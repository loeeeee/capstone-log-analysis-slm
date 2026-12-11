"""Failure mining for DPO (W5): student mistakes become rejected responses.

Runs the SFT student over a pool of *verified* teacher traces (a filtered
`all_tasks.jsonl`, never the held-out split), re-checks every student answer with
the same verifiers used for teacher filtering (schema, public-label agreement,
Drain parser agreement, nl2query execution, summary grounding) and emits a
preference pair whenever the student fails:

    {"prompt": [...], "chosen": [{assistant: verified reference}],
     "rejected": [{assistant: student output}], "failure": "<reason>", ...}

Each prompt is decoded greedily plus `--samples` sampled completions, so a prompt
can yield several distinct rejected responses (on-policy negatives).

Usage:
    python -m capstone.training.dpo_pairs --pool <all_tasks.jsonl> \
        --base-model Qwen/Qwen2.5-1.5B-Instruct --adapter checkpoints/<sft>/adapter \
        --out data/dpo/<name>
"""

from __future__ import annotations

import argparse
import json
import random
import time
from collections import Counter
from pathlib import Path
from typing import Any

from capstone.llm import parse_json_object, stable_seed
from capstone.training import filters as F
from capstone.training.sft_data import completion_json, relabeled_example, to_example
from capstone.training.tasks import load_task_specs, normalize_answer

# dedup / style / length are dataset-level, not correctness checks
VERIFY = ["schema_valid", "label_valid", "label_agreement", "parser_agreement", "executable_agreement", "grounding"]


def verify(student_rec: dict[str, Any], ctx: F.FilterContext) -> str | None:
    """None if the student answer passes every verifier, else the first failure reason."""
    for name in VERIFY:
        res = F.FILTERS[name](student_rec, ctx)
        if not res.keep:
            return f"{name}:{res.reason or 'fail'}"
    return None


def student_record(pool_rec: dict[str, Any], text: str) -> dict[str, Any]:
    env = parse_json_object(text)
    cands = ((pool_rec.get("meta") or {}).get("source_meta") or {}).get("candidates")
    out = normalize_answer(pool_rec["task"], env or {}, candidates=cands) if env else None
    rec = {k: v for k, v in pool_rec.items() if k not in ("raw_output", "output", "filter_scores")}
    rec["raw_output"] = text
    rec["output"] = out
    return rec


class Generator:
    def __init__(self, base_model: str, adapter: str | None, max_new_tokens: int = 256) -> None:
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.torch = torch
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        dtype = torch.bfloat16 if self.device == "cuda" else torch.float32
        self.tok = AutoTokenizer.from_pretrained(adapter or base_model)
        model = AutoModelForCausalLM.from_pretrained(base_model, dtype=dtype)
        if adapter:
            from peft import PeftModel

            model = PeftModel.from_pretrained(model, adapter).merge_and_unload()
        self.model = model.to(self.device).eval()
        self.max_new_tokens = max_new_tokens

    def __call__(self, messages: list[dict[str, str]], samples: int, temperature: float) -> list[str]:
        ids = self.tok.apply_chat_template(messages, add_generation_prompt=True, return_tensors="pt", return_dict=True)
        ids = {k: v.to(self.device) for k, v in ids.items()}
        n_in = ids["input_ids"].shape[1]
        pad = self.tok.pad_token_id or self.tok.eos_token_id
        outs: list[str] = []
        with self.torch.inference_mode():
            g = self.model.generate(**ids, max_new_tokens=self.max_new_tokens, do_sample=False, pad_token_id=pad)
            outs.append(self.tok.decode(g[0][n_in:], skip_special_tokens=True))
            if samples > 0:
                g = self.model.generate(
                    **ids, max_new_tokens=self.max_new_tokens, do_sample=True, temperature=temperature,
                    top_p=0.95, num_return_sequences=samples, pad_token_id=pad,
                )
                outs.extend(self.tok.decode(x[n_in:], skip_special_tokens=True) for x in g)
        return outs


def _chosen_label(pair: dict[str, Any]) -> str | None:
    if pair.get("task") != "anomaly":
        return None
    env = parse_json_object(pair["chosen"][0]["content"]) or {}
    return env.get("label")


def balance_pairs(
    pairs: list[dict[str, Any]], max_per_prompt: int | None = 2, anomaly_ratio: float | None = 1.5, seed: int = 13
) -> list[dict[str, Any]]:
    """Curb the two skews that collapsed the first strong DPO run (2026-12-02): many rejected
    samples for one prompt, and anomaly pairs whose chosen label is ~90% 'normal'
    (the policy learned to always answer 'normal'). Deterministic for a given seed."""
    order = sorted(pairs, key=lambda q: stable_seed("dpo-balance", seed, q["instance_id"], q["rejected"][0]["content"]))
    per_prompt: Counter[str] = Counter()
    kept = []
    for q in order:
        if max_per_prompt and per_prompt[q["instance_id"]] >= max_per_prompt:
            continue
        per_prompt[q["instance_id"]] += 1
        kept.append(q)
    if anomaly_ratio is not None:
        labels = Counter(_chosen_label(q) for q in kept if q.get("task") == "anomaly")
        if len(labels) == 2:
            minority = min(labels.values())
            cap = {lab: (n if n == minority else int(round(anomaly_ratio * minority))) for lab, n in labels.items()}
            used: Counter[str] = Counter()
            out = []
            for q in kept:
                lab = _chosen_label(q)
                if lab is not None:
                    if used[lab] >= cap.get(lab, 0):
                        continue
                    used[lab] += 1
                out.append(q)
            kept = out
    return kept


def mine(
    pool_path: Path,
    out_dir: Path,
    gen: Any,
    samples: int = 2,
    temperature: float = 0.8,
    limit: int | None = None,
    seed: int = 13,
    exclude_ids: set[str] | None = None,
    relabel_pool: Path | None = None,
    relabel_tasks: tuple[str, ...] = ("anomaly",),
) -> dict[str, Any]:
    specs = load_task_specs()
    pool = [json.loads(line) for line in open(pool_path)]
    if relabel_pool is not None:
        # anomaly lines the teacher got wrong: chosen = the public label (same targets as SFT)
        have = {r["instance_id"] for r in pool}
        for line in open(relabel_pool):
            r = json.loads(line)
            if r["instance_id"] not in have and relabeled_example(r, specs, relabel_tasks) is not None:
                pool.append(r)
                have.add(r["instance_id"])
    if exclude_ids:
        pool = [r for r in pool if r["instance_id"] not in exclude_ids]
    random.Random(seed).shuffle(pool)
    if limit:
        pool = pool[:limit]
    ctx = F.build_context(pool)
    out_dir.mkdir(parents=True, exist_ok=True)
    pairs_path = out_dir / "pairs.jsonl"
    stats: Counter[str] = Counter()
    fails: Counter[str] = Counter()
    t0 = time.time()
    with open(pairs_path, "w") as f:
        for rec in pool:
            ex = to_example(rec, specs)
            fixed = relabeled_example(rec, specs, relabel_tasks) if relabel_pool is not None else None
            if fixed is not None:
                ex = fixed
                stats["prompts:relabeled"] += 1
            if ex is None:
                continue
            stats[f"prompts:{rec['task']}"] += 1
            chosen = ex["completion"][0]["content"]
            seen: set[str] = set()
            for text in gen(ex["prompt"], samples, temperature):
                norm = " ".join(text.split())
                if norm in seen:
                    continue
                seen.add(norm)
                reason = verify(student_record(rec, text), ctx)
                stats["completions"] += 1
                if reason is None:
                    stats["passed"] += 1
                    continue
                fails[reason] += 1
                f.write(json.dumps({
                    "prompt": ex["prompt"],
                    "chosen": [{"role": "assistant", "content": chosen}],
                    "rejected": [{"role": "assistant", "content": text}],
                    "task": rec["task"],
                    "instance_id": rec["instance_id"],
                    "failure": reason,
                }, ensure_ascii=False) + "\n")
                stats[f"pairs:{rec['task']}"] += 1
                stats["pairs"] += 1
    manifest = {
        "pool": str(pool_path),
        "relabel_pool": str(relabel_pool) if relabel_pool else None,
        "samples_per_prompt": samples,
        "temperature": temperature,
        "wall_s": round(time.time() - t0, 1),
        "stats": dict(stats),
        "failure_reasons": dict(fails.most_common()),
    }
    (out_dir / "dpo_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    return manifest


def teacher_error_pairs(pool_path: Path, out_dir: Path, tasks: tuple[str, ...] = ("anomaly", "parsing", "rca")) -> dict[str, Any]:
    """Preference pairs from the *teacher's* mistakes, before any student exists.

    For every trace in ``pool_path`` (use the deduplicated pool, e.g.
    ``filtered/schema_dedup/all_tasks.jsonl``) where the teacher's answer
    contradicts the public answer: chosen = the public answer (same target as
    ``sft_data --relabel-tasks``), rejected = the teacher's own reply reduced to
    its envelope fields. These are off-policy negatives: plausible, confidently
    stated errors from a strong model, complementing the on-policy student
    failures that ``mine`` collects after SFT.
    """
    specs = load_task_specs()
    out_dir.mkdir(parents=True, exist_ok=True)
    stats: Counter[str] = Counter()
    with open(pool_path) as src, open(out_dir / "pairs.jsonl", "w") as f:
        for line in src:
            rec = json.loads(line)
            fixed = relabeled_example(rec, specs, tasks)
            if fixed is None:
                continue
            spec = specs[rec["task"]]
            rejected = completion_json(rec["task"], rec, list(spec.envelope))
            if rejected is None:
                continue
            f.write(json.dumps({
                "prompt": fixed["prompt"],
                "chosen": fixed["completion"],
                "rejected": [{"role": "assistant", "content": rejected}],
                "task": rec["task"],
                "instance_id": rec["instance_id"],
                "failure": "teacher:label_agreement",
                "source": "teacher_error",
            }, ensure_ascii=False) + "\n")
            stats[f"pairs:{rec['task']}"] += 1
            stats["pairs"] += 1
    manifest = {"pool": str(pool_path), "tasks": list(tasks), "source": "teacher_error", "stats": dict(stats)}
    (out_dir / "dpo_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    return manifest


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pool", type=Path, required=True, help="filtered all_tasks.jsonl (verified traces)")
    ap.add_argument("--base-model", default=None, help="required unless --teacher-errors")
    ap.add_argument("--adapter", default=None)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--samples", type=int, default=2)
    ap.add_argument("--temperature", type=float, default=0.8)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--max-new-tokens", type=int, default=256)
    ap.add_argument("--relabel-pool", type=Path, default=None,
                    help="also mine anomaly traces the teacher got wrong, with the public label as chosen")
    ap.add_argument("--relabel-tasks", default="anomaly",
                    help="comma-separated tasks whose teacher errors are mined with the public answer as chosen")
    ap.add_argument("--teacher-errors", action="store_true",
                    help="no student: emit pairs from teacher errors in --pool (chosen = public answer)")
    args = ap.parse_args(argv)
    rtasks = tuple(t.strip() for t in args.relabel_tasks.split(",") if t.strip())
    if args.teacher_errors:
        print(json.dumps(teacher_error_pairs(args.pool, args.out, rtasks), indent=2))
        return
    if not args.base_model:
        ap.error("--base-model is required unless --teacher-errors")
    gen = Generator(args.base_model, args.adapter, args.max_new_tokens)
    print(json.dumps(mine(args.pool, args.out, gen, args.samples, args.temperature, args.limit,
                          relabel_pool=args.relabel_pool, relabel_tasks=rtasks), indent=2))


if __name__ == "__main__":
    main()
