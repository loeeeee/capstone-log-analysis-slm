"""Summary-targeted DPO pairs: the student's own grounded summaries against its ungrounded ones.

The failure-mined DPO set (`dpo_pairs`) holds few summary pairs: the training pool has 7 summary
prompts. DPO on it lowered REFLEX groundedness (3.43 -> 3.02 on the same seed,
reports/toolchain_w5_7.md §11). This builds pairs that target summaries directly, in three steps
on two machines:

    windows   (allegany: reads the full raw logs) 20-line windows from training-side sources
    generate  (GPU) greedy + sampled summaries from the SFT policy, one row per window
    pairs     (gateway) score every distinct sample, pair a grounded one with ungrounded ones

Windows come from the same sources as the teacher summary pool (full raw Loghub logs, the full
BGL stream) under a different seed, and are dropped if any line is a held-out Loghub-2.0 line, a
LogEval line, or a line of the BGL_2k file the end-to-end eval windows are cut from, or if the
window is already in the teacher pool. The LogEval summary eval set is never read.

A sample is *grounded* (chosen) if the mining judge scores groundedness >= 4 and coverage >= 3,
it names no URL/IP/path/command absent from the window, and its lexical grounding coverage is at
least 0.55 (the pool's grounding filter). It is *ungrounded* (rejected) if the judge scores
groundedness <= 2, or it names an absent entity, or its lexical coverage is below 0.55; and it is
only paired if it names an absent entity or the judge rates it strictly less grounded than the
chosen sample (rule fixed 2026-12-08, before any training on the pairs: 28 of the first 69 pairs
had no judged gap).
Unparseable samples are not used: they are a schema failure, not a grounding one. Per window the
best grounded sample is paired with at most two ungrounded ones.

The mining judge is a different model family from the REFLEX evaluation judge, so DPO is not
fitted to the evaluator's own preferences.

    python -m capstone.training.summary_pairs windows --out data/dpo/summary/windows.jsonl --per-log 20 \
        --teacher-pools data/teacher/raw/*/summary.jsonl
    python -m capstone.training.summary_pairs generate --windows data/dpo/summary/windows.jsonl \
        --base-model Qwen/Qwen2.5-3B-Instruct --adapter checkpoints/<sft>/adapter --out .../samples.jsonl
    python -m capstone.training.summary_pairs pairs --samples .../samples.jsonl --judge-model gpt-5.4-mini \
        --out data/dpo/summary
"""

from __future__ import annotations

import argparse
import json
import random
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

from capstone.inference.guard import ungrounded_entities
from capstone.llm import parse_json_object
from capstone.training import sources as S
from capstone.training.style import grounding_coverage
from capstone.training.tasks import load_task_specs, normalize_answer, prompt_fields

GROUNDING_MIN = 0.55
CHOSEN_GROUNDEDNESS, CHOSEN_COVERAGE, REJECTED_GROUNDEDNESS = 4, 3, 2
MAX_REJECTED = 2


# ------------------------------------------------------------------ windows

def _e2e_contents() -> set[str]:
    from capstone.eval.e2e import labeled_lines

    out: set[str] = set()
    for text, _ in labeled_lines("bgl"):
        out.add(S.norm_content(text))
        out.update(S.norm_content(text[m.end():]) for m in S._SUFFIX_RE.finditer(text))
    return out


def build_windows(per_log: int, bgl_windows: int, seed: int, teacher_pools: list[Path]) -> tuple[list[dict], dict]:
    excluded = set(S._logeval_excluded_full() | S._held_out_contents()) | _e2e_contents()
    raw = S.summary_pool_raw(per_log=per_log * 3, seed=seed)  # oversample, then drop e2e overlaps
    bgl = S._summary_pool_bgl_full(excluded, bgl_windows * 3, random.Random(f"{seed}:bgl"), S.BGL_FULL, 200_000)
    have: set[str] = set()
    for path in teacher_pools:  # any window the teacher already summarised (all pool versions)
        for ln in open(path):
            try:
                have.add(json.loads(ln).get("instance_id", ""))
            except json.JSONDecodeError:
                continue
    stats: Counter[str] = Counter()
    out, per_ds = [], Counter()
    for w in raw + bgl:
        cap = bgl_windows if w["dataset"] == "BGL" else per_log
        if per_ds[w["dataset"]] >= cap:
            continue
        if w["instance_id"] in have:
            stats["drop:in_teacher_pool"] += 1
            continue
        lines = [ln.split("] ", 1)[1] if ln.startswith("[") and "] " in ln else ln for ln in w["input"].splitlines()]
        if any(S._raw_line_excluded(ln, excluded) for ln in lines):
            stats["drop:eval_overlap"] += 1
            continue
        w = {**w, "instance_id": w["instance_id"].replace("summary:", "summary-dpo:")}
        out.append(w)
        per_ds[w["dataset"]] += 1
    stats.update({f"kept:{k}": v for k, v in per_ds.items()})
    return out, dict(stats)


# ------------------------------------------------------------------ generate

def summary_messages(text: str) -> list[dict[str, str]]:
    return load_task_specs()["summary"].render_messages(**prompt_fields("summary", text))


def generate(windows: list[dict], gen: Any, samples: int, temperature: float, out: Path) -> dict[str, Any]:
    t0 = time.time()
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w") as fh:
        for w in windows:
            msgs = summary_messages(w["input"])
            texts = gen(msgs, samples, temperature)
            fh.write(json.dumps({"instance_id": w["instance_id"], "dataset": w["dataset"], "input": w["input"],
                                 "prompt": msgs, "completions": texts}, ensure_ascii=False) + "\n")
            fh.flush()
    return {"windows": len(windows), "samples_per_window": samples + 1, "temperature": temperature,
            "wall_s": round(time.time() - t0, 1)}


# ------------------------------------------------------------------ pairs

def _summary(text: str) -> str | None:
    env = parse_json_object(text)
    ans = normalize_answer("summary", env) if env else None
    return ans["summary"] if ans and ans.get("summary") else None


def grade(window: str, completion: str, judgment: dict[str, Any] | None) -> dict[str, Any]:
    s = _summary(completion)
    if s is None:
        return {"parsed": False}
    ents = ungrounded_entities(s, window)
    cov = grounding_coverage(s, window)
    g = (judgment or {}).get("groundedness")
    c = (judgment or {}).get("coverage")
    chosen = (g is not None and c is not None and g >= CHOSEN_GROUNDEDNESS and c >= CHOSEN_COVERAGE
              and not ents and cov >= GROUNDING_MIN)
    reasons = [r for r, bad in (("judge_groundedness", g is not None and g <= REJECTED_GROUNDEDNESS),
                                ("ungrounded_entities", bool(ents)), ("low_lexical_grounding", cov < GROUNDING_MIN))
               if bad]
    return {"parsed": True, "summary": s, "groundedness": g, "coverage": c,
            "conciseness": (judgment or {}).get("conciseness"), "lexical_grounding": round(cov, 3),
            "ungrounded_entities": ents[:5], "chosen_ok": chosen, "rejected_for": reasons}


def make_pairs(row: dict[str, Any], graded: list[tuple[str, dict[str, Any]]]) -> list[dict[str, Any]]:
    good = [(t, g) for t, g in graded if g.get("chosen_ok")]
    bad = [(t, g) for t, g in graded if g.get("parsed") and g["rejected_for"]]
    if not good or not bad:
        return []
    best = max(good, key=lambda tg: (tg[1]["groundedness"], tg[1]["coverage"], tg[1]["lexical_grounding"]))
    # a pair must carry a judged groundedness gap (or a hallucinated entity): lexical overlap alone
    # rejects summaries the judge rates as grounded as the chosen one
    bad = [(t, g) for t, g in bad if g["ungrounded_entities"] or (g["groundedness"] or 0) < best[1]["groundedness"]]
    if not bad:
        return []
    worst = sorted(bad, key=lambda tg: ((tg[1]["groundedness"] or 0), tg[1]["lexical_grounding"]))[:MAX_REJECTED]
    return [{"prompt": row["prompt"], "chosen": [{"role": "assistant", "content": best[0]}],
             "rejected": [{"role": "assistant", "content": t}], "task": "summary",
             "instance_id": row["instance_id"], "failure": "summary:" + "+".join(g["rejected_for"]),
             "chosen_scores": {k: best[1][k] for k in ("groundedness", "coverage", "lexical_grounding")},
             "rejected_scores": {k: g[k] for k in ("groundedness", "coverage", "lexical_grounding")}}
            for t, g in worst]


def pairs_from_graded(samples: Path, out_dir: Path) -> dict[str, Any]:
    """Rebuild pairs.jsonl from an earlier run's graded.jsonl (no judge calls)."""
    rows = [json.loads(ln) for ln in open(samples)]
    by_row: dict[str, list[tuple[str, dict[str, Any]]]] = {}
    for ln in open(out_dir / "graded.jsonl"):
        g = json.loads(ln)
        by_row.setdefault(g.pop("instance_id"), []).append((g.pop("completion"), g))
    pairs = [p for r in rows for p in make_pairs(r, by_row.get(r["instance_id"], []))]
    with open(out_dir / "pairs.jsonl", "w") as fh:
        for p in pairs:
            fh.write(json.dumps(p, ensure_ascii=False) + "\n")
    m = json.loads((out_dir / "summary_pairs_manifest.json").read_text())
    m.update({"windows_with_pair": len({p["instance_id"] for p in pairs}), "pairs": len(pairs),
              "pair_rule": "rejected needs an absent entity or a lower judged groundedness than chosen"})
    (out_dir / "summary_pairs_manifest.json").write_text(json.dumps(m, indent=2) + "\n")
    return m


def build_pairs(samples: Path, out_dir: Path, judge_model: str, workers: int = 8) -> dict[str, Any]:
    from capstone.eval.judge import ReflexJudge
    from capstone.llm import ChatClient

    judge = ReflexJudge(ChatClient(), model=judge_model)
    rows = [json.loads(ln) for ln in open(samples)]
    jobs = []
    for r in rows:
        seen: set[str] = set()
        for t in r["completions"]:
            k = " ".join(t.split())
            if k not in seen:
                seen.add(k)
                jobs.append((r, t))

    def score(job: tuple[dict, str]) -> tuple[dict, str, dict[str, Any]]:
        r, t = job
        s = _summary(t)
        j = judge.score(r["input"], s) if s is not None else None
        return r, t, grade(r["input"], t, j)

    t0 = time.time()
    with ThreadPoolExecutor(max_workers=workers) as pool:
        scored = list(pool.map(score, jobs))
    out_dir.mkdir(parents=True, exist_ok=True)
    by_row: dict[str, list[tuple[str, dict[str, Any]]]] = {}
    with open(out_dir / "graded.jsonl", "w") as fh:
        for r, t, g in scored:
            by_row.setdefault(r["instance_id"], []).append((t, g))
            fh.write(json.dumps({"instance_id": r["instance_id"], "completion": t, **g}, ensure_ascii=False) + "\n")
    pairs = [p for r in rows for p in make_pairs(r, by_row.get(r["instance_id"], []))]
    with open(out_dir / "pairs.jsonl", "w") as fh:
        for p in pairs:
            fh.write(json.dumps(p, ensure_ascii=False) + "\n")
    gs = [g for _, _, g in scored]
    judged = [g for g in gs if g.get("groundedness") is not None]
    manifest = {
        "samples": str(samples), "judge_model": judge_model, "wall_s": round(time.time() - t0, 1),
        "windows": len(rows), "distinct_completions": len(gs), "parsed": sum(g["parsed"] for g in gs),
        "judged": len(judged),
        "mean_groundedness": round(sum(g["groundedness"] for g in judged) / len(judged), 3) if judged else None,
        "grounded": sum(bool(g.get("chosen_ok")) for g in gs),
        "ungrounded": sum(bool(g.get("rejected_for")) for g in gs),
        "rejected_for": dict(Counter(r for g in gs for r in g.get("rejected_for", []))),
        "windows_with_pair": len({p["instance_id"] for p in pairs}), "pairs": len(pairs),
        "pair_rule": "rejected needs an absent entity or a lower judged groundedness than chosen",
    }
    (out_dir / "summary_pairs_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    return manifest


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    w = sub.add_parser("windows")
    w.add_argument("--out", type=Path, required=True)
    w.add_argument("--per-log", type=int, default=20)
    w.add_argument("--bgl-windows", type=int, default=40)
    w.add_argument("--seed", type=int, default=2026)
    w.add_argument("--teacher-pools", type=Path, nargs="*", default=[],
                   help="teacher summary jsonl files whose windows are left out")
    g = sub.add_parser("generate")
    g.add_argument("--windows", type=Path, required=True)
    g.add_argument("--base-model", required=True)
    g.add_argument("--adapter", default=None)
    g.add_argument("--samples", type=int, default=4)
    g.add_argument("--temperature", type=float, default=0.8)
    g.add_argument("--out", type=Path, required=True)
    p = sub.add_parser("pairs")
    p.add_argument("--samples", type=Path, required=True)
    p.add_argument("--judge-model", required=True)
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--from-graded", action="store_true", help="reuse --out/graded.jsonl, no judge calls")
    args = ap.parse_args(argv)

    if args.cmd == "windows":
        ws, stats = build_windows(args.per_log, args.bgl_windows, args.seed, args.teacher_pools)
        args.out.parent.mkdir(parents=True, exist_ok=True)
        with open(args.out, "w") as fh:
            for x in ws:
                fh.write(json.dumps(x, ensure_ascii=False) + "\n")
        print(json.dumps({"windows": len(ws), **stats}, indent=2))
    elif args.cmd == "generate":
        from capstone.training.dpo_pairs import Generator

        ws = [json.loads(ln) for ln in open(args.windows)]
        m = generate(ws, Generator(args.base_model, args.adapter), args.samples, args.temperature, args.out)
        print(json.dumps(m, indent=2))
    elif args.from_graded:
        print(json.dumps(pairs_from_graded(args.samples, args.out), indent=2))
    else:
        print(json.dumps(build_pairs(args.samples, args.out, args.judge_model, args.workers), indent=2))


if __name__ == "__main__":
    main()
