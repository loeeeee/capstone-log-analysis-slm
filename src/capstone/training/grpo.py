"""GRPO with verifiable rewards (W5–6 ablation), starting from the SFT adapter.

Unlike DPO, GRPO needs no teacher answer: every reward is checked against public
ground truth or the input itself, so the larger `schema_dedup` pool (all traces with
GT, whatever the teacher said) is usable, which addresses the W4–5 finding that the
failure-mined DPO pool was too small and too easy.

Rewards (summed by TRL across the two functions):
    format    0.2 if the completion is a valid JSON envelope for its task, else 0
    task      parsing    1 if the template equals the Loghub-2.0 GT template
              anomaly    1 if the label equals the public label
              rca        1 if the fault equals the GT fault (must be a candidate)
              nl2query   1 if the query executes to the GT answer on the train-side DB
              summary    grounding coverage of the summary in its window, 0 if it
                         introduces URLs/IPs/paths/commands absent from the window

Policy init = base + merged SFT adapter; a fresh LoRA is trained on top, so the KL
reference (adapter disabled) is the SFT model.

    python -m capstone.training.grpo --config configs/grpo.yaml [--set key=value ...]
"""

from __future__ import annotations

import argparse
import json
import sqlite3
import time
from collections import Counter
from pathlib import Path
from typing import Any

import yaml

from capstone.inference.guard import ungrounded_entities
from capstone.llm import parse_json_object, stable_seed
from capstone.training.style import grounding_coverage
from capstone.training.tasks import load_task_specs, normalize_answer, prompt_fields

ROOT = Path(__file__).resolve().parents[3]
DEFAULT_CONFIG = ROOT / "configs" / "grpo.yaml"
FORMAT_REWARD = 0.2


def build_dataset(records: list[dict[str, Any]], tasks: list[str] | None = None,
                  anomaly_ratio: float | None = 1.5, max_per_task: int | None = None,
                  seed: int = 13) -> list[dict[str, Any]]:
    """Pool records with something to verify against -> GRPO rows (prompt + reward columns)."""
    specs = load_task_specs()
    rows: list[dict[str, Any]] = []
    seen: set[str] = set()
    for rec in sorted(records, key=lambda r: stable_seed(seed, r["instance_id"])):
        task = rec["task"]
        if (tasks and task not in tasks) or rec["instance_id"] in seen:
            continue
        gt = rec.get("gt") or {}
        meta = (rec.get("meta") or {}).get("source_meta") or {}
        if task == "parsing" and not gt.get("template"):
            continue
        if task == "anomaly" and gt.get("label") not in ("normal", "abnormal"):
            continue
        if task == "rca" and not (gt.get("fault") and meta.get("candidates")):
            continue
        if task == "nl2query" and not gt.get("query"):
            continue
        seen.add(rec["instance_id"])
        rows.append({
            "prompt": specs[task].render_messages(**prompt_fields(task, rec["input"], meta)),
            "task": task,
            "instance_id": rec["instance_id"],
            "dataset": rec.get("dataset") or "",
            "source": rec["input"],
            "gt": json.dumps(gt, ensure_ascii=False),
            "candidates": json.dumps(meta.get("candidates") or []),
        })
    if anomaly_ratio:
        n_ab = sum(1 for r in rows if r["task"] == "anomaly" and json.loads(r["gt"])["label"] == "abnormal")
        cap, kept = int(anomaly_ratio * n_ab), 0
        out = []
        for r in rows:
            if r["task"] == "anomaly" and json.loads(r["gt"])["label"] == "normal":
                kept += 1
                if kept > cap:
                    continue
            out.append(r)
        rows = out
    if max_per_task:
        cnt: Counter[str] = Counter()
        capped = []
        for r in rows:
            cnt[r["task"]] += 1
            if cnt[r["task"]] <= max_per_task:
                capped.append(r)
        rows = capped
    return rows


def _text(completion: Any) -> str:
    if isinstance(completion, list):  # conversational: [{"role": "assistant", "content": ...}]
        return completion[0].get("content", "") if completion else ""
    return str(completion)


def _answer(task: str, text: str, candidates: list[str]) -> dict[str, Any] | None:
    env = parse_json_object(text)
    if not env:
        return None
    return normalize_answer(task, env, candidates=candidates or None)


class Rewards:
    """Reward callables for TRL (`reward_funcs=[r.format, r.task]`). Extra dataset columns
    arrive as keyword lists aligned with `completions`."""

    def __init__(self, nl2_dbs: dict[str, sqlite3.Connection] | None = None) -> None:
        self.nl2_dbs = nl2_dbs or {}

    def format(self, completions: list[Any], task: list[str], candidates: list[str], **_: Any) -> list[float]:
        out = []
        for c, t, cands in zip(completions, task, candidates, strict=True):
            a = _answer(t, _text(c), json.loads(cands))
            ok = a is not None and not (t == "rca" and a.get("off_candidate"))
            out.append(FORMAT_REWARD if ok else 0.0)
        return out

    def task(self, completions: list[Any], task: list[str], gt: list[str], source: list[str],
             dataset: list[str], candidates: list[str], **_: Any) -> list[float]:
        return [self.score(t, _text(c), json.loads(g), s, d, json.loads(cd))
                for c, t, g, s, d, cd in zip(completions, task, gt, source, dataset, candidates, strict=True)]

    def score(self, task: str, text: str, gt: dict[str, Any], source: str, dataset: str,
              candidates: list[str]) -> float:
        a = _answer(task, text, candidates)
        if a is None:
            return 0.0
        if task == "parsing":
            return float(" ".join(a["template"].split()) == " ".join(gt["template"].split()))
        if task == "anomaly":
            return float(a["label"] == gt["label"])
        if task == "rca":
            return float(a["fault"] == gt["fault"] and not a.get("off_candidate"))
        if task == "nl2query":
            conn = self.nl2_dbs.get(dataset)
            if conn is None:
                return float(" ".join(a["query"].split()) == " ".join(gt["query"].split()))
            from capstone.training import nl2query

            try:
                return float(nl2query.run_sql(conn, a["query"]) == gt.get("answer"))
            except sqlite3.Error:
                return 0.0
        if task == "summary":
            if ungrounded_entities(a["summary"], source):
                return 0.0
            return round(grounding_coverage(a["summary"], source), 4)
        return 0.0


def train(cfg: dict[str, Any]) -> dict[str, Any]:
    import torch
    from datasets import Dataset
    from peft import LoraConfig, PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from trl import GRPOConfig, GRPOTrainer

    from capstone.training.filters import build_nl2_dbs
    from capstone.training.sft import _resolve

    seed = int(cfg.get("seed", 13))
    run_id = cfg.get("run_id") or time.strftime("grpo-%Y%m%d-%H%M%S")
    out_dir = _resolve(cfg.get("output_root", "checkpoints")) / run_id
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "train_config.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False))

    records = []
    for p in cfg["pools"]:
        records += [json.loads(line) for line in open(_resolve(p)) if line.strip()]
    d = cfg.get("data") or {}
    rows = build_dataset(records, tasks=d.get("tasks"), anomaly_ratio=d.get("anomaly_ratio", 1.5),
                         max_per_task=d.get("max_per_task"), seed=seed)
    mix = dict(Counter(r["task"] for r in rows))
    ds = Dataset.from_list(rows)
    nl2 = build_nl2_dbs(sorted({r["dataset"] for r in rows if r["task"] == "nl2query"}))
    rewards = Rewards(nl2)

    gpu = torch.cuda.is_available()
    dtype = torch.bfloat16 if gpu else torch.float32
    tok = AutoTokenizer.from_pretrained(cfg["base_model"])
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "left"
    model = AutoModelForCausalLM.from_pretrained(cfg["base_model"], dtype=dtype)
    if cfg.get("sft_adapter"):
        model = PeftModel.from_pretrained(model, str(_resolve(cfg["sft_adapter"]))).merge_and_unload()
    lora = cfg.get("lora") or {}
    peft_cfg = LoraConfig(r=int(lora.get("r", 16)), lora_alpha=int(lora.get("alpha", 32)),
                          lora_dropout=float(lora.get("dropout", 0.05)),
                          target_modules=lora.get("target_modules", "all-linear"), task_type="CAUSAL_LM")
    tr = cfg.get("train") or {}
    args = GRPOConfig(
        output_dir=str(out_dir),
        seed=seed,
        num_generations=int(tr.get("num_generations", 8)),
        max_completion_length=int(tr.get("max_completion_length", 256)),
        temperature=float(tr.get("temperature", 1.0)),
        beta=float(tr.get("beta", 0.04)),
        learning_rate=float(tr.get("lr", 5e-6)),
        num_train_epochs=float(tr.get("epochs", 1)),
        max_steps=int(tr.get("max_steps", -1)),
        per_device_train_batch_size=int(tr.get("batch_size", 8)),
        gradient_accumulation_steps=int(tr.get("grad_accum", 2)),
        logging_steps=int(tr.get("logging_steps", 5)),
        save_strategy=tr.get("save_strategy", "no"),
        bf16=gpu,
        gradient_checkpointing=bool(tr.get("gradient_checkpointing", gpu)),
        report_to="none",
        **(cfg.get("extra_args") or {}),
    )
    trainer = GRPOTrainer(model=model, reward_funcs=[rewards.format, rewards.task], args=args,
                          train_dataset=ds, processing_class=tok, peft_config=peft_cfg)
    t0 = time.time()
    result = trainer.train()
    trainer.save_model(str(out_dir / "adapter"))
    tok.save_pretrained(str(out_dir / "adapter"))
    summary = {
        "run_id": run_id, "base_model": cfg["base_model"], "sft_adapter": cfg.get("sft_adapter"),
        "device": "gpu" if gpu else "cpu", "n_prompts": len(ds), "task_mix": mix,
        "wall_s": round(time.time() - t0, 1), "metrics": dict(result.metrics),
        "log_history": trainer.state.log_history, "adapter_dir": str(out_dir / "adapter"),
        "note": "adapter applies on top of base+merged SFT adapter",
    }
    (out_dir / "train_summary.json").write_text(json.dumps(summary, indent=2, default=str) + "\n")
    return summary


def main(argv: list[str] | None = None) -> None:
    from capstone.training.sft import load_config

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    ap.add_argument("--set", dest="overrides", action="append", default=[])
    ap.add_argument("--dry-run", action="store_true", help="build the dataset and print its mix, no training")
    args = ap.parse_args(argv)
    cfg = load_config(args.config, args.overrides)
    if args.dry_run:
        from capstone.training.sft import _resolve

        recs = [json.loads(line) for p in cfg["pools"] for line in open(_resolve(p)) if line.strip()]
        d = cfg.get("data") or {}
        rows = build_dataset(recs, d.get("tasks"), d.get("anomaly_ratio", 1.5), d.get("max_per_task"),
                             int(cfg.get("seed", 13)))
        print(json.dumps({"n_prompts": len(rows), "task_mix": dict(Counter(r["task"] for r in rows))}, indent=2))
        return
    s = train(cfg)
    print(json.dumps({k: v for k, v in s.items() if k != "log_history"}, indent=2, default=str))


if __name__ == "__main__":
    main()
