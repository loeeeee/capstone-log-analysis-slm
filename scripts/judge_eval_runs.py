#!/usr/bin/env python3
"""REFLEX-judge the summaries of finished eval runs, on one shared set of items.

The runner judges summaries only while it predicts (`--judge`). This scores saved predictions
instead, so runs from any machine compare on the same items: the first N summary ids of the
`--ids-from` run (default: the first run). Runs sampled with the same seed and a larger limit
contain those ids (sample_items keeps a prefix of one shuffle). Judge model: CAPSTONE_JUDGE_MODEL
or configs/llm_gateway.yaml `judge_model`.

    python scripts/judge_eval_runs.py --runs dpo-..._logeval base-qwen2.5-3b_logeval --n 50 --run-id reflex-w7
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from capstone.eval import datasets as ds
from capstone.eval.judge import ReflexJudge, aggregate_judgments
from capstone.llm import ChatClient, default_judge_model

ROOT = ds.ROOT  # the installed package's repo: where its data and outputs live


def load_preds(run: str) -> dict[str, dict]:
    path = ROOT / "outputs" / "eval" / run / "summary" / "predictions.jsonl"
    return {(p := json.loads(ln))["id"]: p for ln in open(path)}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", nargs="+", required=True, help="eval run ids with a summary/ folder")
    ap.add_argument("--ids-from", default=None)
    ap.add_argument("--n", type=int, default=50)
    ap.add_argument("--run-id", required=True)
    args = ap.parse_args()

    sources = {it.id: it.input for it in ds.logeval_items("summary")}
    preds = {r: load_preds(r) for r in args.runs}
    ids = list(preds.get(args.ids_from) or load_preds(args.ids_from or args.runs[0]))[: args.n]
    missing = {r: [i for i in ids if i not in p] for r, p in preds.items()}
    if any(missing.values()):
        raise SystemExit(f"error: runs lack some of the shared ids: { {r: len(m) for r, m in missing.items() if m} }")

    judge = ReflexJudge(ChatClient(), model=default_judge_model(None))
    out = ROOT / "outputs" / "eval" / args.run_id
    out.mkdir(parents=True, exist_ok=True)
    results = {}
    with open(out / "judgments.jsonl", "w") as fh:
        for run in args.runs:
            js = []
            for i in ids:
                j = judge.score(sources[i], preds[run][i]["answer"] or "")
                js.append(j)
                fh.write(json.dumps({"run": run, "id": i, "judgment": j}) + "\n")
            results[run] = aggregate_judgments(js)
            print(run, results[run], flush=True)
    (out / "reflex.json").write_text(json.dumps({"ids": ids, "results": results}, indent=2) + "\n")
    crit = ["groundedness", "coverage", "conciseness"]
    rows = [f"# REFLEX on {len(ids)} shared LogEval summaries (judge: {judge.model})", "",
            "| Run | n scored | " + " | ".join(crit) + " | overall |", "|---|---:|" + "---:|" * (len(crit) + 1)]
    for run, r in results.items():
        rows.append(f"| {run} | {r.get('n_scored', 0)} | " + " | ".join(str(r.get(c)) for c in crit)
                    + f" | {r.get('overall')} |")
    (out / "reflex.md").write_text("\n".join(rows) + "\n")
    print("\n".join(rows))


if __name__ == "__main__":
    main()
