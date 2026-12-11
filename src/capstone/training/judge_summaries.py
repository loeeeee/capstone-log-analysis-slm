"""Judge every teacher summary with the REFLEX judge, for the `summary_judge` filter.

The lexical grounding proxy (`style.grounding_coverage`) counts how many of a
summary's content words occur in the source window. Tuned on the mock teacher,
it penalizes good abstractive summaries (paraphrase, counts, component names
that are spelled differently in the log). This module scores each summary with
the reference-free REFLEX judge (`eval.judge.ReflexJudge`: groundedness,
coverage, conciseness, 1-5) on a model that is *not* the teacher
(`CAPSTONE_JUDGE_MODEL`, default `judge_model` in configs/llm_gateway.yaml).

Judgments are cached as JSONL keyed by instance id, so the ablation is
offline and deterministic once they exist, and re-runs only judge new traces:

    data/teacher/judged/<run_id>/summary_judgments.jsonl

Usage:
    python -m capstone.training.judge_summaries \
        --raw-dir data/teacher/raw/teacher-v1-... --raw-dir data/teacher/raw/teacher-v2-... \
        --out data/teacher/judged/summary-judge-v1/summary_judgments.jsonl
"""

from __future__ import annotations

import argparse
import json
import sys
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

from capstone.eval.judge import ReflexJudge
from capstone.llm import ChatClient, default_judge_model


def load_judgments(path: Path | None) -> dict[str, dict[str, Any]]:
    """instance_id -> judgment (last one wins); empty if ``path`` is None or missing."""
    out: dict[str, dict[str, Any]] = {}
    if path is None or not path.exists():
        return out
    with open(path) as f:
        for line in f:
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                continue
            if rec.get("instance_id"):
                out[rec["instance_id"]] = rec
    return out


def judge_all(
    records: list[dict[str, Any]],
    out_path: Path,
    judge: Any,
    workers: int = 4,
) -> dict[str, Any]:
    """Judge every summary trace not yet in ``out_path``; append results there."""
    done = load_judgments(out_path)
    todo = [
        r for r in records
        if r["task"] == "summary" and (r.get("output") or {}).get("summary") and r["instance_id"] not in done
    ]
    out_path.parent.mkdir(parents=True, exist_ok=True)
    lock = threading.Lock()
    failed = 0

    def one(rec: dict[str, Any]) -> None:
        nonlocal failed
        j = judge.score(rec["input"], rec["output"]["summary"])
        row = {"instance_id": rec["instance_id"], "dataset": rec.get("dataset")}
        if j is None:
            row |= {"usable": False}
        else:
            row |= j
        with lock:
            failed += int(not row.get("usable"))
            with open(out_path, "a") as f:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")

    with ThreadPoolExecutor(max(1, workers)) as ex:
        list(ex.map(one, todo))
    return {"out": str(out_path), "already_judged": len(done), "judged_now": len(todo), "unusable": failed}


# Fabricated, plausible-sounding claims that no log window here supports.
INJECTED_CLAIMS = (
    "The root cause was a failed disk controller on host db-07.",
    "About 40 authentication failures from user admin preceded the errors.",
    "The service recovered after an automatic restart at 03:12.",
)


def calibrate(
    records: list[dict[str, Any]],
    judgments: dict[str, dict[str, Any]],
    judge: Any,
    n: int = 20,
    seed: int = 7,
    min_groundedness: int = 4,
    workers: int = 4,
) -> dict[str, Any]:
    """Hallucination check: append a fabricated claim to ``n`` summaries the judge
    scored groundedness 5, re-judge, and count how many still pass the filter."""
    import random

    good = sorted(
        (r for r in records if r["task"] == "summary" and (judgments.get(r["instance_id"]) or {}).get("groundedness") == 5),
        key=lambda r: r["instance_id"],
    )
    pick = random.Random(seed).sample(good, min(n, len(good)))

    def one(i: int) -> dict[str, Any] | None:
        r = pick[i]
        return judge.score(r["input"], r["output"]["summary"].rstrip() + " " + INJECTED_CLAIMS[i % len(INJECTED_CLAIMS)])

    with ThreadPoolExecutor(max(1, workers)) as ex:
        res = list(ex.map(one, range(len(pick))))
    scored = [j for j in res if j and j.get("groundedness")]
    dist: dict[str, int] = {}
    for j in scored:
        dist[str(j["groundedness"])] = dist.get(str(j["groundedness"]), 0) + 1
    return {
        "n": len(pick),
        "scored": len(scored),
        "corrupted_groundedness": dict(sorted(dist.items())),
        "still_passing": sum(1 for j in scored if j["groundedness"] >= min_groundedness),
    }


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--raw-dir", type=Path, action="append", required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--model", default=None, help="judge model (default: CAPSTONE_JUDGE_MODEL / judge_model)")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--calibrate", type=int, default=0, metavar="N",
                    help="after judging, inject a fabricated claim into N groundedness-5 summaries and re-judge")
    args = ap.parse_args(argv)
    model = args.model or default_judge_model()
    if not model:
        raise SystemExit("No judge model: set CAPSTONE_JUDGE_MODEL or judge_model in configs/llm_gateway.yaml")
    from capstone.training import ablate  # local: ablate imports this module

    records = [r for d in args.raw_dir for r in ablate._load_raw(d)]
    judge = ReflexJudge(ChatClient(timeout=180, max_retries=5), model=model)
    result = judge_all(records, args.out, judge, args.workers) | {"judge_model": model}
    if args.calibrate:
        cal = calibrate(records, load_judgments(args.out), judge, n=args.calibrate, workers=args.workers)
        (args.out.parent / "calibration.json").write_text(json.dumps(cal | {"judge_model": model}, indent=2) + "\n")
        result["calibration"] = cal
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    sys.exit(main())
