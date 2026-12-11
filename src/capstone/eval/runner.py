"""Evaluation harness runner.

One command, one run directory:
    python -m capstone.eval.runner \
        --tasks parsing,anomaly,diagnosis,summary \
        --set logeval --predictor chat --model <teacher> \
        --limit 300 --seed 7 --run-id zero_shot_reference

Outputs under outputs/eval/<run_id>/:
    <task>/predictions.jsonl  <task>/metrics.json  manifest.json  summary.md
"""

from __future__ import annotations

import argparse
import json
import sqlite3
import sys
import time
from pathlib import Path
from typing import Any

from capstone.eval import datasets as ds
from capstone.eval.judge import ReflexJudge
from capstone.eval.metrics import (
    anomaly_metrics,
    calibration_metrics,
    parsing_metrics,
    rca_metrics,
    summary_metrics,
)
from capstone.eval.metrics.parsing import confusion_preview
from capstone.eval.predictors import (
    ChatPredictor,
    ConstantPredictor,
    FilePredictor,
    OraclePredictor,
    Predictor,
)
from capstone.llm import ChatClient, default_judge_model
from capstone.training import nl2query

ROOT = Path(__file__).resolve().parents[3]


def _nl2query_metrics(predictions: list[dict[str, Any]], items: list[ds.EvalItem]) -> dict[str, Any]:
    held: dict[str, set[int]] = {}
    from capstone.splits import SPLITS_DIR

    split = SPLITS_DIR / "held_out_test.jsonl"
    if split.exists():
        for line in split.read_text().splitlines():
            rec = json.loads(line)
            held.setdefault(rec["dataset"], set()).add(int(rec["line_id"]))
    dbs: dict[str, sqlite3.Connection] = {}
    ok = err = 0
    for pred, item in zip(predictions, items, strict=False):
        dsname = item.meta.get("dataset")
        if dsname not in dbs:
            try:
                dbs[dsname] = nl2query.build_db(dsname, only_line_ids=held.get(dsname))
            except Exception:
                dbs[dsname] = None  # type: ignore[assignment]
        conn = dbs.get(dsname)
        if conn is None:
            continue
        try:
            ans = nl2query.run_sql(conn, pred["answer"])
            pred["correct"] = int(nl2query.answers_equal(ans, item.meta.get("answer")))  # per item, for bootstrap CIs
            ok += pred["correct"]
        except sqlite3.Error:
            pred["correct"] = 0
            err += 1
    n = len(predictions)
    return {
        "n": n,
        "exec_accuracy": round(ok / n, 4) if n else 0.0,
        "sql_error_rate": round(err / n, 4) if n else 0.0,
    }


def run_task(
    task: str,
    items: list[ds.EvalItem],
    predictor: Predictor,
    out_dir: Path,
    judge: ReflexJudge | None = None,
    judge_limit: int | None = None,
) -> dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    predictions: list[dict[str, Any]] = []
    batch = getattr(predictor, "predict_batch", None)
    preds_iter = batch(items) if batch is not None else (predictor.predict(it) for it in items)
    for item, pred in zip(items, preds_iter, strict=True):
        predictions.append(
            {
                "id": pred.id,
                "answer": pred.answer,
                "text": pred.text[:4000],
                "confidence": pred.confidence,
                "gold": item.gold,
                "raw": pred.raw,
            }
        )
    preds = [p["answer"] for p in predictions]
    golds = [p["gold"] for p in predictions]
    metrics: dict[str, Any] = {"task": task, "predictor": predictor.name, "n": len(items)}

    if task == "parsing":
        metrics.update(parsing_metrics(preds, golds))
        metrics["top_confusions"] = confusion_preview(preds, golds)
    elif task == "anomaly":
        metrics.update(anomaly_metrics(preds, golds))
    elif task == "diagnosis":
        cands = [it.meta.get("candidates") for it in items]
        metrics.update(rca_metrics(preds, golds, cands))
    elif task == "summary":
        metrics.update(summary_metrics(preds, golds))
        if judge is not None:
            from capstone.eval.judge import aggregate_judgments

            scored = len(items) if judge_limit is None else min(len(items), judge_limit)
            judgments = [judge.score(it.input, p["answer"]) for it, p in zip(items[:scored], predictions[:scored], strict=False)]
            metrics["reflex"] = aggregate_judgments(judgments)
    elif task == "nl2query":
        metrics.update(_nl2query_metrics(predictions, items))
    else:
        metrics["note"] = "no task-specific metric; see predictions.jsonl"

    confs = [p["confidence"] for p in predictions]
    if task in ("anomaly", "diagnosis") and any(c is not None for c in confs):
        usable = [(c, 1 if pr == g else 0) for c, pr, g in zip(confs, preds, golds, strict=False) if c is not None]
        if usable:
            metrics["calibration"] = calibration_metrics([u[0] for u in usable], [u[1] for u in usable])

    with open(out_dir / "predictions.jsonl", "w") as f:
        for p in predictions:
            f.write(json.dumps(p, ensure_ascii=False) + "\n")
    (out_dir / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")
    return metrics


def resolve_predictor(args: argparse.Namespace) -> Predictor:
    if args.predictor == "oracle":
        return OraclePredictor()
    if args.predictor == "constant":
        return ConstantPredictor(args.constant_answer)
    if args.predictor == "file":
        if not args.predictions:
            raise SystemExit("--predictor file requires --predictions <path>")
        return FilePredictor(Path(args.predictions))
    if args.predictor == "hf":
        from capstone.eval.predictors import HFPredictor

        if not args.base_model:
            raise SystemExit("--predictor hf requires --base-model")
        return HFPredictor(args.base_model, adapter=args.adapter, prompt_style=args.prompt_style,
                           extra_adapters=[args.adapter2] if args.adapter2 else None,
                           max_new_tokens=args.max_new_tokens, batch_size=args.batch_size)
    client = ChatClient(base_url=args.base_url, api_key=args.api_key, timeout=args.timeout,
                        max_retries=args.max_retries)
    if args.base_url and not client.api_key:
        client.api_key = "none"  # local llama.cpp / Ollama servers need no key
    return ChatPredictor(client, model=args.model, temperature=args.temperature, max_tokens=args.max_tokens,
                         prompt_style=args.chat_prompt_style)


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tasks", type=str, default="parsing,anomaly,diagnosis,summary")
    ap.add_argument("--set", dest="dataset", default="logeval", choices=["logeval", "loghub20_parsing", "nl2query"])
    ap.add_argument("--lang", default="english")
    ap.add_argument("--shot", default="zero_shot")
    ap.add_argument("--predictor", default="chat", choices=["chat", "oracle", "constant", "file", "hf"])
    ap.add_argument("--base-model", default=None, help="HF id/path for --predictor hf")
    ap.add_argument("--adapter", default=None, help="LoRA adapter dir for --predictor hf")
    ap.add_argument("--batch-size", type=int, default=16, help="hf predictor: generation batch size")
    ap.add_argument("--adapter2", default=None, help="second adapter stacked after --adapter (DPO on SFT)")
    ap.add_argument("--prompt-style", default="task", choices=["task", "harness"],
                    help="hf predictor: task-conditioned prompt pack (default) or the harness prompt")
    ap.add_argument("--max-new-tokens", type=int, default=256)
    ap.add_argument("--model", default=None)
    ap.add_argument("--base-url", default=None,
                    help="chat predictor: OpenAI-compatible server (e.g. llama.cpp) instead of the gateway")
    ap.add_argument("--api-key", default=None)
    ap.add_argument("--chat-prompt-style", default="harness", choices=["harness", "task"],
                    help="chat predictor: harness prompt (zero-shot reference) or the student's task pack")
    ap.add_argument("--predictions", default=None, help="predictions.jsonl for --predictor file")
    ap.add_argument("--constant-answer", default="normal")
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--max-tokens", type=int, default=4096)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--run-id", default=None)
    ap.add_argument("--out-root", type=Path, default=ROOT / "outputs" / "eval")
    ap.add_argument("--judge", action="store_true", help="REFLEX judge for summary (gateway calls)")
    ap.add_argument("--judge-limit", type=int, default=None, help="score only the first N summaries with the judge")
    ap.add_argument("--timeout", type=float, default=180.0)
    ap.add_argument("--max-retries", type=int, default=5)
    args = ap.parse_args(argv)

    tasks = [t.strip() for t in args.tasks.split(",") if t.strip()]
    if args.dataset == "logeval":
        unknown = [t for t in tasks if t not in ds.TASK_FILES]
        if unknown:
            raise SystemExit(f"LogEval has no task(s) {unknown}; valid: {list(ds.TASK_FILES)}")
    else:
        # single-set datasets define their own task
        tasks = [args.dataset if args.dataset != "loghub20_parsing" else "parsing"]

    run_id = args.run_id or time.strftime("%Y%m%d-%H%M%S")
    out_root = Path(args.out_root) / run_id
    out_root.mkdir(parents=True, exist_ok=True)
    predictor = resolve_predictor(args)

    judge = None
    if args.judge and "summary" in tasks:
        judge = ReflexJudge(ChatClient(timeout=args.timeout), model=default_judge_model(args.model))

    manifest: dict[str, Any] = {
        "run_id": run_id,
        "dataset": args.dataset,
        "lang": args.lang,
        "shot": args.shot,
        "predictor": predictor.name,
        "model": args.model,
        "base_url": args.base_url,
        "temperature": args.temperature,
        "limit": args.limit,
        "seed": args.seed,
        "tasks": {},
        "started": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "note": "teacher/hosted outputs are machine-generated and never verified results",
    }
    all_metrics: dict[str, Any] = {}
    for task in tasks:
        if args.dataset == "logeval":
            items = ds.logeval_items(task, lang=args.lang, shot=args.shot)
        else:
            items = ds.load_eval_set(args.dataset)
        items = ds.sample_items(items, args.limit, args.seed)
        m = run_task(
            task, items, predictor, out_root / task,
            judge=judge if task == "summary" else None,
            judge_limit=args.judge_limit,
        )
        all_metrics[task] = m
        manifest["tasks"][task] = {"n": len(items), "metrics_file": str(out_root / task / "metrics.json")}

    from capstone.eval.report import write_run_summary

    write_run_summary(run_id, all_metrics, out_root, manifest)
    (out_root / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps({"run_id": run_id, "out_dir": str(out_root), "metrics": all_metrics}, indent=2))


if __name__ == "__main__":
    sys.exit(main())
