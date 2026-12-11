"""End-to-end evaluation of the analysis service pipeline on labeled raw logs.

Feeds raw windows of a labeled log (BGL: the first token is the alert tag, '-' =
normal; the tag is stripped before the analyzer sees the line) through
`LogAnalyzer.analyze` exactly as the API does, then scores:

* line-level anomaly P/R/F1/MCC (per-template triage propagated to lines),
* incident evidence grounding (cited line ids vs gold alert lines),
* summary entity grounding and acceptance/abstention rates,
* wall time per window (the latency side of the Pareto study).

    python -m capstone.eval.e2e --backend openai --base-url http://127.0.0.1:8080 --model student-q4 \
        --windows 10 --run-id e2e-3b-sft-q4

Caveat: BGL alert *types* overlap the training pool (the anomaly top-up covers every
abnormal BGL message shape), so this measures the integrated pipeline, not
generalisation to unseen alert types.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

from capstone.eval.metrics import anomaly_metrics
from capstone.eval.metrics.grounding import entity_grounding, evidence_grounding
from capstone.inference.analyzer import AnalyzerConfig, LogAnalyzer

ROOT = Path(__file__).resolve().parents[3]
SOURCES = {"bgl": ROOT / "data" / "raw" / "loghub" / "BGL" / "BGL_2k.log"}


def labeled_lines(source: str) -> list[tuple[str, str]]:
    """(line without the label column, 'normal'|'abnormal')."""
    out = []
    for raw in SOURCES[source].read_text(errors="replace").splitlines():
        if not raw.strip():
            continue
        tag, _, rest = raw.partition(" ")
        out.append((rest, "normal" if tag == "-" else "abnormal"))
    return out


def windows(lines: list[tuple[str, str]], size: int, n: int, require_abnormal: bool = True) -> list[list[tuple[str, str]]]:
    """Consecutive windows; with `require_abnormal`, prefer windows holding at least one alert
    while keeping a third of the windows alert-free (false-alarm behaviour)."""
    all_w = [lines[i:i + size] for i in range(0, len(lines) - size + 1, size)]
    if not require_abnormal:
        return all_w[:n]
    bad = [w for w in all_w if any(lab == "abnormal" for _, lab in w)]
    clean = [w for w in all_w if w not in bad]
    n_clean = min(len(clean), n // 3)
    return (bad[: n - n_clean] + clean[:n_clean])[:n]


def evaluate(an: LogAnalyzer, wins: list[list[tuple[str, str]]], out_dir: Path) -> dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    preds, golds = [], []
    ev_tp = ev_cited = ev_gold = 0
    ent_rates, n_summ, n_summ_ok, n_diag, n_diag_ok = [], 0, 0, 0, 0
    times = []
    with open(out_dir / "windows.jsonl", "w") as fh:
        for k, win in enumerate(wins):
            text = "\n".join(t for t, _ in win)
            t0 = time.time()
            rep = an.analyze(text)
            times.append(time.time() - t0)
            label_by_id = {ln["line_id"]: ln["label"] for ln in rep["lines"]}
            gold_ids = {i for i, (_, lab) in enumerate(win, start=1) if lab == "abnormal"}
            for i, (_, lab) in enumerate(win, start=1):
                preds.append(label_by_id.get(i, "unknown"))
                golds.append(lab)
            cited = {i for inc in rep["incidents"] for i in inc["evidence_line_ids"]}
            eg = evidence_grounding(cited, gold_ids)
            ev_tp, ev_cited, ev_gold = ev_tp + eg["tp"], ev_cited + eg["n_cited"], ev_gold + eg["n_gold"]
            for inc in rep["incidents"]:
                s = inc["summary"]
                n_summ += 1
                if s["answer"]:
                    window_text = "\n".join(ln["raw"] for ln in rep["lines"] if inc["start"] <= ln["line_id"] <= inc["end"])
                    g = entity_grounding(s["answer"]["summary"], window_text)
                    if g["grounded_rate"] is not None:
                        ent_rates.append(g["grounded_rate"])
                n_summ_ok += int(s["ok"] and not s["abstained"])
                if "diagnosis" in inc:
                    n_diag += 1
                    n_diag_ok += int(inc["diagnosis"]["ok"] and not inc["diagnosis"]["abstained"])
            fh.write(json.dumps({"window": k, "evidence": eg, "n_incidents": len(rep["incidents"]),
                                 "n_abnormal_pred": rep["n_abnormal_lines"], "n_abnormal_gold": len(gold_ids),
                                 "timing_s": rep["timing_s"], "incidents": rep["incidents"]}, default=str) + "\n")
    p = ev_tp / ev_cited if ev_cited else None
    r = ev_tp / ev_gold if ev_gold else None
    return {
        "backend": an.backend.name,
        "guard": an.cfg.guard,
        "n_windows": len(wins),
        "n_lines": len(preds),
        "line_anomaly": anomaly_metrics(preds, golds),
        "evidence": {"precision": None if p is None else round(p, 4), "recall": None if r is None else round(r, 4),
                     "cited": ev_cited, "gold": ev_gold},
        "summary": {"n": n_summ, "accepted_rate": round(n_summ_ok / n_summ, 3) if n_summ else None,
                    "entity_grounded_rate": round(sum(ent_rates) / len(ent_rates), 4) if ent_rates else None},
        "diagnosis": {"n": n_diag, "accepted_rate": round(n_diag_ok / n_diag, 3) if n_diag else None},
        "latency_s": {"mean_window": round(sum(times) / len(times), 3) if times else None,
                      "max_window": round(max(times), 3) if times else None},
    }


def main(argv: list[str] | None = None) -> None:
    from capstone.api.__main__ import build_backend

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--backend", choices=["openai", "hf", "heuristic"], default="openai")
    ap.add_argument("--base-url", default=None)
    ap.add_argument("--model", default=None)
    ap.add_argument("--api-key", default=None)
    ap.add_argument("--base-model", default=None)
    ap.add_argument("--adapter", action="append", default=[])
    ap.add_argument("--source", choices=sorted(SOURCES), default="bgl")
    ap.add_argument("--window", type=int, default=100)
    ap.add_argument("--windows", type=int, default=10)
    ap.add_argument("--no-guard", action="store_true")
    ap.add_argument("--run-id", default=None)
    ap.add_argument("--out-root", type=Path, default=ROOT / "outputs" / "e2e")
    args = ap.parse_args(argv)
    an = LogAnalyzer(build_backend(args), config=AnalyzerConfig(guard=not args.no_guard))
    run_id = args.run_id or time.strftime("e2e-%Y%m%d-%H%M%S")
    out = args.out_root / run_id
    m = evaluate(an, windows(labeled_lines(args.source), args.window, args.windows), out)
    m.update({"run_id": run_id, "source": args.source, "window": args.window})
    (out / "metrics.json").write_text(json.dumps(m, indent=2) + "\n")
    print(json.dumps(m, indent=2))


if __name__ == "__main__":
    main()
