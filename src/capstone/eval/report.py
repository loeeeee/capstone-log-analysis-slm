"""Markdown summaries for evaluation runs."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

TASK_TITLES = {
    "parsing": "Log parsing (LogEval EN zero-shot)",
    "anomaly": "Anomaly detection (LogEval EN zero-shot)",
    "diagnosis": "Fault diagnosis (LogEval EN zero-shot)",
    "summary": "Incident summarization (LogEval EN zero-shot)",
    "nl2query": "NL→log-query (held-out micro-bench)",
}


def _fmt(v: Any) -> str:
    if v is None:
        return "—"
    if isinstance(v, float):
        return f"{v:.4f}".rstrip("0").rstrip(".")
    return str(v)


def write_run_summary(run_id: str, all_metrics: dict[str, Any], out_root: Path, manifest: dict[str, Any]) -> Path:
    lines = [
        f"# Eval run `{run_id}`",
        "",
        f"- dataset: `{manifest.get('dataset')}` ({manifest.get('shot')}, {manifest.get('lang')})",
        f"- predictor: `{manifest.get('predictor')}` · model: `{manifest.get('model')}`",
        f"- temperature: {manifest.get('temperature')} · limit: {manifest.get('limit')} · seed: {manifest.get('seed')}",
        f"- started: {manifest.get('started')}",
        "",
        "> Teacher/hosted outputs are machine-generated references, never verified results.",
        "",
    ]
    for task, m in all_metrics.items():
        lines.append(f"## {TASK_TITLES.get(task, task)}")
        lines.append("")
        if task == "parsing":
            lines.append(
                f"| n | PA | P | R | F1 | GA | FGA | FTA | unparsed |\n|---:|---:|---:|---:|---:|---:|---:|---:|---:|\n"
                f"| {m.get('n')} | {_fmt(m.get('pa'))} | {_fmt(m.get('precision'))} | {_fmt(m.get('recall'))} | "
                f"{_fmt(m.get('f1'))} | {_fmt(m.get('ga'))} | {_fmt(m.get('fga'))} | {_fmt(m.get('fta'))} | "
                f"{m.get('n_unparsed')} |"
            )
        elif task == "anomaly":
            lines.append(
                f"| n | P | R | F1 | ACC | MCC |\n|---:|---:|---:|---:|---:|---:|\n"
                f"| {m.get('n')} | {_fmt(m.get('precision'))} | {_fmt(m.get('recall'))} | {_fmt(m.get('f1'))} | "
                f"{_fmt(m.get('accuracy'))} | {_fmt(m.get('mcc'))} |"
            )
            cal = m.get("calibration")
            if cal:
                lines.append(f"\nCalibration (confidence elicited from the model): ECE={_fmt(cal.get('ece'))}, "
                             f"Brier={_fmt(cal.get('brier'))} (n={cal.get('n')}).")
        elif task == "diagnosis":
            lines.append(
                f"| n | accuracy | grounding (in candidates) |\n|---:|---:|---:|\n"
                f"| {m.get('n')} | {_fmt(m.get('accuracy'))} | {_fmt(m.get('grounding'))} |"
            )
        elif task == "summary":
            lines.append(f"| n | ROUGE-L | pred tokens |\n|---:|---:|---:|\n"
                         f"| {m.get('n')} | {_fmt(m.get('rouge_l'))} | {_fmt(m.get('mean_pred_tokens'))} |")
            reflex = m.get("reflex")
            if reflex:
                lines.append(
                    f"\nREFLEX judge (n={reflex.get('n_scored')}, model `{reflex.get('judge_model')}`): "
                    f"groundedness={_fmt(reflex.get('groundedness'))}, coverage={_fmt(reflex.get('coverage'))}, "
                    f"conciseness={_fmt(reflex.get('conciseness'))}, overall={_fmt(reflex.get('overall'))}."
                )
        elif task == "nl2query":
            lines.append(
                f"| n | exec accuracy | SQL error rate |\n|---:|---:|---:|\n"
                f"| {m.get('n')} | {_fmt(m.get('exec_accuracy'))} | {_fmt(m.get('sql_error_rate'))} |"
            )
        lines.append("")
        if m.get("top_confusions"):
            lines.append("Top confusions:")
            for c in m["top_confusions"]:
                lines.append(f"- gold `{c['gold'][:80]}` ← pred `{c['pred'][:80]}` ×{c['count']}")
            lines.append("")
    path = out_root / "summary.md"
    path.write_text("\n".join(lines) + "\n")
    return path


def run_to_report_table(run_dir: Path) -> list[dict[str, Any]]:
    rows = []
    for metrics_path in sorted(run_dir.glob("*/metrics.json")):
        m = json.loads(metrics_path.read_text())
        rows.append({"task": m.get("task"), **{k: v for k, v in m.items() if isinstance(v, (int, float, str, type(None)))}})
    return rows
