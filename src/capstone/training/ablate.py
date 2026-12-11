"""Filtering ablations: volume vs. compatibility (Quality-Utility Paradox, log domain).

For each strategy (compose of filters) we report retention, per-filter pass
counts, and *quality proxies* on the retained set:
  * schema rate            — parseable, task-valid envelopes
  * GT agreement rate      — teacher answer matches the public label (where labeled)
  * executable agreement   — nl2query answers match under execution
  * grounding              — summary content-word coverage in the source window
  * style divergence       — distance from the human reference style
  * difficulty mix         — easy/medium/hard composition
A volume-matched random control isolates the effect of *what* was kept from
*how much* was kept. The definitive downstream test (student fine-tuning) is W4+.

Usage:
    python -m capstone.training.ablate --config configs/filter_ablations.yaml
"""

from __future__ import annotations

import argparse
import csv
import json
import random
import sys
from pathlib import Path
from typing import Any

import yaml

from capstone.training import filters as F
from capstone.training import nl2query
from capstone.training import style as style_mod
from capstone.training.judge_summaries import load_judgments

ROOT = Path(__file__).resolve().parents[3]
DEFAULT_CONFIG = ROOT / "configs" / "filter_ablations.yaml"


def _load_raw(raw_dir: Path) -> list[dict[str, Any]]:
    recs: list[dict[str, Any]] = []
    for shard in sorted(raw_dir.glob("*.jsonl")):
        if shard.name.endswith(".partial.jsonl"):
            continue
        with open(shard) as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    recs.append(json.loads(line))
                except json.JSONDecodeError:
                    continue
    return [r for r in recs if r.get("task")]


def proxy_scores(
    records: list[dict[str, Any]],
    ref_styles: dict[str, dict[str, float]],
    nl2_dbs: dict | None = None,
    judgments: dict[str, dict[str, Any]] | None = None,
) -> dict[str, Any]:
    n = len(records)
    if n == 0:
        return {"n": 0}
    schema = sum(1 for r in records if r.get("output") is not None)
    gt_total = gt_ok = 0
    exec_total = exec_ok = 0
    grounding_vals = []
    judge_vals = []
    div_vals = []
    out_tokens = []
    diff_mix: dict[str, int] = {"easy": 0, "medium": 0, "hard": 0, "unknown": 0}
    per_task: dict[str, int] = {}
    for r in records:
        per_task[r["task"]] = per_task.get(r["task"], 0) + 1
        out = r.get("output") or {}
        text = " ".join(str(out.get(k)) for k in ("template", "summary", "query", "label", "fault") if out.get(k))
        if text:
            ref = ref_styles.get(r["task"]) or {}
            if ref:
                div_vals.append(style_mod.trace_style_score(text, ref))
            out_tokens.append(len(text.split()))
        diff_mix[r.get("difficulty") or "unknown"] = diff_mix.get(r.get("difficulty") or "unknown", 0) + 1
        gt = r.get("gt") or {}
        if r["task"] in ("anomaly", "rca") and (gt.get("label") or gt.get("fault")):
            gt_total += 1
            gt_ok += int((out.get("label") or out.get("fault")) == (gt.get("label") or gt.get("fault")))
        elif r["task"] == "parsing" and gt.get("template"):
            gt_total += 1
            gt_ok += int(" ".join(out.get("template", "").split()) == " ".join(gt["template"].split()))
        elif r["task"] == "nl2query" and gt.get("query") and out.get("query") and nl2_dbs:
            conn = nl2_dbs.get(r["dataset"])
            exec_total += 1
            if conn is not None:
                try:
                    exec_ok += int(nl2query.answers_equal(nl2query.run_sql(conn, out["query"]), gt.get("answer")))
                except Exception:
                    pass
        if r["task"] == "summary" and out.get("summary"):
            grounding_vals.append(style_mod.grounding_coverage(out["summary"], r["input"]))
            j = (judgments or {}).get(r["instance_id"])
            if j and j.get("usable") and j.get("groundedness"):
                judge_vals.append(j["groundedness"])
    return {
        "n": n,
        "schema_rate": round(schema / n, 4),
        "gt_agreement_rate": round(gt_ok / gt_total, 4) if gt_total else None,
        "gt_n": gt_total,
        "exec_agreement_rate": round(exec_ok / exec_total, 4) if exec_total else None,
        "exec_n": exec_total,
        "grounding_mean": round(sum(grounding_vals) / len(grounding_vals), 4) if grounding_vals else None,
        "judge_groundedness_mean": round(sum(judge_vals) / len(judge_vals), 3) if judge_vals else None,
        "style_divergence_mean": round(sum(div_vals) / len(div_vals), 4) if div_vals else None,
        "mean_output_tokens": round(sum(out_tokens) / len(out_tokens), 2) if out_tokens else None,
        "difficulty_mix": diff_mix,
        "per_task": per_task,
    }


def run_ablation(config: dict[str, Any], raw_dir: Path | list[Path], out_dir: Path) -> dict[str, Any]:
    """Run every strategy over the traces in ``raw_dir`` (one run dir or several, pooled)."""
    seed = int(config.get("seed", 13))
    thresholds = config.get("thresholds") or {}
    raw_dirs = raw_dir if isinstance(raw_dir, list) else [raw_dir]
    records = [r for d in raw_dirs for r in _load_raw(d)]
    if not records:
        raise SystemExit(f"No teacher traces found under {', '.join(map(str, raw_dirs))}")

    ref_styles = style_mod.reference_style([r for r in records if r.get("gt")] or records)
    nl2_dbs = F.build_nl2_dbs(sorted({r["dataset"] for r in records if r["task"] == "nl2query"}))

    judgments_path = config.get("summary_judgments")
    judgments: dict[str, Any] = {}
    if judgments_path:
        jp = Path(judgments_path)
        jp = jp if jp.is_absolute() else ROOT / jp
        judgments = load_judgments(jp)
        if not judgments:
            print(f"warning: no summary judgments at {jp}; summary_judge drops every summary", file=sys.stderr)

    strategies = config.get("strategies") or []
    results: dict[str, Any] = {"run_id": config.get("run_id", "ablation"), "raw_dir": ", ".join(str(d) for d in raw_dirs), "n_raw": len(records), "strategies": {}}

    filtered_root = out_dir / "filtered"
    for strat in strategies:
        name = strat["name"]
        flist = list(strat.get("filters") or [])
        ctx = F.build_context(records, thresholds=thresholds)
        ctx.summary_judgments = judgments
        # annotate difficulty on the full pool once (stable across strategies)
        F.annotate_difficulty(records)
        kept, stats = F.apply_filters(records, flist, ctx)
        if strat.get("volume_match"):
            target = strat["volume_match"]
            k = len(results["strategies"].get(target, {}).get("kept_records", kept))
            rng = random.Random(f"{seed}:{name}")
            pool = list(records)
            rng.shuffle(pool)
            kept = pool[:k]
            stats = {"input": len(records), "volume_matched_to": target, "k": k, "per_filter": {}}
        proxies = proxy_scores(kept, ref_styles, nl2_dbs, judgments)
        results["strategies"][name] = {
            "filters": flist,
            "retention": round(len(kept) / len(records), 4),
            "filter_stats": {k: v for k, v in stats.items() if k != "per_filter"} | {
                "per_filter": stats.get("per_filter", {})
            },
            "proxies": proxies,
            "kept_records": kept,
        }
        F.dump_records(kept, filtered_root / name / "all_tasks.jsonl")

    # strip heavy fields from the JSON artifact
    artifact = json.loads(json.dumps({k: v for k, v in results.items()}, default=str))
    for _name, res in artifact["strategies"].items():
        res.pop("kept_records", None)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "ablation.json").write_text(json.dumps(artifact, indent=2) + "\n")

    rows = []
    for name, res in results["strategies"].items():
        p = res["proxies"]
        rows.append(
            {
                "strategy": name,
                "filters": "+".join(res["filters"]) or "none",
                "kept": p.get("n", 0),
                "retention": res["retention"],
                "schema_rate": p.get("schema_rate"),
                "gt_agreement_rate": p.get("gt_agreement_rate"),
                "exec_agreement_rate": p.get("exec_agreement_rate"),
                "grounding_mean": p.get("grounding_mean"),
                "judge_groundedness_mean": p.get("judge_groundedness_mean"),
                "style_divergence_mean": p.get("style_divergence_mean"),
                "mean_output_tokens": p.get("mean_output_tokens"),
                "hard_frac": round(
                    (p.get("difficulty_mix", {}).get("hard", 0)) / max(1, p.get("n", 1)), 3
                ),
            }
        )
    with open(out_dir / "ablation.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    results["table"] = rows
    return results


def _fmt(v: Any) -> str:
    if v is None:
        return "—"
    return str(v)


def write_markdown(results: dict[str, Any], out_path: Path, config: dict[str, Any]) -> None:
    lines = [
        "# Teacher-data filtering ablation (volume vs. compatibility)",
        "",
        f"Raw traces: **{results['n_raw']}** · run: `{results.get('run_id')}` · raw dir: `{results['raw_dir']}`",
        "",
        "Quality proxies are computed on the *retained* set of each strategy. The",
        "`volume_matched_*` control keeps the same number of traces as its target",
        "strategy but samples them at random from the raw pool, isolating *what* was",
        "kept from *how much*. Definitive downstream evaluation (student fine-tuning)",
        "follows in W4+; these proxies are the pre-training compatibility screen",
        "motivated by the Quality-Utility Paradox.",
        "",
        "| strategy | filters | kept | retention | schema | GT agree | exec agree | grounding | judge grounded | style div | hard frac |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in results["table"]:
        lines.append(
            f"| {row['strategy']} | {row['filters']} | {row['kept']} | {row['retention']} | "
            f"{_fmt(row['schema_rate'])} | {_fmt(row['gt_agreement_rate'])} | {_fmt(row['exec_agreement_rate'])} | "
            f"{_fmt(row['grounding_mean'])} | {_fmt(row.get('judge_groundedness_mean'))} | {_fmt(row['style_divergence_mean'])} | {_fmt(row['hard_frac'])} |"
        )
    lines += [
        "",
        "## Strategy definitions",
        "",
    ]
    for name, res in results["strategies"].items():
        lines.append(f"- `{name}`: filters = {res['filters'] or '[]'}")
    lines += [
        "",
        "## Proxy definitions",
        "",
        "- **schema rate** — envelope parses and passes task-normalization.",
        "- **GT agree** — teacher answer equals the public ground-truth label/template (labeled instances only).",
        "- **exec agree** — (nl2query) the teacher's SQL returns the same answer as the gold SQL.",
        "- **grounding** — (summary) content-word coverage of the summary in the source window.",
        "- **judge grounded** — (summary) mean REFLEX-judge groundedness (1-5) of kept summaries, from the cached judgments.",
        "- **style div** — divergence of output style stats from the human reference style (lower is better).",
        "- **hard frac** — share of traces graded hard (long input, rare label, complex output).",
        "",
    ]
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(lines) + "\n")


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    ap.add_argument("--raw-dir", type=Path, action="append", default=None, help="repeatable; traces are pooled")
    ap.add_argument("--out-dir", type=Path, default=None)
    args = ap.parse_args(argv)
    config = yaml.safe_load(args.config.read_text()) or {}
    raw_dirs = args.raw_dir or [
        Path(d) for d in (config.get("raw_dirs") or [config.get("raw_dir", "data/teacher/raw/mock-run")])
    ]
    raw_dir = [d if d.is_absolute() else ROOT / d for d in raw_dirs]
    out_dir = args.out_dir or (ROOT / "outputs" / "filter_ablation" / config.get("run_id", "ablation"))
    if not out_dir.is_absolute():
        out_dir = ROOT / out_dir
    results = run_ablation(config, raw_dir, out_dir)
    md = out_dir / "ablation.md"
    write_markdown(results, md, config)
    print(json.dumps({"out_dir": str(out_dir), "table": results["table"]}, indent=2))


if __name__ == "__main__":
    sys.exit(main())
