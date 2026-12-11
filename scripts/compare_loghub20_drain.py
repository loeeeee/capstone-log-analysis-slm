#!/usr/bin/env python3
"""Compare reproduced Drain metrics against the published Loghub-2.0 RQ2 results.

Reads the summary CSV produced by the official Loghub-2.0 harness
(``benchmark/evaluation/Drain_eval.py``) and the published reference table
(``RQs_experiments/RQ2/effectiveness_results.csv``), then writes a per-dataset
comparison CSV and a markdown table under ``outputs/baseline_reproduction/``.

Usage:
    python scripts/compare_loghub20_drain.py \
        --summary "data/raw/loghub-2.0/result/result_Drain_2k/summary_[otc=True,complex=0,frequent=0].csv" \
        --published data/raw/loghub-2.0/RQs_experiments/RQ2/effectiveness_results.csv
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
DATASETS = [
    "Proxifier", "Linux", "Apache", "Zookeeper", "Hadoop", "HealthApp",
    "OpenStack", "HPC", "Mac", "OpenSSH", "Spark", "Thunderbird", "BGL", "HDFS",
]
METRICS = ["GA", "FGA", "PA", "FTA"]


def parse_published_cell(cell: str) -> tuple[float, float]:
    """Parse a RQ2 cell of the form '0.850 / 0.840' (2k / full)."""
    two_k, full = [part.strip() for part in str(cell).split("/")]
    return float(two_k), float(full)


def build_comparison(summary_path: Path, published_path: Path, parser: str) -> pd.DataFrame:
    summary = pd.read_csv(summary_path).set_index("Dataset")
    published = pd.read_csv(published_path).set_index("dataset+metrics")

    missing = [ds for ds in DATASETS if ds not in summary.index]
    if missing:
        raise SystemExit(f"Summary CSV is missing datasets: {missing}")

    rows = []
    for dataset in DATASETS:
        for metric in METRICS:
            key = f"{dataset} {metric}"
            if key not in published.index:
                continue
            pub_2k, _pub_full = parse_published_cell(published.loc[key, parser])
            reproduced = float(summary.loc[dataset, metric])
            rows.append(
                {
                    "dataset": dataset,
                    "metric": metric,
                    "published_2k": pub_2k,
                    "reproduced_2k": reproduced,
                    "delta": round(reproduced - pub_2k, 3),
                }
            )
    return pd.DataFrame(rows)


def build_averages(comparison: pd.DataFrame, summary_path: Path, published_path: Path, parser: str) -> pd.DataFrame:
    summary = pd.read_csv(summary_path).set_index("Dataset")
    published = pd.read_csv(published_path).set_index("dataset+metrics")

    rows = []
    for metric in METRICS:
        key = f"Average {metric}"
        pub_avg_row, _ = parse_published_cell(published.loc[key, parser])
        pub_rows = comparison.loc[comparison["metric"] == metric, "published_2k"]
        reproduced_avg = float(summary.loc[DATASETS, metric].mean().round(3))
        rows.append(
            {
                "metric": metric,
                "published_average_row": pub_avg_row,
                "mean_of_published_rows": round(float(pub_rows.mean()), 3),
                "reproduced_average": reproduced_avg,
                "delta_vs_published_average": round(reproduced_avg - pub_avg_row, 3),
            }
        )
    return pd.DataFrame(rows)


def to_markdown(comparison: pd.DataFrame, averages: pd.DataFrame) -> str:
    pivot = comparison.pivot(index="dataset", columns="metric", values=["published_2k", "reproduced_2k", "delta"])
    lines = ["### Per-dataset reproduction (Drain, Loghub-2k)", ""]
    header = ["Dataset"] + [f"{m} (pub / repro / Δ)" for m in METRICS]
    lines.append("| " + " | ".join(header) + " |")
    lines.append("|" + "---|" * len(header))
    for dataset in DATASETS:
        cells = [dataset]
        for metric in METRICS:
            row = comparison[(comparison["dataset"] == dataset) & (comparison["metric"] == metric)]
            if row.empty:
                cells.append("—")
                continue
            r = row.iloc[0]
            cells.append(f"{r['published_2k']:.3f} / {r['reproduced_2k']:.3f} / {r['delta']:+.3f}")
        lines.append("| " + " | ".join(cells) + " |")
    lines.append("")
    lines.append("### Averages")
    lines.append("")
    lines.append("| Metric | Published avg row | Mean of published rows | Reproduced avg | Δ vs published avg |")
    lines.append("|---|---|---|---|---|")
    for _, r in averages.iterrows():
        lines.append(
            f"| {r['metric']} | {r['published_average_row']:.3f} | {r['mean_of_published_rows']:.3f} "
            f"| {r['reproduced_average']:.3f} | {r['delta_vs_published_average']:+.3f} |"
        )
    lines.append("")
    exact = int((comparison["delta"].abs() < 1e-9).sum())
    total = len(comparison)
    n_datasets_exact = (
        comparison.groupby("dataset")["delta"].apply(lambda s: (s.abs() < 1e-9).all()).sum()
    )
    lines.append(
        f"**Match rate:** {exact}/{total} metric cells exact; "
        f"{int(n_datasets_exact)}/{len(DATASETS)} datasets exact on all four metrics."
    )
    return "\n".join(lines)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--summary", type=Path,
                    default=REPO_ROOT / "data/raw/loghub-2.0/result/result_Drain_2k"
                                   "/summary_[otc=True,complex=0,frequent=0].csv")
    ap.add_argument("--published", type=Path,
                    default=REPO_ROOT / "data/raw/loghub-2.0/RQs_experiments/RQ2/effectiveness_results.csv")
    ap.add_argument("--parser", default="Drain")
    ap.add_argument("--out-dir", type=Path, default=REPO_ROOT / "outputs/baseline_reproduction")
    args = ap.parse_args()

    for path in (args.summary, args.published):
        if not path.exists():
            raise SystemExit(f"Input not found: {path}")

    comparison = build_comparison(args.summary, args.published, args.parser)
    averages = build_averages(comparison, args.summary, args.published, args.parser)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    csv_path = args.out_dir / f"{args.parser.lower()}_2k_vs_published.csv"
    md_path = args.out_dir / f"{args.parser.lower()}_2k_vs_published.md"
    comparison.to_csv(csv_path, index=False)
    averages.to_csv(args.out_dir / f"{args.parser.lower()}_2k_averages.csv", index=False)

    markdown = to_markdown(comparison, averages)
    md_path.write_text(markdown + "\n")
    print(markdown)
    print(f"\nWrote {csv_path}")
    print(f"Wrote {md_path}")


if __name__ == "__main__":
    sys.exit(main())
