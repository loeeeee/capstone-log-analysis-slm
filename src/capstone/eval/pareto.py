"""Quality-vs-cost Pareto study (W7): each point is one model variant served one way
(e.g. 3B SFT as bf16 on GPU, or as q4_k_m / q8_0 GGUF on CPU via llama.cpp).

Quality = the selection composite (`capstone.eval.select`, same weights, bootstrap CI);
latency = mean seconds per item over the point's predictions (`raw.latency_s`, written
by every predictor); size = model file size. A point is on the frontier if no other
point has both higher-or-equal quality and lower-or-equal latency (one strictly).

    python -m capstone.eval.pareto --config configs/pareto.yaml --run-id pareto-w7

Outputs: pareto.json, pareto.md and, if matplotlib is installed, pareto.png/.svg.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import yaml

from capstone.eval.select import COMPONENTS, load_items, select

ROOT = Path(__file__).resolve().parents[3]


def mean_latency(eval_root: Path, prefix: str) -> float | None:
    vals = []
    for suffix in sorted({s for s, _, _ in COMPONENTS.values()}):
        for p in (eval_root / f"{prefix}{suffix}").glob("*/predictions.jsonl"):
            for line in p.read_text().splitlines():
                lat = (json.loads(line).get("raw") or {}).get("latency_s")
                if isinstance(lat, (int, float)):
                    vals.append(float(lat))
    return sum(vals) / len(vals) if vals else None


def frontier(points: list[dict[str, Any]]) -> set[str]:
    on = set()
    for p in points:
        dominated = any(
            q is not p and q["quality"] >= p["quality"] and q["latency_s"] <= p["latency_s"]
            and (q["quality"] > p["quality"] or q["latency_s"] < p["latency_s"])
            for q in points
        )
        if not dominated:
            on.add(p["name"])
    return on


def build(cfg: dict[str, Any], eval_root: Path, n_boot: int = 1000) -> dict[str, Any]:
    # A point with no predictions at all (e.g. a run still on the cluster) would empty the
    # composite for everyone, since select() only scores metrics every candidate has.
    weights = cfg.get("weights") or {}
    needed = [m for m in COMPONENTS if weights.get(m, 1.0) > 0]
    pts_cfg, skipped = [], []
    for p in cfg["points"]:
        (pts_cfg if all(load_items(eval_root, p["run"], m) is not None for m in needed) else skipped).append(p)
    if not pts_cfg:
        return {"metrics_in_composite": [], "missing": [], "skipped": [p["name"] for p in skipped], "points": []}
    sel = select({"weights": cfg.get("weights"), "seed": cfg.get("seed", 0),
                  "candidates": [{"name": p["name"], "runs": [p["run"]]} for p in pts_cfg]},
                 eval_root, n_boot=n_boot)
    by_name = {c["name"]: c for c in sel["candidates"]}
    points = []
    for p in pts_cfg:
        c = by_name.get(p["name"])
        lat = mean_latency(eval_root, p["run"])
        if c is None or "composite" not in c["metrics"] or lat is None:
            continue
        comp = c["metrics"]["composite"]
        points.append({"name": p["name"], "run": p["run"], "hardware": p.get("hardware"), "quant": p.get("quant"),
                       "size_gb": p.get("size_gb"), "quality": comp["value"], "quality_ci95": comp["ci95"],
                       "latency_s": round(lat, 4)})
    on = frontier(points)
    for p in points:
        p["on_frontier"] = p["name"] in on
    return {"metrics_in_composite": sel["metrics_in_composite"], "missing": sel["missing"],
            "skipped": [p["name"] for p in skipped], "points": points}


def markdown(res: dict[str, Any]) -> str:
    lines = ["# Quality vs. latency", "",
             f"Quality = composite of {', '.join(res['metrics_in_composite'])} (95% bootstrap CI). "
             "Latency = mean seconds per benchmark item.", "",
             "| Variant | Hardware | Quant | Size (GB) | Quality [95% CI] | s / item | Frontier |",
             "|---|---|---|---:|---:|---:|:---:|"]
    for p in sorted(res["points"], key=lambda p: p["latency_s"]):
        lo, hi = p["quality_ci95"]
        lines.append(f"| {p['name']} | {p.get('hardware') or '–'} | {p.get('quant') or '–'} | "
                     f"{p['size_gb'] if p.get('size_gb') is not None else '–'} | {p['quality']:.3f} [{lo:.2f}, {hi:.2f}] | "
                     f"{p['latency_s']:.3f} | {'●' if p['on_frontier'] else ''} |")
    if res.get("skipped"):
        lines += ["", "Skipped (no predictions for every composite metric): " + ", ".join(res["skipped"])]
    if res["missing"]:
        lines += ["", "Missing predictions: " + ", ".join(res["missing"])]
    return "\n".join(lines) + "\n"


def plot(res: dict[str, Any], out: Path) -> bool:
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return False
    pts = res["points"]
    if not pts:
        return False
    accent, muted, ink, ink2, grid = "#257de0", "#9c9c9c", "#191919", "#666666", "#e6e6e6"
    fig, ax = plt.subplots(figsize=(6.4, 4.2), dpi=150)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(grid)
    ax.grid(True, color=grid, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.tick_params(colors=ink2, labelsize=8)
    front = sorted([p for p in pts if p["on_frontier"]], key=lambda p: p["latency_s"])
    if len(front) > 1:
        ax.plot([p["latency_s"] for p in front], [p["quality"] for p in front], color=accent, linewidth=2, zorder=2)
    for p in pts:
        c = accent if p["on_frontier"] else muted
        lo, hi = p["quality_ci95"]
        ax.plot([p["latency_s"]] * 2, [lo, hi], color=c, linewidth=1, alpha=0.6, zorder=2)
        ax.scatter([p["latency_s"]], [p["quality"]], s=64, color=c, edgecolors="white", linewidths=2, zorder=3)
        ax.annotate(p["name"], (p["latency_s"], p["quality"]), xytext=(7, 4), textcoords="offset points",
                    fontsize=8, color=ink if p["on_frontier"] else ink2)
    ax.set_xscale("log")
    ax.set_xlabel("Seconds per item (log scale)", color=ink2, fontsize=9)
    ax.set_ylabel("Quality (composite)", color=ink2, fontsize=9)
    ax.set_title("Quality vs. latency; blue = Pareto frontier, bars = 95% CI", color=ink, fontsize=10, loc="left")
    fig.tight_layout()
    fig.savefig(out / "pareto.png")
    fig.savefig(out / "pareto.svg")
    plt.close(fig)
    return True


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", type=Path, default=ROOT / "configs" / "pareto.yaml")
    ap.add_argument("--eval-root", type=Path, default=ROOT / "outputs" / "eval")
    ap.add_argument("--n-boot", type=int, default=1000)
    ap.add_argument("--run-id", default="pareto")
    ap.add_argument("--out-root", type=Path, default=ROOT / "outputs" / "pareto")
    args = ap.parse_args(argv)
    res = build(yaml.safe_load(args.config.read_text()), args.eval_root, args.n_boot)
    out = args.out_root / args.run_id
    out.mkdir(parents=True, exist_ok=True)
    (out / "pareto.json").write_text(json.dumps(res, indent=2) + "\n")
    (out / "pareto.md").write_text(markdown(res))
    res["plotted"] = plot(res, out)
    print(markdown(res) + ("" if res["plotted"] else "\n(matplotlib not installed: no plot)\n"))


if __name__ == "__main__":
    main()
