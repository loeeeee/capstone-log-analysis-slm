"""Final model selection (W6): per-task metrics with bootstrap CIs, seed averaging,
paired deltas, and a pre-registered selection rule.

Each candidate is one or more eval run prefixes (one per seed) as written by
`scripts/run_post_training.sh` (`<prefix>_logeval`, `<prefix>_logeval_anomaly`,
`<prefix>_loghub20`, `<prefix>_nl2query`). Items are aligned by id across candidates
and seeds, so every bootstrap draw resamples the same items for all of them (paired).

Rule (from `configs/model_selection.yaml`): rank by the weighted composite; the
selected model is the *first-listed* (cheapest) candidate whose composite is not
significantly below the best one (95% CI of the paired delta includes 0 or is
positive). Candidates are therefore listed cheapest first; `selectable: false` keeps a
reference (e.g. the base model) in the table without making it eligible.

Only the selectable candidates decide which metrics enter the composite: a reference
that lacks a metric is shown without a composite, and a candidate with no predictions
at all (e.g. an ablation that was not run) is listed under "not run" and left out.

    python -m capstone.eval.select --config configs/model_selection.yaml --run-id selection-w6
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from capstone.training.style import rouge_l

ROOT = Path(__file__).resolve().parents[3]

# metric -> (run suffix, task dir, per-item extractor kind)
COMPONENTS: dict[str, tuple[str, str, str]] = {
    "logeval_pa": ("_logeval", "parsing", "exact"),
    "loghub20_pa": ("_loghub20", "parsing", "exact"),
    "anomaly_f1": ("_logeval_anomaly", "anomaly", "f1"),
    "diagnosis_acc": ("_logeval", "diagnosis", "exact"),
    "summary_rouge_l": ("_logeval", "summary", "rouge"),
    "nl2query_exec": ("_nl2query", "nl2query", "correct"),
}


def _norm(s: Any) -> str:
    return " ".join(str(s or "").split())


def load_items(eval_root: Path, prefix: str, metric: str) -> dict[str, tuple[float, float]] | None:
    """id -> (value, aux). exact/rouge/correct: (score, 0). f1: (pred_pos, gold_pos)."""
    suffix, task, kind = COMPONENTS[metric]
    path = eval_root / f"{prefix}{suffix}" / task / "predictions.jsonl"
    if not path.exists():
        return None
    out = {}
    for line in path.read_text().splitlines():
        p = json.loads(line)
        if kind == "exact":
            v = (float(_norm(p["answer"]) == _norm(p["gold"])), 0.0)
        elif kind == "rouge":
            v = (rouge_l(p["answer"], p["gold"]), 0.0)
        elif kind == "f1":
            v = (float(_norm(p["answer"]).lower() == "abnormal"), float(_norm(p["gold"]).lower() == "abnormal"))
        else:
            if "correct" not in p:
                return None  # pre-W6 run: rerun scoring with the current runner
            v = (float(p["correct"]), 0.0)
        out[p["id"]] = v
    return out


def _f1(pred: np.ndarray, gold: np.ndarray, axis: int = -1) -> np.ndarray:
    tp = (pred * gold).sum(axis)
    fp = (pred * (1 - gold)).sum(axis)
    fn = ((1 - pred) * gold).sum(axis)
    denom = 2 * tp + fp + fn
    return np.where(denom > 0, 2 * tp / np.maximum(denom, 1e-12), 0.0)


def statistic(metric: str) -> Callable[[np.ndarray, np.ndarray], np.ndarray]:
    if COMPONENTS[metric][2] == "f1":
        return _f1
    return lambda v, _aux: v.mean(-1)


def ci(samples: np.ndarray, alpha: float = 0.05) -> tuple[float, float]:
    lo, hi = np.quantile(samples, [alpha / 2, 1 - alpha / 2])
    return float(lo), float(hi)


def select(cfg: dict[str, Any], eval_root: Path, n_boot: int = 2000, seed: int = 0) -> dict[str, Any]:
    cands: list[dict[str, Any]] = cfg["candidates"]
    weights: dict[str, float] = cfg.get("weights") or {m: 1.0 for m in COMPONENTS}
    rng = np.random.default_rng(seed)
    point: dict[str, dict[str, float]] = {c["name"]: {} for c in cands}
    seed_sd: dict[str, dict[str, float]] = {c["name"]: {} for c in cands}
    boot: dict[str, dict[str, np.ndarray]] = {c["name"]: {} for c in cands}
    missing: list[str] = []
    for metric in COMPONENTS:
        per_cand: dict[str, list[dict[str, tuple[float, float]]]] = {}
        for c in cands:
            runs = [load_items(eval_root, p, metric) for p in c["runs"]]
            if any(r is None for r in runs):
                missing.append(f"{c['name']}:{metric}")
                continue
            per_cand[c["name"]] = runs  # type: ignore[assignment]
        if not per_cand:
            continue
        ids = sorted(set.intersection(*(set(r) for runs in per_cand.values() for r in runs)))
        if not ids:
            missing.append(f"*:{metric}:no_shared_items")
            continue
        idx = rng.integers(0, len(ids), size=(n_boot, len(ids)))  # shared draws = paired bootstrap
        stat = statistic(metric)
        for name, runs in per_cand.items():
            vals = np.array([[r[i][0] for i in ids] for r in runs])  # seeds x items
            aux = np.array([[r[i][1] for i in ids] for r in runs])
            per_seed = stat(vals, aux)
            point[name][metric] = float(per_seed.mean())
            seed_sd[name][metric] = float(per_seed.std(ddof=1)) if len(runs) > 1 else 0.0
            boot[name][metric] = np.mean([stat(vals[s][idx], aux[s][idx]) for s in range(len(runs))], axis=0)

    not_run = [c["name"] for c in cands if not boot[c["name"]]]
    cands = [c for c in cands if boot[c["name"]]]
    missing = [m for m in missing if not any(m.startswith(f"{n}:") for n in not_run)]
    eligible = [c for c in cands if c.get("selectable", True)]
    # only selectable candidates gate the composite; references without a metric get no composite
    used = [m for m in COMPONENTS if weights.get(m, 0) > 0 and all(m in boot[c["name"]] for c in eligible or cands)]
    wsum = sum(weights[m] for m in used) or 1.0
    for c in cands:
        n = c["name"]
        if used and all(m in boot[n] for m in used):
            boot[n]["composite"] = sum(weights[m] * boot[n][m] for m in used) / wsum
            point[n]["composite"] = sum(weights[m] * point[n][m] for m in used) / wsum

    result: dict[str, Any] = {"metrics_in_composite": used, "weights": {m: weights[m] for m in used},
                              "n_boot": n_boot, "missing": missing, "not_run": not_run, "candidates": []}
    if not used:
        result["selected"] = None
        result["note"] = "no metric available for every selectable candidate"
        return result
    best = max(eligible or cands, key=lambda c: point[c["name"]]["composite"])["name"]
    selected = None
    for c in cands:
        n = c["name"]
        row = {"name": n, "runs": c["runs"], "n_seeds": len(c["runs"]),
               "metrics": {m: {"value": round(point[n][m], 4),
                               "ci95": [round(x, 4) for x in ci(boot[n][m])],
                               "seed_sd": round(seed_sd[n].get(m, 0.0), 4)} for m in boot[n] if m in point[n]},
               "delta_vs_best": None, "not_worse_than_best": False}
        if "composite" in boot[n]:
            lo, hi = ci(boot[n]["composite"] - boot[best]["composite"])
            row["delta_vs_best"] = {"value": round(point[n]["composite"] - point[best]["composite"], 4),
                                    "ci95": [round(lo, 4), round(hi, 4)]}
            row["not_worse_than_best"] = n == best or hi >= 0
        row["selectable"] = c.get("selectable", True)
        if selected is None and row["not_worse_than_best"] and row["selectable"]:
            selected = n
        result["candidates"].append(row)
    result["best_composite"] = best
    result["selected"] = selected
    return result


def markdown(res: dict[str, Any]) -> str:
    used = res["metrics_in_composite"]
    cols = [m for m in COMPONENTS if any(m in c["metrics"] for c in res["candidates"])] + ["composite"]
    lines = ["# Model selection", "",
             f"Composite = weighted mean of {', '.join(used)} (weights {res['weights']}). "
             f"95% CIs from a {res['n_boot']}-draw paired bootstrap over items; seeds averaged.", "",
             "| Candidate | seeds | " + " | ".join(cols) + " | Δ vs best [95% CI] |",
             "|---|---:|" + "---:|" * len(cols) + "---:|"]
    for c in res["candidates"]:
        cells = []
        for m in cols:
            v = c["metrics"].get(m)
            cells.append(f"{v['value']:.3f} [{v['ci95'][0]:.2f}, {v['ci95'][1]:.2f}]" if v else "–")
        d = c["delta_vs_best"]
        mark = " **selected**" if c["name"] == res["selected"] else ""
        dcell = f"{d['value']:+.3f} [{d['ci95'][0]:+.3f}, {d['ci95'][1]:+.3f}]" if d else "–"
        lines.append(f"| {c['name']}{mark} | {c['n_seeds']} | " + " | ".join(cells) + f" | {dcell} |")
    lines += ["", f"Best composite: **{res.get('best_composite')}**. Selected (cheapest candidate not "
              f"significantly below the best): **{res['selected']}**."]
    if res.get("not_run"):
        lines += ["", "Not run (no predictions): " + ", ".join(res["not_run"])]
    if res["missing"]:
        lines += ["", "Missing predictions (excluded): " + ", ".join(res["missing"])]
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", type=Path, default=ROOT / "configs" / "model_selection.yaml")
    ap.add_argument("--eval-root", type=Path, default=ROOT / "outputs" / "eval")
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--run-id", default="selection")
    ap.add_argument("--out-root", type=Path, default=ROOT / "outputs" / "selection")
    args = ap.parse_args(argv)
    cfg = yaml.safe_load(args.config.read_text())
    res = select(cfg, args.eval_root, args.n_boot, seed=int(cfg.get("seed", 0)))
    out = args.out_root / args.run_id
    out.mkdir(parents=True, exist_ok=True)
    (out / "selection.json").write_text(json.dumps(res, indent=2) + "\n")
    (out / "selection.md").write_text(markdown(res))
    print(markdown(res))


if __name__ == "__main__":
    main()
