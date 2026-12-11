from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from capstone.eval import pareto, select
from capstone.eval.metrics.grounding import entity_grounding, evidence_grounding


def _write(root: Path, prefix: str, n: int, acc: float, rng: np.random.Generator | float, latency: float = 0.1) -> None:
    """rng: a Generator (random hits) or a float phase (deterministic, evenly spread hits)."""
    for _metric, (suffix, task, kind) in select.COMPONENTS.items():
        d = root / f"{prefix}{suffix}" / task
        d.mkdir(parents=True, exist_ok=True)
        with open(d / "predictions.jsonl", "a") as f:
            for i in range(n):
                hit = (rng.random() if isinstance(rng, np.random.Generator) else (i * 0.618034 + rng) % 1) < acc
                rec = {"id": f"{task}:{i}", "raw": {"latency_s": latency}}
                if kind == "f1":
                    gold = "abnormal" if i % 4 == 0 else "normal"
                    rec.update(gold=gold, answer=gold if hit else ("normal" if gold == "abnormal" else "abnormal"))
                elif kind == "correct":
                    rec.update(gold="q", answer="q", correct=int(hit))
                else:
                    rec.update(gold=f"t{i}", answer=f"t{i}" if hit else "x")
                f.write(json.dumps(rec) + "\n")


def test_selection_picks_cheapest_not_worse(tmp_path):
    _write(tmp_path, "small", 200, 0.80, 0.0)  # same accuracy as big, different items right
    _write(tmp_path, "big", 200, 0.80, 0.5)
    _write(tmp_path, "bad", 200, 0.30, 0.0)
    _write(tmp_path, "base", 200, 0.10, 0.0)
    cfg = {"candidates": [{"name": "bad", "runs": ["bad"]}, {"name": "small", "runs": ["small"]},
                          {"name": "big", "runs": ["big"]}, {"name": "base", "runs": ["base"], "selectable": False}]}
    res = select.select(cfg, tmp_path, n_boot=300)
    assert res["selected"] == "small"
    rows = {c["name"]: c for c in res["candidates"]}
    assert not rows["bad"]["not_worse_than_best"]
    lo, hi = rows["small"]["metrics"]["composite"]["ci95"]
    assert lo <= rows["small"]["metrics"]["composite"]["value"] <= hi
    assert "**selected**" in select.markdown(res)


def test_unrun_and_partial_references_do_not_gate_composite(tmp_path):
    _write(tmp_path, "small", 200, 0.80, 0.0)
    _write(tmp_path, "big", 200, 0.80, 0.5)
    _write(tmp_path, "base", 200, 0.10, 0.0)
    nl2q = tmp_path / "base_nl2query" / "nl2query" / "predictions.jsonl"  # pre-W6: no `correct`
    nl2q.write_text("".join(json.dumps({"id": f"nl2query:{i}", "gold": "q", "answer": "q"}) + "\n" for i in range(200)))
    cfg = {"candidates": [{"name": "small", "runs": ["small"]}, {"name": "big", "runs": ["big"]},
                          {"name": "ablation", "runs": ["never-run"], "selectable": False},
                          {"name": "base", "runs": ["base"], "selectable": False}]}
    res = select.select(cfg, tmp_path, n_boot=300)
    assert "nl2query_exec" in res["metrics_in_composite"]
    assert res["selected"] == "small"
    assert res["not_run"] == ["ablation"]
    assert not any(m.startswith("ablation:") for m in res["missing"])
    rows = {c["name"]: c for c in res["candidates"]}
    assert "ablation" not in rows
    assert rows["base"]["delta_vs_best"] is None and "composite" not in rows["base"]["metrics"]
    md = select.markdown(res)
    assert "Not run (no predictions): ablation" in md


def test_seed_runs_are_averaged(tmp_path):
    rng = np.random.default_rng(2)
    _write(tmp_path, "m-s1", 100, 1.0, rng)
    _write(tmp_path, "m-s2", 100, 0.0, rng)
    res = select.select({"candidates": [{"name": "m", "runs": ["m-s1", "m-s2"]}]}, tmp_path, n_boot=50)
    m = res["candidates"][0]["metrics"]["logeval_pa"]
    assert m["value"] == 0.5 and m["seed_sd"] > 0.5


def test_pareto_frontier(tmp_path):
    rng = np.random.default_rng(3)
    _write(tmp_path, "fast", 100, 0.6, rng, latency=0.05)
    _write(tmp_path, "slow_good", 100, 0.9, rng, latency=0.5)
    _write(tmp_path, "slow_bad", 100, 0.5, rng, latency=0.6)
    cfg = {"points": [{"name": n, "run": n} for n in ("fast", "slow_good", "slow_bad")]}
    res = pareto.build(cfg, tmp_path, n_boot=100)
    on = {p["name"] for p in res["points"] if p["on_frontier"]}
    assert on == {"fast", "slow_good"}
    assert "| fast |" in pareto.markdown(res)


def test_pareto_skips_points_without_predictions(tmp_path):
    _write(tmp_path, "a", 50, 0.6, 0.1, latency=0.05)
    _write(tmp_path, "b", 50, 0.8, 0.2, latency=0.5)
    cfg = {"points": [{"name": n, "run": n} for n in ("a", "b", "on_cluster")]}
    res = pareto.build(cfg, tmp_path, n_boot=50)
    assert {p["name"] for p in res["points"]} == {"a", "b"}
    assert res["skipped"] == ["on_cluster"]
    assert "Skipped" in pareto.markdown(res)


def test_grounding_metrics():
    g = entity_grounding("Node R02-M1-N0 at 10.0.0.5 failed; see http://evil.example/x",
                         "R02-M1-N0 10.0.0.5 kernel panic")
    assert g["n_entities"] == 3 and g["ungrounded"] == ["http://evil.example/x"]
    e = evidence_grounding([1, 2, 3, 4], [2, 4, 9])
    assert e["tp"] == 2 and e["precision"] == 0.5 and abs(e["recall"] - 0.6667) < 1e-3
    assert evidence_grounding([], [])["f1"] is None
