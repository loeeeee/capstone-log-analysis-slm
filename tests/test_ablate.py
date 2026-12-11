import json
from pathlib import Path

from capstone.training import filters as F
from capstone.training.ablate import run_ablation


def _synth_records(n=40):
    recs = []
    for i in range(n):
        wrong = i % 5 == 0
        recs.append(
            {
                "instance_id": f"anomaly:BGL:{i}",
                "task": "anomaly",
                "dataset": "BGL",
                "input": f"log line number {i} with some words",
                "gt": {"label": "abnormal" if i % 2 else "normal"},
                "raw_output": "{}",
                "output": {
                    "label": "normal" if (i % 2 == 0) ^ wrong else ("abnormal" if i % 2 else "normal"),
                    "confidence": 80,
                },
                "meta": {},
            }
        )
    # fix labels: base label = gt, wrong flips it
    for i, r in enumerate(recs):
        base = "abnormal" if i % 2 else "normal"
        r["output"]["label"] = ("normal" if base == "abnormal" else "abnormal") if i % 5 == 0 else base
    # one malformed
    recs[1]["output"] = None
    # two exact duplicates
    recs[2]["instance_id"] = "anomaly:BGL:2"
    dup = dict(recs[3])
    dup["instance_id"] = "anomaly:BGL:dup"
    recs.append(dup)
    return recs


def test_ablation_volume_and_compatibility(tmp_path: Path):
    raw_dir = tmp_path / "raw"
    raw_dir.mkdir()
    with open(raw_dir / "anomaly.jsonl", "w") as f:
        for r in _synth_records():
            f.write(json.dumps(r) + "\n")
    config = {
        "run_id": "t",
        "seed": 1,
        "thresholds": {"style_max": 0.9},
        "strategies": [
            {"name": "volume_all", "filters": []},
            {"name": "compatibility", "filters": ["schema_valid", "label_valid", "dedup", "label_agreement"]},
            {"name": "volume_matched_random", "filters": [], "volume_match": "compatibility"},
        ],
    }
    res = run_ablation(config, raw_dir, tmp_path / "out")
    all_n = res["strategies"]["volume_all"]["proxies"]["n"]
    compat = res["strategies"]["compatibility"]
    ctrl = res["strategies"]["volume_matched_random"]
    assert compat["proxies"]["n"] < all_n
    assert ctrl["proxies"]["n"] == compat["proxies"]["n"]
    assert compat["proxies"]["gt_agreement_rate"] == 1.0
    assert ctrl["proxies"]["gt_agreement_rate"] < 1.0
    assert (tmp_path / "out" / "ablation.csv").exists()
    assert (tmp_path / "out" / "filtered" / "compatibility" / "all_tasks.jsonl").exists()


def test_apply_filters_reasons_recorded():
    ctx = F.FilterContext()
    rec = {
        "instance_id": "x",
        "task": "anomaly",
        "dataset": "BGL",
        "input": "line",
        "gt": {"label": "abnormal"},
        "output": {"label": "normal"},
        "meta": {},
    }
    kept, stats = F.apply_filters([rec], ["label_agreement"], ctx)
    assert kept == []
    assert stats["reasons"]["label_agreement"] == {"label_disagreement": 1}


def test_ablation_pools_several_raw_dirs(tmp_path: Path):
    recs = _synth_records()
    for k, part in enumerate((recs[:20], recs[20:])):
        d = tmp_path / f"raw{k}"
        d.mkdir()
        with open(d / "anomaly.jsonl", "w") as f:
            for r in part:
                f.write(json.dumps(r) + "\n")
    config = {"run_id": "t", "seed": 1, "strategies": [{"name": "volume_all", "filters": []}]}
    res = run_ablation(config, [tmp_path / "raw0", tmp_path / "raw1"], tmp_path / "out")
    assert res["n_raw"] == len(recs)
    assert res["strategies"]["volume_all"]["proxies"]["n"] == len(recs)
