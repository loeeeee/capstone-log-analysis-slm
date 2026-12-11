import json
from pathlib import Path

from capstone.training import generate as G
from capstone.training import sources


def _tiny_pool():
    pool = []
    for i in range(6):
        pool.append(
            {
                "instance_id": f"parsing:Apache:{i}",
                "task": "parsing",
                "dataset": "Apache",
                "input": f"mod_jk child workerEnv in error state {i}",
                "gt": {"template": "mod_jk child workerEnv in error state <*>"},
                "meta": {"line_id": i},
            }
        )
    for i in range(6):
        pool.append(
            {
                "instance_id": f"anomaly:BGL:{i}",
                "task": "anomaly",
                "dataset": "BGL",
                "input": f"kernel null pointer dereference {i}",
                "gt": {"label": "abnormal" if i % 2 else "normal"},
                "meta": {},
            }
        )
    return pool


def test_mock_generation_writes_provenance_and_resumes(monkeypatch, tmp_path: Path):
    monkeypatch.setattr(G.sources, "build_pool", lambda tasks=None, seed=13, options=None: _tiny_pool())
    cfg = {"run_id": "t", "seed": 13, "tasks": ["parsing", "anomaly"], "per_task": {"parsing": 4, "anomaly": 4},
           "generation": {"temperature": 0.5, "max_tokens": 256},
           "mock": {"malformed": 0.0, "wrong_label": 0.0, "verbose": 0.0, "style_drift": 0.0}}
    out = tmp_path / "gen"
    s1 = G.generate(cfg, mock=True, out_dir=out)
    assert s1["written"] == 8
    shard = out / "anomaly.jsonl"
    rec = json.loads(shard.read_text().splitlines()[0])
    assert rec["meta"]["machine_generated"] is True
    assert rec["meta"]["prompt_version"] == "v1"
    assert rec["meta"]["model"] == "mock-teacher"
    assert rec["output"]["label"] in ("normal", "abnormal")
    # resumability: second run skips everything
    s2 = G.generate(cfg, mock=True, out_dir=out)
    assert s2["written"] == 0 and s2["skipped_existing"] == 8


def test_mock_noise_produces_schema_failures(monkeypatch, tmp_path: Path):
    monkeypatch.setattr(G.sources, "build_pool", lambda tasks=None, seed=13, options=None: _tiny_pool())
    cfg = {"run_id": "t", "seed": 13, "tasks": ["parsing"], "per_task": {"parsing": 6},
           "mock": {"malformed": 1.0, "wrong_label": 0.0, "verbose": 0.0, "style_drift": 0.0}}
    s = G.generate(cfg, mock=True, out_dir=tmp_path / "gen2")
    assert s["per_task"]["parsing"]["schema_ok"] == 0
    assert s["written"] == 6


def test_parsing_pool_excludes_held_out():
    held = sources.load_held_out()
    if not held:
        return
    pool = sources.parsing_pool(held_out=held)
    pool_ids = {(r["dataset"], r["meta"]["line_id"]) for r in pool}
    assert pool_ids.isdisjoint(held)


def test_input_key_masks_numbers_and_hex():
    assert sources.input_key("Got  0x1F2a block 123") == sources.input_key("got 0xdead block 9")
    assert sources.input_key("a 1") != sources.input_key("b 1")


def test_sample_pool_skips_prior_ids_and_caps_input_shapes():
    pool = _tiny_pool()  # 6 parsing lines share one shape, 6 anomaly lines share another
    prior_ids = {"parsing:Apache:0"}
    prior_keys = G.Counter({f"parsing|{sources.input_key(pool[0]['input'])}": 1})
    got = G._sample_pool(pool, {"parsing": 6, "anomaly": 6}, 13, prior_ids, prior_keys, max_per_input_key=2)
    parsing = [r for r in got if r["task"] == "parsing"]
    anomaly = [r for r in got if r["task"] == "anomaly"]
    assert len(parsing) == 1 and parsing[0]["instance_id"] != "parsing:Apache:0"
    assert len(anomaly) == 2
    # defaults reproduce the plain sampler
    assert len(G._sample_pool(pool, {"parsing": 6}, 13)) == 6


def test_raw_line_exclusion_matches_content_after_header():
    excluded = {"received block blk_1 of size 67108864"}
    line = "081109 204014 312 INFO dfs.DataNode$PacketResponder: Received block blk_1 of size 67108864"
    assert sources._raw_line_excluded(line, excluded)
    assert not sources._raw_line_excluded("081109 INFO something else entirely", excluded)
