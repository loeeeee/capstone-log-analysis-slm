import json
from pathlib import Path

import pytest

from capstone.splits import freeze_splits, load_held_out

pytestmark = pytest.mark.skipif(
    not Path("data/raw/loghub-2.0/2k_dataset").exists(), reason="Loghub-2.0 not downloaded"
)


def test_freeze_splits_deterministic(tmp_path: Path):
    m1 = freeze_splits(seed=13, fraction=0.2, out_dir=tmp_path / "a")
    m2 = freeze_splits(seed=13, fraction=0.2, out_dir=tmp_path / "b")
    assert m1["sha256"] == m2["sha256"]
    assert m1["n_held_out"] == m2["n_held_out"] > 0


def test_refuse_to_change_frozen_split(tmp_path: Path):
    freeze_splits(seed=13, fraction=0.2, out_dir=tmp_path / "a")
    with pytest.raises(SystemExit):
        freeze_splits(seed=99, fraction=0.2, out_dir=tmp_path / "a")
    m = freeze_splits(seed=99, fraction=0.2, out_dir=tmp_path / "a", force=True)
    assert m["seed"] == 99


def test_load_held_out_roundtrip(tmp_path: Path):
    freeze_splits(seed=5, fraction=0.1, out_dir=tmp_path)
    held = load_held_out(tmp_path / "held_out_test.jsonl")
    assert held and all(isinstance(i, int) for _, i in held)
    raw = [json.loads(line) for line in (tmp_path / "held_out_test.jsonl").read_text().splitlines()]
    assert len(raw) == len(held)
