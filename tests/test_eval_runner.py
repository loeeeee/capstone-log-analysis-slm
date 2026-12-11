import json
from pathlib import Path

import pytest

from capstone.eval import datasets as ds
from capstone.eval.predictors import (
    ConstantPredictor,
    FilePredictor,
    OraclePredictor,
    extract_answer,
)
from capstone.eval.runner import run_task


def test_extract_answer_variants():
    assert extract_answer("anomaly", "The line is abnormal.") == "abnormal"
    assert extract_answer("anomaly", 'Answer: normal') == "normal"
    assert extract_answer("anomaly", '{"label": "Abnormal", "confidence": 90}') == "abnormal"
    assert extract_answer("diagnosis", "I think the fault is Memory Throttled", ["CPU Fault", "Memory Throttled"]) == "Memory Throttled"
    assert extract_answer("parsing", 'Answer: workerEnv.init() ok <*>') == "workerEnv.init() ok <*>"
    assert extract_answer("nl2query", "SELECT COUNT(*) FROM logs WHERE Level = 'error';").startswith("SELECT")


def test_oracle_metrics_at_ceiling(tmp_path: Path):
    items = [
        ds.EvalItem(id="a:0", task="anomaly", instruction="classify", input="x", gold="normal"),
        ds.EvalItem(id="a:1", task="anomaly", instruction="classify", input="y", gold="abnormal"),
        ds.EvalItem(id="a:2", task="anomaly", instruction="classify", input="z", gold="abnormal"),
    ]
    m = run_task("anomaly", items, OraclePredictor(), tmp_path / "anomaly")
    assert m["f1"] == 1.0 and m["accuracy"] == 1.0
    assert (tmp_path / "anomaly" / "predictions.jsonl").exists()
    assert (tmp_path / "anomaly" / "metrics.json").exists()


def test_constant_predictor_confusion(tmp_path: Path):
    items = [
        ds.EvalItem(id="a:0", task="anomaly", instruction="c", input="x", gold="normal"),
        ds.EvalItem(id="a:1", task="anomaly", instruction="c", input="y", gold="abnormal"),
    ]
    m = run_task("anomaly", items, ConstantPredictor("normal"), tmp_path / "anomaly")
    assert m["recall"] == 0.0 and m["accuracy"] == 0.5


def test_file_predictor_replay(tmp_path: Path):
    pred_file = tmp_path / "preds.jsonl"
    with open(pred_file, "w") as f:
        f.write(json.dumps({"id": "a:0", "answer": "normal", "text": "normal", "confidence": 0.9}) + "\n")
        f.write(json.dumps({"id": "a:1", "answer": "abnormal", "text": "abnormal", "confidence": 0.8}) + "\n")
    items = [
        ds.EvalItem(id="a:0", task="anomaly", instruction="c", input="x", gold="normal"),
        ds.EvalItem(id="a:1", task="anomaly", instruction="c", input="y", gold="abnormal"),
    ]
    m = run_task("anomaly", items, FilePredictor(pred_file), tmp_path / "anomaly")
    assert m["accuracy"] == 1.0
    assert m["calibration"]["ece"] is not None


@pytest.mark.skipif(
    not Path("data/raw/logeval/dataset").exists(), reason="LogEval not downloaded"
)
def test_logeval_loader_shapes():
    items = ds.logeval_items("parsing")
    assert len(items) == 4000
    diag = ds.logeval_items("diagnosis")
    assert all("candidates" in it.meta for it in diag[:50])
    sampled = ds.sample_items(items, 10, seed=7)
    assert len(sampled) == 10


@pytest.mark.skipif(
    not Path("data/splits/held_out_test.jsonl").exists(), reason="splits not frozen"
)
def test_heldout_parsing_loader():
    items = ds.loghub20_heldout_parsing()
    assert len(items) > 1000
    assert all(it.gold for it in items[:100])


def test_task_input_unwraps_logeval_headers():
    from capstone.eval.predictors import build_messages, task_input

    le = {"source": "logeval"}
    line = ds.EvalItem(id="p:0", task="parsing", instruction="Parse", gold="",
                       input="\nlog entry:\ninstruction cache parity error corrected", meta=le)
    assert task_input(line) == "instruction cache parity error corrected"
    window = ds.EvalItem(id="s:0", task="summary", instruction="Summarise", gold="",
                         input="\nlog:\n['RAS APP FATAL a : b', \"it's c\"]", meta=le)
    assert task_input(window) == "RAS APP FATAL a : b\nit's c"
    user = build_messages(window, "task")[-1]["content"]
    assert "(2 lines)" in user and "['" not in user
    # harness protocol keeps the benchmark input verbatim; other sources pass through
    assert "log entry:" in build_messages(line, "harness")[-1]["content"]
    other = ds.EvalItem(id="l:0", task="parsing", instruction="", gold="", input="log: x y", meta={})
    assert task_input(other) == "log: x y"
