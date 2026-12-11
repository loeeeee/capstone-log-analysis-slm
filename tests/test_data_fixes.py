"""Tests for the teacher-data fixes (reports/teacher_data_qwen.md §9)."""

import json
import random
import sqlite3

from capstone.training import dpo_pairs, nl2query, resample
from capstone.training import filters as F
from capstone.training import style as S
from capstone.training.judge_summaries import judge_all, load_judgments
from capstone.training.sft_data import build, cap_per_shape, parse_caps, relabeled_example
from capstone.training.tasks import load_task_specs


def _rec(task="parsing", output=None, gt=None, input_text="workerEnv.init() ok /path", instance_id="i1", meta=None):
    return {
        "instance_id": instance_id,
        "task": task,
        "dataset": "Apache",
        "input": input_text,
        "gt": gt,
        "raw_output": json.dumps(output or {}),
        "output": output,
        "meta": meta or {"model": "teacher", "source_meta": {}},
    }


# ---------------------------------------------------------------- style reference


def _gt_recs(templates):
    return [_rec(gt={"template": t}, instance_id=f"g{i}") for i, t in enumerate(templates)]


def test_style_reference_is_pool_size_invariant():
    rng = random.Random(0)
    words = ["conn", "reset", "<*>", "peer", "disk", "failed", "node", "ok", "init", "<*>"]
    tpls = [" ".join(rng.choice(words) for _ in range(rng.randint(2, 14))) for _ in range(200)]
    small = S.reference_style(_gt_recs(tpls[:100]))["parsing"]
    big = S.reference_style(_gt_recs(tpls[:100] * 5))["parsing"]
    assert small == big  # same distribution, 5x the pool: identical reference
    # the old corpus-level stats drifted with pool size (type-token ratio shrinks)
    assert S.style_stats(tpls[:100] * 5)["ttr"] < S.style_stats(tpls[:100])["ttr"]


def test_ground_truth_answer_passes_its_own_reference():
    tpls = [f"connection {i} reset by peer <*>" for i in range(50)] + ["a much longer template " * 3 + "<*>"]
    ref = S.reference_style(_gt_recs(tpls))["parsing"]
    assert S.trace_style_score("connection 7 reset by peer <*>", ref) == 0.0
    assert S.trace_style_score("Let me think step by step about the template " * 4, ref) > 0.2


def test_style_divergence_keeps_legacy_point_reference():
    assert S.style_divergence({"mean_tokens": 4.0}, {"mean_tokens": 4.0}) == 0.0
    assert S.style_divergence({"mean_tokens": 8.0}, {"mean_tokens": 4.0}) == 1.0


# ---------------------------------------------------------------------- dedup


def test_dedup_does_not_merge_different_labels_on_one_input():
    ctx = F.FilterContext()
    line = "R02-M1-N0-C:J12-U11 RAS KERNEL INFO {} ddr error(s) detected and corrected on rank 0, symbol 24 bit 2"
    wrong = _rec(task="anomaly", output={"label": "abnormal"}, input_text=line.format(3))
    right = _rec(task="anomaly", output={"label": "normal"}, input_text=line.format(3), instance_id="i1#r1")
    again = _rec(task="anomaly", output={"label": "normal"}, input_text=line.format(4), instance_id="i2")
    kept, stats = F.apply_filters([wrong, right, again], ["dedup"], ctx)
    assert [r["instance_id"] for r in kept] == ["i1", "i1#r1"]
    assert stats["reasons"]["dedup"] == {"near_dup": 1}


# ---------------------------------------------------------------- summary judge


def test_summary_judge_filter():
    ctx = F.FilterContext()
    src = "[ERROR] disk sda failed to respond\n[INFO] retrying disk sda"
    good = _rec(task="summary", output={"summary": "disk sda failed to respond and is being retried"},
                input_text=src, instance_id="s1")
    ungrounded = _rec(task="summary", output={"summary": "disk sda failed"}, input_text=src, instance_id="s2")
    unjudged = _rec(task="summary", output={"summary": "disk sda failed"}, input_text=src, instance_id="s3")
    other = _rec(output={"template": "a <*>"}, instance_id="p1")
    ctx.summary_judgments = {
        "s1": {"usable": True, "groundedness": 5, "coverage": 4},
        "s2": {"usable": True, "groundedness": 2, "coverage": 5},
    }
    kept, stats = F.apply_filters([good, ungrounded, unjudged, other], ["summary_judge"], ctx)
    assert {r["instance_id"] for r in kept} == {"s1", "p1"}
    assert stats["reasons"]["summary_judge"] == {"judge_ungrounded": 1, "no_judgment": 1}


class _FakeJudge:
    def __init__(self):
        self.calls = 0

    def score(self, source, summary):
        self.calls += 1
        return {"judge_model": "fake", "groundedness": 4, "coverage": 4, "conciseness": 4, "usable": True}


def test_judge_all_is_resumable(tmp_path):
    recs = [_rec(task="summary", output={"summary": f"s{i}"}, instance_id=f"s{i}") for i in range(3)]
    recs.append(_rec(output={"template": "x"}, instance_id="p"))
    out = tmp_path / "j.jsonl"
    judge = _FakeJudge()
    assert judge_all(recs, out, judge, workers=2)["judged_now"] == 3
    assert judge_all(recs, out, judge, workers=2)["judged_now"] == 0
    assert judge.calls == 3 and set(load_judgments(out)) == {"s0", "s1", "s2"}


# -------------------------------------------------------------------- nl2query


def test_answers_equal_after_json_round_trip():
    rows = [(1998,), (1997,)]
    assert rows != json.loads(json.dumps(rows))
    assert nl2query.answers_equal(rows, json.loads(json.dumps(rows)))
    assert not nl2query.answers_equal(rows, [[1998], [1996]])


def test_executable_agreement_accepts_multi_row_answers():
    conn = sqlite3.connect(":memory:")
    conn.execute(nl2query.CREATE_SQL)
    conn.executemany("INSERT INTO logs (LineId, Level, Content, EventTemplate) VALUES (?, ?, ?, ?)",
                     [(i, "INFO", f"c{i}", "t") for i in range(1, 8)])
    sql = "SELECT LineId FROM logs WHERE Level = 'INFO' ORDER BY LineId LIMIT 5"
    gt = {"query": sql, "answer": json.loads(json.dumps(nl2query.run_sql(conn, sql)))}
    rec = _rec(task="nl2query", output={"query": sql}, gt=gt)
    rec["dataset"] = "X"
    ctx = F.FilterContext(nl2_dbs={"X": conn})
    assert F.f_executable_agreement(rec, ctx).keep


def test_extended_questions_are_deterministic_and_execute():
    conn = sqlite3.connect(":memory:")
    conn.execute(nl2query.CREATE_SQL)
    conn.executemany(
        "INSERT INTO logs (LineId, Time, Level, Content, EventTemplate) VALUES (?, ?, ?, ?, ?)",
        [(i, f"t{i}", ["INFO", "WARN"][i % 2], f"worker{i % 3} socket closed", f"worker<*> {i % 4}")
         for i in range(1, 150)],
    )
    a = nl2query._extended_questions(conn, random.Random("s"), ["INFO", "WARN"], ["worker<*> 1"])
    b = nl2query._extended_questions(conn, random.Random("s"), ["INFO", "WARN"], ["worker<*> 1"])
    assert a == b and len(a) >= 10
    for _, sql in a:
        nl2query.run_sql(conn, sql)


# ---------------------------------------------------------- relabel / DPO / caps


def test_relabel_parsing_and_rca_from_public_answer():
    specs = load_task_specs()
    parsing = _rec(output={"template": "conn 42 reset"}, gt={"template": "conn <*> reset"})
    rca = _rec(task="rca", output={"fault": "APPBUSY", "confidence": 80}, gt={"fault": "KERNMNTF"},
               meta={"source_meta": {"candidates": ["KERNMNTF", "APPBUSY"]}})
    agrees = _rec(output={"template": "conn <*> reset"}, gt={"template": "conn <*> reset"})
    assert relabeled_example(parsing, specs) is None  # default: anomaly only
    ex = relabeled_example(parsing, specs, ("parsing", "rca"))
    assert json.loads(ex["completion"][0]["content"]) == {"template": "conn <*> reset"}
    assert json.loads(relabeled_example(rca, specs, ("rca",))["completion"][0]["content"]) == {"fault": "KERNMNTF"}
    assert relabeled_example(agrees, specs, ("parsing",)) is None


def test_teacher_error_pairs(tmp_path):
    pool = tmp_path / "pool.jsonl"
    rows = [
        _rec(task="anomaly", output={"label": "abnormal", "confidence": 90}, gt={"label": "normal"},
             instance_id="a1"),
        _rec(task="anomaly", output={"label": "normal", "confidence": 90}, gt={"label": "normal"},
             instance_id="a2"),
    ]
    rows[0]["raw_output"] = json.dumps({"label": "abnormal", "confidence": 90, "reason": "kernel"})
    pool.write_text("".join(json.dumps(r) + "\n" for r in rows))
    m = dpo_pairs.teacher_error_pairs(pool, tmp_path / "out", ("anomaly",))
    assert m["stats"]["pairs"] == 1
    pair = json.loads((tmp_path / "out" / "pairs.jsonl").read_text())
    assert json.loads(pair["chosen"][0]["content"]) == {"label": "normal"}
    assert json.loads(pair["rejected"][0]["content"])["label"] == "abnormal"


def test_resampled_trace_replaces_relabel_of_its_original(tmp_path):
    orig = _rec(task="anomaly", output={"label": "abnormal", "confidence": 90}, gt={"label": "normal"},
                instance_id="anomaly:BGL:1", input_text="RAS KERNEL INFO x")
    redo = _rec(task="anomaly", output={"label": "normal", "confidence": 70}, gt={"label": "normal"},
                instance_id="anomaly:BGL:1#r2", input_text="RAS KERNEL INFO x",
                meta={"model": "teacher", "source_meta": {"resample_of": "anomaly:BGL:1"}})
    filtered, pool = tmp_path / "f.jsonl", tmp_path / "p.jsonl"
    filtered.write_text(json.dumps(redo) + "\n")
    pool.write_text(json.dumps(orig) + "\n" + json.dumps(redo) + "\n")
    stats = build(filtered, tmp_path / "out", val_frac=0.0, relabel_pool=pool)
    assert stats["train"] == 1 and stats["relabeled_from_gt"] == 0


def test_cap_per_shape_and_parse_caps():
    rows = [{"task": "anomaly", "instance_id": f"a{i}",
             "prompt": [{"role": "user", "content": f"node {i} ddr error"}]} for i in range(10)]
    rows.append({"task": "anomaly", "instance_id": "b", "prompt": [{"role": "user", "content": "other"}]})
    kept, dropped = cap_per_shape(rows, 3)
    assert len(kept) == 4 and dropped == 7
    assert parse_caps("parsing=300, anomaly=250") == {"parsing": 300, "anomaly": 250}


# ------------------------------------------------------------------- resample


def test_resample_selection_and_consistency():
    recs = [
        _rec(task="anomaly", output={"label": "abnormal"}, gt={"label": "normal"}, instance_id="a1",
             input_text="x 1"),
        _rec(task="anomaly", output={"label": "normal"}, gt={"label": "normal"}, instance_id="a2", input_text="y"),
        _rec(output={"template": "q"}, gt={"template": "p"}, instance_id="p1", input_text="z"),
    ]
    origs = resample.select_disagreements(recs, ["anomaly", "rca"])
    assert [r["instance_id"] for r in origs] == ["a1"]
    inst = resample.resample_instances(origs, 2)
    assert [i["instance_id"] for i in inst] == ["a1#r1", "a1#r2"]
    assert inst[0]["meta"]["resample_of"] == "a1"
    samples = [
        _rec(task="anomaly", output={"label": "normal"}, gt={"label": "normal"}, instance_id="a1#r1",
             meta={"source_meta": {"resample_of": "a1"}}),
        _rec(task="anomaly", output={"label": "abnormal"}, gt={"label": "normal"}, instance_id="a1#r2",
             meta={"source_meta": {"resample_of": "a1"}}),
    ]
    assert resample.consistency(origs, samples)["distribution"] == {"anomaly:1/2": 1}
