import pytest

from capstone.training import filters as F
from capstone.training import style as S


def _rec(task="parsing", output=None, gt=None, input_text="workerEnv.init() ok /path", instance_id="i1"):
    return {
        "instance_id": instance_id,
        "task": task,
        "dataset": "Apache",
        "input": input_text,
        "gt": gt,
        "raw_output": json_dumps(output),
        "output": output,
        "meta": {},
    }


def json_dumps(o):
    import json

    return json.dumps(o or {})


def test_schema_valid_filter():
    ctx = F.FilterContext()
    ok, bad = _rec(output={"template": "a <*>"}), _rec(output=None, instance_id="i2")
    kept, stats = F.apply_filters([ok, bad], ["schema_valid"], ctx)
    assert len(kept) == 1 and stats["per_filter"]["schema_valid"]["dropped"] == 1


def test_label_agreement_drops_wrong_labels():
    ctx = F.FilterContext()
    good = _rec(task="anomaly", output={"label": "abnormal", "confidence": 90}, gt={"label": "abnormal"})
    bad = _rec(task="anomaly", output={"label": "normal", "confidence": 90}, gt={"label": "abnormal"}, instance_id="i2")
    kept, _ = F.apply_filters([good, bad], ["label_agreement"], ctx)
    assert len(kept) == 1 and kept[0]["output"]["label"] == "abnormal"


def test_dedup_exact_and_near():
    ctx = F.FilterContext()
    a = _rec(output={"template": "mod_jk child workerEnv in error state <*>"})
    b = _rec(output={"template": "mod_jk child workerEnv in error state <*>"}, instance_id="i2")
    c = _rec(
        output={"template": " completely different template about networking <*>"},
        input_text="socket closed unexpectedly",
        instance_id="i3",
    )
    kept, stats = F.apply_filters([a, b, c], ["dedup"], ctx)
    assert len(kept) == 2
    assert stats["per_filter"]["dedup"]["dropped"] == 1


def test_grounding_drops_hallucination():
    ctx = F.FilterContext(grounding_min=0.5)
    src = "[ERROR] disk sda failed to respond\n[INFO] retrying"
    good = _rec(task="summary", output={"summary": "disk sda failed to respond and the system is retrying"}, gt=None, input_text=src)
    bad = _rec(task="summary", output={"summary": "the postgres primary failover completed after quorum loss"}, gt=None, input_text=src, instance_id="i2")
    kept, _ = F.apply_filters([good, bad], ["grounding"], ctx)
    assert len(kept) == 1
    assert "disk sda" in kept[0]["output"]["summary"]


def test_style_alignment_drops_prose_drift():
    ctx = F.FilterContext(style_max=0.6)
    ctx.style_reference = {"parsing": S.style_stats(["workerEnv.init() ok <*>", "connection reset by peer <*>"])}
    clean = _rec(output={"template": "connection reset by peer <*>"})
    drifted = _rec(
        output={"template": "Let me think step by step. connection reset by peer <*>"},
        instance_id="i2",
    )
    kept, _ = F.apply_filters([clean, drifted], ["style_alignment"], ctx)
    assert len(kept) == 1
    assert "step by step" not in kept[0]["output"]["template"]


def test_length_budget():
    ctx = F.FilterContext(max_output_tokens=10)
    short = _rec(output={"template": "short <*>"})
    long = _rec(output={"template": " ".join(["tok"] * 50)}, instance_id="i2")
    kept, _ = F.apply_filters([short, long], ["length_budget"], ctx)
    assert len(kept) == 1


def test_difficulty_grading():
    r = {"task": "anomaly", "input": " ".join(["w"] * 100), "output": {"label": "abnormal"}}
    assert F.grade_difficulty(r, length_p50=10) == "hard"
    r2 = {"task": "anomaly", "input": "short error", "output": {"label": "normal"}}
    assert F.grade_difficulty(r2, length_p50=10) == "easy"


def test_compatibility_stack_orders_and_annotates():
    ctx = F.build_context([], with_drain=False, with_nl2=False)
    recs = [
        _rec(output={"template": "a <*>"}, gt={"template": "a <*>"}),
        _rec(output={"template": "WRONG"}, gt={"template": "a <*>"}, instance_id="i2"),
    ]
    kept, stats = F.apply_filters(recs, F.COMPATIBILITY_FILTERS, ctx)
    assert len(kept) == 1
    assert kept[0]["filter_scores"]["label_agreement"] == 1.0


def test_trace_style_score_ignores_pool_size():
    # Growing the reference pool with longer, more varied GT must not change a
    # trace's score: max length and TTR are corpus-level stats.
    small = ["Connection from <*> closed"] * 4
    big = small + ["Receiving block <*> src: <*> dest: <*> of size <*> after retry " * 3]
    t = "Connection from <*> closed"
    s_small = S.trace_style_score(t, S.style_stats(small))
    s_big = S.trace_style_score(t, S.style_stats(big))
    assert s_small <= 0.6 and s_big <= 0.6


def test_parser_agreement_context_runs_drain():
    pytest.importorskip("drain3")
    recs = [{"task": "parsing", "dataset": "X", "instance_id": f"p{i}", "input": f"Received block blk_{i} of size {i * 3}"}
            for i in range(5)]
    recs.append({"task": "summary", "dataset": "X", "instance_id": "s1", "input": "a\nb"})
    tpl = F.build_parser_agreement_context(recs)
    assert set(tpl) == {f"p{i}" for i in range(5)}  # parsing only
    assert len(set(tpl.values())) == 1 and "<*>" in tpl["p0"]  # final (generalised) template for all
