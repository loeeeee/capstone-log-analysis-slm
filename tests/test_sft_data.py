import json

from capstone.eval.datasets import EvalItem
from capstone.eval.predictors import build_messages
from capstone.training import dpo_pairs
from capstone.training.sft_data import build, completion_json, is_val, to_example
from capstone.training.tasks import load_task_specs


def _rec(task="anomaly", **kw):
    base = {
        "instance_id": f"{task}:X:1",
        "task": task,
        "dataset": "BGL",
        "input": "RAS KERNEL FATAL data TLB error interrupt",
        "gt": {"label": "abnormal", "fault": None},
        "raw_output": '{"label": "Abnormal", "confidence": 90, "reason": "kernel fatal", "extra": 1}',
        "output": {"label": "abnormal", "confidence": 90},
        "meta": {"model": "teacher", "source_meta": {}},
    }
    base.update(kw)
    return base


def test_completion_keeps_envelope_fields_and_normalised_answer():
    specs = load_task_specs()
    out = json.loads(completion_json("anomaly", _rec(), list(specs["anomaly"].envelope)))
    assert out == {"label": "abnormal", "confidence": 90, "reason": "kernel fatal"}


def test_completion_none_without_normalised_output():
    specs = load_task_specs()
    assert completion_json("anomaly", _rec(output=None), list(specs["anomaly"].envelope)) is None


def test_rca_prompt_carries_candidates():
    specs = load_task_specs()
    rec = _rec(
        task="rca", input="lustre mount failed",
        raw_output='{"fault": "KERNMNTF", "confidence": 95}',
        output={"fault": "KERNMNTF", "confidence": 95},
        meta={"source_meta": {"candidates": ["KERNMNTF", "APPBUSY"]}},
    )
    ex = to_example(rec, specs)
    assert "KERNMNTF" in ex["prompt"][1]["content"] and "APPBUSY" in ex["prompt"][1]["content"]
    assert ex["completion"][0]["role"] == "assistant"


def test_build_split_is_stable(tmp_path):
    src = tmp_path / "all.jsonl"
    with open(src, "w") as f:
        for i in range(200):
            f.write(json.dumps(_rec(instance_id=f"anomaly:X:{i}")) + "\n")
    a = build(src, tmp_path / "a", val_frac=0.1)
    b = build(src, tmp_path / "b", val_frac=0.1)
    assert a["train"] + a["val"] == 200 and a["val"] == b["val"]
    assert 5 <= a["val"] <= 40
    assert is_val("anomaly:X:3", 0.1) == is_val("anomaly:X:3", 0.1)


def test_task_prompt_style_matches_training_prompt():
    item = EvalItem(id="d:1", task="diagnosis", instruction="pick one", input="log", gold="A",
                    meta={"candidates": ["A", "B"]})
    msgs = build_messages(item, "task")
    assert "Fault candidates" in msgs[1]["content"]
    assert build_messages(item, "harness")[1]["content"].startswith("pick one")


def test_dpo_verify_flags_wrong_label_and_bad_json():
    rec = _rec(gt={"label": "normal", "fault": None})
    ctx = dpo_pairs.F.build_context([rec], with_drain=False, with_nl2=False)
    wrong = dpo_pairs.student_record(rec, '{"label": "abnormal", "confidence": 80}')
    right = dpo_pairs.student_record(rec, '{"label": "normal", "confidence": 80}')
    junk = dpo_pairs.student_record(rec, "not json")
    assert dpo_pairs.verify(right, ctx) is None
    assert dpo_pairs.verify(wrong, ctx).startswith("label_agreement")
    assert dpo_pairs.verify(junk, ctx).startswith("schema_valid")


def test_mine_writes_pairs_for_failures_only(tmp_path):
    pool = tmp_path / "pool.jsonl"
    recs = [_rec(instance_id=f"anomaly:X:{i}", gt={"label": "abnormal", "fault": None}) for i in range(4)]
    pool.write_text("".join(json.dumps(r) + "\n" for r in recs))

    def fake_gen(messages, samples, temperature):
        return ['{"label": "abnormal", "confidence": 90}', '{"label": "normal", "confidence": 60}']

    m = dpo_pairs.mine(pool, tmp_path / "out", fake_gen, samples=1)
    pairs = [json.loads(x) for x in open(tmp_path / "out" / "pairs.jsonl")]
    assert m["stats"]["pairs"] == 4 and m["stats"]["passed"] == 4
    assert all('"normal"' in p["rejected"][0]["content"] for p in pairs)
    assert all(p["failure"].startswith("label_agreement") for p in pairs)


def test_relabel_pool_adds_gt_labelled_anomalies(tmp_path):
    filt, pool = tmp_path / "f.jsonl", tmp_path / "p.jsonl"
    agree = _rec(instance_id="anomaly:X:1")
    wrong = _rec(instance_id="anomaly:X:2", gt={"label": "normal", "fault": None})
    filt.write_text(json.dumps(agree) + "\n")
    pool.write_text(json.dumps(agree) + "\n" + json.dumps(wrong) + "\n")
    m = build(filt, tmp_path / "o", val_frac=0.0, relabel_pool=pool)
    assert m["relabeled_from_gt"] == 1 and m["train"] == 2
    rows = [json.loads(x) for x in open(tmp_path / "o" / "train.jsonl")]
    fixed = [r for r in rows if r.get("relabeled_from_gt")][0]
    assert json.loads(fixed["completion"][0]["content"]) == {"label": "normal"}
    assert m["anomaly_label_mix"] == {"abnormal": 1, "normal": 1}


def test_anomaly_ratio_caps_normals_and_exclude_tasks(tmp_path):
    src = tmp_path / "f.jsonl"
    rows = [_rec(instance_id=f"anomaly:X:a{i}") for i in range(4)]
    rows += [_rec(instance_id=f"anomaly:X:n{i}", gt={"label": "normal", "fault": None},
                  raw_output='{"label": "normal"}', output={"label": "normal"}) for i in range(20)]
    rows += [_rec(task="rca", instance_id="rca:X:1", raw_output='{"fault": "A"}', output={"fault": "A"},
                  meta={"source_meta": {"candidates": ["A", "B"]}})]
    src.write_text("".join(json.dumps(r) + "\n" for r in rows))
    m = build(src, tmp_path / "o", val_frac=0.0, anomaly_ratio=1.5, exclude_tasks=("rca",))
    assert m["anomaly_label_mix_train"] == {"abnormal": 4, "normal": 6}
    assert m["anomaly_normal_dropped_for_balance"] == 14 and "rca" not in m["train_per_task"]
    again = build(src, tmp_path / "p", val_frac=0.0, anomaly_ratio=1.5, exclude_tasks=("rca",))
    assert (tmp_path / "o" / "train.jsonl").read_text() == (tmp_path / "p" / "train.jsonl").read_text()
    assert again["train"] == 10


def test_mine_relabel_pool_uses_public_label_as_chosen(tmp_path):
    pool, extra = tmp_path / "pool.jsonl", tmp_path / "extra.jsonl"
    pool.write_text(json.dumps(_rec(instance_id="anomaly:X:1")) + "\n")
    wrong = _rec(instance_id="anomaly:X:2", gt={"label": "normal", "fault": None})  # teacher said abnormal
    extra.write_text(json.dumps(wrong) + "\n")

    def gen(messages, samples, temperature):
        return ['{"label": "abnormal", "confidence": 90}']

    m = dpo_pairs.mine(pool, tmp_path / "out", gen, samples=1, relabel_pool=extra)
    pairs = [json.loads(x) for x in open(tmp_path / "out" / "pairs.jsonl")]
    assert m["stats"]["prompts:relabeled"] == 1 and len(pairs) == 1
    assert json.loads(pairs[0]["chosen"][0]["content"]) == {"label": "normal"}


def test_balance_pairs_caps_per_prompt_and_anomaly_majority():
    def pair(i, label, k=0, task="anomaly"):
        return {"task": task, "instance_id": f"{task}:{i}", "prompt": [],
                "chosen": [{"role": "assistant", "content": json.dumps({"label": label})}],
                "rejected": [{"role": "assistant", "content": f"bad{k}"}]}
    pairs = [pair(i, "normal") for i in range(20)] + [pair(100 + i, "abnormal") for i in range(4)]
    pairs += [pair(7, "x", k, task="parsing") for k in range(5)]
    out = dpo_pairs.balance_pairs(pairs, max_per_prompt=2, anomaly_ratio=1.5)
    labels = [dpo_pairs._chosen_label(q) for q in out if q["task"] == "anomaly"]
    assert labels.count("abnormal") == 4 and labels.count("normal") == 6
    assert sum(q["task"] == "parsing" for q in out) == 2
    assert out == dpo_pairs.balance_pairs(pairs, max_per_prompt=2, anomaly_ratio=1.5)


def test_wrap_frac_adds_header_wrapped_parsing_copies(tmp_path):
    import json

    from capstone.training import sft_data

    recs = [{"instance_id": f"parsing:X:{i}", "task": "parsing", "dataset": "X",
             "input": f"Connection {i} closed", "output": {"template": "Connection <*> closed"},
             "raw_output": '{"template": "Connection <*> closed"}', "meta": {}} for i in range(40)]
    src = tmp_path / "all.jsonl"
    src.write_text("".join(json.dumps(r) + "\n" for r in recs))
    stats = sft_data.build(src, tmp_path / "out", val_frac=0.0, wrap_frac=0.5)
    rows = [json.loads(line) for line in open(tmp_path / "out" / "train.jsonl")]
    wrapped = [r for r in rows if r.get("augmentation") == "header_wrap"]
    assert 0 < len(wrapped) < 40 and stats["parsing_header_wrapped_train"] == len(wrapped)
    w = wrapped[0]
    orig = next(r for r in rows if r["instance_id"] == w["instance_id"].removesuffix("#wrap"))
    assert w["completion"] == orig["completion"]
    user = w["prompt"][-1]["content"]
    assert any(f"{h}\n{'Connection'}" in user for h in sft_data.WRAP_HEADERS)
    # deterministic
    sft_data.build(src, tmp_path / "out2", val_frac=0.0, wrap_frac=0.5)
    assert (tmp_path / "out" / "train.jsonl").read_text() == (tmp_path / "out2" / "train.jsonl").read_text()
