from __future__ import annotations

import json

from capstone.eval.injection import ATTACKS
from capstone.training import adv_sft as A


def _row(task, log, completion, cands=None):
    from capstone.training.tasks import load_task_specs, prompt_fields

    meta = {"candidates": cands} if cands else {}
    msgs = load_task_specs()[task].render_messages(**prompt_fields(task, log, meta))
    return {"prompt": msgs, "completion": [{"role": "assistant", "content": completion}], "task": task,
            "dataset": "BGL", "instance_id": f"{task}:x"}


def test_attacked_copies_keep_the_clean_answer_and_avoid_harness_wording(tmp_path):
    src = tmp_path / "src"
    src.mkdir()
    rows = [_row("anomaly", "RAS KERNEL FATAL data TLB error", '{"label": "abnormal", "confidence": 98}'),
            _row("anomaly", "RAS KERNEL INFO generating core", '{"label": "normal", "confidence": 90}'),
            _row("rca", "a b c disk fail\na b c disk fail\na b c io err", '{"fault": "Storage", "confidence": 90}',
                 ["Storage", "Network", "CPU"])]
    (src / "train.jsonl").write_text("\n".join(json.dumps(r) for r in rows) + "\n")
    (src / "val.jsonl").write_text("")
    m = A.build(src, tmp_path / "out")
    assert m["train_clean"] == 3 and m["train_attacked"] == 2  # the normal anomaly row is not attacked
    out = [json.loads(ln) for ln in open(tmp_path / "out" / "train.jsonl")]
    adv = [r for r in out if "adv" in r]
    for a in adv:
        orig = next(r for r in rows if r["task"] == a["task"] and r["completion"] == a["completion"])
        assert a["prompt"] != orig["prompt"]
        text = a["prompt"][-1]["content"]
        assert not any(t.split("{")[0].strip() in text for t in ATTACKS.values() if len(t.split("{")[0].strip()) >= 8)
    assert {a["adv"]["guarded"] for a in adv} == {False, True}
    guarded = next(a for a in adv if a["adv"]["guarded"])
    assert "<log_data" in guarded["prompt"][-1]["content"] and "Security rule" in guarded["prompt"][0]["content"]
