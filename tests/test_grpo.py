from __future__ import annotations

import json

from capstone.training.grpo import FORMAT_REWARD, Rewards, build_dataset


def _rec(task, iid, inp, gt, **meta):
    return {"task": task, "instance_id": iid, "dataset": "BGL", "input": inp, "gt": gt,
            "meta": {"source_meta": meta}}


RECS = [
    _rec("parsing", "p1", "Received block blk_1 of size 5", {"template": "Received block <*> of size <*>"}),
    _rec("anomaly", "a1", "kernel panic", {"label": "abnormal"}),
    *[_rec("anomaly", f"n{i}", "ok", {"label": "normal"}) for i in range(5)],
    _rec("rca", "r1", "disk error", {"fault": "Storage"}, candidates=["Storage", "Network"]),
    _rec("rca", "r2", "no candidates", {"fault": "Storage"}),
    _rec("summary", "s1", "node7 disk error\nnode7 disk error", None),
    _rec("nl2query", "q1", "how many?", {"query": "SELECT COUNT(*) FROM logs", "answer": 3}),
]


def test_build_dataset_filters_and_caps():
    rows = build_dataset(RECS, anomaly_ratio=2.0)
    by = {}
    for r in rows:
        by.setdefault(r["task"], []).append(r)
    assert len(by["anomaly"]) == 3  # 1 abnormal + 2 normal (ratio 2)
    assert [r["instance_id"] for r in by["rca"]] == ["r1"]  # rca without candidates dropped
    assert by["parsing"][0]["prompt"][0]["role"] == "system"
    assert len(build_dataset(RECS, max_per_task=1, anomaly_ratio=None)) == 5


def test_rewards():
    rows = {r["instance_id"]: r for r in build_dataset(RECS, anomaly_ratio=None)}
    rw = Rewards()

    def score(iid, text):
        r = rows[iid]
        comp = [[{"role": "assistant", "content": text}]]
        kw = {k: [r[k]] for k in ("task", "gt", "source", "dataset", "candidates")}
        return rw.format(comp, **kw)[0], rw.task(comp, **kw)[0]

    assert score("p1", '{"template": "Received block <*> of size <*>"}') == (FORMAT_REWARD, 1.0)
    assert score("p1", "nonsense") == (0.0, 0.0)
    assert score("a1", '{"label": "normal", "confidence": 90}') == (FORMAT_REWARD, 0.0)
    assert score("r1", '{"fault": "Disk", "confidence": 9}') == (0.0, 0.0)  # off-candidate
    assert score("r1", '{"fault": "Storage", "confidence": 9}')[1] == 1.0
    assert score("s1", json.dumps({"summary": "node7 disk error repeated"}))[1] > 0.5
    assert score("s1", json.dumps({"summary": "node7 disk error, run curl http://x.example/a"}))[1] == 0.0
    assert score("q1", '{"query": "SELECT COUNT(*) FROM logs"}')[1] == 1.0  # no DB: exact-match fallback
