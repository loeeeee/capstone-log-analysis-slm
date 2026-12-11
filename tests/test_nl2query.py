from pathlib import Path

import pytest

from capstone.training import nl2query

pytestmark = pytest.mark.skipif(
    not Path("data/raw/loghub-2.0/2k_dataset").exists(), reason="Loghub-2.0 not downloaded"
)


def test_generated_instances_are_executable():
    insts = list(nl2query.generate_instances(datasets=["Apache"], per_dataset=4, seed=3))
    assert insts
    conn = nl2query.build_db("Apache")
    for inst in insts:
        assert inst.sql.lower().startswith("select")
        assert ";" not in inst.sql
        assert nl2query.run_sql(conn, inst.sql) == inst.answer


def test_only_line_ids_restricts_db():
    conn = nl2query.build_db("Apache", only_line_ids={1, 2, 3})
    (n,) = conn.execute("SELECT COUNT(*) FROM logs").fetchone()
    assert n == 3


@pytest.mark.skipif(
    not __import__("pathlib").Path("data/splits/held_out_test.jsonl").exists(), reason="splits not frozen"
)
def test_exclude_held_out():
    from capstone.splits import load_held_out

    held = load_held_out()
    apache = {lid for ds, lid in held if ds == "Apache"}
    conn = nl2query.build_db("Apache", exclude_line_ids=apache)
    ids = {r[0] for r in conn.execute("SELECT LineId FROM logs")}
    assert apache.isdisjoint(ids)
