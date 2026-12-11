"""Verifiable NL→log-query (nl2query) instances over Loghub-2.0 structured logs.

Questions are generated from a small grammar over a sqlite table built from the
structured CSVs. Ground-truth queries are executed, so every instance carries a
verifiable answer — used by the executable-agreement filter now and as a
verifiable reward for GRPO in W5.
"""

from __future__ import annotations

import json
import random
import re
import sqlite3
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[3]
LOGHUB20 = ROOT / "data" / "raw" / "loghub-2.0" / "2k_dataset"

CREATE_SQL = """
CREATE TABLE logs (
    LineId INTEGER PRIMARY KEY,
    Time TEXT,
    Level TEXT,
    Content TEXT,
    EventId TEXT,
    EventTemplate TEXT,
    Component TEXT
)
"""


@dataclass
class NL2QueryInstance:
    instance_id: str
    dataset: str
    question: str
    sql: str
    answer: Any

    def to_record(self) -> dict[str, Any]:
        return {
            "instance_id": self.instance_id,
            "task": "nl2query",
            "dataset": self.dataset,
            "input": self.question,
            "gt": {"query": self.sql, "answer": self.answer},
            "meta": {"source": "loghub-2.0", "verifiable": True},
        }


def build_db(
    dataset: str,
    exclude_line_ids: set[int] | None = None,
    only_line_ids: set[int] | None = None,
) -> sqlite3.Connection:
    import pandas as pd

    csv = LOGHUB20 / dataset / f"{dataset}_2k.log_structured_corrected.csv"
    df = pd.read_csv(csv)
    for col, default in (("LineId", None), ("Time", ""), ("Level", "INFO"), ("Content", ""),
                         ("EventId", ""), ("EventTemplate", "")):
        if col not in df.columns:
            df[col] = default
    df = df[["LineId", "Time", "Level", "Content", "EventId", "EventTemplate"]]
    df["Component"] = dataset
    if only_line_ids is not None:
        df = df[df["LineId"].isin(only_line_ids)]
    if exclude_line_ids:
        df = df[~df["LineId"].isin(exclude_line_ids)]
    conn = sqlite3.connect(":memory:")
    conn.execute(CREATE_SQL)
    df.to_sql("logs", conn, if_exists="append", index=False)
    conn.commit()
    return conn


def run_sql(conn: sqlite3.Connection, sql: str) -> Any:
    cur = conn.execute(sql)
    rows = cur.fetchall()
    if not rows:
        return None
    if len(rows) == 1 and len(rows[0]) == 1:
        return rows[0][0]
    return rows


def canonical_answer(answer: Any) -> Any:
    """JSON-canonical form of a query result: row tuples become lists.

    Ground-truth answers are stored in JSONL, where ``run_sql``'s row tuples
    come back as lists; comparing a fresh ``run_sql`` result against them with
    ``==`` would reject every correct multi-row query.
    """
    return json.loads(json.dumps(answer, default=str))


def answers_equal(a: Any, b: Any) -> bool:
    return canonical_answer(a) == canonical_answer(b)


_KEYWORD_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_.:/-]{3,}")


def _gen_questions(conn: sqlite3.Connection, dataset: str, rng: random.Random, per_ds: int) -> list[NL2QueryInstance]:
    levels = [r[0] for r in conn.execute("SELECT DISTINCT Level FROM logs WHERE Level IS NOT NULL")]
    templates = [
        r[0]
        for r in conn.execute(
            "SELECT EventTemplate FROM logs GROUP BY EventTemplate ORDER BY COUNT(*) DESC LIMIT 12"
        )
    ]
    contents = [r[0] for r in conn.execute("SELECT Content FROM logs ORDER BY RANDOM() LIMIT 300")]
    keywords: list[str] = []
    for c in contents:
        for m in _KEYWORD_RE.findall(c or ""):
            if 4 <= len(m) <= 20 and m.lower() not in {"error", "warning"} :
                keywords.append(m)
    keywords = sorted(set(rng.sample(keywords, min(40, len(keywords))))) if keywords else []

    gens: list[tuple[str, str]] = []
    if levels:
        lv = rng.choice(levels)
        gens.append((f"How many log lines have level {lv}?", f"SELECT COUNT(*) FROM logs WHERE Level = '{lv}'"))
        lv2 = rng.choice(levels)
        gens.append(
            (
                f"How many log lines have level {lv} or level {lv2}?",
                f"SELECT COUNT(*) FROM logs WHERE Level IN ('{lv}', '{lv2}')",
            )
        )
    if keywords:
        kw = rng.choice(keywords)
        gens.append(
            (
                f"How many log lines mention '{kw}'?",
                f"SELECT COUNT(*) FROM logs WHERE Content LIKE '%{kw}%'",
            )
        )
    if templates:
        tpl = rng.choice(templates)
        snippet = " ".join(tpl.split()[:4])
        gens.append(
            (
                f"How many log lines match the template beginning '{snippet}'?",
                f"SELECT COUNT(*) FROM logs WHERE EventTemplate LIKE '{snippet}%'",
            )
        )
    gens.append(
        (
            "How many distinct log templates appear in the dataset?",
            "SELECT COUNT(DISTINCT EventTemplate) FROM logs",
        )
    )
    if levels:
        lv = rng.choice(levels)
        gens.append(
            (
                f"List the LineIds of the first 5 lines with level {lv} (by LineId).",
                f"SELECT LineId FROM logs WHERE Level = '{lv}' ORDER BY LineId LIMIT 5",
            )
        )
    if keywords and levels:
        kw = rng.choice(keywords)
        lv = rng.choice(levels)
        gens.append(
            (
                f"How many lines with level {lv} mention '{kw}'?",
                f"SELECT COUNT(*) FROM logs WHERE Level = '{lv}' AND Content LIKE '%{kw}%'",
            )
        )
    gens.extend(_extended_questions(conn, rng, levels, templates))

    out: list[NL2QueryInstance] = []
    seen_q: set[str] = set()
    for question, sql in gens:
        if question in seen_q:
            continue
        seen_q.add(question)
        try:
            answer = run_sql(conn, sql)
        except sqlite3.Error:
            continue
        out.append(
            NL2QueryInstance(
                instance_id=f"nl2query:{dataset}:{len(out)}",
                dataset=dataset,
                question=question,
                sql=sql,
                answer=answer,
            )
        )
        if len(out) >= per_ds:
            break
    return out


def _extended_questions(
    conn: sqlite3.Connection, rng: random.Random, levels: list[str], templates: list[str]
) -> list[tuple[str, str]]:
    """Grammar v2: aggregation, ranking, ratios and nested queries.

    Appended after the v1 question types so the first ``per_dataset <= 7``
    questions of a dataset (and the held-out eval set, ``per_dataset=4``) are
    unchanged. Every draw here uses ``rng`` only (no sqlite ``RANDOM()``), so
    these questions are reproducible for a given seed and table.
    """
    rows = conn.execute("SELECT LineId, Content FROM logs ORDER BY LineId").fetchall()
    if not rows:
        return []
    kws = sorted({m for _, c in rows for m in _KEYWORD_RE.findall(c or "")
                  if 4 <= len(m) <= 20 and m.lower() not in {"error", "warning"} and "'" not in m})
    line_ids = [r[0] for r in rows]
    tpls = [t for t in templates if t and "'" not in t]
    gens: list[tuple[str, str]] = [
        ("Which log template occurs most often?",
         "SELECT EventTemplate FROM logs GROUP BY EventTemplate ORDER BY COUNT(*) DESC, EventTemplate LIMIT 1"),
        ("List the 3 most frequent log templates with their line counts.",
         "SELECT EventTemplate, COUNT(*) AS n FROM logs GROUP BY EventTemplate ORDER BY n DESC, EventTemplate LIMIT 3"),
        ("How many log templates occur exactly once?",
         "SELECT COUNT(*) FROM (SELECT EventTemplate FROM logs GROUP BY EventTemplate HAVING COUNT(*) = 1)"),
    ]
    if levels:
        gens.append(("How many log lines are there per level? Return level and count, ordered by level.",
                     "SELECT Level, COUNT(*) FROM logs GROUP BY Level ORDER BY Level"))
        lv = rng.choice(levels)
        gens.append((f"How many distinct log templates occur in lines with level {lv}?",
                     f"SELECT COUNT(DISTINCT EventTemplate) FROM logs WHERE Level = '{lv}'"))
        lv = rng.choice(levels)
        gens.append((f"What fraction of log lines have level {lv}? Round to 3 decimals.",
                     f"SELECT ROUND(AVG(Level = '{lv}'), 3) FROM logs"))
        lv = rng.choice(levels)
        gens.append((f"Among the first 100 lines by LineId, how many have level {lv}?",
                     f"SELECT COUNT(*) FROM (SELECT Level FROM logs ORDER BY LineId LIMIT 100) WHERE Level = '{lv}'"))
    if kws:
        kw = rng.choice(kws)
        gens.append((f"How many log lines do not mention '{kw}'?",
                     f"SELECT COUNT(*) FROM logs WHERE Content NOT LIKE '%{kw}%'"))
        kw = rng.choice(kws)
        gens.append((f"What is the timestamp of the first line (by LineId) that mentions '{kw}'?",
                     f"SELECT Time FROM logs WHERE Content LIKE '%{kw}%' ORDER BY LineId LIMIT 1"))
        k1, k2 = rng.choice(kws), rng.choice(kws)
        if k1 != k2:
            gens.append((f"How many log lines mention either '{k1}' or '{k2}'?",
                         f"SELECT COUNT(*) FROM logs WHERE Content LIKE '%{k1}%' OR Content LIKE '%{k2}%'"))
    if tpls:
        snippet = " ".join(rng.choice(tpls).split()[:4])
        gens.append((f"List the LineIds of the last 3 lines whose template begins '{snippet}'.",
                     f"SELECT LineId FROM logs WHERE EventTemplate LIKE '{snippet}%' ORDER BY LineId DESC LIMIT 3"))
    lid = rng.choice(line_ids)
    gens.append((f"What is the log template of the line with LineId {lid}?",
                 f"SELECT EventTemplate FROM logs WHERE LineId = {lid}"))
    return gens


def generate_instances(
    datasets: list[str] | None = None,
    per_dataset: int = 6,
    seed: int = 13,
    exclude: dict[str, set[int]] | None = None,
    only: dict[str, set[int]] | None = None,
) -> Iterator[NL2QueryInstance]:
    exclude = exclude or {}
    only = only or {}
    datasets = datasets or sorted(
        d.name for d in LOGHUB20.iterdir() if d.is_dir() and (d / f"{d.name}_2k.log_structured_corrected.csv").exists()
    )
    for ds in datasets:
        only_ids = only.get(ds) if only else None
        if only and only_ids is None:
            continue
        conn = build_db(ds, exclude_line_ids=exclude.get(ds), only_line_ids=only_ids)
        rng = random.Random(f"{seed}:{ds}")
        yield from _gen_questions(conn, ds, rng, per_dataset)
        conn.close()
