"""Eval-set loaders.

Two sources:
  * LogEval EN zero/few-shot sets (the protocol used by the LogEval leaderboard)
    — eval-only, never part of the teacher pool.
  * Loghub-2.0 held-out lines (frozen in data/splits/) for parsing, and a
    held-out-only nl2query micro-bench with executable ground truth.
"""

from __future__ import annotations

import json
import random
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pandas as pd

from capstone.splits import LOGHUB20, SPLITS_DIR
from capstone.training import nl2query

ROOT = Path(__file__).resolve().parents[3]
LOGEVAL = ROOT / "data" / "raw" / "logeval" / "dataset"

TASK_FILES = {
    "parsing": "log_parsing/evaluation_set_{lang}_log_parsing_{shot}.json",
    "anomaly": "log_anormaly/evaluation_set_{lang}_abnormal_detect_{shot}.json",
    "diagnosis": "log_diagnosis/fault_diagnosis_{shot}_evaluation_set_{lang}.json",
    "summary": "log_summary/log_summary_{shot}_evaluation_set_{lang}.json",
}

_CAND_RE = re.compile(r"\{([^{}]+)\}")


@dataclass
class EvalItem:
    id: str
    task: str
    instruction: str
    input: str
    gold: str
    meta: dict[str, Any] = field(default_factory=dict)


def logeval_items(task: str, lang: str = "english", shot: str = "zero_shot") -> list[EvalItem]:
    if task not in TASK_FILES:
        raise ValueError(f"Unknown LogEval task: {task}")
    path = LOGEVAL / TASK_FILES[task].format(lang=lang, shot=shot)
    data = json.loads(path.read_text())
    items: list[EvalItem] = []
    for rec in data:
        meta: dict[str, Any] = {"source": "logeval", "shot": shot, "lang": lang}
        if task == "diagnosis":
            m = _CAND_RE.search(rec.get("instruction") or "")
            if m:
                meta["candidates"] = [c.strip() for c in m.group(1).split(",") if c.strip()]
        items.append(
            EvalItem(
                id=f"{task}:{rec['id']}",
                task=task,
                instruction=rec.get("instruction") or "",
                input=rec.get("input") or "",
                gold=rec.get("output") or "",
                meta=meta,
            )
        )
    return items


def loghub20_heldout_parsing() -> list[EvalItem]:
    split = SPLITS_DIR / "held_out_test.jsonl"
    if not split.exists():
        return []
    items: list[EvalItem] = []
    by_ds: dict[str, list[int]] = {}
    for line in split.read_text().splitlines():
        rec = json.loads(line)
        by_ds.setdefault(rec["dataset"], []).append(int(rec["line_id"]))
    for ds, ids in sorted(by_ds.items()):
        csv = LOGHUB20 / ds / f"{ds}_2k.log_structured_corrected.csv"
        df = pd.read_csv(csv).set_index("LineId")
        for lid in sorted(ids):
            if lid not in df.index:
                continue
            row = df.loc[lid]
            items.append(
                EvalItem(
                    id=f"loghub20:{ds}:{lid}",
                    task="parsing",
                    instruction="Parse the log line into a template, replacing variable parts with <*>.",
                    input=str(row["Content"]),
                    gold=" ".join(str(row["EventTemplate"]).split()),
                    meta={"source": "loghub-2.0", "dataset": ds, "line_id": lid},
                )
            )
    return items


def loghub20_heldout_nl2query(seed: int = 999, per_dataset: int = 4) -> list[EvalItem]:
    """Questions generated over held-out-only sqlite DBs (executable gold)."""
    split = SPLITS_DIR / "held_out_test.jsonl"
    held: dict[str, set[int]] = {}
    if split.exists():
        for line in split.read_text().splitlines():
            rec = json.loads(line)
            held.setdefault(rec["dataset"], set()).add(int(rec["line_id"]))
    items: list[EvalItem] = []
    for inst in nl2query.generate_instances(
        datasets=sorted(held), per_dataset=per_dataset, seed=seed, only=held
    ):
        items.append(
            EvalItem(
                id=inst.instance_id,
                task="nl2query",
                instruction="Translate the question into SQL over the logs table.",
                input=inst.question,
                gold=inst.sql,
                meta={"source": "loghub-2.0-heldout", "dataset": inst.dataset, "answer": inst.answer},
            )
        )
    return items


def sample_items(items: list[EvalItem], limit: int | None, seed: int) -> list[EvalItem]:
    if limit is None or limit >= len(items):
        return items
    rng = random.Random(seed)
    idx = list(range(len(items)))
    rng.shuffle(idx)
    idx = sorted(idx[:limit])
    return [items[i] for i in idx]


def load_eval_set(name: str, **kwargs: Any) -> list[EvalItem]:
    if name in TASK_FILES:
        return logeval_items(name, **kwargs)
    if name == "loghub20_parsing":
        return loghub20_heldout_parsing()
    if name == "nl2query":
        return loghub20_heldout_nl2query(**{k: v for k, v in kwargs.items() if k in ("seed", "per_dataset")})
    raise ValueError(f"Unknown eval set: {name}")
