"""BM25 retrieval over historical incidents (RAG context for diagnosis/summary).

Documents are keyed on the *template* view of a log window (variables masked by the
same masking as `capstone.training.sources.message_shape`), so a new incident matches
past incidents of the same shape regardless of node ids, addresses, or counters.

Build from verified teacher traces (rca + summary tasks of a filtered pool):
    python -m capstone.retrieval.index --pool <all_tasks.jsonl> --out outputs/retrieval/incidents.jsonl
Historical summaries are machine-generated and stay tagged as such in every hit.
"""

from __future__ import annotations

import argparse
import json
import math
import re
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

_TOKEN_RE = re.compile(r"[A-Za-z][A-Za-z_]{2,}")
_MASK_RE = re.compile(r"0x[0-9a-fA-F]+|[0-9a-fA-F]{8,}|\d+")


def tokenize(text: str) -> list[str]:
    return [t.lower() for t in _TOKEN_RE.findall(_MASK_RE.sub(" ", text))]


@dataclass
class Incident:
    doc_id: str
    text: str  # log window (or its template view)
    summary: str | None = None
    fault: str | None = None
    meta: dict[str, Any] = field(default_factory=dict)


class IncidentIndex:
    def __init__(self, k1: float = 1.2, b: float = 0.75) -> None:
        self.k1, self.b = k1, b
        self.docs: list[Incident] = []
        self._tf: list[Counter[str]] = []
        self._df: Counter[str] = Counter()
        self._len: list[int] = []

    def __len__(self) -> int:
        return len(self.docs)

    def add(self, inc: Incident) -> None:
        tf = Counter(tokenize(inc.text))
        self.docs.append(inc)
        self._tf.append(tf)
        self._len.append(sum(tf.values()))
        self._df.update(tf.keys())

    def search(self, query: str, k: int = 3, min_score: float = 0.0) -> list[tuple[Incident, float]]:
        if not self.docs:
            return []
        q = set(tokenize(query))
        n, avg = len(self.docs), (sum(self._len) / len(self._len)) or 1.0
        scored = []
        for i, tf in enumerate(self._tf):
            s = 0.0
            for t in q:
                f = tf.get(t)
                if not f:
                    continue
                idf = math.log(1 + (n - self._df[t] + 0.5) / (self._df[t] + 0.5))
                s += idf * f * (self.k1 + 1) / (f + self.k1 * (1 - self.b + self.b * self._len[i] / avg))
            if s > min_score:
                scored.append((i, s))
        scored.sort(key=lambda x: (-x[1], x[0]))
        return [(self.docs[i], round(s, 3)) for i, s in scored[:k]]

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w") as f:
            for d in self.docs:
                f.write(json.dumps(d.__dict__, ensure_ascii=False) + "\n")

    @classmethod
    def load(cls, path: Path) -> IncidentIndex:
        idx = cls()
        for line in Path(path).read_text().splitlines():
            if line.strip():
                idx.add(Incident(**json.loads(line)))
        return idx


def incidents_from_pool(records: list[dict[str, Any]]) -> list[Incident]:
    """rca and summary traces with a verified answer -> incidents (one per window)."""
    out = []
    for rec in records:
        task, o = rec.get("task"), rec.get("output") or {}
        if task not in ("rca", "summary") or not o:
            continue
        gt = rec.get("gt") or {}
        out.append(Incident(
            doc_id=rec["instance_id"],
            text=rec["input"],
            summary=o.get("summary"),
            fault=gt.get("fault") or o.get("fault"),
            meta={"dataset": rec.get("dataset"), "task": task, "machine_generated": True,
                  "teacher_model": (rec.get("meta") or {}).get("model")},
        ))
    return out


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pool", type=Path, required=True, help="filtered all_tasks.jsonl (never the held-out split)")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args(argv)
    recs = [json.loads(line) for line in args.pool.read_text().splitlines() if line.strip()]
    idx = IncidentIndex()
    for inc in incidents_from_pool(recs):
        idx.add(inc)
    idx.save(args.out)
    print(json.dumps({"incidents": len(idx), "out": str(args.out)}))


if __name__ == "__main__":
    main()
