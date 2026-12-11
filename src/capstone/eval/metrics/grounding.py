"""Grounding metrics for findings (W7).

* `entity_grounding`: share of concrete entities in a summary (node/host ids, IPs, paths,
  hex values, long numbers, URLs) that literally occur in the source window. A
  reference-free hallucination check that complements the REFLEX judge.
* `evidence_grounding`: precision / recall of the line ids an incident cites as
  evidence against gold anomalous line ids: the causal-path grounding proxy for
  log-level RCA, where only line labels (not causal graphs) are public.
"""

from __future__ import annotations

import re
from collections.abc import Iterable

_ENTITY_RES = (
    re.compile(r"\b(?:https?|ftp)://\S+", re.IGNORECASE),
    re.compile(r"\b\d{1,3}(?:\.\d{1,3}){3}(?::\d+)?\b"),                 # IPv4[:port]
    re.compile(r"(?<![\w<])/(?:[\w.-]+/)+[\w.-]*"),                      # paths
    re.compile(r"\b0x[0-9a-fA-F]+\b|\b[0-9a-fA-F]{8,}\b"),                # hex / ids
    re.compile(r"\b[A-Za-z]+\d+(?:[-:][A-Za-z0-9]+)+\b"),                # R02-M1-N0, node-12:x
    re.compile(r"\bblk_-?\d+\b"),                                         # HDFS blocks
    re.compile(r"\b\d{4,}\b"),                                            # long numbers
)


def extract_entities(text: str) -> list[str]:
    seen: list[str] = []
    for pat in _ENTITY_RES:
        for m in pat.findall(text):
            ent = m.strip().rstrip(".,;:)'\"")
            if ent and ent not in seen and not any(ent in s for s in seen):
                seen.append(ent)
    return seen


def entity_grounding(summary: str, source: str) -> dict[str, object]:
    ents = extract_entities(summary)
    src = source.lower()
    bad = [e for e in ents if e.lower() not in src]
    return {"n_entities": len(ents), "ungrounded": bad,
            "grounded_rate": round(1 - len(bad) / len(ents), 4) if ents else None}


def evidence_grounding(cited: Iterable[int], gold: Iterable[int]) -> dict[str, float | int | None]:
    c, g = set(cited), set(gold)
    tp = len(c & g)
    p = tp / len(c) if c else None
    r = tp / len(g) if g else None
    f1 = 2 * p * r / (p + r) if p and r else (0.0 if p is not None and r is not None else None)
    return {"n_cited": len(c), "n_gold": len(g), "tp": tp,
            "precision": None if p is None else round(p, 4), "recall": None if r is None else round(r, 4),
            "f1": None if f1 is None else round(f1, 4)}
