"""Chunking parsed logs into windows and incidents."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field

from capstone.parsing import ParsedLine


@dataclass
class Chunk:
    chunk_id: str
    lines: list[ParsedLine]
    anomalous_ids: list[int] = field(default_factory=list)

    @property
    def start(self) -> int:
        return self.lines[0].line_id

    @property
    def end(self) -> int:
        return self.lines[-1].line_id

    def text(self, max_lines: int | None = None) -> str:
        rows = self.lines if max_lines is None else self.lines[:max_lines]
        return "\n".join(p.raw for p in rows)

    def template_text(self) -> str:
        """Template-level view (variables masked) — the retrieval key."""
        return "\n".join(t for t, _ in Counter(p.template for p in self.lines).most_common())


def fixed_windows(parsed: list[ParsedLine], size: int = 50, stride: int | None = None) -> list[Chunk]:
    stride = stride or size
    out = []
    for start in range(0, max(1, len(parsed)), stride):
        rows = parsed[start:start + size]
        if rows:
            out.append(Chunk(f"w{start // stride}", rows))
        if start + size >= len(parsed):
            break
    return out


def _trim_to_evidence(rows: list[ParsedLine], anomalous: set[int], max_lines: int) -> list[ParsedLine]:
    """Keep every anomalous line, then the context lines closest to one, in log order."""
    hits = [i for i, p in enumerate(rows) if p.line_id in anomalous]
    dist = {i: min(abs(i - h) for h in hits) for i in range(len(rows))}
    keep = sorted(range(len(rows)), key=lambda i: (dist[i], i))[:max(max_lines, len(hits))]
    return [rows[i] for i in sorted(keep)]


def incident_windows(
    parsed: list[ParsedLine],
    anomalous: set[int],
    context: int = 5,
    max_lines: int = 40,
) -> list[Chunk]:
    """Group anomalous lines (by line_id) into incidents: each anomalous line pulls in
    `context` neighbours on each side, overlapping spans merge, and long spans are cut
    at `max_lines` (anomalous lines kept first, so evidence is never cut)."""
    if not anomalous:
        return []
    pos = {p.line_id: i for i, p in enumerate(parsed)}
    spans: list[list[int]] = []
    for lid in sorted(anomalous):
        if lid not in pos:
            continue
        lo, hi = max(0, pos[lid] - context), min(len(parsed) - 1, pos[lid] + context)
        if spans and lo <= spans[-1][1] + 1:
            spans[-1][1] = max(spans[-1][1], hi)
        else:
            spans.append([lo, hi])
    out = []
    for k, (lo, hi) in enumerate(spans):
        rows = parsed[lo:hi + 1]
        if len(rows) > max_lines:
            rows = _trim_to_evidence(rows, anomalous, max_lines)
        out.append(Chunk(f"incident-{k}", rows, sorted(p.line_id for p in rows if p.line_id in anomalous)))
    return out
