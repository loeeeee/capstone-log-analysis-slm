"""Streaming Drain3 adapter: raw log text -> structured lines (template + parameters).

This is the deployment-side parser of the toolchain (adopted, not rebuilt): the
same Drain configuration the teacher filter uses for parser agreement
(`capstone.training.filters.build_parser_agreement_context`). A light header split
pulls the timestamp/level prefix off each line so Drain sees the message content.
"""

from __future__ import annotations

import re
from collections import Counter
from dataclasses import asdict, dataclass, field
from typing import Any

# Level token, optionally followed by ':' — everything after it is the message content.
_LEVEL_RE = re.compile(
    r"\b(TRACE|DEBUG|INFO|NOTICE|WARN|WARNING|ERROR|ERR|SEVERE|CRITICAL|FATAL|FAILURE)\b:?\s*",
)
_TS_RE = re.compile(
    r"^\s*(\d{4}[-/.]\d{2}[-/.]\d{2}[ T]\d{2}:\d{2}:\d{2}(?:[.,]\d+)?|"
    r"[A-Z][a-z]{2}\s+\d{1,2}\s+\d{2}:\d{2}:\d{2}|\d{2}:\d{2}:\d{2}(?:[.,]\d+)?|\d{9,13}(?:\.\d+)?)"
)
_CTRL_RE = re.compile(r"[\x00-\x08\x0b-\x1f\x7f]|\x1b\[[0-9;]*[A-Za-z]")


@dataclass
class ParsedLine:
    line_id: int  # 1-based position in the submitted text
    raw: str
    content: str
    template: str
    cluster_id: int
    params: list[str] = field(default_factory=list)
    timestamp: str | None = None
    level: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def clean_line(line: str) -> str:
    """Strip ANSI escapes and control characters (log text is untrusted input)."""
    return _CTRL_RE.sub("", line).rstrip()


def split_header(line: str) -> tuple[str | None, str | None, str]:
    """(timestamp, level, content). Falls back to the whole line as content."""
    ts = None
    m = _TS_RE.match(line)
    if m:
        ts = m.group(1)
    lv = _LEVEL_RE.search(line[:160])
    if lv:
        content = line[lv.end():].strip()
        return ts, lv.group(1).upper(), content or line.strip()
    return ts, None, line.strip()


def template_params(template: str, content: str) -> list[str]:
    """Token-aligned parameter extraction (exact when token counts match)."""
    t_toks, c_toks = template.split(), content.split()
    if len(t_toks) != len(c_toks):
        return []
    return [c for t, c in zip(t_toks, c_toks, strict=True) if "<*>" in t and t != c]


class StreamParser:
    """Online Drain parser; templates refine as more lines arrive, so `parse` does two
    passes (learn, then match) and every line gets its cluster's final template."""

    def __init__(self, sim_th: float = 0.4999, depth: int = 4, max_clusters: int = 5000) -> None:
        from drain3.drain import Drain

        self.drain = Drain(sim_th=sim_th, depth=depth, max_clusters=max_clusters)

    def parse(self, text: str | list[str]) -> list[ParsedLine]:
        lines = text.splitlines() if isinstance(text, str) else list(text)
        rows: list[tuple[int, str, str | None, str | None, str]] = []
        for i, raw in enumerate(lines, start=1):
            raw = clean_line(raw)
            if not raw.strip():
                continue
            ts, level, content = split_header(raw)
            rows.append((i, raw, ts, level, content))
        ids = []
        for *_, content in rows:
            cluster, _ = self.drain.add_log_message(content)
            ids.append(cluster.cluster_id)
        clusters = {c.cluster_id: " ".join(c.get_template().split()) for c in self.drain.clusters}
        out = []
        for (i, raw, ts, level, content), cid in zip(rows, ids, strict=True):
            tpl = clusters.get(cid, content)
            out.append(ParsedLine(i, raw, content, tpl, cid, template_params(tpl, content), ts, level))
        return out


def template_counts(parsed: list[ParsedLine]) -> Counter[str]:
    return Counter(p.template for p in parsed)
