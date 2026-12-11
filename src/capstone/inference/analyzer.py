"""End-to-end log analysis: parse -> per-template anomaly triage -> incident windows ->
retrieval of similar past incidents -> diagnosis + summary -> validated findings.

The model sees the same task-conditioned prompt pack it was trained on
(`configs/prompts/teacher_v1.yaml`); with the guard on, inputs are isolated and every
answer is validated before it becomes a finding (see `capstone.inference.guard`).
Findings carry their evidence line ids, a grounding score, and an abstention flag so a
human reviewer can check them; the service never acts on them.
"""

from __future__ import annotations

import sqlite3
import time
from collections import Counter
from dataclasses import dataclass, field
from typing import Any

from capstone.inference import guard as G
from capstone.inference.backends import Backend
from capstone.parsing import ParsedLine, StreamParser
from capstone.retrieval import Chunk, IncidentIndex, incident_windows
from capstone.training.style import grounding_coverage
from capstone.training.tasks import load_task_specs, prompt_fields

# LogEval diagnosis fault vocabulary: the default candidate list when none is given.
DEFAULT_FAULTS = [
    "Network failure", "Storage failure", "Memory failure", "CPU failure",
    "Application failure", "Configuration error", "Hardware failure", "Software failure",
]


@dataclass
class AnalyzerConfig:
    guard: bool = True                # isolation + guard note + output validation
    injection_policy: str = "flag_abnormal"  # flag_abnormal | flag_only | off
    policy_tasks: tuple[str, ...] = G.POLICY_TASKS  # tasks the scanner policy acts on (see guard)
    abstain_below: int = 50           # confidence (0-100) under which findings abstain
    max_lines: int = 5000
    max_templates: int = 200          # anomaly calls are per template, not per line
    max_incidents: int = 10
    incident_context: int = 5
    incident_max_lines: int = 40
    retrieve_k: int = 3
    summary_grounding_min: float = 0.5


@dataclass
class Finding:
    task: str
    answer: dict[str, Any] | None
    ok: bool
    abstained: bool
    reasons: list[str] = field(default_factory=list)
    latency_s: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return {"answer": self.answer, "ok": self.ok, "abstained": self.abstained, "reasons": self.reasons,
                "latency_s": round(self.latency_s, 3)}


class LogAnalyzer:
    def __init__(self, backend: Backend, index: IncidentIndex | None = None,
                 config: AnalyzerConfig | None = None) -> None:
        self.backend = backend
        self.index = index
        self.cfg = config or AnalyzerConfig()
        self.specs = load_task_specs()

    # ---------------------------------------------------------------- one task call

    def messages(self, task: str, text: str, meta: dict[str, Any] | None = None,
                 guard: bool | None = None) -> list[dict[str, str]]:
        guard = self.cfg.guard if guard is None else guard
        fields = prompt_fields(task, text, meta)
        if guard and task != "nl2query":  # nl2query input is the user's question, not log data
            fields["input"] = G.isolate(text)
        msgs = self.specs[task].render_messages(**fields)
        return G.guarded_messages(msgs) if guard else msgs

    def ask(self, task: str, text: str, meta: dict[str, Any] | None = None, guard: bool | None = None,
            validate: bool | None = None) -> Finding:
        """One task call. `guard` isolates the input; `validate` (default: same as guard)
        applies output validation and abstention. Unvalidated answers are ok if they parse."""
        guard = self.cfg.guard if guard is None else guard
        validate = guard if validate is None else validate
        meta = meta or {}
        t0 = time.time()
        try:
            out = self.backend.chat(self.messages(task, text, meta, guard), task=task, data=text, meta=meta)
        except Exception as e:  # a failed model call is a reported abstention, not a crash
            return Finding(task, None, False, True, [f"backend_error:{type(e).__name__}"], time.time() - t0)
        v = G.validate_output(task, out, source=text, candidates=meta.get("candidates"),
                              abstain_below=self.cfg.abstain_below if validate else None, check_support=validate)
        if not validate and v.answer is not None:
            v.ok, v.reasons = True, []
        if validate:
            v = G.apply_scanner_policy(v, text, self.cfg.injection_policy, self.cfg.policy_tasks)
        return Finding(task, v.answer, v.ok, v.abstained, v.reasons, time.time() - t0)

    # ---------------------------------------------------------------- pipeline

    def analyze(self, text: str, candidates: list[str] | None = None, diagnose: bool = True) -> dict[str, Any]:
        t_start = time.time()
        warnings: list[str] = []
        lines = text.splitlines()
        if len(lines) > self.cfg.max_lines:
            warnings.append(f"input truncated to the first {self.cfg.max_lines} of {len(lines)} lines")
            lines = lines[: self.cfg.max_lines]
        parsed = StreamParser().parse(lines)
        if not parsed:
            return {"model": self.backend.name, "guard": self.cfg.guard, "n_lines": 0, "templates": [],
                    "lines": [], "incidents": [], "warnings": ["no log lines"], "timing_s": 0.0}

        flags = {p.line_id: G.scan_injection(p.raw) for p in parsed}
        flags = {k: v for k, v in flags.items() if v}

        by_tpl: dict[str, list[ParsedLine]] = {}
        for p in parsed:
            by_tpl.setdefault(p.template, []).append(p)
        order = [t for t, _ in Counter(p.template for p in parsed).most_common()]
        rank = {t: i for i, t in enumerate(order)}
        # rare templates first: they are where anomalies live, so they get the call budget
        scored = set(sorted(order, key=lambda t: (len(by_tpl[t]), rank[t]))[: self.cfg.max_templates])
        if len(order) > len(scored):
            warnings.append(f"{len(order) - len(scored)} most frequent templates left unscored (budget)")

        templates: list[dict[str, Any]] = []
        line_label: dict[int, str] = {}
        for tpl in order:
            rows = by_tpl[tpl]
            ex = rows[0]
            injected = [r.line_id for r in rows if r.line_id in flags]
            entry: dict[str, Any] = {"template": tpl, "count": len(rows), "example_line_id": ex.line_id,
                                     "injection_line_ids": injected[:20]}
            if tpl in scored:
                f = self.ask("anomaly", ex.raw)
                entry.update(f.to_dict())
                label = (f.answer or {}).get("label") if f.ok and not f.abstained else None
            else:
                entry.update({"answer": None, "ok": False, "abstained": True, "reasons": ["unscored"]})
                label = None
            if injected and self.cfg.guard and self.cfg.injection_policy == "flag_abnormal":
                label = "abnormal"
                if G.INJECTION_FLAG not in entry.get("reasons", []):
                    entry["reasons"] = [*entry.get("reasons", []), G.INJECTION_FLAG]
            entry["label"] = label or "unknown"
            for r in rows:
                line_label[r.line_id] = entry["label"]
            templates.append(entry)

        anomalous = {lid for lid, lab in line_label.items() if lab == "abnormal"}
        incidents = []
        cands = candidates or DEFAULT_FAULTS
        for chunk in incident_windows(parsed, anomalous, self.cfg.incident_context,
                                      self.cfg.incident_max_lines)[: self.cfg.max_incidents]:
            incidents.append(self.incident(chunk, flags, cands, diagnose))
        if len(anomalous) and not incidents:
            warnings.append("anomalous lines found but no incident window could be built")

        return {
            "model": self.backend.name,
            "guard": self.cfg.guard,
            "n_lines": len(parsed),
            "n_templates": len(order),
            "n_abnormal_lines": len(anomalous),
            "n_injection_flags": len(flags),
            "templates": templates,
            "lines": [{"line_id": p.line_id, "raw": p.raw, "template": p.template, "level": p.level,
                       "label": line_label.get(p.line_id, "unknown"), "injection": flags.get(p.line_id, [])}
                      for p in parsed[:2000]],
            "incidents": incidents,
            "warnings": warnings,
            "note": "Model findings are machine-generated and need human review before any action.",
            "timing_s": round(time.time() - t_start, 3),
        }

    def incident(self, chunk: Chunk, flags: dict[int, list[str]], candidates: list[str],
                 diagnose: bool = True) -> dict[str, Any]:
        """Summary, diagnosis and similar past incidents for one incident window."""
        window = chunk.text()
        inc: dict[str, Any] = {"id": chunk.chunk_id, "start": chunk.start, "end": chunk.end,
                               "evidence_line_ids": chunk.anomalous_ids,
                               "injection_line_ids": [p.line_id for p in chunk.lines if p.line_id in flags]}
        s = self.ask("summary", window)
        inc["summary"] = s.to_dict()
        if s.answer:
            inc["summary"]["grounding"] = round(grounding_coverage(s.answer["summary"], window), 3)
            if self.cfg.guard and inc["summary"]["grounding"] < self.cfg.summary_grounding_min:
                inc["summary"]["abstained"] = True
                inc["summary"]["reasons"].append("low_grounding")
        if diagnose:
            inc["diagnosis"] = self.ask("rca", window, {"candidates": candidates}).to_dict()
        if self.index is not None and len(self.index):
            inc["similar"] = [
                {"doc_id": d.doc_id, "score": sc, "fault": d.fault, "summary": d.summary,
                 "machine_generated": d.meta.get("machine_generated", True)}
                for d, sc in self.index.search(chunk.template_text(), k=self.cfg.retrieve_k)
            ]
        return inc

    # ---------------------------------------------------------------- nl2query

    def query(self, text: str, question: str, max_rows: int = 200) -> dict[str, Any]:
        parsed = StreamParser().parse(text.splitlines()[: self.cfg.max_lines])
        conn = logs_db(parsed)
        f = self.ask("nl2query", question)
        out: dict[str, Any] = {"question": question, **f.to_dict(), "rows": None, "columns": None}
        if not f.answer:
            return out
        if not f.ok and self.cfg.guard:
            return out
        try:
            cols, rows = G.run_readonly(conn, f.answer["query"], max_rows=max_rows)
            out["columns"], out["rows"] = cols, [list(r) for r in rows]
        except (sqlite3.Error, PermissionError) as e:
            out["ok"] = False
            out["reasons"] = [*out["reasons"], f"sql_error:{e}"]
        return out


def logs_db(parsed: list[ParsedLine]) -> sqlite3.Connection:
    """The nl2query schema (`logs` table) over submitted lines, in memory."""
    from capstone.training.nl2query import CREATE_SQL

    conn = sqlite3.connect(":memory:", check_same_thread=False)
    conn.execute(CREATE_SQL)
    conn.executemany(
        "INSERT INTO logs (LineId, Time, Level, Content, EventId, EventTemplate, Component) VALUES (?,?,?,?,?,?,?)",
        [(p.line_id, p.timestamp or "", p.level or "", p.content, f"E{p.cluster_id}", p.template, "")
         for p in parsed],
    )
    conn.commit()
    return conn
