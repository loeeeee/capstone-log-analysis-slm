"""Live log ingestion: incremental Drain + windowed triage over an unbounded line stream.

`LogAnalyzer.analyze` takes a finished batch. A live syslog never finishes, so this keeps the
parser state across calls and works in tumbling windows:

* **ingest** (caller's thread, cheap): each line is cleaned, header-split and fed to one
  persistent Drain; it gets a monotonic line id and joins the open window. A window closes when
  it holds `window_lines` lines or its first line is `window_seconds` old (checked on ingest and
  by `tick`, which a timer thread calls). Closed windows go to a bounded queue; when the queue is
  full the window is **dropped** and counted, so falling behind is visible, never silent.
* **process** (one worker thread, slow: model calls): templates are triaged once per Drain
  cluster (the label is cached by cluster id, as `/analyze` triages each distinct template
  once), new clusters first-seen first, at most `max_new_templates` per window; the rest wait for
  later windows and their lines are `unknown` meanwhile. Scanner-flagged lines are abnormal
  (the injection policy). Anomalous lines then become incident windows (with `incident_context`
  lines of history from before the window) that get the same summary + diagnosis as `/analyze`.

Each processed window reports its latency: `queue_wait_s` (closed -> picked up), `process_s`,
and `lag_s` (first line arrived -> result ready: the worst time-to-alert of the window).
"""

from __future__ import annotations

import os
import queue
import threading
import time
from collections import Counter, deque
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from capstone.inference import guard as G
from capstone.inference.analyzer import DEFAULT_FAULTS, LogAnalyzer
from capstone.parsing.drain import ParsedLine, clean_line, split_header, template_params
from capstone.retrieval import incident_windows


@dataclass
class StreamConfig:
    window_lines: int = 200
    window_seconds: float = 30.0
    max_pending_windows: int = 20
    max_new_templates: int = 50     # anomaly calls per window; the rest carry over
    max_incidents: int = 3          # summary + diagnosis calls per window
    buffer_lines: int = 5000        # recent lines kept for context and GET /stream/lines
    keep_results: int = 500
    diagnose: bool = True
    candidates: tuple[str, ...] = tuple(DEFAULT_FAULTS)


@dataclass
class _Line:
    parsed: ParsedLine
    arrived: float


class StreamAnalyzer:
    def __init__(self, analyzer: LogAnalyzer, config: StreamConfig | None = None,
                 clock: Callable[[], float] = time.monotonic) -> None:
        from drain3.drain import Drain

        self.an = analyzer
        self.cfg = config or StreamConfig()
        self.clock = clock
        self.drain = Drain(sim_th=0.4999, depth=4, max_clusters=5000)  # same settings as StreamParser
        self._lock = threading.Lock()          # parser state + open window
        self._next_id = 1
        self._open: list[_Line] = []
        self._open_since: float | None = None
        self._window_seq = 0
        self.buffer: deque[_Line] = deque(maxlen=self.cfg.buffer_lines)
        self.queue: queue.Queue[dict[str, Any]] = queue.Queue(maxsize=self.cfg.max_pending_windows)
        # worker-owned state
        self.labels: dict[int, dict[str, Any]] = {}     # cluster id -> triage result
        self.pending: dict[int, ParsedLine] = {}        # untriaged cluster id -> example line (insertion order)
        self.results: deque[dict[str, Any]] = deque(maxlen=self.cfg.keep_results)
        self.stats: Counter[str] = Counter()
        self._threads: list[threading.Thread] = []
        self._stop = threading.Event()
        self._idle = threading.Condition()

    # ---------------------------------------------------------------- ingest

    def ingest(self, lines: list[str] | str, now: float | None = None) -> list[int]:
        """Parse and buffer lines; returns their ids (blank lines are skipped)."""
        now = self.clock() if now is None else now
        lines = lines.splitlines() if isinstance(lines, str) else lines
        ids: list[int] = []
        with self._lock:
            for raw in lines:
                raw = clean_line(raw)
                if not raw.strip():
                    continue
                ts, level, content = split_header(raw)
                cluster, _ = self.drain.add_log_message(content)
                tpl = " ".join(cluster.get_template().split())
                p = ParsedLine(self._next_id, raw, content, tpl, cluster.cluster_id, [], ts, level)
                self._next_id += 1
                item = _Line(p, now)
                self._open.append(item)
                self.buffer.append(item)
                ids.append(p.line_id)
                self.stats["lines_in"] += 1
                if self._open_since is None:
                    self._open_since = now
                if len(self._open) >= self.cfg.window_lines:
                    self._close(now)
            self._maybe_close_by_age(now)
        return ids

    def tick(self, now: float | None = None) -> None:
        with self._lock:
            self._maybe_close_by_age(self.clock() if now is None else now)

    def flush(self, now: float | None = None) -> None:
        """Close the open window now (end of a replay, or an operator asking for results)."""
        with self._lock:
            if self._open:
                self._close(self.clock() if now is None else now)

    def _maybe_close_by_age(self, now: float) -> None:
        if self._open and self._open_since is not None and now - self._open_since >= self.cfg.window_seconds:
            self._close(now)

    def _close(self, now: float) -> None:
        win = {"window": self._window_seq, "lines": self._open, "closed": now}
        self._window_seq += 1
        self._open, self._open_since = [], None
        try:
            self.queue.put_nowait(win)
            self.stats["windows_closed"] += 1
        except queue.Full:
            self.stats["windows_dropped"] += 1
            self.stats["lines_dropped"] += len(win["lines"])

    # ---------------------------------------------------------------- process

    def _current_template(self, cid: int, fallback: str) -> str:
        with self._lock:
            c = self.drain.id_to_cluster.get(cid)
            return " ".join(c.get_template().split()) if c is not None else fallback

    def process(self, win: dict[str, Any], now: float | None = None) -> dict[str, Any]:
        t0 = self.clock() if now is None else now
        items: list[_Line] = win["lines"]
        parsed = []
        for it in items:
            p = it.parsed
            tpl = self._current_template(p.cluster_id, p.template)  # Drain may have generalised it since
            parsed.append(ParsedLine(p.line_id, p.raw, p.content, tpl, p.cluster_id,
                                     template_params(tpl, p.content), p.timestamp, p.level))
        for p in parsed:
            if p.cluster_id not in self.labels and p.cluster_id not in self.pending:
                self.pending[p.cluster_id] = p
        calls = 0
        for cid in list(self.pending)[: self.cfg.max_new_templates]:
            ex = self.pending.pop(cid)
            f = self.an.ask("anomaly", ex.raw)
            label = (f.answer or {}).get("label") if f.ok and not f.abstained else None
            self.labels[cid] = {"label": label or "unknown", "example_line_id": ex.line_id, "reasons": f.reasons,
                                "latency_s": round(f.latency_s, 3)}
            calls += 1
        self.stats["anomaly_calls"] += calls

        flags = {p.line_id: G.scan_injection(p.raw) for p in parsed}
        flags = {k: v for k, v in flags.items() if v}
        line_label: dict[int, str] = {}
        for p in parsed:
            lab = (self.labels.get(p.cluster_id) or {}).get("label", "unknown")
            if p.line_id in flags and self.an.cfg.guard and self.an.cfg.injection_policy == "flag_abnormal":
                lab = "abnormal"
            line_label[p.line_id] = lab
        anomalous = {lid for lid, lab in line_label.items() if lab == "abnormal"}

        incidents = []
        if anomalous:
            first = parsed[0].line_id
            history = [it.parsed for it in list(self.buffer) if it.parsed.line_id < first]
            ctx = history[-self.an.cfg.incident_context:] if self.an.cfg.incident_context else []
            chunks = incident_windows(ctx + parsed, anomalous, self.an.cfg.incident_context,
                                      self.an.cfg.incident_max_lines)
            for k, chunk in enumerate(chunks[: self.cfg.max_incidents]):
                chunk.chunk_id = f"w{win['window']}-incident-{k}"
                incidents.append(self.an.incident(chunk, flags, list(self.cfg.candidates), self.cfg.diagnose))
            if len(chunks) > self.cfg.max_incidents:
                self.stats["incidents_skipped"] += len(chunks) - self.cfg.max_incidents
        self.stats["incident_calls"] += len(incidents) * (2 if self.cfg.diagnose else 1)

        done = self.clock() if now is None else now
        counts = Counter(line_label.values())
        res = {
            "window": win["window"], "first_line_id": parsed[0].line_id, "last_line_id": parsed[-1].line_id,
            "n_lines": len(parsed), "labels": dict(counts), "abnormal_line_ids": sorted(anomalous),
            "injection_line_ids": sorted(flags), "new_templates_triaged": calls,
            "templates_pending": len(self.pending), "incidents": incidents,
            "timing": {"queue_wait_s": round(t0 - win["closed"], 3), "process_s": round(done - t0, 3),
                       "lag_s": round(done - min(it.arrived for it in items), 3),
                       "closed_after_s": round(win["closed"] - min(it.arrived for it in items), 3)},
            "line_labels": {str(k): v for k, v in line_label.items()},
        }
        self.results.append(res)
        self.stats["windows_processed"] += 1
        self.stats["lines_processed"] += len(parsed)
        return res

    def drain_queue(self) -> list[dict[str, Any]]:
        """Process every queued window in this thread (tests and synchronous replays)."""
        out = []
        while True:
            try:
                win = self.queue.get_nowait()
            except queue.Empty:
                return out
            out.append(self.process(win))
            self.queue.task_done()

    # ---------------------------------------------------------------- threads

    def start(self, tick_s: float = 1.0) -> None:
        def work() -> None:
            while not self._stop.is_set():
                try:
                    win = self.queue.get(timeout=0.2)
                except queue.Empty:
                    continue
                try:
                    self.process(win)
                except Exception as e:  # a failing window must not kill the stream
                    self.stats["window_errors"] += 1
                    self.results.append({"window": win["window"], "error": f"{type(e).__name__}: {e}"})
                finally:
                    self.queue.task_done()

        def ticker() -> None:
            while not self._stop.wait(tick_s):
                self.tick()

        self._threads = [threading.Thread(target=work, daemon=True, name="stream-worker"),
                         threading.Thread(target=ticker, daemon=True, name="stream-ticker")]
        for t in self._threads:
            t.start()

    def stop(self, wait: bool = True) -> None:
        if wait:
            self.queue.join()
        self._stop.set()
        for t in self._threads:
            t.join(timeout=5)

    def status(self) -> dict[str, Any]:
        lags = [r["timing"]["lag_s"] for r in self.results if "timing" in r]
        return {"lines_in": self.stats["lines_in"], "lines_processed": self.stats["lines_processed"],
                "lines_dropped": self.stats["lines_dropped"], "windows_closed": self.stats["windows_closed"],
                "windows_processed": self.stats["windows_processed"],
                "windows_dropped": self.stats["windows_dropped"], "windows_pending": self.queue.qsize(),
                "open_window_lines": len(self._open), "templates_known": len(self.labels),
                "templates_pending": len(self.pending), "anomaly_calls": self.stats["anomaly_calls"],
                "incident_calls": self.stats["incident_calls"], "window_errors": self.stats["window_errors"],
                "last_lag_s": lags[-1] if lags else None, "max_lag_s": max(lags) if lags else None,
                "config": {"window_lines": self.cfg.window_lines, "window_seconds": self.cfg.window_seconds,
                           "max_pending_windows": self.cfg.max_pending_windows}}


# -------------------------------------------------------------------- file tail

def follow(path: Path, sink: Callable[[list[str]], Any], stop: threading.Event, poll_s: float = 0.2,
           from_start: bool = False, chunk: int = 1 << 16) -> None:
    """`tail -F`: feed complete lines appended to `path` to `sink`, surviving rotation and
    truncation. A line the writer has not finished (no newline yet) waits for the next read."""
    fh = None
    inode = None
    pos = 0
    rest = b""
    while not stop.is_set():
        if fh is None:
            try:
                fh = open(path, "rb")
            except FileNotFoundError:
                stop.wait(poll_s)
                continue
            inode = os.fstat(fh.fileno()).st_ino
            pos = 0 if from_start else fh.seek(0, os.SEEK_END)
            from_start = True  # a file rotated in later is read from its start
            rest = b""
        fh.seek(pos)
        data = fh.read(chunk)
        if data:
            pos += len(data)
            *done, rest = (rest + data).split(b"\n")
            if done:
                sink([ln.decode("utf-8", errors="replace").rstrip("\r") for ln in done])
            continue
        try:
            st = os.stat(path)
            rotated = st.st_ino != inode or st.st_size < pos
        except FileNotFoundError:
            rotated = False  # removed but not yet replaced: keep the open handle
        if rotated:
            fh.close()
            fh = None
            continue
        stop.wait(poll_s)
    if fh is not None:
        fh.close()
