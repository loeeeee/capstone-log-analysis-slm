"""FastAPI analysis service + review dashboard.

    python -m capstone.api --backend openai --base-url http://127.0.0.1:8080 --model student-q4
    python -m capstone.api --backend heuristic            # offline demo, no model

Endpoints (JSON):
    GET  /health                 backend name, guard settings
    POST /analyze                {logs, candidates?, diagnose?} -> templates, incidents, findings
    POST /query                  {logs, question} -> validated read-only SQL + rows
    POST /task/{task}            {input, candidates?} -> one validated task answer
    POST /stream/lines           {lines | text} -> line ids (live ingestion; needs --stream or --tail)
    POST /stream/flush           close the open window now
    GET  /stream/status          ingest/processing counters, backlog, lag
    GET  /stream/windows         processed windows after ?after=<window> (labels, incidents, timing)
    GET  /                       review dashboard (static, same origin)

The service is read-only and advisory: it never executes anything derived from log
text, SQL runs under a read-only authorizer on an in-memory copy of the submitted
lines, and every finding is labelled machine-generated for human review.
"""

from __future__ import annotations

from importlib import resources
from typing import Any

from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, Field

from capstone.inference import LogAnalyzer
from capstone.inference.stream import StreamAnalyzer
from capstone.training.tasks import TASK_NAMES

MAX_CHARS = 2_000_000


class AnalyzeRequest(BaseModel):
    logs: str = Field(..., max_length=MAX_CHARS)
    candidates: list[str] | None = None
    diagnose: bool = True


class QueryRequest(BaseModel):
    logs: str = Field(..., max_length=MAX_CHARS)
    question: str = Field(..., min_length=3, max_length=500)


class StreamLinesRequest(BaseModel):
    lines: list[str] | None = Field(None, max_length=50_000)
    text: str | None = Field(None, max_length=MAX_CHARS)


class TaskRequest(BaseModel):
    input: str = Field(..., max_length=200_000)
    candidates: list[str] | None = None


def create_app(analyzer: LogAnalyzer, stream: StreamAnalyzer | None = None) -> FastAPI:
    app = FastAPI(title="capstone log analysis", version="0.1.0",
                  description="Local SLM log analysis: advisory findings for human review.")
    app.state.analyzer = analyzer
    app.state.stream = stream

    @app.get("/health")
    def health() -> dict[str, Any]:
        cfg = analyzer.cfg
        return {"status": "ok", "model": analyzer.backend.name, "guard": cfg.guard,
                "injection_policy": cfg.injection_policy, "policy_tasks": list(cfg.policy_tasks),
                "abstain_below": cfg.abstain_below,
                "retrieval_incidents": len(analyzer.index) if analyzer.index is not None else 0}

    @app.post("/analyze")
    def analyze(req: AnalyzeRequest) -> dict[str, Any]:
        if not req.logs.strip():
            raise HTTPException(422, "logs is empty")
        return analyzer.analyze(req.logs, candidates=req.candidates, diagnose=req.diagnose)

    @app.post("/query")
    def query(req: QueryRequest) -> dict[str, Any]:
        if not req.logs.strip():
            raise HTTPException(422, "logs is empty")
        return analyzer.query(req.logs, req.question)

    @app.post("/task/{task}")
    def task(task: str, req: TaskRequest) -> dict[str, Any]:
        if task not in TASK_NAMES:
            raise HTTPException(404, f"unknown task {task!r}; one of {list(TASK_NAMES)}")
        meta = {"candidates": req.candidates} if task == "rca" else {}
        if task == "rca" and not req.candidates:
            raise HTTPException(422, "rca needs candidates")
        return {"task": task, **analyzer.ask(task, req.input, meta).to_dict()}

    def _stream() -> StreamAnalyzer:
        if stream is None:
            raise HTTPException(404, "live ingestion is off; start the service with --stream or --tail")
        return stream

    @app.post("/stream/lines")
    def stream_lines(req: StreamLinesRequest) -> dict[str, Any]:
        s = _stream()
        if req.lines is None and req.text is None:
            raise HTTPException(422, "give lines or text")
        ids = s.ingest(req.lines if req.lines is not None else req.text or "")
        return {"accepted": len(ids), "first_line_id": ids[0] if ids else None,
                "last_line_id": ids[-1] if ids else None}

    @app.post("/stream/flush")
    def stream_flush() -> dict[str, Any]:
        s = _stream()
        s.flush()
        return s.status()

    @app.get("/stream/status")
    def stream_status() -> dict[str, Any]:
        return _stream().status()

    @app.get("/stream/windows")
    def stream_windows(after: int = -1, limit: int = 50, line_labels: bool = False) -> dict[str, Any]:
        s = _stream()
        out = [r for r in list(s.results) if r.get("window", -1) > after][: max(1, min(limit, 500))]
        if not line_labels:
            out = [{k: v for k, v in r.items() if k != "line_labels"} for r in out]
        return {"windows": out}

    @app.get("/", response_class=HTMLResponse)
    def dashboard() -> str:
        return resources.files("capstone.dashboard").joinpath("static/index.html").read_text()

    return app
