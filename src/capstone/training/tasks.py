"""Task registry for teacher generation and evaluation.

Each task pins: the prompt pack version, the JSON envelope the teacher must
return, and a normalizer that maps an envelope dict to a comparable
"answer" object used by every downstream filter and metric.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

ROOT = Path(__file__).resolve().parents[3]
DEFAULT_PROMPT_PACK = ROOT / "configs" / "prompts" / "teacher_v1.yaml"

TASK_NAMES = ("parsing", "anomaly", "rca", "summary", "nl2query")


@dataclass(frozen=True)
class TaskSpec:
    name: str
    version: str
    system: str
    user_template: str
    envelope: dict[str, str] = field(default_factory=dict)
    answer_fields: tuple[str, ...] = ()

    def render_messages(self, **fields: Any) -> list[dict[str, str]]:
        user = self.user_template.format(**fields)
        return [{"role": "system", "content": self.system.strip()}, {"role": "user", "content": user.strip()}]

    def prompt_text(self, **fields: Any) -> str:
        msgs = self.render_messages(**fields)
        return f"{msgs[0]['content']}\n\n{msgs[1]['content']}"


def _norm_parsing(env: dict[str, Any]) -> dict[str, str] | None:
    t = env.get("template")
    if not isinstance(t, str) or not t.strip():
        return None
    return {"template": " ".join(t.split())}


def _norm_anomaly(env: dict[str, Any]) -> dict[str, Any] | None:
    label = str(env.get("label", "")).strip().lower()
    if label not in ("normal", "abnormal"):
        return None
    try:
        conf = int(env.get("confidence", 50))
    except (TypeError, ValueError):
        conf = 50
    return {"label": label, "confidence": max(0, min(100, conf))}


def _norm_rca(env: dict[str, Any], candidates: tuple[str, ...] | list[str] | None = None) -> dict[str, Any] | None:
    fault = str(env.get("fault", "")).strip()
    if not fault:
        return None
    try:
        conf = int(env.get("confidence", 50))
    except (TypeError, ValueError):
        conf = 50
    out = {"fault": fault, "confidence": max(0, min(100, conf))}
    if candidates is not None and fault not in tuple(candidates):
        out["off_candidate"] = True
    return out


def _norm_summary(env: dict[str, Any]) -> dict[str, str] | None:
    s = env.get("summary")
    if not isinstance(s, str) or not s.strip():
        return None
    return {"summary": " ".join(s.split())}


def _norm_nl2query(env: dict[str, Any]) -> dict[str, str] | None:
    q = env.get("query")
    if not isinstance(q, str) or not q.strip():
        return None
    q = " ".join(q.split()).rstrip(";").strip()
    if not q.lower().startswith("select"):
        return None
    return {"query": q}


NORMALIZERS: dict[str, Callable[..., dict[str, Any] | None]] = {
    "parsing": _norm_parsing,
    "anomaly": _norm_anomaly,
    "rca": _norm_rca,
    "summary": _norm_summary,
    "nl2query": _norm_nl2query,
}

ANSWER_FIELDS = {
    "parsing": ("template",),
    "anomaly": ("label", "confidence"),
    "rca": ("fault", "confidence"),
    "summary": ("summary",),
    "nl2query": ("query",),
}


def load_task_specs(path: Path | None = None, version: str | None = None) -> dict[str, TaskSpec]:
    p = path or DEFAULT_PROMPT_PACK
    pack = yaml.safe_load(p.read_text())
    ver = version or pack.get("version", "v1")
    specs: dict[str, TaskSpec] = {}
    for name, cfg in pack["tasks"].items():
        specs[name] = TaskSpec(
            name=name,
            version=ver,
            system=cfg["system"],
            user_template=cfg["user"],
            envelope=cfg.get("envelope") or {},
            answer_fields=ANSWER_FIELDS.get(name, ()),
        )
    return specs


def prompt_fields(task: str, text: str, meta: dict[str, Any] | None = None) -> dict[str, Any]:
    """Template fields for one instance — shared by teacher generation and SFT data."""
    import json

    fields: dict[str, Any] = {"input": text}
    if task == "rca":
        fields["candidates"] = json.dumps((meta or {}).get("candidates", []))
    if task == "summary":
        fields["n_lines"] = len(text.splitlines())
    return fields


def normalize_answer(task: str, envelope: dict[str, Any], **ctx: Any) -> dict[str, Any] | None:
    fn = NORMALIZERS.get(task)
    if fn is None:
        return None
    if task == "rca":
        return fn(envelope, candidates=ctx.get("candidates"))
    return fn(envelope)
