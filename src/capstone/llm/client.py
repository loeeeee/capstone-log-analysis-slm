"""OpenAI-compatible chat client for the hosted teacher gateway.

Everything in this repo that talks to a hosted model goes through here so that
retries, timeouts, usage logging, and provenance stay in one place.

Configuration precedence: explicit args > environment > ``configs/llm_gateway.yaml``.

Environment variables:
    CAPSTONE_GATEWAY_BASE_URL  e.g. https://llm.example.internal (LiteLLM proxy)
    CAPSTONE_GATEWAY_API_KEY   gateway shared key
    CAPSTONE_TEACHER_MODEL     default model id for teacher generation
    CAPSTONE_JUDGE_MODEL       default model id for LLM judges (defaults to teacher)
"""

from __future__ import annotations

import hashlib
import json
import os
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import httpx
import yaml

DEFAULT_CONFIG = Path(__file__).resolve().parents[3] / "configs" / "llm_gateway.yaml"


@dataclass
class ChatResult:
    text: str
    model: str
    usage: dict[str, Any] = field(default_factory=dict)
    latency_s: float = 0.0
    finish_reason: str | None = None


class GatewayError(RuntimeError):
    pass


def _load_gateway_config(path: Path | None = None) -> dict[str, Any]:
    p = path or Path(os.environ.get("CAPSTONE_GATEWAY_CONFIG", DEFAULT_CONFIG))
    if p.exists():
        with open(p) as f:
            return yaml.safe_load(f) or {}
    return {}


def default_judge_model(fallback: str | None = None) -> str | None:
    """Judge model id: ``CAPSTONE_JUDGE_MODEL`` > config ``judge_model`` > ``fallback``.

    Kept separate from the teacher so summaries are not scored by the model that
    generated the training data.
    """
    return os.environ.get("CAPSTONE_JUDGE_MODEL") or _load_gateway_config().get("judge_model") or fallback


class ChatClient:
    """Minimal OpenAI-compatible ``/v1/chat/completions`` client."""

    def __init__(
        self,
        base_url: str | None = None,
        api_key: str | None = None,
        model: str | None = None,
        timeout: float = 120.0,
        max_retries: int = 5,
        usage_log: Path | str | None = None,
    ) -> None:
        cfg = _load_gateway_config()
        self.base_url = (base_url or os.environ.get("CAPSTONE_GATEWAY_BASE_URL") or cfg.get("base_url") or "").rstrip("/")
        self.api_key = api_key or os.environ.get("CAPSTONE_GATEWAY_API_KEY") or cfg.get("api_key") or ""
        self.model = model or os.environ.get("CAPSTONE_TEACHER_MODEL") or cfg.get("default_model") or ""
        self.timeout = timeout
        self.max_retries = max_retries
        self.usage_log = Path(usage_log) if usage_log else None
        self.total_calls = 0
        self.total_tokens = 0

    def chat(
        self,
        messages: list[dict[str, str]],
        *,
        model: str | None = None,
        temperature: float = 0.0,
        max_tokens: int = 1024,
        json_mode: bool = False,
    ) -> ChatResult:
        if not self.base_url:
            raise GatewayError(
                "No gateway base URL configured. Set CAPSTONE_GATEWAY_BASE_URL or configs/llm_gateway.yaml"
            )
        if not self.api_key:
            raise GatewayError(
                "No gateway API key configured. Set CAPSTONE_GATEWAY_API_KEY in the environment."
            )
        model = model or self.model
        if not model:
            raise GatewayError("No model configured. Set CAPSTONE_TEACHER_MODEL or pass --model.")
        payload: dict[str, Any] = {
            "model": model,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
        }
        if json_mode:
            payload["response_format"] = {"type": "json_object"}
        url = f"{self.base_url}/v1/chat/completions"
        headers = {"Authorization": f"Bearer {self.api_key}", "Content-Type": "application/json"}

        last_err: Exception | None = None
        for attempt in range(self.max_retries + 1):
            t0 = time.time()
            try:
                resp = httpx.post(url, headers=headers, json=payload, timeout=self.timeout)
            except httpx.HTTPError as e:  # network-level
                last_err = e
                self._sleep(attempt)
                continue
            latency = time.time() - t0
            if resp.status_code == 200:
                data = resp.json()
                choice = (data.get("choices") or [{}])[0]
                text = (choice.get("message") or {}).get("content") or ""
                result = ChatResult(
                    text=text,
                    model=data.get("model", model),
                    usage=data.get("usage") or {},
                    latency_s=latency,
                    finish_reason=choice.get("finish_reason"),
                )
                self.total_calls += 1
                self.total_tokens += int(result.usage.get("total_tokens") or 0)
                self._log_usage(payload, result)
                return result
            if resp.status_code in (429, 500, 502, 503, 504):
                last_err = GatewayError(f"HTTP {resp.status_code}: {resp.text[:200]}")
                self._sleep(attempt)
                continue
            self._log_usage(payload, None, error=f"HTTP {resp.status_code}: {resp.text[:200]}")
            raise GatewayError(f"HTTP {resp.status_code}: {resp.text[:500]}")
        raise GatewayError(f"Gateway unavailable after {self.max_retries + 1} attempts: {last_err}")

    def _sleep(self, attempt: int) -> None:
        time.sleep(min(2**attempt, 30))

    def _log_usage(self, payload: dict[str, Any], result: ChatResult | None, error: str | None = None) -> None:
        if not self.usage_log:
            return
        self.usage_log.parent.mkdir(parents=True, exist_ok=True)
        rec = {
            "ts": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "model": payload.get("model"),
            "temperature": payload.get("temperature"),
            "max_tokens": payload.get("max_tokens"),
            "prompt_chars": sum(len(m.get("content") or "") for m in payload.get("messages", [])),
            "usage": result.usage if result else {},
            "latency_s": round(result.latency_s, 3) if result else None,
            "error": error,
        }
        with open(self.usage_log, "a") as f:
            f.write(json.dumps(rec) + "\n")


class MockChatClient(ChatClient):
    """Deterministic offline backend used by tests and dry-runs.

    The mock never talks to a network. The generator injects a prepared reply via
    ``pending`` so task-level noise models (wrong labels, malformed JSON, verbose
    style) can be simulated reproducibly.
    """

    def __init__(self, **kwargs: Any) -> None:
        kwargs.setdefault("base_url", "mock://local")
        kwargs.setdefault("model", "mock-teacher")
        super().__init__(**kwargs)
        self.pending: str = ""
        self.calls: list[list[dict[str, str]]] = []

    def chat(self, messages: list[dict[str, str]], **kwargs: Any) -> ChatResult:
        self.calls.append(messages)
        self.total_calls += 1
        return ChatResult(text=self.pending, model="mock-teacher", usage={"total_tokens": 0}, latency_s=0.0)


def parse_json_object(text: str) -> dict[str, Any] | None:
    """Extract the first balanced JSON object from free text; None on failure."""
    if not text:
        return None
    text = text.strip()
    if text.startswith("```"):
        text = text.strip("`")
        if text.startswith("json"):
            text = text[4:]
    try:
        obj = json.loads(text)
        return obj if isinstance(obj, dict) else None
    except json.JSONDecodeError:
        pass
    start = text.find("{")
    if start == -1:
        return None
    depth = 0
    in_str = False
    esc = False
    for i in range(start, len(text)):
        c = text[i]
        if in_str:
            if esc:
                esc = False
            elif c == "\\":
                esc = True
            elif c == '"':
                in_str = False
            continue
        if c == '"':
            in_str = True
        elif c == "{":
            depth += 1
        elif c == "}":
            depth -= 1
            if depth == 0:
                try:
                    obj = json.loads(text[start : i + 1])
                    return obj if isinstance(obj, dict) else None
                except json.JSONDecodeError:
                    return None
    return None


def stable_seed(*parts: Any) -> int:
    h = hashlib.sha256("::".join(str(p) for p in parts).encode()).hexdigest()
    return int(h[:12], 16)
