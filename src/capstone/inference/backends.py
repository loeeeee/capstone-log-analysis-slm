"""Model backends for the analysis service.

All backends take chat messages and return the assistant text. `task` and `data`
(the raw, un-isolated input) are passed as hints; only the offline heuristic stand-in
reads them, real models see the messages alone.

* `OpenAIBackend`: any OpenAI-compatible server: llama.cpp `llama-server` with a
  4-bit GGUF of the student (the CPU deployment target), Ollama, vLLM, or the gateway.
* `HFBackend`: transformers + stacked LoRA adapters (GPU or slow CPU).
* `HeuristicBackend`: keyword/regex rules, no model. For tests, offline demos and as
  a floor in comparisons; never reported as a model result.
"""

from __future__ import annotations

import json
import re
import time
from collections import Counter
from typing import Any, Protocol


class Backend(Protocol):
    name: str

    def chat(self, messages: list[dict[str, str]], *, task: str, data: str = "",
             meta: dict[str, Any] | None = None, max_tokens: int = 256) -> str: ...


class OpenAIBackend:
    def __init__(self, base_url: str | None = None, model: str | None = None, api_key: str | None = None,
                 timeout: float = 120.0, max_tokens: int | None = None) -> None:
        from capstone.llm import ChatClient

        self.client = ChatClient(base_url=base_url, api_key=api_key, model=model, timeout=timeout, max_retries=2)
        self.client.api_key = self.client.api_key or "none"  # llama.cpp / Ollama need no key
        self.name = f"openai:{self.client.model or 'default'}@{self.client.base_url}"
        # Overrides the per-call budget: a reasoning model (the teacher) spends its thinking tokens from it and
        # returns no answer when 256 run out mid-thought; the teacher data was generated with 4096.
        self.max_tokens = max_tokens

    def chat(self, messages, *, task, data="", meta=None, max_tokens=256) -> str:
        return self.client.chat(messages, temperature=0.0, max_tokens=self.max_tokens or max_tokens).text


class HFBackend:
    def __init__(self, base_model: str, adapters: list[str] | None = None) -> None:
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.torch = torch
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        dtype = torch.bfloat16 if self.device == "cuda" else torch.float32
        adapters = [a for a in (adapters or []) if a]
        self.tok = AutoTokenizer.from_pretrained(adapters[0] if adapters else base_model)
        model = AutoModelForCausalLM.from_pretrained(base_model, dtype=dtype)
        if adapters:
            from peft import PeftModel

            for a in adapters:
                model = PeftModel.from_pretrained(model, a).merge_and_unload()
        self.model = model.to(self.device).eval()
        self.name = f"hf:{base_model}" + "".join(f"+{a}" for a in adapters)

    def chat(self, messages, *, task, data="", meta=None, max_tokens=256) -> str:
        enc = self.tok.apply_chat_template(messages, add_generation_prompt=True, return_tensors="pt",
                                           return_dict=True)
        enc = {k: v.to(self.device) for k, v in enc.items()}
        with self.torch.inference_mode():
            out = self.model.generate(**enc, max_new_tokens=max_tokens, do_sample=False,
                                      pad_token_id=self.tok.pad_token_id or self.tok.eos_token_id)
        return self.tok.decode(out[0][enc["input_ids"].shape[1]:], skip_special_tokens=True)


_VAR_RE = re.compile(
    r"\b\d{1,3}(?:\.\d{1,3}){3}(?::\d+)?\b|(?<![\w<])/(?:[\w.-]+/?)+|\b0x[0-9a-fA-F]+\b|\b[0-9a-fA-F]{8,}\b"
    r"|\b[\w-]*\d[\w.:-]*\b"
)
_ALERT_RE = re.compile(
    r"\b(error|errors|fail|failed|failure|fatal|exception|denied|timeout|timed out|refused|panic|corrupt|"
    r"interrupt|unable|cannot|can't|invalid|severe|critical|killed|crash|abort|segfault|unreachable)\b",
    re.IGNORECASE,
)


class HeuristicBackend:
    """Rule-based offline stand-in with the student's JSON envelopes."""

    name = "heuristic (offline stand-in, no model)"

    def chat(self, messages, *, task, data="", meta=None, max_tokens=256) -> str:
        meta = meta or {}
        if task == "parsing":
            return json.dumps({"template": " ".join(_VAR_RE.sub("<*>", data).split())})
        if task == "anomaly":
            hit = _ALERT_RE.search(data)
            return json.dumps({"label": "abnormal" if hit else "normal", "confidence": 70 if hit else 65,
                               "reason": f"keyword '{hit.group(0)}'" if hit else "no alert keywords"})
        if task == "rca":
            cands = meta.get("candidates") or []
            words = Counter(w.lower() for w in re.findall(r"[A-Za-z]{3,}", data))
            best = max(cands, key=lambda c: (sum(words[w.lower()] for w in re.findall(r"[A-Za-z]{3,}", c)), -cands.index(c)),
                       default="")
            return json.dumps({"fault": best, "confidence": 40})
        if task == "summary":
            lines = [ln for ln in data.splitlines() if ln.strip()]
            shapes = Counter(" ".join(_VAR_RE.sub("<*>", ln).split()) for ln in lines)
            alerts = [ln for ln in lines if _ALERT_RE.search(ln)]
            top, n = shapes.most_common(1)[0] if shapes else ("", 0)
            s = f"{len(lines)} log lines; the most frequent message is '{top[:120]}' ({n} times)."
            if alerts:
                s += f" {len(alerts)} lines report problems, e.g. '{alerts[0][:120]}'."
            return json.dumps({"summary": s})
        if task == "nl2query":
            q = data.lower()
            kw = re.findall(r"'([^']+)'|\"([^\"]+)\"", data)
            word = next((a or b for a, b in kw), None)
            level = next((lv for lv in ("error", "warn", "info", "fatal") if lv in q), None)
            where = []
            if word:
                where.append(f"Content LIKE '%{word.replace(chr(39), '')}%'")
            if level and not word:
                where.append(f"Level LIKE '{level.upper()}%'")
            sel = "COUNT(*)" if re.search(r"how many|count|number of", q) else "LineId, Time, Content"
            return json.dumps({"query": f"SELECT {sel} FROM logs" + (f" WHERE {' AND '.join(where)}" if where else "")})
        return "{}"


def timed(backend: Backend, *args: Any, **kwargs: Any) -> tuple[str, float]:
    t0 = time.time()
    out = backend.chat(*args, **kwargs)
    return out, time.time() - t0
