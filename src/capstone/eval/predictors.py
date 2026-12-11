"""Model predictors behind one interface: hosted chat, local OpenAI-compatible
(vLLM/llama.cpp/Ollama), oracle mock (harness self-test), and file replay."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol

from capstone.eval.datasets import EvalItem
from capstone.llm import ChatClient, parse_json_object


@dataclass
class Prediction:
    id: str
    text: str
    answer: str
    confidence: float | None = None
    raw: dict[str, Any] = field(default_factory=dict)


class Predictor(Protocol):
    name: str

    def predict(self, item: EvalItem) -> Prediction: ...


def extract_answer(task: str, text: str, candidates: list[str] | None = None) -> str:
    """Map free-form model output to the task's answer space."""
    t = text.strip()
    env = parse_json_object(t)
    if env:
        for key in ("template", "label", "fault", "summary", "query", "answer"):
            if isinstance(env.get(key), str) and env[key].strip():
                t = env[key].strip()
                break
    t = t.strip().strip("`").strip('"').strip()
    if t.lower().startswith("answer:"):
        t = t.split(":", 1)[1].strip()
    if task == "anomaly":
        matches = re.findall(r"\b(normal|abnormal)\b", t, flags=re.IGNORECASE)
        return matches[-1].lower() if matches else t.lower()
    if task == "diagnosis":
        low = t.lower()
        if candidates:
            for c in sorted(candidates, key=len, reverse=True):
                if c.lower() in low:
                    return c
        lines = [ln.strip() for ln in t.splitlines() if ln.strip()]
        return lines[-1] if lines else t
    if task == "nl2query":
        m = re.search(r"SELECT\b.*", t, flags=re.IGNORECASE | re.DOTALL)
        return m.group(0).strip().rstrip(";") if m else t
    return " ".join(t.split())


def extract_confidence(text: str) -> float | None:
    env = parse_json_object(text)
    if env and "confidence" in env:
        try:
            return max(0.0, min(1.0, int(env["confidence"]) / 100.0))
        except (TypeError, ValueError):
            return None
    return None


class ChatPredictor:
    """Zero-shot (or few-shot) prompting of any OpenAI-compatible endpoint."""

    def __init__(
        self,
        client: ChatClient,
        model: str | None = None,
        temperature: float = 0.0,
        max_tokens: int = 4096,
        name: str | None = None,
        prompt_style: str = "harness",
    ) -> None:
        self.client = client
        self.model = model or client.model
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.prompt_style = prompt_style  # "task" for a served student (llama.cpp GGUF)
        self.name = name or f"chat:{self.model}" + (":task" if prompt_style == "task" else "")

    def predict(self, item: EvalItem) -> Prediction:
        result = self.client.chat(
            build_messages(item, self.prompt_style),
            model=self.model,
            temperature=self.temperature,
            max_tokens=self.max_tokens,
        )
        answer = extract_answer(item.task, result.text, item.meta.get("candidates"))
        return Prediction(
            id=item.id,
            text=result.text,
            answer=answer,
            confidence=extract_confidence(result.text),
            raw={"model": result.model, "usage": result.usage, "latency_s": round(result.latency_s, 3)},
        )


# eval task -> teacher prompt-pack task (the student's trained, task-conditioned format)
PACK_TASK = {"parsing": "parsing", "anomaly": "anomaly", "diagnosis": "rca", "summary": "summary", "nl2query": "nl2query"}
HARNESS_SYSTEM = (
    "You are an expert log-analysis assistant. Follow the user's instructions exactly "
    "and output only what they ask for."
)


_BENCH_HEADERS = ("log entry:", "log:")


def task_input(item: EvalItem) -> str:
    """The raw log content of a benchmark item, for the task prompt pack.

    LogEval wraps inputs for its own instruction: ``"\\nlog entry:\\n<line>"`` (parsing,
    anomaly, diagnosis) and ``"\\nlog:\\n['l1', 'l2', ...]"`` (summary, a Python list
    literal). The task prompt names the input itself ("Raw log line", "Log window (N
    lines)"), so the header is dropped and the list becomes one line per entry, matching
    how the training pools present the same sources. Other inputs pass through.
    """
    import ast

    if (item.meta or {}).get("source") != "logeval":
        return item.input
    text = item.input.strip()
    first, _, rest = text.partition("\n")
    if first.strip().lower() in _BENCH_HEADERS:
        text = rest.strip()
    if text.startswith("[") and text.endswith("]"):
        try:
            lines = ast.literal_eval(text)
        except (ValueError, SyntaxError):
            lines = None
        if isinstance(lines, list) and all(isinstance(x, str) for x in lines):
            text = "\n".join(x.strip() for x in lines)
    return text


def build_messages(item: EvalItem, prompt_style: str = "harness") -> list[dict[str, str]]:
    """`harness`: generic system + the benchmark's own instruction (zero-shot reference
    protocol, input verbatim). `task`: the task-conditioned prompt pack the student was
    trained on, filled with the item's log content (`task_input`)."""
    if prompt_style == "task":
        from capstone.training.tasks import load_task_specs, prompt_fields

        pack_task = PACK_TASK[item.task]
        spec = load_task_specs()[pack_task]
        return spec.render_messages(**prompt_fields(pack_task, task_input(item), item.meta))
    return [
        {"role": "system", "content": HARNESS_SYSTEM},
        {"role": "user", "content": f"{item.instruction.strip()}\n{item.input.strip()}"},
    ]


class HFPredictor:
    """Local transformers model (+ optional LoRA adapter), greedy decoding.

    CPU-capable for pilots; the same class serves the GPU student evaluation."""

    def __init__(
        self,
        base_model: str,
        adapter: str | None = None,
        prompt_style: str = "task",
        extra_adapters: list[str] | None = None,
        max_new_tokens: int = 256,
        name: str | None = None,
        batch_size: int = 16,
    ) -> None:
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.torch = torch
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        dtype = torch.bfloat16 if self.device == "cuda" else torch.float32
        self.tok = AutoTokenizer.from_pretrained(adapter or base_model)
        model = AutoModelForCausalLM.from_pretrained(base_model, dtype=dtype)
        adapters = [a for a in [adapter, *(extra_adapters or [])] if a]
        if adapters:
            from peft import PeftModel

            for a in adapters:  # stacked: SFT merged first, then e.g. the DPO adapter
                model = PeftModel.from_pretrained(model, a).merge_and_unload()
        self.model = model.to(self.device).eval()
        self.prompt_style = prompt_style
        self.max_new_tokens = max_new_tokens
        self.batch_size = max(1, batch_size)
        self.tok.padding_side = "left"  # batched greedy decoding
        if self.tok.pad_token is None:
            self.tok.pad_token = self.tok.eos_token
        tag = "".join(f"+{Path(a).parent.name}" for a in adapters)
        self.name = name or f"hf:{base_model}{tag}:{prompt_style}"

    def predict(self, item: EvalItem) -> Prediction:
        import time

        msgs = build_messages(item, self.prompt_style)
        ids = self.tok.apply_chat_template(msgs, add_generation_prompt=True, return_tensors="pt", return_dict=True)
        ids = {k: v.to(self.device) for k, v in ids.items()}
        t0 = time.time()
        with self.torch.inference_mode():
            out = self.model.generate(
                **ids, max_new_tokens=self.max_new_tokens, do_sample=False,
                pad_token_id=self.tok.pad_token_id or self.tok.eos_token_id,
            )
        n_in = ids["input_ids"].shape[1]
        text = self.tok.decode(out[0][n_in:], skip_special_tokens=True)
        answer = extract_answer(item.task, text, item.meta.get("candidates"))
        return Prediction(
            id=item.id,
            text=text,
            answer=answer,
            confidence=extract_confidence(text),
            raw={"model": self.name, "prompt_tokens": n_in, "completion_tokens": int(out.shape[1] - n_in),
                 "latency_s": round(time.time() - t0, 3)},
        )


    def predict_batch(self, items: list[EvalItem]) -> list[Prediction]:
        """Left-padded batched greedy decoding (bf16 numerics can differ from batch=1 in rare ties)."""
        import time

        out_preds: list[Prediction] = []
        for start in range(0, len(items), self.batch_size):
            chunk = items[start:start + self.batch_size]
            texts = [self.tok.apply_chat_template(build_messages(it, self.prompt_style), add_generation_prompt=True,
                                                  tokenize=False) for it in chunk]
            enc = self.tok(texts, return_tensors="pt", padding=True, add_special_tokens=False).to(self.device)
            t0 = time.time()
            with self.torch.inference_mode():
                out = self.model.generate(
                    **enc, max_new_tokens=self.max_new_tokens, do_sample=False, pad_token_id=self.tok.pad_token_id,
                )
            dt = (time.time() - t0) / len(chunk)
            n_in = enc["input_ids"].shape[1]
            for it, row, mask in zip(chunk, out, enc["attention_mask"], strict=True):
                gen = row[n_in:]
                text = self.tok.decode(gen, skip_special_tokens=True)
                n_out = int((gen != self.tok.pad_token_id).sum())
                out_preds.append(Prediction(
                    id=it.id, text=text,
                    answer=extract_answer(it.task, text, it.meta.get("candidates")),
                    confidence=extract_confidence(text),
                    raw={"model": self.name, "prompt_tokens": int(mask.sum()), "completion_tokens": n_out,
                         "latency_s": round(dt, 3), "batch": len(chunk)},
                ))
        return out_preds


class OraclePredictor:
    """Returns the gold answer — harness self-test (metrics must come out at ceiling)."""

    name = "oracle"

    def predict(self, item: EvalItem) -> Prediction:
        return Prediction(id=item.id, text=item.gold, answer=item.gold, confidence=1.0, raw={"oracle": True})


class ConstantPredictor:
    """Fixed-answer baseline (e.g. always 'normal') for sanity checks."""

    def __init__(self, answer: str, name: str | None = None) -> None:
        self.answer = answer
        self.name = name or f"constant:{answer}"

    def predict(self, item: EvalItem) -> Prediction:
        return Prediction(id=item.id, text=self.answer, answer=self.answer, confidence=1.0, raw={})


class FilePredictor:
    """Replay a saved predictions.jsonl (metric recompute without re-querying)."""

    def __init__(self, path: Path, name: str | None = None) -> None:
        self.path = path
        self.index: dict[str, dict[str, Any]] = {}
        with open(path) as f:
            for line in f:
                rec = json.loads(line)
                self.index[rec["id"]] = rec
        self.name = name or f"file:{path.name}"

    def predict(self, item: EvalItem) -> Prediction:
        rec = self.index.get(item.id)
        if rec is None:
            raise KeyError(f"No saved prediction for {item.id}")
        return Prediction(
            id=item.id,
            text=rec.get("text", ""),
            answer=rec.get("answer", ""),
            confidence=rec.get("confidence"),
            raw=rec.get("raw", {}),
        )
