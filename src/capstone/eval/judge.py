"""REFLEX-style reference-free summary judging via the hosted gateway."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml

from capstone.llm import ChatClient, parse_json_object

ROOT = Path(__file__).resolve().parents[3]
DEFAULT_JUDGE_PACK = ROOT / "configs" / "prompts" / "judge_reflex_v1.yaml"
CRITERIA = ("groundedness", "coverage", "conciseness")


class ReflexJudge:
    def __init__(self, client: ChatClient, model: str | None = None, pack_path: Path | None = None) -> None:
        pack = yaml.safe_load((pack_path or DEFAULT_JUDGE_PACK).read_text())
        self.version = pack.get("version", "v1")
        self.system = pack["system"].strip()
        self.user_template = pack["user"]
        self.client = client
        self.model = model

    def score(self, source: str, summary: str) -> dict[str, Any] | None:
        messages = [
            {"role": "system", "content": self.system},
            {"role": "user", "content": self.user_template.format(source=source, summary=summary).strip()},
        ]
        try:
            result = self.client.chat(
                messages, model=self.model, temperature=0.0, max_tokens=2048, json_mode=True
            )
        except Exception:
            return None
        env = parse_json_object(result.text)
        if not env:
            return None
        out: dict[str, Any] = {"judge_model": result.model, "judge_version": self.version}
        for c in CRITERIA:
            try:
                out[c] = max(1, min(5, int(env.get(c, 0))))
            except (TypeError, ValueError):
                out[c] = None
        out["justification"] = str(env.get("justification", ""))[:300]
        out["usable"] = any(out[c] is not None for c in CRITERIA)
        return out


def aggregate_judgments(judgments: list[dict[str, Any] | None]) -> dict[str, Any]:
    usable = [j for j in judgments if j and j.get("usable")]
    if not usable:
        return {"n_scored": 0, "note": "judge unavailable or returned no scores"}
    out: dict[str, Any] = {"n_scored": len(usable), "judge_model": usable[0].get("judge_model")}
    for c in CRITERIA:
        vals = [j[c] for j in usable if j.get(c) is not None]
        out[c] = round(sum(vals) / len(vals), 3) if vals else None
    out["overall"] = round(sum(v for c in CRITERIA if (v := out.get(c)) is not None) / 3, 3) if any(
        out.get(c) is not None for c in CRITERIA
    ) else None
    return out
