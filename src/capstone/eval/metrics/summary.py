"""Summary metrics: lexical proxies (ROUGE-L) + optional REFLEX judge."""

from __future__ import annotations

from typing import Any

from capstone.eval.judge import ReflexJudge, aggregate_judgments
from capstone.training.style import rouge_l


def summary_metrics(
    preds: list[str],
    golds: list[str],
    sources: list[str] | None = None,
    judge: ReflexJudge | None = None,
) -> dict[str, Any]:
    assert len(preds) == len(golds)
    n = len(preds)
    if n == 0:
        return {"n": 0}
    rouge_vals = [rouge_l(p, g) for p, g in zip(preds, golds, strict=False)]
    out: dict[str, Any] = {
        "n": n,
        "rouge_l": round(sum(rouge_vals) / n, 4),
        "rouge_l_std": round((sum((v - sum(rouge_vals) / n) ** 2 for v in rouge_vals) / n) ** 0.5, 4),
        "mean_pred_tokens": round(sum(len(p.split()) for p in preds) / n, 1),
    }
    if judge is not None and sources is not None:
        judgments = [judge.score(src, pred) for src, pred in zip(sources, preds, strict=False)]
        out["reflex"] = aggregate_judgments(judgments)
    return out
