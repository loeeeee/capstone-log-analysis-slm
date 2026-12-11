"""Parsing metrics: LogPAI P/R/F1 plus Loghub-2.0 GA / FGA / PA / FTA.

Definitions follow Jiang et al., ISSTA 2024 (Loghub-2.0) and the LogPAI
benchmark: PA = per-line exact template match; GA = group accuracy (the set of
lines sharing a predicted template must equal the set sharing the GT template);
FGA = GA weighted by template frequency; FTA = F1 over distinct templates.
"""

from __future__ import annotations

from collections.abc import Iterable
from typing import Any


def _norm(t: str | None) -> str | None:
    if t is None:
        return None
    t = " ".join(str(t).split())
    return t or None


def parsing_metrics(preds: Iterable[str | None], golds: Iterable[str]) -> dict[str, float]:
    preds = list(preds)
    golds = [_norm(g) for g in golds]
    assert len(preds) == len(golds)
    n = len(golds)
    if n == 0:
        return {"n": 0, "pa": 0.0, "precision": 0.0, "recall": 0.0, "f1": 0.0, "ga": 0.0, "fga": 0.0, "fta": 0.0}

    norm_preds = [_norm(p) for p in preds]
    correct = sum(1 for p, g in zip(norm_preds, golds, strict=False) if p is not None and p == g)
    parsed = sum(1 for p in norm_preds if p is not None)
    pa = correct / n
    precision = correct / parsed if parsed else 0.0
    recall = correct / n
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0

    # Group accuracy: groups are index-sets sharing the same template string.
    gt_groups: dict[str, set[int]] = {}
    for i, g in enumerate(golds):
        gt_groups.setdefault(g or f"__none_{i}", set()).add(i)
    pred_groups: dict[str, set[int]] = {}
    for i, p in enumerate(norm_preds):
        pred_groups.setdefault(p if p is not None else f"__unparsed_{i}", set()).add(i)

    matched_gt_groups = 0
    matched_freq = 0
    for _g_tpl, g_idx in gt_groups.items():
        for _p_tpl, p_idx in pred_groups.items():
            if p_idx == g_idx:
                matched_gt_groups += 1
                matched_freq += len(g_idx)
                break
    ga = matched_gt_groups / len(gt_groups)
    fga = matched_freq / n

    pred_templates = {p for p in norm_preds if p is not None}
    gold_templates = {g for g in golds if g is not None}
    tpl_hits = pred_templates & gold_templates
    t_precision = len(tpl_hits) / len(pred_templates) if pred_templates else 0.0
    t_recall = len(tpl_hits) / len(gold_templates) if gold_templates else 0.0
    fta = 2 * t_precision * t_recall / (t_precision + t_recall) if (t_precision + t_recall) else 0.0

    return {
        "n": n,
        "pa": round(pa, 4),
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1": round(f1, 4),
        "ga": round(ga, 4),
        "fga": round(fga, 4),
        "fta": round(fta, 4),
        "n_unparsed": n - parsed,
        "n_templates_gold": len(gold_templates),
        "n_templates_pred": len(pred_templates),
    }


def confusion_preview(preds: list[str | None], golds: list[str], k: int = 5) -> list[dict[str, Any]]:
    """Most frequent (gold, pred) mismatches — for the report appendix."""
    from collections import Counter

    c: Counter[tuple[str, str]] = Counter()
    for p, g in zip(preds, golds, strict=False):
        pn, gn = _norm(p), _norm(g)
        if pn != gn:
            c[(gn or "?", pn or "<unparsed>")] += 1
    return [{"gold": g, "pred": p, "count": n} for (g, p), n in c.most_common(k)]
