"""Root-cause / fault-diagnosis metrics: top-1 accuracy + candidate grounding."""

from __future__ import annotations


def rca_metrics(
    preds: list[str],
    golds: list[str],
    candidates: list[list[str] | None] | None = None,
) -> dict[str, float | int]:
    assert len(preds) == len(golds)
    n = len(golds)
    if n == 0:
        return {"n": 0, "accuracy": 0.0, "grounding": None}
    correct = sum(1 for p, g in zip(preds, golds, strict=False) if p.strip() == g.strip())
    grounding = None
    if candidates is not None:
        in_cand = sum(
            1 for p, cands in zip(preds, candidates, strict=False) if cands is None or p.strip() in {c.strip() for c in cands}
        )
        grounding = round(in_cand / n, 4)
    return {
        "n": n,
        "accuracy": round(correct / n, 4),
        "grounding": grounding,
        "n_candidates_mean": (
            round(sum(len(c) for c in candidates if c) / max(1, sum(1 for c in candidates if c)), 2)
            if candidates
            else None
        ),
    }
