"""Calibration metrics: ECE (10-bin), Brier score, reliability bins."""

from __future__ import annotations

from collections.abc import Sequence


def calibration_metrics(confidences: Sequence[float], correct: Sequence[int], n_bins: int = 10) -> dict:
    """confidences in [0, 1]; correct is 0/1 per example."""
    assert len(confidences) == len(correct)
    n = len(confidences)
    if n == 0:
        return {"n": 0, "ece": None, "brier": None, "bins": []}
    conf = [min(1.0, max(0.0, float(c))) for c in confidences]
    brier = sum((c - y) ** 2 for c, y in zip(conf, correct, strict=False)) / n
    bins = []
    ece = 0.0
    width = 1.0 / n_bins
    for b in range(n_bins):
        lo, hi = b * width, (b + 1) * width
        idx = [i for i, c in enumerate(conf) if (lo <= c < hi) or (b == n_bins - 1 and c == 1.0)]
        if not idx:
            bins.append({"lo": lo, "hi": hi, "n": 0, "conf": None, "acc": None})
            continue
        mean_conf = sum(conf[i] for i in idx) / len(idx)
        mean_acc = sum(correct[i] for i in idx) / len(idx)
        ece += (len(idx) / n) * abs(mean_conf - mean_acc)
        bins.append(
            {"lo": round(lo, 2), "hi": round(hi, 2), "n": len(idx), "conf": round(mean_conf, 4), "acc": round(mean_acc, 4)}
        )
    return {"n": n, "ece": round(ece, 4), "brier": round(brier, 4), "bins": bins}
