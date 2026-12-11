"""Binary anomaly-detection metrics (positive class = abnormal)."""

from __future__ import annotations


def anomaly_metrics(preds: list[str], golds: list[str], positive: str = "abnormal") -> dict[str, float | int]:
    assert len(preds) == len(golds)
    tp = fp = tn = fn = 0
    for p, g in zip(preds, golds, strict=False):
        p, g = p.strip().lower(), g.strip().lower()
        if p == positive and g == positive:
            tp += 1
        elif p == positive and g != positive:
            fp += 1
        elif p != positive and g != positive:
            tn += 1
        else:
            fn += 1
    n = tp + fp + tn + fn
    prec = tp / (tp + fp) if (tp + fp) else 0.0
    rec = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = 2 * prec * rec / (prec + rec) if (prec + rec) else 0.0
    acc = (tp + tn) / n if n else 0.0
    denom = ((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn)) ** 0.5
    mcc = ((tp * tn - fp * fn) / denom) if denom else 0.0
    return {
        "n": n,
        "tp": tp,
        "fp": fp,
        "tn": tn,
        "fn": fn,
        "precision": round(prec, 4),
        "recall": round(rec, 4),
        "f1": round(f1, 4),
        "accuracy": round(acc, 4),
        "mcc": round(mcc, 4),
    }
