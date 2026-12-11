"""Style-alignment metrics (Quality-Utility Paradox mitigation).

Teacher traces that drift from the style the student will be asked to imitate
(verbose chain-of-thought, markdown wrappers, over/under-generalized templates)
hurt 1.5–3B students even when factually correct. Before any student exists we
compare teacher outputs against a *reference style* built from human-authored
answers in the public datasets (and LogEval author-written exemplars); from W4
onwards the reference is refreshed to the student's own SFT distribution.
"""

from __future__ import annotations

import math
import re
from collections.abc import Iterable
from typing import Any

_WORD_RE = re.compile(r"[A-Za-z0-9<>*]+")
PROSE_MARKERS = (
    "step by step",
    "let me",
    "here is my answer",
    "in conclusion",
    "after careful",
    "i will ",
    "first,",
    "detailed analysis",
)


def _tokens(text: str) -> list[str]:
    return _WORD_RE.findall(text.lower())


def style_stats(texts: Iterable[str]) -> dict[str, float]:
    texts = [t for t in texts if t]
    if not texts:
        return {}
    n = len(texts)
    toks = [_tokens(t) for t in texts]
    all_toks = [w for ws in toks for w in ws]
    vocab = len(set(all_toks))
    ttr = vocab / max(1, len(all_toks))
    return {
        "mean_tokens": sum(len(ws) for ws in toks) / n,
        "mean_chars": sum(len(t) for t in texts) / n,
        "max_tokens": float(max(len(ws) for ws in toks)),
        "prose_rate": sum(any(m in t.lower() for m in PROSE_MARKERS) for t in texts) / n,
        "markdown_rate": sum(("```" in t or "**" in t or t.lstrip().startswith("#")) for t in texts) / n,
        "ttr": ttr,
        "wildcard_rate": sum("<*>" in t for t in texts) / n,
    }


def style_divergence(teacher: dict[str, float], reference: dict[str, Any]) -> float:
    """Distance of ``teacher`` style stats from a reference, in [0, 1].

    A reference feature is either a number (legacy point reference: normalized
    absolute difference from it) or a range ``{"lo", "hi", "mean"}`` from
    ``reference_style``: values inside [lo, hi] cost 0, values outside cost
    their distance to the nearest edge, normalized by the range's scale.
    """
    keys = set(teacher) & set(reference)
    if not keys:
        return 1.0
    diffs = []
    for k in sorted(keys):
        ref, v = reference[k], teacher[k]
        if isinstance(ref, dict):
            lo, hi = ref["lo"], ref["hi"]
            gap = lo - v if v < lo else v - hi if v > hi else 0.0
            scale = max(hi - lo, abs(ref.get("mean", 0.0)), 1e-9)
            if scale <= 1e-9:
                scale = 1.0
            diffs.append(min(1.0, gap / scale))
        else:
            scale = abs(ref) if abs(ref) > 1e-9 else 1.0
            diffs.append(min(1.0, abs(v - ref) / scale))
    return sum(diffs) / len(diffs)


def _quantile(sorted_vals: list[float], q: float) -> float:
    i = q * (len(sorted_vals) - 1)
    lo = int(math.floor(i))
    hi = min(lo + 1, len(sorted_vals) - 1)
    return sorted_vals[lo] + (sorted_vals[hi] - sorted_vals[lo]) * (i - lo)


def answer_style_range(texts: Iterable[str], q_lo: float = 0.05, q_hi: float = 0.95) -> dict[str, dict[str, float]]:
    """Per-feature range of *per-answer* style stats over human reference answers.

    A trace is scored as ``style_stats([one_answer])``, so the reference must be
    on the same per-answer scale. The old corpus-level reference
    (``style_stats(all_answers)``) was not: its ``max_tokens`` only grows and its
    type-token ratio only shrinks as more answers are pooled, so the same trace
    scored worse against a bigger pool. Quantiles of per-answer stats are stable
    in pool size, and an answer is judged against what human answers actually
    look like (its own ground truth is inside the range by construction unless
    it is a reference outlier) rather than against the average answer.
    """
    per = [p for p in (style_stats([t]) for t in texts if t) if p]
    if not per:
        return {}
    out: dict[str, dict[str, float]] = {}
    for k in per[0]:
        vals = sorted(p[k] for p in per)
        out[k] = {"lo": _quantile(vals, q_lo), "hi": _quantile(vals, q_hi), "mean": sum(vals) / len(vals)}
    return out


def reference_style(records: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    """Per-task reference style ranges from human GT answers (fallback: no reference)."""
    by_task: dict[str, list[str]] = {}
    for rec in records:
        gt = rec.get("gt")
        if isinstance(gt, dict):
            for key in ("template", "summary", "label", "fault", "query"):
                if isinstance(gt.get(key), str):
                    by_task.setdefault(rec.get("task", "unknown"), []).append(gt[key])
                    break
    return {task: answer_style_range(texts) for task, texts in by_task.items() if texts}


# Corpus-level stats: a single trace's max length or type/token ratio is not
# comparable to a *pooled* (legacy flat) reference, and both drift as the pool
# grows. Range references (``answer_style_range``) are built from per-answer
# stats, so there these keys are comparable and kept.
CORPUS_ONLY_KEYS = frozenset({"max_tokens", "ttr"})


def trace_style_score(output_text: str, reference: dict[str, Any]) -> float:
    """Divergence of a single trace from the reference style (lower is better)."""
    ref = {k: v for k, v in reference.items() if isinstance(v, dict) or k not in CORPUS_ONLY_KEYS}
    return style_divergence(style_stats([output_text]), ref)


def has_style_drift(text: str, max_tokens: int = 200) -> bool:
    low = text.lower()
    if any(m in low for m in PROSE_MARKERS):
        return True
    return len(_tokens(text)) > max_tokens


def rouge_l(pred: str, ref: str) -> float:
    """ROUGE-L F1 on whitespace tokens (no external deps)."""
    p, r = _tokens(pred), _tokens(ref)
    if not p or not r:
        return 0.0
    lcs = _lcs_len(p, r)
    prec = lcs / len(p)
    rec = lcs / len(r)
    return 2 * prec * rec / (prec + rec) if (prec + rec) else 0.0


def _lcs_len(a: list[str], b: list[str]) -> int:
    if len(a) > len(b):
        a, b = b, a
    prev = [0] * (len(a) + 1)
    for wb in b:
        cur = [0]
        for j, wa in enumerate(a, 1):
            cur.append(prev[j - 1] + 1 if wa == wb else max(prev[j], cur[j - 1]))
        prev = cur
    return prev[-1]


def grounding_coverage(summary: str, source: str) -> float:
    """Fraction of content words in the summary that appear in the source logs."""
    stop = {
        "the", "and", "of", "to", "in", "a", "is", "was", "were", "are", "for", "on", "with",
        "that", "this", "it", "as", "at", "by", "an", "be", "from", "or", "line", "lines",
        "out", "total", "remaining", "routine", "operational", "traffic", "recurring",
        "pattern", "window", "shows", "system", "emitted", "messages", "above", "no",
        "further", "action", "obviously", "required", "fatal", "error", "errors",
    }
    src = set(_tokens(source))
    words = [w for w in _tokens(summary) if w not in stop and len(w) > 2]
    if not words:
        return 1.0
    hit = sum(1 for w in words if w in src or any(w in s for s in src))
    return hit / len(words)


def perplexity_proxy(text: str) -> float:
    """Cheap corpus-fit proxy: character 4-gram surprisal placeholder (unused by default)."""
    return math.log(max(1, len(text)))
