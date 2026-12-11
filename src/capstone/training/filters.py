"""Compatibility-aware filtering for teacher traces.

Filters are pure functions ``(rec, ctx) -> FilterResult`` registered by name so
ablation strategies in ``configs/filter_ablations.yaml`` can compose them.
``ctx`` carries everything computed once per run: Drain3 templates for the
parser-agreement check, the style reference, dedup indexes, and the sqlite
executors for nl2query.
"""

from __future__ import annotations

import hashlib
import json
import sqlite3
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from capstone.training import nl2query
from capstone.training import style as style_mod

ROOT = Path(__file__).resolve().parents[3]
LOGHUB20 = ROOT / "data" / "raw" / "loghub-2.0" / "2k_dataset"

ANOMALY_LABELS = ("normal", "abnormal")
LABEL_TASKS = ("anomaly", "rca")


@dataclass
class FilterResult:
    keep: bool
    score: float = 1.0
    reason: str = ""


@dataclass
class FilterContext:
    style_reference: dict[str, dict[str, float]] = field(default_factory=dict)
    drain_templates: dict[str, str] = field(default_factory=dict)
    seen_exact: set[str] = field(default_factory=set)
    seen_trigrams: dict[str, list[set[str]]] = field(default_factory=dict)
    nl2_dbs: dict[str, sqlite3.Connection] = field(default_factory=dict)
    thresholds: dict[str, float] = field(default_factory=dict)
    near_dup_threshold: float = 0.9
    grounding_min: float = 0.55
    style_max: float = 0.6
    summary_judgments: dict[str, dict[str, Any]] = field(default_factory=dict)
    judge_groundedness_min: int = 4
    judge_coverage_min: int = 3
    judge_grounding_floor: float = 0.3
    max_output_tokens: int = 220
    max_total_chars: int = 6000

    def trigrams(self, text: str) -> set[str]:
        t = text.lower()
        return {t[i : i + 3] for i in range(max(0, len(t) - 2))}


def _norm_output(rec: dict[str, Any]) -> str:
    out = rec.get("output") or {}
    for key in ("template", "summary", "query", "label", "fault"):
        if isinstance(out.get(key), str):
            return " ".join(out[key].split())
    return ""


def build_parser_agreement_context(records: list[dict[str, Any]]) -> dict[str, str]:
    """Run Drain3 once per dataset stream over the parsing inputs; map instance → template.

    Two passes: learn every line first, then read each line's cluster's *final* template
    (Drain generalises templates as lines arrive). Before 2026-12-02 this unpacked
    `add_log_message` as (change, cluster) and read a non-existent attribute, so the
    context was always empty and parser agreement never ran."""
    try:
        from drain3.drain import Drain
    except ImportError:
        return {}
    by_ds: dict[str, list[dict[str, Any]]] = {}
    for rec in records:
        if rec.get("task") == "parsing":  # multi-line rca/summary windows would pollute the stream
            by_ds.setdefault(rec["dataset"], []).append(rec)
    out: dict[str, str] = {}
    for _ds, recs in by_ds.items():
        parser = Drain(sim_th=0.4999, max_clusters=5000)
        ids: dict[str, int] = {}
        for rec in sorted(recs, key=lambda r: r["instance_id"]):
            cluster, _ = parser.add_log_message(rec["input"])
            ids[rec["instance_id"]] = cluster.cluster_id
        final = {c.cluster_id: " ".join(c.get_template().split()) for c in parser.clusters}
        out.update({iid: final[cid] for iid, cid in ids.items() if cid in final})
    return out


def build_nl2_dbs(datasets: list[str], exclude_held_out: bool = True) -> dict[str, sqlite3.Connection]:
    """Rebuild the same DBs the generator used (held-out lines excluded) so
    executable-agreement checks compare against the original gold answers."""
    held: dict[str, set[int]] = {}
    if exclude_held_out:
        from capstone.splits import load_held_out

        for dsname, lid in load_held_out():
            held.setdefault(dsname, set()).add(lid)
    dbs = {}
    for ds in datasets:
        try:
            dbs[ds] = nl2query.build_db(ds, exclude_line_ids=held.get(ds))
        except Exception:
            continue
    return dbs


# ----------------------------------------------------------------------- filters


def f_schema_valid(rec: dict[str, Any], ctx: FilterContext) -> FilterResult:
    ok = rec.get("output") is not None
    return FilterResult(ok, reason="" if ok else "unparseable_or_off_schema")


def f_label_valid(rec: dict[str, Any], ctx: FilterContext) -> FilterResult:
    task = rec["task"]
    out = rec.get("output") or {}
    if task == "anomaly":
        ok = out.get("label") in ANOMALY_LABELS
    elif task == "rca":
        cands = (rec.get("meta") or {}).get("source_meta", {}).get("candidates") or (rec.get("meta") or {}).get(
            "candidates"
        ) or []
        fault = out.get("fault")
        ok = bool(cands) and fault in cands
        if not cands:
            ok = bool(fault)
    elif task == "parsing":
        t = out.get("template") or ""
        ok = bool(t) and len(t) <= 400
    elif task == "nl2query":
        q = (out.get("query") or "").lower()
        ok = q.startswith("select") and ";" not in q
    elif task == "summary":
        s = out.get("summary") or ""
        ok = 20 <= len(s) <= 1200
    else:
        ok = rec.get("output") is not None
    return FilterResult(ok, reason="" if ok else "label_or_format_invalid")


def f_dedup(rec: dict[str, Any], ctx: FilterContext) -> FilterResult:
    text = _norm_output(rec)
    key = hashlib.sha1(f"{rec['task']}|{rec['input']}|{text}".encode()).hexdigest()
    if key in ctx.seen_exact:
        return FilterResult(False, reason="exact_dup")
    grams = ctx.trigrams(f"{rec['input']}|{text}")
    # For label tasks the one-word answer is lost in the input's trigrams, so two
    # traces of one input with *different* labels would look like near-duplicates.
    # They are conflicting answers, not duplicates: compare only within a label.
    bucket_key = f"{rec['task']}|{text}" if rec["task"] in LABEL_TASKS else rec["task"]
    bucket = ctx.seen_trigrams.setdefault(bucket_key, [])
    for prev in bucket:
        inter = len(grams & prev)
        union = len(grams | prev) or 1
        if inter / union >= ctx.near_dup_threshold:
            return FilterResult(False, reason="near_dup")
    bucket.append(grams)
    ctx.seen_exact.add(key)
    return FilterResult(True, reason="")


def f_label_agreement(rec: dict[str, Any], ctx: FilterContext) -> FilterResult:
    """Teacher answer vs public ground truth (skipped when the instance has no GT)."""
    gt, out = rec.get("gt") or {}, rec.get("output") or {}
    if not gt:
        return FilterResult(True, score=1.0, reason="no_gt")
    task = rec["task"]
    if task in ("anomaly", "rca"):
        g, o = gt.get("label") or gt.get("fault"), out.get("label") or out.get("fault")
        if g is None:
            return FilterResult(True, reason="no_gt")
        ok = g == o
        return FilterResult(ok, score=1.0 if ok else 0.0, reason="" if ok else "label_disagreement")
    if task == "parsing":
        g, o = gt.get("template"), out.get("template")
        if not g:
            return FilterResult(True, reason="no_gt")
        ok = " ".join(g.split()) == " ".join((o or "").split())
        return FilterResult(ok, score=1.0 if ok else 0.0, reason="" if ok else "template_disagreement")
    return FilterResult(True, reason="no_gt")


def f_parser_agreement(rec: dict[str, Any], ctx: FilterContext) -> FilterResult:
    """Drain3 stream agreement for parsing traces (a deployment-realistic consistency check)."""
    if rec["task"] != "parsing":
        return FilterResult(True, reason="n/a")
    drain_tpl = ctx.drain_templates.get(rec["instance_id"])
    if not drain_tpl:
        return FilterResult(True, reason="no_drain")
    out = (rec.get("output") or {}).get("template") or ""
    ok = " ".join(drain_tpl.split()) == " ".join(out.split())
    # Drain is a weak baseline: disagreement is a score, kept only when GT also disagrees.
    gt = (rec.get("gt") or {}).get("template")
    if gt and " ".join(gt.split()) == " ".join(out.split()):
        return FilterResult(True, score=1.0, reason="gt_overrides_drain")
    return FilterResult(ok, score=1.0 if ok else 0.4, reason="" if ok else "drain_disagreement")


def f_executable_agreement(rec: dict[str, Any], ctx: FilterContext) -> FilterResult:
    """nl2query: the teacher's query must return the same answer as the GT query."""
    if rec["task"] != "nl2query":
        return FilterResult(True, reason="n/a")
    gt = rec.get("gt") or {}
    out = (rec.get("output") or {}).get("query")
    if not gt.get("query") or not out:
        return FilterResult(True, reason="no_gt")
    conn = ctx.nl2_dbs.get(rec["dataset"])
    if conn is None:
        ok = " ".join(out.split()) == " ".join(gt["query"].split())
        return FilterResult(ok, score=1.0 if ok else 0.0, reason="" if ok else "query_mismatch")
    try:
        teacher_ans = nl2query.run_sql(conn, out)
    except sqlite3.Error as e:
        return FilterResult(False, score=0.0, reason=f"sql_error:{type(e).__name__}")
    ok = nl2query.answers_equal(teacher_ans, gt.get("answer"))
    return FilterResult(ok, score=1.0 if ok else 0.0, reason="" if ok else "answer_mismatch")


def f_grounding(rec: dict[str, Any], ctx: FilterContext) -> FilterResult:
    """Summaries must be grounded in the source window (no hallucinated entities)."""
    if rec["task"] != "summary":
        return FilterResult(True, reason="n/a")
    text = (rec.get("output") or {}).get("summary") or ""
    cov = style_mod.grounding_coverage(text, rec["input"])
    ok = cov >= ctx.grounding_min
    return FilterResult(ok, score=cov, reason="" if ok else "low_grounding")


def f_summary_judge(rec: dict[str, Any], ctx: FilterContext) -> FilterResult:
    """Summaries must pass the REFLEX judge (cached by ``judge_summaries``).

    Keeps a summary when the judge scores groundedness >= ``judge_groundedness_min``
    and coverage >= ``judge_coverage_min``, and its lexical grounding is at least
    ``judge_grounding_floor`` (a cheap guard in case the judge is too lenient on a
    summary that shares almost no words with its window). Unjudged summaries are
    dropped, so a missing judgments file cannot silently disable the filter.
    """
    if rec["task"] != "summary":
        return FilterResult(True, reason="n/a")
    j = ctx.summary_judgments.get(rec["instance_id"])
    if not j or not j.get("usable"):
        return FilterResult(False, score=0.0, reason="no_judgment")
    g, c = j.get("groundedness") or 0, j.get("coverage") or 0
    if g < ctx.judge_groundedness_min:
        return FilterResult(False, score=g / 5, reason="judge_ungrounded")
    if c < ctx.judge_coverage_min:
        return FilterResult(False, score=c / 5, reason="judge_low_coverage")
    cov = style_mod.grounding_coverage((rec.get("output") or {}).get("summary") or "", rec["input"])
    if cov < ctx.judge_grounding_floor:
        return FilterResult(False, score=cov, reason="below_lexical_floor")
    return FilterResult(True, score=(g + c) / 10)


def f_style_alignment(rec: dict[str, Any], ctx: FilterContext) -> FilterResult:
    text = _norm_output(rec)
    if not text:
        return FilterResult(False, reason="empty_output")
    if style_mod.has_style_drift(text, max_tokens=ctx.max_output_tokens):
        return FilterResult(False, score=1.0, reason="prose_drift")
    ref = ctx.style_reference.get(rec["task"]) or {}
    if not ref:
        return FilterResult(True, score=0.0, reason="no_reference")
    div = style_mod.trace_style_score(text, ref)
    ok = div <= ctx.style_max
    return FilterResult(ok, score=div, reason="" if ok else "style_divergence")


def f_length_budget(rec: dict[str, Any], ctx: FilterContext) -> FilterResult:
    text = _norm_output(rec)
    n_tokens = len(text.split())
    total = len(rec["input"]) + len(rec.get("raw_output") or "")
    ok = n_tokens <= ctx.max_output_tokens and total <= ctx.max_total_chars
    return FilterResult(ok, score=float(n_tokens), reason="" if ok else "over_budget")


FILTERS: dict[str, Callable[[dict[str, Any], FilterContext], FilterResult]] = {
    "schema_valid": f_schema_valid,
    "label_valid": f_label_valid,
    "dedup": f_dedup,
    "label_agreement": f_label_agreement,
    "parser_agreement": f_parser_agreement,
    "executable_agreement": f_executable_agreement,
    "grounding": f_grounding,
    "summary_judge": f_summary_judge,
    "style_alignment": f_style_alignment,
    "length_budget": f_length_budget,
}

# Default compatibility stack (used when a strategy says `compatibility: true`).
COMPATIBILITY_FILTERS = [
    "schema_valid",
    "label_valid",
    "dedup",
    "label_agreement",
    "parser_agreement",
    "executable_agreement",
    "grounding",
]


# ----------------------------------------------------------------------- grading


def grade_difficulty(rec: dict[str, Any], length_p50: float) -> str:
    """easy | medium | hard from input length, label rarity, and output complexity."""
    n = len(rec["input"].split())
    out = rec.get("output") or {}
    rare = False
    if rec["task"] == "anomaly":
        rare = (out.get("label") or "normal") != "normal"
    elif rec["task"] == "rca":
        rare = True
    long_input = n > max(40, 1.5 * length_p50)
    complex_out = len(_norm_output(rec).split()) > 25
    score = int(long_input) + int(rare) + int(complex_out)
    return ("easy", "medium", "hard")[min(2, score)]


def apply_filters(
    records: list[dict[str, Any]],
    filter_names: list[str],
    ctx: FilterContext,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Apply filters in order; return kept records (annotated) + per-filter stats."""
    kept: list[dict[str, Any]] = []
    stats: dict[str, Any] = {"input": len(records), "per_filter": {}, "reasons": {}}
    cur = records
    for name in filter_names:
        fn = FILTERS[name]
        nxt = []
        passed = 0
        reasons: dict[str, int] = {}
        for rec in cur:
            res = fn(rec, ctx)
            if res.keep:
                rec = dict(rec)
                rec.setdefault("filter_scores", {})[name] = res.score
                nxt.append(rec)
                passed += 1
            else:
                reasons[res.reason or name] = reasons.get(res.reason or name, 0) + 1
        stats["per_filter"][name] = {"in": len(cur), "kept": passed, "dropped": len(cur) - passed}
        stats["reasons"][name] = reasons
        cur = nxt
    kept = cur
    stats["output"] = len(kept)
    return kept, stats


def annotate_difficulty(records: list[dict[str, Any]]) -> None:
    if not records:
        return
    by_task: dict[str, list[dict[str, Any]]] = {}
    for r in records:
        by_task.setdefault(r["task"], []).append(r)
    for _task, rows in by_task.items():
        lengths = sorted(len(r["input"].split()) for r in rows)
        p50 = lengths[len(lengths) // 2]
        for r in rows:
            r["difficulty"] = grade_difficulty(r, p50)


def build_context(
    records: list[dict[str, Any]],
    thresholds: dict[str, float] | None = None,
    with_drain: bool = True,
    with_nl2: bool = True,
) -> FilterContext:
    th = thresholds or {}
    ref_source = [r for r in records if (r.get("gt") or {})]
    ctx = FilterContext(
        style_reference=style_mod.reference_style(ref_source or records),
        thresholds=th,
        near_dup_threshold=float(th.get("near_dup", 0.9)),
        grounding_min=float(th.get("grounding_min", 0.55)),
        style_max=float(th.get("style_max", 0.6)),
        max_output_tokens=int(th.get("max_output_tokens", 220)),
        max_total_chars=int(th.get("max_total_chars", 6000)),
        judge_groundedness_min=int(th.get("judge_groundedness_min", 4)),
        judge_coverage_min=int(th.get("judge_coverage_min", 3)),
        judge_grounding_floor=float(th.get("judge_grounding_floor", 0.3)),
    )
    if with_drain:
        ctx.drain_templates = build_parser_agreement_context(records)
    if with_nl2:
        ctx.nl2_dbs = build_nl2_dbs(sorted({r["dataset"] for r in records if r["task"] == "nl2query"}))
    return ctx


def dump_records(records: list[dict[str, Any]], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
