"""Build teacher-data instance pools from public datasets.

Rules enforced here (proposal §6):
  * LogEval evaluation sets are eval-only and never enter the teacher pool.
  * Frozen held-out Loghub-2.0 lines (data/splits/) are excluded.
  * Normalized log contents that appear in any LogEval eval set are excluded
    (the LogEval sets were built from the Loghub 2k samples).
"""

from __future__ import annotations

import json
import random
import re
from collections.abc import Iterator
from functools import lru_cache
from pathlib import Path
from typing import Any

import pandas as pd

from capstone.splits import LOGHUB20, load_held_out
from capstone.training import nl2query

ROOT = Path(__file__).resolve().parents[3]
LOGEVAL = ROOT / "data" / "raw" / "logeval" / "dataset"
BGL_FULL = ROOT / "data" / "raw" / "BGL" / "BGL.log"

SUMMARY_CHUNK = 20
RAW = ROOT / "data" / "raw"
# Full raw logs used for extra summary windows (expansion runs). HDFS is huge;
# only its head is read (see max_lines).
RAW_LOGS = {
    "Apache": RAW / "Apache" / "Apache.log",
    "HDFS": RAW / "HDFS_v1" / "HDFS.log",
    "HealthApp": RAW / "HealthApp" / "HealthApp.log",
    "Linux": RAW / "Linux" / "Linux.log",
    "Mac": RAW / "Mac" / "Mac.log",
    "Proxifier": RAW / "Proxifier" / "Proxifier.log",
    "Zookeeper": RAW / "Zookeeper" / "Zookeeper.log",
}

_MASK_RE = re.compile(r"0x[0-9a-f]+|\d+")
_SUFFIX_RE = re.compile(r"[\s|:\]]+")


def _datasets() -> list[str]:
    return sorted(
        d.name for d in LOGHUB20.iterdir() if d.is_dir() and (d / f"{d.name}_2k.log_structured_corrected.csv").exists()
    )


def norm_content(text: str) -> str:
    return " ".join((text or "").split()).lower()


def input_key(text: str) -> str:
    """Diversity key: normalized text with numbers/hex masked (one key per template-ish shape)."""
    return _MASK_RE.sub("<n>", norm_content(text))


def logeval_exclusion_contents() -> set[str]:
    """Normalized log contents used by any LogEval eval set (train-pool exclusion)."""
    out: set[str] = set()
    for p in LOGEVAL.rglob("*.json"):
        if "few_shot" in p.name and "zero_shot" not in p.name:
            continue  # few-shot exemplars also come from the same pools; still exclude below
        try:
            items = json.loads(p.read_text())
        except json.JSONDecodeError:
            continue
        for it in items:
            inp = it.get("input") or ""
            for line in inp.splitlines():
                line = line.strip()
                if line.startswith("log entry:"):
                    line = line[len("log entry:") :].strip()
                if line.startswith("log:"):
                    continue
                if len(line) >= 8:
                    out.add(norm_content(line))
    return out


@lru_cache(maxsize=1)
def _logeval_excluded_full() -> frozenset[str]:
    """Include few-shot sets too: any LogEval line content stays out of training pools."""
    out: set[str] = set()
    for p in LOGEVAL.rglob("*.json"):
        try:
            items = json.loads(p.read_text())
        except json.JSONDecodeError:
            continue
        for it in items:
            for line in (it.get("input") or "").splitlines():
                line = line.strip()
                if line.startswith("log entry:"):
                    line = line[len("log entry:") :].strip()
                if len(line) >= 8:
                    out.add(norm_content(line))
    return out


@lru_cache(maxsize=1)
def _held_out_contents() -> frozenset[str]:
    """Normalized contents of the frozen held-out Loghub-2.0 lines.

    Needed when sampling from full raw logs: the 2k samples were drawn from
    them, so held-out lines appear there verbatim under other line numbers.
    """
    held = load_held_out()
    by_ds: dict[str, set[int]] = {}
    for ds, lid in held:
        by_ds.setdefault(ds, set()).add(lid)
    out: set[str] = set()
    for ds, ids in by_ds.items():
        csv = LOGHUB20 / ds / f"{ds}_2k.log_structured_corrected.csv"
        if not csv.exists():
            continue
        df = pd.read_csv(csv, usecols=["LineId", "Content"])
        out.update(norm_content(str(c)) for lid, c in zip(df.LineId, df.Content, strict=True) if int(lid) in ids)
    return frozenset(out)


def _raw_line_excluded(line: str, excluded: frozenset[str] | set[str]) -> bool:
    """True if any suffix of a raw line (after a header delimiter) is an excluded content."""
    starts = [0] + [m.end() for m in _SUFFIX_RE.finditer(line)]
    return any(norm_content(line[i:]) in excluded for i in starts)


# --------------------------------------------------------------------------- pools


def parsing_pool(held_out: set[tuple[str, int]] | None = None) -> list[dict[str, Any]]:
    held = held_out if held_out is not None else load_held_out()
    excluded = _logeval_excluded_full()
    out: list[dict[str, Any]] = []
    for ds in _datasets():
        csv = LOGHUB20 / ds / f"{ds}_2k.log_structured_corrected.csv"
        df = pd.read_csv(csv, usecols=["LineId", "Content", "EventTemplate"])
        for row in df.itertuples(index=False):
            if (ds, int(row.LineId)) in held:
                continue
            if norm_content(row.Content) in excluded:
                continue
            out.append(
                {
                    "instance_id": f"parsing:{ds}:{row.LineId}",
                    "task": "parsing",
                    "dataset": ds,
                    "input": str(row.Content),
                    "gt": {"template": " ".join(str(row.EventTemplate).split())},
                    "meta": {"line_id": int(row.LineId), "source": "loghub-2.0"},
                }
            )
    return out


_SHAPE_RE = re.compile(r"0x[0-9a-fA-F]+|[0-9a-fA-F]{8,}|\d+")


def message_shape(content: str) -> str:
    """Message identity with variable numbers/hex masked (dedup key for sampling)."""
    return " ".join(_SHAPE_RE.sub("#", content).split()).lower()


def anomaly_pool(
    path: Path | None = None,
    max_per_label: int = 3000,
    seed: int = 13,
    excluded_contents: set[str] | None = None,
    max_scan: int = 1_500_000,
    distinct_shapes: bool = False,
) -> list[dict[str, Any]]:
    """Line-level anomaly instances from BGL (label in column 0), reservoir-sampled.

    BGL alerts are dominated by a few messages repeated thousands of times, so a
    uniform sample collapses to a handful of distinct lines after dedup. With
    `distinct_shapes`, only the first line of each message shape (numbers/hex
    masked) per label enters the reservoir."""
    excluded = excluded_contents if excluded_contents is not None else _logeval_excluded_full()
    rng = random.Random(seed)
    path = path or BGL_FULL
    if not path.exists():
        return _anomaly_pool_from_loghub20(excluded, max_per_label, rng)
    reservoir: dict[str, list[dict[str, Any]]] = {"normal": [], "abnormal": []}
    seen: dict[str, int] = {"normal": 0, "abnormal": 0}
    shapes: set[tuple[str, str]] = set()
    with open(path, errors="replace") as f:
        for i, line in enumerate(f):
            if i >= max_scan:
                break
            parts = line.rstrip("\n").split(" ", 6)
            if len(parts) < 7:
                continue
            label = parts[0]
            content = parts[6].strip()
            if not content or norm_content(content) in excluded:
                continue
            key = "normal" if label == "-" else "abnormal"
            if distinct_shapes:
                shape = (key, message_shape(content))
                if shape in shapes:
                    continue
                shapes.add(shape)
            seen[key] += 1
            rec = {
                "instance_id": f"anomaly:BGL:{i}",
                "task": "anomaly",
                "dataset": "BGL",
                "input": content,
                "gt": {"label": key, "fault": None if key == "normal" else label},
                "meta": {"line_no": i, "bgl_label": label, "source": "BGL"},
            }
            bucket = reservoir[key]
            if len(bucket) < max_per_label:
                bucket.append(rec)
            else:
                j = rng.randint(0, seen[key] - 1)
                if j < max_per_label:
                    bucket[j] = rec
    out = reservoir["normal"] + reservoir["abnormal"]
    rng.shuffle(out)
    return out


def anomaly_pool_stratified(
    path: Path | None = None,
    per_abnormal_key: int = 3,
    normal_keys: int = 200,
    seed: int = 13,
    excluded_contents: set[str] | frozenset[str] | None = None,
) -> list[dict[str, Any]]:
    """Template-stratified BGL anomaly pool over the *full* log.

    The uniform reservoir in ``anomaly_pool`` is dominated by a handful of
    alert types (7 distinct abnormal shapes in 3,000 samples), so most teacher
    calls are later dropped as near-duplicates. Here every abnormal shape
    (``input_key``) contributes up to ``per_abnormal_key`` lines, and
    ``normal_keys`` distinct normal shapes contribute one line each.
    """
    excluded = excluded_contents if excluded_contents is not None else _logeval_excluded_full()
    path = path or BGL_FULL
    if not path.exists():
        return []
    rng = random.Random(f"{seed}:anomaly-stratified")
    res: dict[tuple[str, str], list[dict[str, Any]]] = {}
    seen: dict[tuple[str, str], int] = {}
    with open(path, errors="replace") as f:
        for i, line in enumerate(f):
            parts = line.rstrip("\n").split(" ", 6)
            if len(parts) < 7:
                continue
            label, content = parts[0], parts[6].strip()
            if not content or norm_content(content) in excluded:
                continue
            key = "normal" if label == "-" else "abnormal"
            bucket_id = (key, input_key(content))
            cap = 1 if key == "normal" else per_abnormal_key
            n = seen[bucket_id] = seen.get(bucket_id, 0) + 1
            rec = {
                "instance_id": f"anomaly:BGL:{i}",
                "task": "anomaly",
                "dataset": "BGL",
                "input": content,
                "gt": {"label": key, "fault": None if key == "normal" else label},
                "meta": {"line_no": i, "bgl_label": label, "source": "BGL", "sampling": "template-stratified"},
            }
            bucket = res.setdefault(bucket_id, [])
            if len(bucket) < cap:
                bucket.append(rec)
            else:
                j = rng.randint(0, n - 1)
                if j < cap:
                    bucket[j] = rec
    abnormal = [r for (k, _), b in sorted(res.items()) if k == "abnormal" for r in b]
    normal_buckets = [b for (k, _), b in sorted(res.items()) if k == "normal"]
    rng.shuffle(normal_buckets)
    normal = [r for b in normal_buckets[:normal_keys] for r in b]
    out = abnormal + normal
    rng.shuffle(out)
    return out


def _anomaly_pool_from_loghub20(
    excluded: set[str], max_per_label: int, rng: random.Random
) -> list[dict[str, Any]]:
    """Fallback: labeled Loghub-2.0 streams (BGL, Thunderbird)."""
    out: list[dict[str, Any]] = []
    for ds in ("BGL", "Thunderbird"):
        csv = LOGHUB20 / ds / f"{ds}_2k.log_structured_corrected.csv"
        if not csv.exists():
            continue
        df = pd.read_csv(csv, usecols=["LineId", "Label", "Content"])
        buckets: dict[str, list[dict[str, Any]]] = {"normal": [], "abnormal": []}
        for row in df.itertuples(index=False):
            content = str(row.Content).strip()
            if not content or norm_content(content) in excluded:
                continue
            key = "normal" if str(row.Label) == "-" else "abnormal"
            buckets[key].append(
                {
                    "instance_id": f"anomaly:{ds}:{row.LineId}",
                    "task": "anomaly",
                    "dataset": ds,
                    "input": content,
                    "gt": {"label": key, "fault": None if key == "normal" else str(row.Label)},
                    "meta": {"line_id": int(row.LineId), "source": ds},
                }
            )
        for _key, rows in buckets.items():
            rng.shuffle(rows)
            out.extend(rows[:max_per_label])
    rng.shuffle(out)
    return out


def rca_pool(
    path: Path | None = None,
    max_per_fault: int = 40,
    window: int = 5,
    seed: int = 13,
) -> list[dict[str, Any]]:
    """Fault-diagnosis instances: evidence window around a BGL anomaly, fault = BGL label."""
    path = path or BGL_FULL
    if not path.exists():
        return []
    rng = random.Random(seed)
    lines: list[tuple[str, str]] = []
    with open(path, errors="replace") as f:
        for line in f:
            parts = line.rstrip("\n").split(" ", 6)
            if len(parts) < 7:
                continue
            lines.append((parts[0], parts[6].strip()))
    by_fault: dict[str, list[int]] = {}
    for i, (label, _) in enumerate(lines):
        if label != "-":
            by_fault.setdefault(label, []).append(i)
    candidates = sorted(by_fault)
    out: list[dict[str, Any]] = []
    for fault, idxs in sorted(by_fault.items()):
        rng.shuffle(idxs)
        for j, idx in enumerate(idxs[:max_per_fault]):
            lo, hi = max(0, idx - window), min(len(lines), idx + 1)
            evidence = "\n".join(t for _, t in lines[lo:hi] if t)
            if not evidence:
                continue
            out.append(
                {
                    "instance_id": f"rca:BGL:{fault}:{j}",
                    "task": "rca",
                    "dataset": "BGL",
                    "input": evidence,
                    "gt": {"fault": fault},
                    "meta": {
                        "candidates": candidates,
                        "line_no": idx,
                        "source": "BGL",
                        "window": [lo, hi],
                    },
                }
            )
    rng.shuffle(out)
    return out


def summary_pool(
    datasets: list[str] | None = None,
    per_dataset: int = 30,
    seed: int = 13,
    held_out: set[tuple[str, int]] | None = None,
    bgl_full: Path | None = None,
    bgl_max_lines: int = 200_000,
    bgl_windows: int | None = None,
    raw_per_log: int = 0,
    raw_max_lines: int = 200_000,
) -> list[dict[str, Any]]:
    """20-line windows for summarization (no reference summary; filtered later).

    Sources: Loghub-2.0 streams minus held-out/LogEval lines (strict), plus the
    full BGL stream (the 2k samples are heavily used by LogEval, so few clean
    windows survive there).
    """
    held = held_out if held_out is not None else load_held_out()
    excluded = _logeval_excluded_full()
    rng = random.Random(seed)
    out: list[dict[str, Any]] = []
    for ds in datasets or _datasets():
        csv = LOGHUB20 / ds / f"{ds}_2k.log_structured_corrected.csv"
        df = pd.read_csv(csv, usecols=lambda c: c in ("LineId", "Content", "Level"))
        if "Level" not in df.columns:
            df["Level"] = "INFO"
        rows = [(int(r.LineId), str(r.Content), str(r.Level)) for r in df.itertuples(index=False)]
        n_chunks = len(rows) // SUMMARY_CHUNK
        chunk_ids = list(range(max(0, n_chunks - 40)))
        rng.shuffle(chunk_ids)
        kept = 0
        for ci in chunk_ids:
            if kept >= per_dataset:
                break
            chunk = rows[ci * SUMMARY_CHUNK : (ci + 1) * SUMMARY_CHUNK]
            if any((ds, lid) in held for lid, _, _ in chunk):
                continue
            if any(norm_content(c) in excluded for _, c, _ in chunk):
                continue
            lines = [f"[{lvl}] {c}" for _, c, lvl in chunk]
            out.append(
                {
                    "instance_id": f"summary:{ds}:{ci}",
                    "task": "summary",
                    "dataset": ds,
                    "input": "\n".join(lines),
                    "gt": None,
                    "meta": {"chunk_id": ci, "line_ids": [lid for lid, _, _ in chunk], "source": "loghub-2.0"},
                }
            )
            kept += 1
    n_bgl = per_dataset if bgl_windows is None else bgl_windows
    out.extend(_summary_pool_bgl_full(excluded, n_bgl, rng, bgl_full or BGL_FULL, bgl_max_lines))
    if raw_per_log > 0:
        out.extend(summary_pool_raw(per_log=raw_per_log, seed=seed, max_lines=raw_max_lines))
    return out


def summary_pool_raw(
    per_log: int = 30,
    seed: int = 13,
    max_lines: int = 200_000,
    logs: dict[str, Path] | None = None,
) -> list[dict[str, Any]]:
    """20-line windows of *raw* lines (headers kept) from the full Loghub logs.

    A window is dropped if any line's content is a held-out Loghub-2.0 line or
    appears in a LogEval set (suffix match after header delimiters).
    """
    excluded = _logeval_excluded_full() | _held_out_contents()
    out: list[dict[str, Any]] = []
    for ds, path in sorted((logs or RAW_LOGS).items()):
        if not path.exists():
            continue
        rows: list[str] = []
        with open(path, errors="replace") as f:
            for i, line in enumerate(f):
                if i >= max_lines:
                    break
                rows.append(line.rstrip("\n"))
        rng = random.Random(f"{seed}:summary-raw:{ds}")
        chunk_ids = list(range(len(rows) // SUMMARY_CHUNK))
        rng.shuffle(chunk_ids)
        kept = 0
        for ci in chunk_ids:
            if kept >= per_log:
                break
            chunk = rows[ci * SUMMARY_CHUNK : (ci + 1) * SUMMARY_CHUNK]
            if any(not ln.strip() for ln in chunk):
                continue
            if any(_raw_line_excluded(ln, excluded) for ln in chunk):
                continue
            out.append(
                {
                    "instance_id": f"summary:{ds}-raw:{ci}",
                    "task": "summary",
                    "dataset": ds,
                    "input": "\n".join(chunk),
                    "gt": None,
                    "meta": {"chunk_id": ci, "source": f"{ds}-raw"},
                }
            )
            kept += 1
    return out


def _summary_pool_bgl_full(
    excluded: set[str], per_dataset: int, rng: random.Random, path: Path, max_lines: int
) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    rows: list[tuple[str, str]] = []
    with open(path, errors="replace") as f:
        for i, line in enumerate(f):
            if i >= max_lines:
                break
            parts = line.rstrip("\n").split(" ", 6)
            if len(parts) < 7:
                continue
            label, content = parts[0], parts[6].strip()
            if not content or norm_content(content) in excluded:
                rows.append(("", ""))  # poison marker: break the window
                continue
            rows.append((label, content))
    out: list[dict[str, Any]] = []
    n_chunks = len(rows) // SUMMARY_CHUNK
    chunk_ids = list(range(n_chunks))
    rng.shuffle(chunk_ids)
    for ci in chunk_ids:
        if len(out) >= per_dataset:
            break
        chunk = rows[ci * SUMMARY_CHUNK : (ci + 1) * SUMMARY_CHUNK]
        if any(not c for _, c in chunk):
            continue
        lines = [f"[{'error' if lab != '-' else 'info'}] {c}" for lab, c in chunk]
        out.append(
            {
                "instance_id": f"summary:BGL-full:{ci}",
                "task": "summary",
                "dataset": "BGL",
                "input": "\n".join(lines),
                "gt": None,
                "meta": {"chunk_id": ci, "source": "BGL-full"},
            }
        )
    return out


def nl2query_pool(per_dataset: int = 6, seed: int = 13) -> list[dict[str, Any]]:
    held = load_held_out()
    exclude: dict[str, set[int]] = {}
    for ds, lid in held:
        exclude.setdefault(ds, set()).add(lid)
    return [inst.to_record() for inst in nl2query.generate_instances(per_dataset=per_dataset, seed=seed, exclude=exclude)]


def build_pool(
    tasks: list[str] | None = None, seed: int = 13, options: dict[str, dict[str, Any]] | None = None
) -> list[dict[str, Any]]:
    """Instance pool for the requested tasks.

    ``options`` (the ``pool:`` block of the generation config) tunes per-task
    sources; with no options the pool is identical to the v1 pool.
    """
    tasks = tasks or ["parsing", "anomaly", "rca", "summary", "nl2query"]
    opts = options or {}
    pool: list[dict[str, Any]] = []
    if "parsing" in tasks:
        pool.extend(parsing_pool())
    if "anomaly" in tasks:
        a = dict(opts.get("anomaly") or {})
        if a.pop("mode", "reservoir") == "stratified":
            pool.extend(anomaly_pool_stratified(seed=seed, **a))
        else:
            pool.extend(anomaly_pool(seed=seed, **a))
    if "rca" in tasks:
        pool.extend(rca_pool(seed=seed, **(opts.get("rca") or {})))
    if "summary" in tasks:
        pool.extend(summary_pool(seed=seed, **(opts.get("summary") or {})))
    if "nl2query" in tasks:
        pool.extend(nl2query_pool(seed=seed, **(opts.get("nl2query") or {})))
    return pool


def iter_pool(pool: list[dict[str, Any]]) -> Iterator[dict[str, Any]]:
    yield from pool
