"""Build the multi-task SFT set from filtered teacher traces (W4).

Input: a filtered `all_tasks.jsonl` from the filtering ablation
(outputs/filter_ablation/<run>/filtered/<strategy>/all_tasks.jsonl).
Output: TRL conversational prompt-completion JSONL, so loss is computed on the
assistant turn only:

    {"prompt": [{system}, {user}], "completion": [{assistant}], "task", "instance_id", ...}

The prompt is re-rendered with the same task prompt pack the teacher saw, and the
completion is the teacher envelope reduced to its declared fields and serialised
canonically (normalised answer fields win over the raw text). With
`--relabel-pool`, anomaly traces the teacher got wrong against the public label
are added back with the public label as target (no confidence/reason). `--anomaly-ratio R`
caps train-split anomaly 'normal' targets at R x the 'abnormal' ones (stable-hash order), and
`--exclude-tasks` drops whole tasks (ablations). `--relabel-tasks` extends the
repair to parsing (public template) and rca (public fault type).
`--max-per-shape` / `--task-caps` cap the train split per masked input shape and
per task. Resampled traces (`<id>#r<j>`) count as their original instance, so an
instance is never in the set twice. `--wrap-frac F` adds, for a stable-hash fraction F of the final train parsing
examples, a copy whose line sits under a header on its own line (e.g. "log entry:\n<line>"),
with the same target: benchmarks and users wrap lines this way, and the header is not
part of the line. Train/val split is a
stable hash of the instance id, so re-runs and different strategies agree on it.

Usage:
    python -m capstone.training.sft_data --filtered <all_tasks.jsonl> --out data/sft/<name>
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path
from typing import Any

from capstone.llm import parse_json_object, stable_seed
from capstone.training.tasks import load_task_specs, prompt_fields

ROOT = Path(__file__).resolve().parents[3]


def completion_json(task: str, record: dict[str, Any], envelope_keys: list[str]) -> str | None:
    """Canonical assistant target for one teacher trace, or None if unusable."""
    norm = record.get("output")
    if not norm:
        return None
    env = parse_json_object(record.get("raw_output") or "") or {}
    out: dict[str, Any] = {}
    for key in envelope_keys:
        if key in norm:
            out[key] = norm[key]
        elif key in env and env[key] not in (None, ""):
            out[key] = env[key]
    if not out:
        return None
    return json.dumps(out, ensure_ascii=False, separators=(", ", ": "))


def to_example(record: dict[str, Any], specs: dict[str, Any]) -> dict[str, Any] | None:
    task = record["task"]
    spec = specs.get(task)
    if spec is None:
        return None
    target = completion_json(task, record, list(spec.envelope))
    if target is None:
        return None
    meta = (record.get("meta") or {}).get("source_meta") or {}
    prompt = spec.render_messages(**prompt_fields(task, record["input"], meta))
    return {
        "prompt": prompt,
        "completion": [{"role": "assistant", "content": target}],
        "task": task,
        "dataset": record.get("dataset"),
        "instance_id": record["instance_id"],
        "teacher_model": (record.get("meta") or {}).get("model"),
        "machine_generated": True,
    }


RELABEL_TASKS = ("anomaly", "parsing", "rca")


def gt_target(record: dict[str, Any]) -> dict[str, Any] | None:
    """The public ground-truth answer as a task envelope, or None if there is none.

    Only the answer field is kept: the teacher's confidence / reason argued for
    a different answer, so they are not carried over.
    """
    gt, task = record.get("gt") or {}, record["task"]
    if task == "anomaly" and gt.get("label") in ("normal", "abnormal"):
        return {"label": gt["label"]}
    if task == "parsing" and isinstance(gt.get("template"), str) and gt["template"].strip():
        return {"template": " ".join(gt["template"].split())}
    if task == "rca" and isinstance(gt.get("fault"), str) and gt["fault"]:
        return {"fault": gt["fault"]}
    return None


def teacher_disagrees(record: dict[str, Any]) -> bool:
    """The teacher produced a valid answer that contradicts the public GT answer."""
    target, out = gt_target(record), record.get("output") or {}
    if target is None or not out:
        return False
    (key, want), = target.items()
    got = out.get(key)
    if key == "template":
        return " ".join((got or "").split()) != want
    return got != want


def relabeled_example(
    record: dict[str, Any], specs: dict[str, Any], tasks: tuple[str, ...] = ("anomaly",)
) -> dict[str, Any] | None:
    """Teacher disagreed with the public answer: train on the public answer.

    ``tasks`` limits which tasks are repaired (default anomaly only, the original
    behaviour). parsing uses the Loghub-2.0 template, rca the public fault type.
    """
    task = record["task"]
    if task not in tasks or task not in RELABEL_TASKS or not teacher_disagrees(record):
        return None
    target = gt_target(record)
    spec = specs[task]
    meta = (record.get("meta") or {}).get("source_meta") or {}
    return {
        "prompt": spec.render_messages(**prompt_fields(task, record["input"], meta)),
        "completion": [{"role": "assistant", "content": json.dumps(target, ensure_ascii=False)}],
        "task": task,
        "dataset": record.get("dataset"),
        "instance_id": record["instance_id"],
        "teacher_model": (record.get("meta") or {}).get("model"),
        "machine_generated": True,
        "relabeled_from_gt": True,
    }


def source_instance(record: dict[str, Any]) -> str:
    """Instance id a trace answers: resampled traces (``<id>#r<j>``) map to their original."""
    meta = (record.get("meta") or {}).get("source_meta") or {}
    return meta.get("resample_of") or record["instance_id"]


# Header labels a caller may put on their own line above the log line. In-line prefixes
# (timestamp, host, level) stay part of the line; a header line does not.
WRAP_HEADERS = ("log entry:", "log:", "Log line:", "log message:", "input:", "line:", "Log entry:")


def wrapped_example(ex: dict[str, Any], specs: dict[str, Any], record_input: str) -> dict[str, Any]:
    h = stable_seed("sft-wrap-header", ex["instance_id"])
    header = WRAP_HEADERS[h % len(WRAP_HEADERS)]
    lead = "\n" if (h // len(WRAP_HEADERS)) % 2 else ""
    spec = specs["parsing"]
    return {**ex, "prompt": spec.render_messages(**prompt_fields("parsing", f"{lead}{header}\n{record_input}")),
            "instance_id": f"{ex['instance_id']}#wrap", "augmentation": "header_wrap"}


def is_val(instance_id: str, val_frac: float) -> bool:
    return (stable_seed("sft-val", instance_id) % 10_000) < int(val_frac * 10_000)


def _anomaly_label(ex: dict[str, Any]) -> str | None:
    if ex["task"] != "anomaly":
        return None
    return json.loads(ex["completion"][0]["content"]).get("label")


def balance_anomaly(rows: list[dict[str, Any]], ratio: float) -> tuple[list[dict[str, Any]], int]:
    """Keep at most ratio x n_abnormal 'normal' anomaly targets (deterministic by instance id)."""
    n_abn = sum(1 for r in rows if _anomaly_label(r) == "abnormal")
    normals = sorted((r for r in rows if _anomaly_label(r) == "normal"),
                     key=lambda r: stable_seed("sft-balance", r["instance_id"]))
    keep = {id(r) for r in normals[: int(round(ratio * n_abn))]}
    out = [r for r in rows if _anomaly_label(r) != "normal" or id(r) in keep]
    return out, len(rows) - len(out)


def _shape_key(ex: dict[str, Any]) -> str:
    """Task + input with numbers/hex masked: near-identical log lines share a key."""
    from capstone.training.sources import input_key

    user = next((m["content"] for m in ex["prompt"] if m["role"] == "user"), "")
    return f"{ex['task']}|{input_key(user)}"


def cap_per_shape(rows: list[dict[str, Any]], cap: int) -> tuple[list[dict[str, Any]], int]:
    """Keep at most ``cap`` examples per (task, masked input) shape, deterministically."""
    order = sorted(rows, key=lambda r: stable_seed("sft-shape", r["instance_id"]))
    count: Counter[str] = Counter()
    keep: set[int] = set()
    for r in order:
        k = _shape_key(r)
        if count[k] < cap:
            count[k] += 1
            keep.add(id(r))
    out = [r for r in rows if id(r) in keep]
    return out, len(rows) - len(out)


def cap_per_task(rows: list[dict[str, Any]], caps: dict[str, int]) -> tuple[list[dict[str, Any]], int]:
    """Keep at most ``caps[task]`` examples of each capped task (stable-hash order)."""
    order = sorted(rows, key=lambda r: stable_seed("sft-taskcap", r["instance_id"]))
    count: Counter[str] = Counter()
    keep: set[int] = set()
    for r in order:
        t = r["task"]
        if t not in caps or count[t] < caps[t]:
            count[t] += 1
            keep.add(id(r))
    out = [r for r in rows if id(r) in keep]
    return out, len(rows) - len(out)


def parse_caps(spec: str) -> dict[str, int]:
    """'parsing=300,anomaly=250' -> {'parsing': 300, 'anomaly': 250}."""
    out: dict[str, int] = {}
    for part in (p.strip() for p in spec.split(",")):
        if part:
            k, _, v = part.partition("=")
            out[k.strip()] = int(v)
    return out


def build(
    filtered: Path,
    out_dir: Path,
    val_frac: float = 0.05,
    relabel_pool: Path | None = None,
    anomaly_ratio: float | None = None,
    exclude_tasks: tuple[str, ...] = (),
    relabel_tasks: tuple[str, ...] = ("anomaly",),
    max_per_shape: int | None = None,
    task_caps: dict[str, int] | None = None,
    wrap_frac: float = 0.0,
) -> dict[str, Any]:
    specs = load_task_specs()
    train, val, dropped, relabeled = [], [], 0, 0
    relabeled_per_task: Counter[str] = Counter()
    seen: set[str] = set()
    inputs: dict[str, str] = {}  # instance id -> raw input, for header-wrap copies
    with open(filtered) as f:
        for line in f:
            rec = json.loads(line)
            if rec["task"] in exclude_tasks:
                continue
            ex = to_example(rec, specs)
            if ex is None:
                dropped += 1
                continue
            # one example per source instance: a verified resample stands in for its original
            src = source_instance(rec)
            if src in seen:
                continue
            seen.add(src)
            (val if is_val(src, val_frac) else train).append(ex)
            inputs[ex["instance_id"]] = rec["input"]
    if relabel_pool is not None:
        # traces the label-agreement filter removed: keep the instance, use the public answer
        with open(relabel_pool) as f:
            for line in f:
                rec = json.loads(line)
                if source_instance(rec) in seen or rec["task"] in exclude_tasks:
                    continue
                ex = relabeled_example(rec, specs, relabel_tasks)
                if ex is None:
                    continue
                seen.add(source_instance(rec))
                relabeled_per_task[rec["task"]] += 1
                relabeled += 1
                (val if is_val(ex["instance_id"], val_frac) else train).append(ex)
    balanced_out = 0
    if anomaly_ratio is not None:
        train, balanced_out = balance_anomaly(train, anomaly_ratio)
    shape_capped = task_capped = 0
    if max_per_shape is not None:
        train, shape_capped = cap_per_shape(train, max_per_shape)
    if task_caps:
        train, task_capped = cap_per_task(train, task_caps)
    if wrap_frac > 0:  # extra copies, added after balancing/caps so they don't displace originals
        train += [wrapped_example(r, specs, inputs[r["instance_id"]]) for r in list(train)
                  if r["task"] == "parsing" and r["instance_id"] in inputs
                  and stable_seed("sft-wrap", r["instance_id"]) % 10_000 < int(wrap_frac * 10_000)]
    out_dir.mkdir(parents=True, exist_ok=True)
    for name, rows in (("train", train), ("val", val)):
        with open(out_dir / f"{name}.jsonl", "w") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
    stats = {
        "source": str(filtered),
        "val_frac": val_frac,
        "train": len(train),
        "val": len(val),
        "dropped_no_target": dropped,
        "relabel_pool": str(relabel_pool) if relabel_pool else None,
        "relabeled_from_gt": relabeled,
        "relabel_tasks": list(relabel_tasks),
        "relabeled_per_task": dict(relabeled_per_task),
        "max_per_shape": max_per_shape,
        "dropped_for_shape_cap": shape_capped,
        "task_caps": task_caps or {},
        "dropped_for_task_cap": task_capped,
        "exclude_tasks": list(exclude_tasks),
        "anomaly_ratio": anomaly_ratio,
        "anomaly_normal_dropped_for_balance": balanced_out,
        "wrap_frac": wrap_frac,
        "parsing_header_wrapped_train": sum(r.get("augmentation") == "header_wrap" for r in train),
        "anomaly_label_mix_train": dict(Counter(_anomaly_label(r) for r in train if r["task"] == "anomaly")),
        "anomaly_label_mix": dict(Counter(_anomaly_label(r) for r in train + val if r["task"] == "anomaly")),
        "train_per_task": dict(Counter(r["task"] for r in train)),
        "val_per_task": dict(Counter(r["task"] for r in val)),
    }
    (out_dir / "sft_manifest.json").write_text(json.dumps(stats, indent=2) + "\n")
    return stats


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--filtered", type=Path, required=True, help="filtered all_tasks.jsonl")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--val-frac", type=float, default=0.05)
    ap.add_argument("--relabel-pool", type=Path, default=None,
                    help="deduped pool (e.g. filtered/schema_dedup/all_tasks.jsonl): anomaly traces whose "
                         "teacher label disagrees with the public label are added with the public label")
    ap.add_argument("--anomaly-ratio", type=float, default=None,
                    help="cap train 'normal' anomaly targets at this multiple of the 'abnormal' ones")
    ap.add_argument("--wrap-frac", type=float, default=0.0,
                    help="add a header-wrapped copy of this fraction of train parsing examples")
    ap.add_argument("--exclude-tasks", default="", help="comma-separated tasks to leave out (ablations)")
    ap.add_argument("--relabel-tasks", default="anomaly",
                    help="comma-separated tasks repaired from --relabel-pool (anomaly, parsing, rca)")
    ap.add_argument("--max-per-shape", type=int, default=None,
                    help="cap train examples per (task, masked input) shape")
    ap.add_argument("--task-caps", default="", help="cap train examples per task, e.g. parsing=300,anomaly=250")
    args = ap.parse_args(argv)
    excl = tuple(t.strip() for t in args.exclude_tasks.split(",") if t.strip())
    rtasks = tuple(t.strip() for t in args.relabel_tasks.split(",") if t.strip())
    print(json.dumps(build(args.filtered, args.out, args.val_frac, args.relabel_pool,
                           args.anomaly_ratio, excl, rtasks, args.max_per_shape,
                           parse_caps(args.task_caps) or None, args.wrap_frac), indent=2))


if __name__ == "__main__":
    main()
