"""Self-consistency resampling of teacher disagreements.

The label-agreement filter drops every trace where the teacher's answer
contradicts the public ground truth. For the classification tasks (anomaly,
rca) a single sample at temperature 0.7 is a noisy read of what the teacher
"believes", so this module asks the teacher again ``k`` times on exactly those
instances, with the same prompt and decoding.

Each new sample is written as its own trace (``<instance_id>#r<j>``) into a
separate run dir, with ``meta.resample_of`` and ``meta.sample_idx`` pointing
back at the original. The ablation then pools this run with the originals, so
the usual filters decide what survives: a resample that agrees with the
public label passes ``label_agreement``; repeated identical answers for the
same input are collapsed by ``dedup``. ``consistency`` reports, per original
instance, how many of the ``k`` resamples agreed with the ground truth, which
is also stored in ``resample_consistency.json`` for weighting or analysis.

Usage:
    python -m capstone.training.resample --config configs/teacher_resample_v3.yaml
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path
from typing import Any

import yaml

from capstone.llm import ChatClient
from capstone.training import ablate
from capstone.training import filters as F
from capstone.training.generate import _existing_ids, generate_one
from capstone.training.tasks import load_task_specs

ROOT = Path(__file__).resolve().parents[3]
DEFAULT_CONFIG = ROOT / "configs" / "teacher_resample_v3.yaml"


def _gt_answer(rec: dict[str, Any]) -> str | None:
    gt = rec.get("gt") or {}
    return gt.get("label") or gt.get("fault") or gt.get("template")


def _teacher_answer(rec: dict[str, Any]) -> str | None:
    out = rec.get("output") or {}
    ans = out.get("label") or out.get("fault") or out.get("template")
    return " ".join(ans.split()) if isinstance(ans, str) else None


def agrees(rec: dict[str, Any]) -> bool:
    g, o = _gt_answer(rec), _teacher_answer(rec)
    return g is not None and o is not None and " ".join(g.split()) == o


def select_disagreements(records: list[dict[str, Any]], tasks: list[str]) -> list[dict[str, Any]]:
    """Schema-valid, deduplicated traces of ``tasks`` whose answer contradicts the GT."""
    ctx = F.build_context(records, with_drain=False, with_nl2=False)
    kept, _ = F.apply_filters(records, ["schema_valid", "dedup"], ctx)
    return [r for r in kept if r["task"] in tasks and _gt_answer(r) is not None and not agrees(r)]


def resample_instances(origs: list[dict[str, Any]], k: int) -> list[dict[str, Any]]:
    """Generation instances for ``k`` new samples of each original trace."""
    out = []
    for rec in origs:
        src_meta = (rec.get("meta") or {}).get("source_meta") or {}
        for j in range(1, k + 1):
            out.append({
                "instance_id": f"{rec['instance_id']}#r{j}",
                "task": rec["task"],
                "dataset": rec["dataset"],
                "input": rec["input"],
                "gt": rec.get("gt"),
                "meta": src_meta | {"resample_of": rec["instance_id"], "sample_idx": j},
            })
    return out


def consistency(origs: list[dict[str, Any]], samples: list[dict[str, Any]]) -> dict[str, Any]:
    """Per original instance: resamples agreeing with GT, and the overall distribution."""
    by_orig: dict[str, list[dict[str, Any]]] = {}
    for s in samples:
        src = ((s.get("meta") or {}).get("source_meta") or {}).get("resample_of")
        if src:
            by_orig.setdefault(src, []).append(s)
    per: dict[str, dict[str, Any]] = {}
    for rec in origs:
        rs = by_orig.get(rec["instance_id"], [])
        per[rec["instance_id"]] = {
            "task": rec["task"],
            "n": len(rs),
            "agree": sum(agrees(s) for s in rs),
        }
    dist: Counter[str] = Counter()
    for v in per.values():
        dist[f"{v['task']}:{v['agree']}/{v['n']}"] += 1
    return {"per_instance": per, "distribution": dict(sorted(dist.items()))}


def run(config: dict[str, Any], out_dir: Path | None = None, limit: int | None = None) -> dict[str, Any]:
    run_id = config["run_id"]
    out_root = out_dir or (ROOT / "data" / "teacher" / "raw" / run_id)
    out_root.mkdir(parents=True, exist_ok=True)
    (out_root / "config_snapshot.yaml").write_text(yaml.safe_dump(config, sort_keys=False))

    raw_dirs = [Path(d) if Path(d).is_absolute() else ROOT / d for d in config["source_runs"]]
    records = [r for d in raw_dirs for r in ablate._load_raw(d)]
    tasks = list(config.get("tasks") or ["anomaly", "rca"])
    k = int(config.get("samples", 2))
    origs = select_disagreements(records, tasks)
    cap = config.get("max_originals_per_task")
    if cap is not None:
        per: Counter[str] = Counter()
        capped = []
        for r in origs:  # stable pool order, so a resumed run picks the same originals
            if per[r["task"]] < int(cap):
                per[r["task"]] += 1
                capped.append(r)
        origs = capped
    instances = resample_instances(origs, k)
    if limit is not None:
        instances = instances[:limit]

    gen = config.get("generation") or {}
    temperature = float(gen.get("temperature", 0.7))
    max_tokens = int(gen.get("max_tokens", 4096))
    client = ChatClient(
        usage_log=out_root / "usage.jsonl",
        timeout=float(gen.get("timeout_s", 300)),
        max_retries=int(gen.get("max_retries", 5)),
    )
    specs = load_task_specs()
    written = errors = skipped = 0
    for inst in instances:
        shard = out_root / f"{inst['task']}.jsonl"
        if inst["instance_id"] in _existing_ids(shard):
            skipped += 1
            continue
        rec = generate_one(client, specs[inst["task"]], inst, temperature, max_tokens)
        with open(shard, "a") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        errors += int(bool(rec["meta"].get("error")))
        written += 1

    samples = [r for r in ablate._load_raw(out_root) if r.get("output") is not None]
    cons = consistency(origs, samples)
    (out_root / "resample_consistency.json").write_text(json.dumps(cons, indent=2) + "\n")
    summary = {
        "run_id": run_id,
        "out_dir": str(out_root),
        "originals": len(origs),
        "originals_per_task": dict(Counter(r["task"] for r in origs)),
        "samples_per_original": k,
        "requested": len(instances),
        "written": written,
        "errors": errors,
        "skipped_existing": skipped,
        "resamples_agreeing_with_gt": sum(agrees(s) for s in samples),
        "resamples_total": len(samples),
        "consistency": cons["distribution"],
    }
    (out_root / "generation_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    return summary


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    ap.add_argument("--out-dir", type=Path, default=None)
    ap.add_argument("--limit", type=int, default=None)
    args = ap.parse_args(argv)
    config = yaml.safe_load(args.config.read_text())
    print(json.dumps(run(config, out_dir=args.out_dir, limit=args.limit), indent=2))


if __name__ == "__main__":
    sys.exit(main())
