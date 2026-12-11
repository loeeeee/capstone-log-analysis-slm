"""Teacher-data generation through the hosted gateway (or the offline mock).

Resumable: shards are JSONL under data/teacher/raw/<run_id>/<task>.jsonl and
already-generated instance ids are skipped on restart. Every trace carries full
provenance (model, prompt version, temperature, machine_generated=True).

Usage:
    python -m capstone.training.generate --config configs/teacher_generation.yaml
    python -m capstone.training.generate --mock --limit 400   # offline dry-run
"""

from __future__ import annotations

import argparse
import json
import random
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any

import yaml

from capstone.llm import ChatClient, MockChatClient, parse_json_object, stable_seed
from capstone.training import sources
from capstone.training.tasks import load_task_specs, normalize_answer, prompt_fields

ROOT = Path(__file__).resolve().parents[3]
DEFAULT_CONFIG = ROOT / "configs" / "teacher_generation.yaml"


def _load_config(path: Path) -> dict[str, Any]:
    return yaml.safe_load(path.read_text()) or {}


# --------------------------------------------------------------------- mock teacher


def _mock_reply(task: str, inst: dict[str, Any], rates: dict[str, float], seed_parts: tuple) -> str:
    """Deterministic simulated teacher with configurable failure modes."""
    def draw(name: str) -> bool:
        r = stable_seed(*seed_parts, name) / 0xFFFFFFFFFFFF
        return r < rates.get(name, 0.0)

    rs = stable_seed(*seed_parts) / 0xFFFFFFFFFFFF

    gt = inst.get("gt") or {}
    verbose = draw("verbose")
    malformed = draw("malformed")
    wrong = draw("wrong_label")
    style_drift = draw("style_drift")

    if task == "parsing":
        tpl = gt.get("template", inst["input"])
        if wrong:
            # style drift: mask too much (over-generalized template)
            tpl = "<*> " + " ".join(tpl.split()[:4]) + " <*>"
        env: dict[str, Any] = {"template": tpl}
    elif task == "anomaly":
        label = gt.get("label", "normal")
        if wrong:
            label = "abnormal" if label == "normal" else "normal"
        env = {"label": label, "confidence": 60 + int(rs * 39), "reason": "matches known fault pattern" if label == "abnormal" else "routine operational traffic"}
    elif task == "rca":
        fault = gt.get("fault", (inst.get("meta") or {}).get("candidates", ["unknown"])[0])
        if wrong:
            cands = (inst.get("meta") or {}).get("candidates") or [fault]
            fault = next((c for c in cands if c != fault), fault)
        env = {"fault": fault, "confidence": 55 + int(rs * 40)}
    elif task == "summary":
        lines = [ln for ln in inst["input"].splitlines() if ln.strip()]
        errs = [ln for ln in lines if "error" in ln.lower() or "fatal" in ln.lower()]
        head = (errs[0] if errs else lines[0]).strip()
        if style_drift:
            summary = (
                "In this detailed analysis I carefully examined every line of the provided window. "
                f"First, I noticed '{head[:80]}'. Then, continuing with exhaustive reasoning, the window "
                "shows repeated operational messages. Therefore, in conclusion, the summary is that the "
                "system emitted the messages shown above and no further action is obviously required."
            )
        else:
            summary = (
                f"Recurring pattern: {head[:120]}. "
                f"{len(errs)} error/fatal lines out of {len(lines)} in the window; "
                "the remaining lines are routine operational traffic."
            )
        env = {"summary": summary}
    elif task == "nl2query":
        q = (gt.get("query") or "SELECT COUNT(*) FROM logs").strip()
        if wrong:
            q = q.replace("COUNT(*)", "COUNT(LineId)").replace("Level = ", "Level LIKE ")
        env = {"query": q}
    else:
        env = {"answer": gt}

    if verbose:
        pre = (
            "Let me think step by step. I will inspect the input carefully, consider the "
            "semantics of each field, and then produce the final answer.\n\n"
        )
        env = {**env, "reason": env.get("reason", "") + " (after detailed analysis of every token)"}
    else:
        pre = ""

    if malformed:
        return pre + json.dumps(env, ensure_ascii=False)[:-3]
    if style_drift and task in ("parsing", "nl2query"):
        return pre + f"Here is my answer: {json.dumps(env, ensure_ascii=False)}"
    return pre + json.dumps(env, ensure_ascii=False)


# ------------------------------------------------------------------------ generation


def _sample_pool(
    pool: list[dict[str, Any]],
    per_task: dict[str, int],
    seed: int,
    exclude_ids: set[str] | None = None,
    prior_keys: Counter[str] | None = None,
    max_per_input_key: int | None = None,
) -> list[dict[str, Any]]:
    """Shuffle each task's pool and take ``per_task[task]`` instances.

    Expansion runs pass the instance ids and input keys of earlier runs: those
    ids are skipped, and with ``max_per_input_key`` no input shape
    (``sources.input_key``) is used more than that many times across runs.
    With the defaults this is the plain v1 sampler.
    """
    rng = random.Random(seed)
    exclude_ids = exclude_ids or set()
    counts: Counter[str] = Counter(prior_keys or {})
    by_task: dict[str, list[dict[str, Any]]] = {}
    for inst in pool:
        by_task.setdefault(inst["task"], []).append(inst)
    out: list[dict[str, Any]] = []
    for task, rows in sorted(by_task.items()):
        n = per_task.get(task, 0)
        if n <= 0:
            continue
        rng.shuffle(rows)
        taken = 0
        for inst in rows:
            if taken >= n:
                break
            if inst["instance_id"] in exclude_ids:
                continue
            if max_per_input_key is not None:
                k = f"{task}|{sources.input_key(inst['input'])}"
                if counts[k] >= max_per_input_key:
                    continue
                counts[k] += 1
            out.append(inst)
            taken += 1
    return out


def _prior_runs(run_ids: list[str]) -> tuple[set[str], Counter[str]]:
    """Instance ids and input-key counts already generated by earlier runs."""
    ids: set[str] = set()
    keys: Counter[str] = Counter()
    for rid in run_ids:
        d = ROOT / "data" / "teacher" / "raw" / rid
        if not d.is_dir():
            raise SystemExit(f"exclude_runs: {d} not found")
        for shard in d.glob("*.jsonl"):
            if shard.name == "usage.jsonl":
                continue
            with open(shard) as f:
                for line in f:
                    try:
                        rec = json.loads(line)
                    except json.JSONDecodeError:
                        continue
                    if "instance_id" not in rec or rec["instance_id"] in ids:
                        continue
                    ids.add(rec["instance_id"])
                    keys[f"{rec['task']}|{sources.input_key(rec['input'])}"] += 1
    return ids, keys


def _existing_ids(shard: Path) -> set[str]:
    if not shard.exists():
        return set()
    ids = set()
    with open(shard) as f:
        for line in f:
            try:
                ids.add(json.loads(line)["instance_id"])
            except (json.JSONDecodeError, KeyError):
                continue
    return ids


def generate_one(
    client: ChatClient,
    spec: Any,
    inst: dict[str, Any],
    temperature: float,
    max_tokens: int,
    json_mode: bool = True,
) -> dict[str, Any]:
    """One teacher call for one instance -> a provenance-carrying trace record.

    Gateway failures are returned as a record with ``output: None`` and
    ``meta.error`` set, so a long run records them and keeps going.
    """
    task = inst["task"]
    messages = spec.render_messages(**prompt_fields(task, inst["input"], inst.get("meta")))
    base = {
        "instance_id": inst["instance_id"],
        "task": task,
        "dataset": inst["dataset"],
        "input": inst["input"],
        "gt": inst.get("gt"),
    }
    created = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    try:
        result = client.chat(messages, temperature=temperature, max_tokens=max_tokens, json_mode=json_mode)
    except Exception as e:  # gateway failure: record and keep going
        return base | {
            "raw_output": None,
            "output": None,
            "meta": {
                "model": client.model,
                "prompt_version": spec.version,
                "temperature": temperature,
                "machine_generated": True,
                "error": str(e),
                "created": created,
            },
        }
    envelope = parse_json_object(result.text)
    cands = (inst.get("meta") or {}).get("candidates")
    answer = normalize_answer(task, envelope or {}, candidates=cands) if envelope else None
    return base | {
        "raw_output": result.text,
        "output": answer,
        "meta": {
            "model": result.model,
            "prompt_version": spec.version,
            "temperature": temperature,
            "machine_generated": True,
            "usage": result.usage,
            "latency_s": round(result.latency_s, 3),
            "created": created,
            "source_meta": inst.get("meta", {}),
        },
    }


def generate(
    config: dict[str, Any],
    mock: bool = False,
    limit: int | None = None,
    out_dir: Path | None = None,
) -> dict[str, Any]:
    seed = int(config.get("seed", 13))
    run_id = config.get("run_id") or time.strftime("%Y%m%d-%H%M%S")
    out_root = out_dir or (ROOT / "data" / "teacher" / "raw" / run_id)
    out_root.mkdir(parents=True, exist_ok=True)
    (out_root / "config_snapshot.yaml").write_text(yaml.safe_dump(config, sort_keys=False))

    specs = load_task_specs()
    tasks = config.get("tasks") or list(specs)
    pool = sources.build_pool(tasks=tasks, seed=seed, options=config.get("pool"))
    per_task = config.get("per_task") or {t: 200 for t in tasks}
    exclude_ids, prior_keys = _prior_runs(list(config.get("exclude_runs") or []))
    max_key = config.get("max_per_input_key")
    instances = _sample_pool(
        pool, per_task, seed, exclude_ids=exclude_ids, prior_keys=prior_keys,
        max_per_input_key=int(max_key) if max_key is not None else None,
    )
    if limit is not None:
        instances = instances[:limit]

    mock_rates = config.get("mock") or {}
    gen_cfg = config.get("generation") or {}
    temperature = float(gen_cfg.get("temperature", 0.7))
    max_tokens = int(gen_cfg.get("max_tokens", 1024))
    client: ChatClient
    if mock:
        client = MockChatClient()
    else:
        client = ChatClient(
            usage_log=out_root / "usage.jsonl",
            timeout=float(gen_cfg.get("timeout_s", 180)),
            max_retries=int(gen_cfg.get("max_retries", 5)),
        )

    stats: dict[str, dict[str, int]] = {}
    written = 0
    skipped = 0
    for inst in instances:
        task = inst["task"]
        shard = out_root / f"{task}.jsonl"
        if inst["instance_id"] in _existing_ids(shard):
            skipped += 1
            continue
        if mock:
            client.pending = _mock_reply(task, inst, mock_rates, (run_id, inst["instance_id"]))  # type: ignore[attr-defined]
        rec = generate_one(client, specs[task], inst, temperature, max_tokens, json_mode=not mock)
        with open(shard, "a") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        if rec["meta"].get("error"):
            stats.setdefault(task, {}).setdefault("error", 0)
            stats[task]["error"] += 1
            continue
        s = stats.setdefault(task, {})
        s["written"] = s.get("written", 0) + 1
        s["schema_ok"] = s.get("schema_ok", 0) + (1 if rec["output"] is not None else 0)
        written += 1

    summary = {
        "run_id": run_id,
        "out_dir": str(out_root),
        "mock": mock,
        "seed": seed,
        "requested": len(instances),
        "written": written,
        "skipped_existing": skipped,
        "per_task": stats,
    }
    (out_root / "generation_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    return summary


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    ap.add_argument("--mock", action="store_true", help="offline deterministic teacher (tests / dry-runs)")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--out-dir", type=Path, default=None)
    ap.add_argument("--run-id", type=str, default=None)
    args = ap.parse_args(argv)
    config = _load_config(args.config)
    if args.run_id:
        config["run_id"] = args.run_id
    summary = generate(config, mock=args.mock, limit=args.limit, out_dir=args.out_dir)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    sys.exit(main())
