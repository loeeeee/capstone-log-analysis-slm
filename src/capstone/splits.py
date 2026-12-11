"""Freeze the held-out test split before any teacher generation or filtering.

The split is taken over Loghub-2.0 2k *lines* (per system), because every
teacher-data source in this repo draws instances from those streams. LogEval
evaluation sets are never part of the teacher pool at all (eval-only).

Outputs (gitignored, under data/splits/):
    held_out_test.jsonl   one {"dataset","line_id"} per held-out line
    SPLITS_MANIFEST.json seed, fraction, counts, sha256 of the jsonl

Idempotent: re-running with the same seed/fraction is a no-op; a different
configuration raises unless --force is passed.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[2]
SPLITS_DIR = ROOT / "data" / "splits"
LOGHUB20 = ROOT / "data" / "raw" / "loghub-2.0" / "2k_dataset"


def _list_datasets() -> list[str]:
    return sorted(
        d.name
        for d in LOGHUB20.iterdir()
        if d.is_dir() and (d / f"{d.name}_2k.log_structured_corrected.csv").exists()
    )


def freeze_splits(
    seed: int = 13,
    fraction: float = 0.2,
    out_dir: Path = SPLITS_DIR,
    force: bool = False,
) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = out_dir / "SPLITS_MANIFEST.json"
    jsonl_path = out_dir / "held_out_test.jsonl"

    if manifest_path.exists() and not force:
        prev = json.loads(manifest_path.read_text())
        if prev.get("seed") == seed and abs(prev.get("fraction", 0) - fraction) < 1e-9:
            return prev
        raise SystemExit(
            f"Held-out split already frozen with seed={prev.get('seed')} fraction={prev.get('fraction')}; "
            "refusing to change it (pass --force to override, which invalidates comparability)."
        )

    rng_rows = []
    counts = {}
    for ds in _list_datasets():
        df = pd.read_csv(LOGHUB20 / ds / f"{ds}_2k.log_structured_corrected.csv", usecols=["LineId"])
        n = len(df)
        # Deterministic: sort by a hash of (seed, dataset, line_id) and take the first fraction.
        scored = pd.DataFrame(
            {
                "dataset": ds,
                "line_id": df["LineId"].astype(int),
            }
        )
        scored["h"] = [
            hashlib.sha256(f"{seed}:{ds}:{lid}".encode()).hexdigest() for lid in scored["line_id"]
        ]
        scored = scored.sort_values("h", kind="mergesort")
        k = max(1, int(round(n * fraction)))
        held = scored.head(k)[["dataset", "line_id"]]
        counts[ds] = {"total": n, "held_out": int(k)}
        rng_rows.append(held)

    all_held = pd.concat(rng_rows, ignore_index=True).sort_values(["dataset", "line_id"])
    with open(jsonl_path, "w") as f:
        for row in all_held.itertuples(index=False):
            f.write(json.dumps({"dataset": row.dataset, "line_id": int(row.line_id)}) + "\n")

    manifest = {
        "seed": seed,
        "fraction": fraction,
        "source": "loghub-2.0 2k structured (corrected GT)",
        "n_held_out": int(len(all_held)),
        "datasets": counts,
        "sha256": hashlib.sha256(jsonl_path.read_bytes()).hexdigest(),
        "note": "Frozen before teacher generation; never used for teacher data or filtering.",
    }
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")
    return manifest


def load_held_out(path: Path | None = None) -> set[tuple[str, int]]:
    p = path or (SPLITS_DIR / "held_out_test.jsonl")
    if not p.exists():
        return set()
    out: set[tuple[str, int]] = set()
    with open(p) as f:
        for line in f:
            rec = json.loads(line)
            out.add((rec["dataset"], int(rec["line_id"])))
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--seed", type=int, default=13)
    ap.add_argument("--fraction", type=float, default=0.2)
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--config", type=Path, default=None, help="optional YAML with seed/fraction")
    args = ap.parse_args()
    seed, fraction = args.seed, args.fraction
    if args.config and args.config.exists():
        cfg = yaml.safe_load(args.config.read_text()) or {}
        seed = args.seed if args.seed != 13 else int(cfg.get("seed", seed))
        fraction = args.fraction if args.fraction != 0.2 else float(cfg.get("held_out_fraction", fraction))
    manifest = freeze_splits(seed=seed, fraction=fraction, force=args.force)
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
