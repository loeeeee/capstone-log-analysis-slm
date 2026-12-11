#!/usr/bin/env bash
# Reproduce the published Drain parser baseline on Loghub-2k with the official
# Loghub-2.0 benchmark harness, then compare against the published RQ2 table.
#
# Reference: Jiang et al., "A Large-scale Evaluation for Log Parsing Techniques:
# How Far are We?", ISSTA 2024 — published numbers in
# data/raw/loghub-2.0/RQs_experiments/RQ2/effectiveness_results.csv (Drain, 2k column).
#
# Usage: ./scripts/reproduce_parser_baseline.sh
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
VENV="$ROOT/.venv"
BENCH="$ROOT/data/raw/loghub-2.0/benchmark/evaluation"
PY="$VENV/bin/python"

if [ ! -d "$ROOT/data/raw/loghub-2.0/2k_dataset" ]; then
    echo "error: Loghub-2.0 not found; run ./scripts/download_data.sh first" >&2
    exit 1
fi

if [ ! -x "$PY" ]; then
    uv venv "$VENV" --python python3
fi
uv pip install --python "$PY" -q numpy pandas scipy tqdm chardet natsort regex

echo "== Running official Loghub-2.0 Drain harness on 2k datasets (-otc) =="
( cd "$BENCH" && "$PY" Drain_eval.py -otc )

echo
echo "== Comparing with published RQ2 numbers =="
"$PY" "$ROOT/scripts/compare_loghub20_drain.py"
