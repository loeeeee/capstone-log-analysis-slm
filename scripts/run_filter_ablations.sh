#!/usr/bin/env bash
# Run the volume-vs-compatibility filtering ablations over a raw teacher run.
#
# Usage: ./scripts/run_filter_ablations.sh [raw_dir] [out_dir]
#   defaults: data/teacher/raw/<run_id from config>  →  outputs/filter_ablation/<run_id>
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PY="$ROOT/.venv/bin/python"
[ -x "$PY" ] || { echo "error: create .venv and pip install -e ." >&2; exit 1; }
exec "$PY" -m capstone.training.ablate --config "$ROOT/configs/filter_ablations.yaml" "$@"
