#!/usr/bin/env bash
# Generate teacher data through the hosted gateway (or --mock offline).
#
# Usage:
#   ./scripts/generate_teacher_data.sh              # real gateway (needs CAPSTONE_GATEWAY_*)
#   ./scripts/generate_teacher_data.sh --mock       # offline deterministic dry-run
#   ./scripts/generate_teacher_data.sh --limit 100  # quick smoke on the real gateway
#
# Requires ./scripts/freeze_splits.sh to have been run first.
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PY="$ROOT/.venv/bin/python"
[ -x "$PY" ] || { echo "error: create .venv and pip install -e ." >&2; exit 1; }
[ -f "$ROOT/data/splits/held_out_test.jsonl" ] || {
    echo "held-out split missing; run ./scripts/freeze_splits.sh first" >&2
    exit 1
}
exec "$PY" -m capstone.training.generate --config "$ROOT/configs/teacher_generation.yaml" "$@"
