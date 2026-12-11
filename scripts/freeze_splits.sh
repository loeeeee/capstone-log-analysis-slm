#!/usr/bin/env bash
# Freeze the held-out test split (idempotent). MUST run before any teacher
# generation or filtering so the test set can never leak into training data.
#
# Usage: ./scripts/freeze_splits.sh [--force]
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PY="$ROOT/.venv/bin/python"
[ -x "$PY" ] || { echo "error: run 'uv venv .venv && uv pip install -e .'" >&2; exit 1; }
exec "$PY" -m capstone.splits "$@"
