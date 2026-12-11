#!/usr/bin/env bash
# Hosted-LLM zero-shot reference run (W3): LogEval EN zero-shot sets through
# the teacher gateway, plus the held-out Loghub-2.0 parsing set and the
# nl2query micro-bench. Records the hosted reference the local SLM must chase.
#
# Usage:
#   ./scripts/run_zeroshot_reference.sh              # default: 300 items/task
#   ./scripts/run_zeroshot_reference.sh --limit 50
#   LIMIT=50 ./scripts/run_zeroshot_reference.sh
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PY="$ROOT/.venv/bin/python"
[ -x "$PY" ] || { echo "error: create .venv and pip install -e ." >&2; exit 1; }
LIMIT="${LIMIT:-300}"
RUN_ID="${RUN_ID:-zero_shot_reference}"
EXTRA=("$@")

echo "== LogEval EN zero-shot (parsing, anomaly, diagnosis, summary) =="
"$PY" -m capstone.eval.runner \
    --tasks parsing,anomaly,diagnosis,summary \
    --set logeval --lang english --shot zero_shot \
    --predictor chat --limit "$LIMIT" --seed 7 \
    --judge --judge-limit 50 \
    --run-id "$RUN_ID" "${EXTRA[@]}"

echo "== Held-out Loghub-2.0 parsing =="
"$PY" -m capstone.eval.runner \
    --set loghub20_parsing --predictor chat --limit "$LIMIT" --seed 7 \
    --run-id "${RUN_ID}_loghub20" "${EXTRA[@]}"

echo "== nl2query held-out micro-bench (executable gold) =="
"$PY" -m capstone.eval.runner \
    --set nl2query --predictor chat --seed 7 \
    --run-id "${RUN_ID}_nl2query" "${EXTRA[@]}"

echo
echo "Results: outputs/eval/${RUN_ID}/summary.md (+ _loghub20, _nl2query)"
