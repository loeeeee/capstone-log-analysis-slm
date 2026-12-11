#!/usr/bin/env bash
# CPU serving runs for the W7 Pareto study: for each GGUF, start llama-server, run the same
# eval sets the GPU runs use (student task prompts, greedy), then the end-to-end pipeline eval.
#
#   GGUFS="checkpoints/gguf/3b-sft-q4_k_m.gguf checkpoints/gguf/3b-sft-q8_0.gguf" ./scripts/run_pareto.sh
#
# Env: GGUFS (required), THREADS [24], PORT [8089], EVAL_LIMIT [100], ANOMALY_LIMIT [500], CTX [4096],
#      E2E_WINDOWS [10]. Single-stream (1 slot), so latency is per request, not throughput.
# THREADS: on the shared 96-vCPU dev LXC, 24 beat 48 (tg 24 vs 7 tok/s). OPENBLAS_NUM_THREADS must
# match: the nixpkgs build runs prompt processing through OpenBLAS (pp256 25 -> 128 tok/s).
# Run ids: cpu-<gguf name>_{logeval,logeval_anomaly,loghub20,nl2query}; list them in configs/pareto.yaml.
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
PY="${PY:-$ROOT/.venv/bin/python}"
: "${GGUFS:?set GGUFS}"
THREADS="${THREADS:-24}"
export OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-$THREADS}"
PORT="${PORT:-8089}"
EVAL_LIMIT="${EVAL_LIMIT:-100}"
ANOMALY_LIMIT="${ANOMALY_LIMIT:-500}"
E2E_WINDOWS="${E2E_WINDOWS:-10}"
CTX="${CTX:-4096}"
SERVER="$(command -v llama-server || echo "${LLAMA_CPP:-$HOME/src/llama.cpp}/build/bin/llama-server")"
[ -x "$SERVER" ] || { echo "error: llama-server not found" >&2; exit 1; }
URL="http://127.0.0.1:$PORT"

for gguf in $GGUFS; do
    name="$(basename "$gguf" .gguf)"
    echo "== $name =="
    "$SERVER" -m "$gguf" --port "$PORT" -t "$THREADS" -c "$CTX" --parallel 1 >"${LOG_DIR:-/tmp}/llama-$name.log" 2>&1 &
    pid=$!
    trap 'kill $pid 2>/dev/null || true' EXIT
    for _ in $(seq 1 120); do curl -sf "$URL/health" >/dev/null && break; sleep 1; done
    run=("$PY" -m capstone.eval.runner --predictor chat --base-url "$URL" --model "$name"
         --chat-prompt-style task --max-tokens 256 --seed 7 --max-retries 1)
    "${run[@]}" --tasks parsing,diagnosis,summary --set logeval --limit "$EVAL_LIMIT" --run-id "cpu-${name}_logeval"
    "${run[@]}" --tasks anomaly --set logeval --limit "$ANOMALY_LIMIT" --run-id "cpu-${name}_logeval_anomaly"
    "${run[@]}" --set loghub20_parsing --limit "$EVAL_LIMIT" --run-id "cpu-${name}_loghub20"
    "${run[@]}" --set nl2query --run-id "cpu-${name}_nl2query"
    "$PY" -m capstone.eval.e2e --backend openai --base-url "$URL" --model "$name" --windows "$E2E_WINDOWS" --run-id "cpu-$name"
    kill "$pid"; wait "$pid" 2>/dev/null || true
    trap - EXIT
done
