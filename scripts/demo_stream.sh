#!/usr/bin/env bash
# Live-ingestion demo: serve a GGUF on CPU, start the analysis API with --stream, and replay a
# contiguous BGL slice into POST /stream/lines at each rate in RATES (lines/s; "ts" = the log's own
# timestamps at SPEEDUP). Each replay waits for the backlog to drain. The API is restarted per
# rate, so template caches and counters start cold every time.
#
#   GGUF=checkpoints/gguf/3b-sft-dpo-s42-q8_0.gguf RATES="ts 6 45" ./scripts/demo_stream.sh
#
# Env: GGUF (required), RATES [ts 6 45], SPEEDUP [1], START [74000], LINES [2000], THREADS [24],
#      LLM_PORT [8095], API_PORT [8002], WINDOW_LINES [200], WINDOW_SECONDS [30], MAX_PENDING [20]
# Writes outputs/stream/stream-<gguf name>-<rate>/{metrics.json,windows.jsonl}.
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
PY="${PY:-$ROOT/.venv/bin/python}"
: "${GGUF:?set GGUF}"
RATES="${RATES:-ts 6 45}"
SPEEDUP="${SPEEDUP:-1}"
START="${START:-74000}"
LINES="${LINES:-2000}"
THREADS="${THREADS:-24}"
export OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-$THREADS}"
LLM_PORT="${LLM_PORT:-8095}"
API_PORT="${API_PORT:-8002}"
SERVER="$(command -v llama-server || echo "${LLAMA_CPP:-$HOME/src/llama.cpp}/build/bin/llama-server")"
[ -x "$SERVER" ] || { echo "error: llama-server not found" >&2; exit 1; }
name="$(basename "$GGUF" .gguf)"

pids=()
cleanup() { kill "${pids[@]}" 2>/dev/null || true; }
trap cleanup EXIT
"$SERVER" -m "$GGUF" --alias "$name" --host 127.0.0.1 --port "$LLM_PORT" -t "$THREADS" -c 4096 --parallel 1 \
    >"${LOG_DIR:-/tmp}/llama-stream-$name.log" 2>&1 &
pids+=($!)
for _ in $(seq 1 120); do curl -sf "http://127.0.0.1:$LLM_PORT/health" >/dev/null && break; sleep 1; done

for rate in $RATES; do
    "$PY" -m capstone.api --backend openai --base-url "http://127.0.0.1:$LLM_PORT" --model "$name" --api-key none \
        --stream --window-lines "${WINDOW_LINES:-200}" --window-seconds "${WINDOW_SECONDS:-30}" \
        --max-pending-windows "${MAX_PENDING:-20}" --port "$API_PORT" >"${LOG_DIR:-/tmp}/api-stream-$name-$rate.log" 2>&1 &
    api=$!
    for _ in $(seq 1 60); do curl -sf "http://127.0.0.1:$API_PORT/health" >/dev/null && break; sleep 1; done
    if [ "$rate" = ts ]; then sched=(--speedup "$SPEEDUP"); tag="ts${SPEEDUP}x"; else sched=(--rate "$rate"); tag="rate$rate"; fi
    "$PY" -m capstone.eval.stream_replay --url "http://127.0.0.1:$API_PORT" --start "$START" --lines "$LINES" \
        "${sched[@]}" --run-id "stream-$name-$tag"
    kill "$api"; wait "$api" 2>/dev/null || true
done
