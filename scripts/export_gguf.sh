#!/usr/bin/env bash
# Merge a trained student and export GGUF quantizations for CPU serving (W7 Pareto).
#
#   BASE=Qwen/Qwen2.5-3B-Instruct NAME=3b-sft ADAPTERS="checkpoints/<sft>/adapter" ./scripts/export_gguf.sh
#
# Env: BASE, NAME, ADAPTERS (space-separated, stacking order), QUANTS [q4_k_m q8_0],
#      LLAMA_CPP [llama.cpp checkout for convert_hf_to_gguf.py; default ~/src/llama.cpp],
#      QUANTIZE [llama-quantize binary; default: on PATH, else $LLAMA_CPP/build/bin], PY [python with
#      torch + transformers 4.57 + peft + gguf, the versions llama.cpp's converter pins]
# Writes checkpoints/merged/$NAME (HF) and checkpoints/gguf/$NAME-{f16,<quant>}.gguf
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
PY="${PY:-$ROOT/.venv/bin/python}"
: "${BASE:?set BASE}" "${NAME:?set NAME}"
ADAPTERS="${ADAPTERS:-}"
QUANTS="${QUANTS:-q4_k_m q8_0}"
LLAMA_CPP="${LLAMA_CPP:-$HOME/src/llama.cpp}"
QUANTIZE="${QUANTIZE:-$(command -v llama-quantize || echo "$LLAMA_CPP/build/bin/llama-quantize")}"
[ -f "$LLAMA_CPP/convert_hf_to_gguf.py" ] || { echo "error: no llama.cpp checkout at $LLAMA_CPP" >&2; exit 1; }
[ -x "$QUANTIZE" ] || { echo "error: llama-quantize not found (build llama.cpp)" >&2; exit 1; }

MERGED="checkpoints/merged/$NAME"
args=(); for a in $ADAPTERS; do args+=(--adapter "$a"); done
"$PY" -m capstone.inference.export --base-model "$BASE" "${args[@]}" --out "$MERGED"
mkdir -p checkpoints/gguf
"$PY" "$LLAMA_CPP/convert_hf_to_gguf.py" "$MERGED" --outtype f16 --outfile "checkpoints/gguf/$NAME-f16.gguf"
for q in $QUANTS; do
    "$QUANTIZE" "checkpoints/gguf/$NAME-f16.gguf" "checkpoints/gguf/$NAME-$q.gguf" "$(echo "$q" | tr a-z A-Z)"
done
ls -la checkpoints/gguf/"$NAME"-*.gguf
