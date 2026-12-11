#!/bin/bash
# Injection-robustness eval of a GGUF served by llama.cpp (CPU), on an ACCRE batch node.
# Mirrors the local CPU runs: same llama.cpp commit, -c 8192 -np 1, --workers 1.
#
#   export GGUF=/nobackup/user/$USER/gguf/qwen2.5-3b-instruct-q4_k_m.gguf MODEL=qwen2.5-3b-instruct-q4_k_m \
#          RUN_ID=inj-base-3b-q4-long EVAL_ARGS="--tasks rca,summary --limit 8"
#   sbatch --export=ALL scripts/accre/injection.slurm
# (export in the shell: commas inside sbatch --export=VAR=... would split EVAL_ARGS)
#
# llama.cpp is built per CPU microarchitecture (GGML_NATIVE) under $LLAMA_ROOT/build-<arch>
# and reused by later jobs on the same arch.
#SBATCH --job-name=capstone-inj
#SBATCH --partition=batch
#SBATCH --account=<slurm-account>
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=24
#SBATCH --mem=32G
#SBATCH --time=12:00:00
#SBATCH --output=logs/%x-%j.out
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$HOME/capstone}"
mkdir -p logs

set +u   # site profile/module scripts reference unset variables
type setup_accre_software_stack &>/dev/null || source /etc/profile
setup_accre_software_stack
module load gcc python/3.12.4 arrow cmake
set -u
PY="${VENV:-$HOME/venvs/capstone}/bin/python"
: "${GGUF:?set GGUF}" "${MODEL:?set MODEL}" "${RUN_ID:?set RUN_ID}"
EVAL_ARGS="${EVAL_ARGS:-}"
LLAMA_ROOT="${LLAMA_ROOT:-/nobackup/user/$USER/llama.cpp}"
PORT="${PORT:-$((8100 + ${SLURM_JOB_ID:-0} % 800))}"
THREADS="${SLURM_CPUS_PER_TASK:-24}"

arch=$(gcc -march=native -Q --help=target 2>/dev/null | awk '/-march=/ && !a++ {print $2}')
build="$LLAMA_ROOT/build-$arch"
echo "job ${SLURM_JOB_ID:-?} on $(hostname)  arch=$arch  threads=$THREADS  port=$PORT"
if [ ! -x "$build/bin/llama-server" ]; then
    cmake -S "$LLAMA_ROOT" -B "$build" -DCMAKE_BUILD_TYPE=Release -DGGML_NATIVE=ON \
        -DLLAMA_CURL=OFF -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_EXAMPLES=OFF
    cmake --build "$build" -j "$THREADS" --target llama-server
fi
"$build/bin/llama-server" --version 2>&1 | tail -2

"$build/bin/llama-server" -m "$GGUF" --host 127.0.0.1 --port "$PORT" -t "$THREADS" -c 8192 -np 1 \
    > "logs/llama-server-${SLURM_JOB_ID:-x}.log" 2>&1 &
srv=$!
trap 'kill $srv 2>/dev/null || true' EXIT
for _ in $(seq 1 300); do curl -sf "localhost:$PORT/health" >/dev/null && break; sleep 1; done
curl -sf "localhost:$PORT/health" >/dev/null || { echo 'llama-server not up' >&2; exit 1; }

start=$(date +%s)
# shellcheck disable=SC2086
PYTHONPATH=src "$PY" -m capstone.eval.injection --backend openai --base-url "http://127.0.0.1:$PORT" \
    --model "$MODEL" --run-id "$RUN_ID" $EVAL_ARGS
echo "wall: $(( $(date +%s) - start ))s"
