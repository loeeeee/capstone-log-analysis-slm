#!/bin/bash
# Serve the teacher (Qwen3.8-Flash-Next on Strata, installed by strata_setup.slurm) on this
# node's loopback, then run the teacher-dependent command(s) in CMD against it. Server and
# client share the job, so nothing crosses nodes and the job ends when the work does.
#
# The capstone LLM client reads CAPSTONE_GATEWAY_*: they are pointed at the local server here,
# so the existing commands run unchanged.
#
#   # injection reference on the teacher
#   sbatch --export=ALL,CMD='python -m capstone.eval.injection --backend openai --limit 30 --run-id inj-teacher' \
#          scripts/accre/strata_teacher.slurm
#   # smoke test: one request, then exit
#   sbatch --time=01:00:00 --export=ALL,CMD=smoke scripts/accre/strata_teacher.slurm
#
# The judge model defaults to the teacher here (deepseek-v4-flash is gateway-only): set
# CAPSTONE_JUDGE_MODEL only if another judge is served, and say which judge scored REFLEX.
#SBATCH --job-name=strata-teacher
#SBATCH --partition=batch_gpu
#SBATCH --account=<slurm-account>
#SBATCH --gres=gpu:nvidia_rtx_a6000:1
#SBATCH --constraint="zen3|icelake"
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16   # the A6000 nodes allow at most 16 CPUs per GPU; production gives Strata 48, so decode is slower
#SBATCH --mem=220G   # 98 GB of experts + the 54 GB n-gram table (--ple-io ram, chosen by setup on a 503 GB node) + headroom
#SBATCH --time=24:00:00
#SBATCH --output=logs/%x-%j.out
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$HOME/capstone}"
mkdir -p logs
: "${CMD:?set CMD to the command to run against the teacher (or CMD=smoke)}"

STRATA_HOME="${STRATA_HOME:-$HOME/strata/Strata}"
PORT="${PORT:-$((18000 + ${SLURM_JOB_ID:-0} % 1000))}"   # per-job so co-located jobs do not clash; the job key guards it
TEACHER_MODEL="${TEACHER_MODEL:-qwen3.8-flash-next}"     # same alias the gateway used, kept in provenance
STARTUP_S="${STARTUP_S:-2700}"                           # until /health reports loaded: 147 GiB come from nobackup

set +u
type setup_accre_software_stack &>/dev/null || source /etc/profile
setup_accre_software_stack
module load gcc/13.3 cudacore/.12.9.1 python/3.12.4 arrow   # runtime libs as at build time; arrow for the capstone venv
set -u
VENV="${VENV:-$HOME/venvs/capstone}"
# shellcheck disable=SC1091
source "$VENV/bin/activate"

echo "job ${SLURM_JOB_ID:-?} on $(hostname)  port=$PORT"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
free -g | head -2

# Run config written by setup (strata-<family>-<model>.json). The server is started directly rather than
# through setup's run-*.sh, which hard-codes --port 8080 and --open; the config file is left untouched.
CFG="$(ls -1 "$STRATA_HOME"/strata-unsloth-ud-q5_k_xl.json 2>/dev/null || ls -1 "$STRATA_HOME"/strata-*.json | head -1)"
[ -f "$CFG" ] || { echo "error: no Strata run config in $STRATA_HOME; run strata_setup.slurm" >&2; exit 1; }

# A throwaway key per job; with a key set the server requires it on /v1/* (other users share the node).
API_KEY="sk-local-$(head -c 16 /dev/urandom | od -An -tx1 | tr -d ' \n')"

LOG="logs/strata-server-${SLURM_JOB_ID:-$$}.log"
(cd "$STRATA_HOME" && STRATA_API_KEY="$API_KEY" exec .venv/bin/python serve/server.py \
    --engine strata --config "$CFG" --host 127.0.0.1 --port "$PORT") >"$LOG" 2>&1 &
SERVER=$!
cleanup() { kill "$SERVER" 2>/dev/null || true; wait "$SERVER" 2>/dev/null || true; }
trap cleanup EXIT

# /health answers as soon as the API is bound; "loaded" turns true once the model is in memory.
echo "waiting for the model to load (log: $LOG)"
t0=$(date +%s)
until curl -sf "http://127.0.0.1:$PORT/health" | grep -q '"loaded": *true'; do
    kill -0 "$SERVER" 2>/dev/null || { echo "error: server exited during startup" >&2; tail -40 "$LOG" >&2; exit 1; }
    [ $(( $(date +%s) - t0 )) -lt "$STARTUP_S" ] || { echo "error: not loaded after ${STARTUP_S}s" >&2; tail -40 "$LOG" >&2; exit 1; }
    sleep 15
done
curl -sf "http://127.0.0.1:$PORT/health" | grep -q '"api_key": *true' || { echo "error: server is not enforcing the API key" >&2; exit 1; }
echo "server loaded after $(( $(date +%s) - t0 ))s: $(curl -sf "http://127.0.0.1:$PORT/health")"

export CAPSTONE_GATEWAY_BASE_URL="http://127.0.0.1:$PORT"
export CAPSTONE_GATEWAY_API_KEY="$API_KEY"
export CAPSTONE_TEACHER_MODEL="$TEACHER_MODEL"
export CAPSTONE_JUDGE_MODEL="${CAPSTONE_JUDGE_MODEL:-$TEACHER_MODEL}"

start=$(date +%s)
if [ "$CMD" = smoke ]; then
    python - <<'PY'
from capstone.llm.client import ChatClient
r = ChatClient().chat([{"role": "user", "content": 'Reply with the JSON {"ok": true} and nothing else.'}], max_tokens=512)
print("model:", r.model, "| latency_s:", round(r.latency_s, 1), "| text:", r.text[:200])
PY
else
    bash -c "$CMD"
fi
echo "wall: $(( $(date +%s) - start ))s"
