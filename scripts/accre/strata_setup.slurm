#!/bin/bash
# One-time install of the teacher (Qwen3.8-Flash-Next on Strata) on ACCRE, so teacher-dependent
# runs no longer need the internal LiteLLM gateway, which ACCRE cannot reach.
#
# Same pins as production (internal deployment config): Strata v0.2.10,
# unsloth UD-Q5_K_XL, int8 KV. Production is ROCm on an RX 7900 XT; this is the CUDA build on
# an RTX A6000 (sm_86). Same weights and decoding, different kernels: outputs can differ in
# the last bits, so a re-run is the same teacher, not a bit-identical one.
#
# --build compiles the engine from the pinned checkout, as production does (setup picks the arch from the
# detected card: sm_86). Without it setup fetches the latest release's prebuilt engine instead, which is not
# the pinned version and stalled on ACCRE (job 15167217).
# Runs on a GPU node because setup measures the card, RAM and PCIe link. It also downloads
# 147.4 GiB of GGUF shards into STRATA_DATA (nobackup: 186 GiB quota).
#
#   sbatch scripts/accre/strata_setup.slurm
#   sbatch --export=ALL,STRATA_VERSION=v0.2.10 scripts/accre/strata_setup.slurm
#SBATCH --job-name=strata-setup
#SBATCH --partition=batch_gpu
#SBATCH --account=<slurm-account>
#SBATCH --gres=gpu:nvidia_rtx_a6000:1
#SBATCH --constraint="zen3|icelake"
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=160G   # setup sizes RAM use from the whole node (503 GB), not this limit; see strata_teacher.slurm
#SBATCH --time=08:00:00
#SBATCH --output=logs/%x-%j.out
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$HOME/capstone}"
mkdir -p logs

STRATA_VERSION="${STRATA_VERSION:-v0.2.10}"
STRATA_HOME="${STRATA_HOME:-$HOME/strata/Strata}"          # checkout + engine build + run config
STRATA_DATA="${STRATA_DATA:-/nobackup/user/$USER/strata-data}"  # GGUF shards, packs
STRATA_CONTEXT="${STRATA_CONTEXT:-32768}"   # teacher prompts are short; production uses 262144
export CUDAARCHS="${CUDAARCHS:-86}"         # CMake default arch: A6000 = Ampere sm_86 (Strata defaults to RTX 50)

set +u
type setup_accre_software_stack &>/dev/null || source /etc/profile
setup_accre_software_stack
module load gcc/13.3 cmake cudacore/.12.9.1 python/3.12.4   # C++20, CMake, nvcc 12.9 (A6000 driver 580 supports it)
set -u
export CC=gcc CXX=g++ CUDAHOSTCXX=g++
export PATH="$HOME/.local/bin:$PATH"
# Standalone uv binary: ACCRE's pip mirror has no uv wheel, so pip builds it from Rust source (~30+ min).
command -v uv >/dev/null || curl -LsSf https://astral.sh/uv/install.sh | env UV_NO_MODIFY_PATH=1 sh

echo "job ${SLURM_JOB_ID:-?} on $(hostname)"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader
nvcc --version | tail -1
free -g | head -2
df -h "$(dirname "$STRATA_DATA")" | tail -1

mkdir -p "$(dirname "$STRATA_HOME")" "$STRATA_DATA"
if [ ! -d "$STRATA_HOME/.git" ]; then
    git clone https://github.com/Niko1221/Strata.git "$STRATA_HOME"
fi
git -C "$STRATA_HOME" fetch -q --tags
git -C "$STRATA_HOME" checkout -qf "$STRATA_VERSION"
git -C "$STRATA_HOME" describe --tags --always

cd "$STRATA_HOME"
start=$(date +%s)
./setup.sh \
    --family unsloth \
    --model UD-Q5_K_XL \
    --context "$STRATA_CONTEXT" \
    --kv int8 \
    --data-dir "$STRATA_DATA" \
    --build \
    --yes \
    --no-start
echo "setup wall: $(( $(date +%s) - start ))s"
ls -1 "$STRATA_HOME"/strata-*.json "$STRATA_HOME"/run-*.sh 2>/dev/null || {
    echo "error: setup wrote no run config / run script" >&2; exit 1; }
du -sh "$STRATA_DATA"
