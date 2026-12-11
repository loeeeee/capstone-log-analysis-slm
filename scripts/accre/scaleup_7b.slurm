#!/bin/bash
# W8 7B scale-up, launched from the Visualization Portal when the gateway refuses SSH:
# unpack the bundle from scripts/accre/bundle.sh, fetch Qwen2.5-7B-Instruct into the HF cache
# (compute nodes have egress), then sbatch the three seeds of the 3B recipe (VARIANT=bal,
# SFT+DPO) on Qwen2.5-7B-Instruct with the unchanged post_training.slurm.
#
#   portal: upload ~/capstone-accre.tar.gz (Files), then Job Composer > New Job > From Path
#           with this file's directory, and Submit. Log: logs/scaleup-7b-<jobid>.out
#
# Env: BUNDLE [~/capstone-accre.tar.gz; skipped if missing]  BASE [Qwen/Qwen2.5-7B-Instruct]
#      SEEDS [42 13 21; the first also runs eval_base]  SUBMIT [1; 0 = unpack + fetch only]
#      HF_HOME [~/hf: /nobackup was over quota on 2026-12-08 and the 7B shards came down as 79-byte stubs]
#      CONSTRAINT [icelake: gpu0301, which "zen3|icelake" also matches, died with "Illegal instruction"
#                  in SFT (job 15228109); every earlier good run was on an icelake node, gpu0070-0078]
#SBATCH --job-name=scaleup-7b
#SBATCH --partition=batch
#SBATCH --account=<slurm-account>
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=02:00:00
#SBATCH --output=%x-%j.out
set -euo pipefail
REPO="${REPO:-$HOME/capstone}"
BUNDLE="${BUNDLE:-$HOME/capstone-accre.tar.gz}"
BASE="${BASE:-Qwen/Qwen2.5-7B-Instruct}"
SEEDS="${SEEDS:-42 13 21}"
mkdir -p "$REPO/logs"
exec > >(tee -a "$REPO/logs/scaleup-7b-${SLURM_JOB_ID:-local}.out") 2>&1
echo "job ${SLURM_JOB_ID:-local} on $(hostname) $(date -Is)"

if [ -f "$BUNDLE" ]; then
    tar xzf "$BUNDLE" -C "$REPO"
    echo "unpacked $BUNDLE ($(du -h "$BUNDLE" | cut -f1))"
fi
cd "$REPO"
sha256sum data/sft/compatibility_style-bal/*.jsonl outputs/filter_ablation/filter-ablation-v1/filtered/compatibility/all_tasks.jsonl

set +u
type setup_accre_software_stack &>/dev/null || source /etc/profile
setup_accre_software_stack
module load gcc python/3.12.4 arrow
set -u
export HF_HOME="${HF_HOME:-$HOME/hf}"
accre_storage 2>/dev/null | grep -i -E "nobackup|home" || true
"$HOME/venvs/capstone/bin/python" -c "from huggingface_hub import snapshot_download as s; print(s('$BASE'))"
mdir="$HF_HOME/hub/models--$(echo "$BASE" | sed 's#/#--#')"
du -shL "$mdir"
gib=$(( $(du -sbL "$mdir" | cut -f1) >> 30 ))
[ "$gib" -ge 10 ] || { echo "error: $BASE is only ${gib} GiB on disk: incomplete download (quota?)" >&2; exit 1; }
scontrol show node gpu0301 2>/dev/null | grep -o 'AvailableFeatures=[^ ]*' || true

[ "${SUBMIT:-1}" = "1" ] || exit 0
# a clean environment for the GPU jobs: drop this job's SLURM_* settings
for v in $(env | grep -o '^SLURM_[A-Z_]*'); do unset "$v"; done
# Later seeds start 10 min after the first one does: the first writes the shared datasets cache
# (HF_HOME/datasets). Seeds 42 and 13 started together on 2026-12-08, and seed 13 died with a bus
# error while building the train set (job 15228134), most likely reading a cache file being rewritten.
first=""
for s in $SEEDS; do
    stages='sft eval_sft mine dpo eval_dpo'
    dep=()
    if [ -z "$first" ]; then stages='sft eval_base eval_sft mine dpo eval_dpo'; else dep=(--dependency="after:$first+10"); fi
    id=$(sbatch --parsable --job-name="cap-7b-s$s" --constraint="${CONSTRAINT:-icelake}" "${dep[@]}" \
        --export=ALL,VARIANT=bal,SEED="$s",BASE="$BASE",STAGES="$stages" scripts/accre/post_training.slurm)
    echo "seed $s: job $id"
    [ -n "$first" ] || first="$id"
done
squeue -u "$USER"
