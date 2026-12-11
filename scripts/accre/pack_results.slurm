#!/bin/bash
# Pack run results into ~/capstone-results-<MATCH>.tar.gz for download with the portal's Files app,
# the portal-only counterpart of `sync.sh pull`. Same file set: adapters + train summaries (no
# intermediate checkpoint-*), eval outputs, DPO pairs, limited to runs whose name contains MATCH.
#
#   portal: Job Composer > New Job > From Path with this file's directory, Submit;
#   then download ~/capstone-results-<MATCH>.tar.gz and `tar xzf` it at the repo root.
#
# Env: MATCH [qwen2.5-7b]
#SBATCH --job-name=pack-results
#SBATCH --partition=batch
#SBATCH --account=<slurm-account>
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=2G
#SBATCH --time=00:30:00
#SBATCH --output=%x-%j.out
set -euo pipefail
MATCH="${MATCH:-qwen2.5-7b}"
cd "$HOME/capstone"
out="$HOME/capstone-results-$MATCH.tar.gz"
shopt -s nullglob
paths=(checkpoints/*"$MATCH"* outputs/eval/*"$MATCH"* data/dpo/*"$MATCH"*)
[ ${#paths[@]} -gt 0 ] || { echo "error: nothing matches $MATCH" >&2; exit 1; }
tar czf "$out" --exclude='checkpoint-*' "${paths[@]}"
ls -la "$out"
tar tzf "$out" | wc -l
