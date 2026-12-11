#!/bin/bash
# W4–5 post-training on one RTX A6000 (48 GB), the GPU type <slurm-account> can use (burst limit 2).
# Pipeline stages and scale come from env vars, passed through sbatch --export:
#
#   sbatch scripts/accre/post_training.slurm                                    # full pipeline, 1.5B
#   sbatch --export=ALL,BASE=Qwen/Qwen2.5-3B-Instruct scripts/accre/post_training.slurm
#   sbatch --time=00:45:00 --export=ALL,STAGES="sft_data sft eval_sft",EVAL_LIMIT=20,EPOCHS=0.05 \
#          scripts/accre/post_training.slurm                                    # smoke test
#
# See scripts/run_post_training.sh for the stage list and env vars.
#SBATCH --job-name=capstone-post
#SBATCH --partition=batch_gpu
#SBATCH --account=<slurm-account>
#SBATCH --gres=gpu:nvidia_rtx_a6000:1
#SBATCH --constraint=icelake   # torch segfaulted on amd_9965 (job 15154512); SFT hit "Illegal instruction" on zen3 gpu0301 (job 15228109)
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=24:00:00
#SBATCH --output=logs/%x-%j.out
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$HOME/capstone}"
mkdir -p logs

set +u   # site profile/module scripts reference unset variables
type setup_accre_software_stack &>/dev/null || source /etc/profile
setup_accre_software_stack
module load gcc python/3.12.4 arrow   # pyarrow (for datasets) comes from the arrow module, not pip
set -u
export VENV="${VENV:-$HOME/venvs/capstone}"
export PY="$VENV/bin/python"
export HF_HOME="${HF_HOME:-/nobackup/user/$USER/hf}"
export HF_HUB_OFFLINE="${HF_HUB_OFFLINE:-1}"           # models pre-fetched by setup_env.sh
export TOKENIZERS_PARALLELISM=false
export USE_HUB_KERNELS="${USE_HUB_KERNELS:-NO}"   # transformers 5 otherwise fetches Hub kernels at load time; jobs are offline

echo "job $SLURM_JOB_ID on $(hostname)  gpus=${CUDA_VISIBLE_DEVICES:-?}"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader
"$PY" -c "import torch; assert torch.cuda.is_available(), 'no CUDA'; print('cuda ok', torch.cuda.get_device_name(0))"

start=$(date +%s)
bash scripts/run_post_training.sh
echo "wall: $(( $(date +%s) - start ))s"
