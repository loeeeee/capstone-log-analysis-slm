#!/usr/bin/env bash
# One-time environment setup on an ACCRE gateway (login node; light work only).
# ACCRE has no torch module: build a venv from the python module and pip-install
# CUDA wheels (driver lives on the GPU nodes). Models are pre-fetched here so
# compute jobs do not depend on egress.
#
#   ssh <vunetid>@login.accre.vu
#   cd ~/capstone && bash scripts/accre/setup_env.sh [Qwen/Qwen2.5-1.5B-Instruct Qwen/Qwen2.5-3B-Instruct]
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
VENV="${VENV:-$HOME/venvs/capstone}"
export HF_HOME="${HF_HOME:-/nobackup/user/$USER/hf}"   # model cache off the backed-up home quota

set +u   # site profile/module scripts reference unset variables
type setup_accre_software_stack &>/dev/null || source /etc/profile
setup_accre_software_stack
module load gcc python/3.12.4 arrow   # pyarrow (for datasets) comes from the arrow module, not pip
set -u
[ -d "$VENV" ] || python -m venv "$VENV"
# shellcheck disable=SC1091
source "$VENV/bin/activate"
pip install -q --upgrade pip
pip install -q torch            # default PyPI wheel = CUDA build; works on the A6000 nodes
pip install -q -e ".[dev,training,post]"
python - <<'EOF'
import torch, transformers, peft, trl
print("torch", torch.__version__, "cuda build", torch.version.cuda)
print("transformers", transformers.__version__, "peft", peft.__version__, "trl", trl.__version__)
EOF

mkdir -p "$HF_HOME"
MODELS=("$@")
[ ${#MODELS[@]} -eq 0 ] && MODELS=(Qwen/Qwen2.5-1.5B-Instruct)
for m in "${MODELS[@]}"; do
    python -c "from huggingface_hub import snapshot_download as s; print(s('$m'))"
done
echo "ok: venv=$VENV HF_HOME=$HF_HOME"
