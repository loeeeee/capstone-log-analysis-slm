#!/usr/bin/env bash
# One-time environment setup on birch (NixOS desktop, Radeon RX 7900 XT, gfx1100).
# PyTorch's ROCm wheels bundle their own ROCm user space; NixOS loads them through nix-ld.
# Safe to run while the GPU is busy: it installs and downloads only (no GPU work).
#
#   ssh birch
#   cd ~/Projects/slm-rca && bash scripts/birch/setup_env.sh [Qwen/Qwen2.5-1.5B-Instruct Qwen/Qwen2.5-3B-Instruct]
#
# Env: VENV [.venv]  TORCH_INDEX [https://download.pytorch.org/whl/rocm7.2]  PYVER [3.12]
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
VENV="${VENV:-.venv}"
TORCH_INDEX="${TORCH_INDEX:-https://download.pytorch.org/whl/rocm7.2}"
PYVER="${PYVER:-3.12}"   # torch ROCm wheels lag the newest CPython; birch's system python is 3.14

[ -d "$VENV" ] || uv venv --python "$PYVER" "$VENV"
export VIRTUAL_ENV="$PWD/$VENV"
uv pip install --index-url "$TORCH_INDEX" torch
uv pip install -e ".[dev,training,post,service]"
"$VENV/bin/python" - <<'PY'
import torch, transformers, peft, trl
print("torch", torch.__version__, "hip", torch.version.hip)
print("transformers", transformers.__version__, "peft", peft.__version__, "trl", trl.__version__)
PY

MODELS=("$@")
[ ${#MODELS[@]} -eq 0 ] && MODELS=(Qwen/Qwen2.5-1.5B-Instruct Qwen/Qwen2.5-3B-Instruct)
for m in "${MODELS[@]}"; do
    "$VENV/bin/python" -c "from huggingface_hub import snapshot_download as s; print(s('$m'))"
done
echo "ok: venv=$VENV"
