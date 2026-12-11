#!/usr/bin/env bash
# Run any command on birch's 7900 XT as a transient user unit, logged to logs/<name>.log (the
# counterpart of run.sh for jobs that are not the post-training pipeline: injection, REFLEX evals).
#
#   bash scripts/birch/run_cmd.sh inj-3b-sft-dpo-s42-rcapolicy \
#       .venv/bin/python -m capstone.eval.injection --backend hf --base-model Qwen/Qwen2.5-3B-Instruct ...
#   tail -f logs/<name>.log   # "exit N wall Ns" marks the end; systemctl --user stop <name> to cancel
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
name="${1:?usage: run_cmd.sh NAME CMD...}"; shift
[ $# -gt 0 ] || { echo "usage: run_cmd.sh NAME CMD..." >&2; exit 2; }
MIN_FREE_GIB="${MIN_FREE_GIB:-16}"
.venv/bin/python - "$MIN_FREE_GIB" <<'PY'
import sys, torch
free = torch.cuda.mem_get_info()[0] / 2**30
sys.exit(0 if free >= float(sys.argv[1]) else f"only {free:.1f} GiB VRAM free (< {sys.argv[1]})")
PY
mkdir -p logs
cmd=$(printf '%q ' "$@")
systemd-run --user --collect --same-dir --unit="$name" \
    -E TOKENIZERS_PARALLELISM=false -E HF_HUB_OFFLINE=1 -E USE_HUB_KERNELS=NO -E PYTHONPATH=src \
    bash -c "s=\$(date +%s); $cmd > logs/$name.log 2>&1; rc=\$?; echo \"exit \$rc wall \$(( \$(date +%s) - s ))s\" >> logs/$name.log; exit \$rc"
echo "started $name"
echo "  log:  tail -f logs/$name.log"
