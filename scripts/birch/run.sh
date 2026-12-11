#!/usr/bin/env bash
# Run the post-training pipeline on birch's 7900 XT, detached in tmux, logged to logs/.
# Takes the same env vars as scripts/run_post_training.sh (BASE, VARIANT, SEED, STAGES, ...).
# Refuses to start if less than MIN_FREE_GIB of VRAM is free (birch is also a desktop).
#
#   VARIANT=bal SEED=21 BASE=Qwen/Qwen2.5-3B-Instruct STAGES='sft eval_sft mine dpo eval_dpo' \
#       bash scripts/birch/run.sh
#   tail -f logs/<name>.log   # name is printed; systemctl --user stop <name> to cancel
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
export PY="${PY:-$PWD/.venv/bin/python}"
export TOKENIZERS_PARALLELISM=false
export HF_HUB_OFFLINE="${HF_HUB_OFFLINE:-1}"           # models pre-fetched by setup_env.sh
export USE_HUB_KERNELS="${USE_HUB_KERNELS:-NO}"
MIN_FREE_GIB="${MIN_FREE_GIB:-16}"

"$PY" - "$MIN_FREE_GIB" <<'PY'
import sys, torch
free = torch.cuda.mem_get_info()[0] / 2**30
need = float(sys.argv[1])
print(f"vram free {free:.1f} GiB")
sys.exit(0 if free >= need else f"only {free:.1f} GiB VRAM free (< {need}); close GPU apps or set MIN_FREE_GIB")
PY

mkdir -p logs
name="post-$(basename "${BASE:-Qwen2.5-1.5B}" | tr 'A-Z.' 'a-z-')${VARIANT:+-$VARIANT}${SEED:+-s$SEED}-$(date +%m%d-%H%M)"
# Transient user unit: survives the SSH session, but not a logout (Linger=no on birch).
envargs=()
for v in BASE TAG ABLATION STRATEGY RELABEL_POOL ANOMALY_RATIO EVAL_SETS EVAL_TAG WRAP_FRAC EXCLUDE_TASKS \
         VARIANT EPOCHS EVAL_LIMIT MINE_LIMIT MINE_SAMPLES EVAL_BATCH RELABEL_TASKS MAX_PER_SHAPE TASK_CAPS \
         TEACHER_PAIRS EXTRA_PAIRS DPO_SUFFIX SEED GRPO_POOL GRPO_MAX_STEPS STAGES PY TOKENIZERS_PARALLELISM HF_HUB_OFFLINE USE_HUB_KERNELS; do
    [ -n "${!v+x}" ] && envargs+=(-E "$v")
done
systemd-run --user --collect --same-dir --unit="$name" "${envargs[@]}" \
    bash -c "s=\$(date +%s); bash scripts/run_post_training.sh > logs/$name.log 2>&1; rc=\$?; echo \"exit \$rc wall \$(( \$(date +%s) - s ))s\" >> logs/$name.log; exit \$rc"
echo "started $name"
echo "  log:  tail -f logs/$name.log"
echo "  stop: systemctl --user stop $name"
