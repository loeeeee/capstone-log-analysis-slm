#!/usr/bin/env bash
# Stage code + the small data subset the post-training pipeline needs on ACCRE,
# or pull results back. Run from a machine whose SSH key ACCRE accepts.
#
#   ./scripts/accre/sync.sh push     # code, eval sets, frozen split, SFT/DPO data, filtered pools
#   ./scripts/accre/sync.sh pull     # adapters + train summaries + eval and injection outputs back to this repo
#
# Env: ACCRE_HOST [<vunetid>@login.accre.vu]  ACCRE_DIR [/home/<vunetid>/capstone]
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT"
HOST="${ACCRE_HOST:-<vunetid>@login.accre.vu}"
DIR="${ACCRE_DIR:-/home/<vunetid>/capstone}"
# Reuse a 2FA'd master connection if one is open (ACCRE asks for Okta on every new login):
#   ssh -fN -M -S ~/.ssh/cm-accre -o ControlPersist=12h <vunetid>@login.accre.vu
CM="${ACCRE_CM:-$HOME/.ssh/cm-accre}"
SSH=(ssh); [ -S "$CM" ] && SSH=(ssh -S "$CM")
ssh() { command "${SSH[@]}" "$@"; }
RS=(rsync -az --info=stats1 --copy-links -e "${SSH[*]}")

case "${1:-}" in
push)
    ssh "$HOST" "mkdir -p '$DIR'"
    # code/configs incl. uncommitted, minus gitignored (.env, .venv, checkpoints, data)
    git ls-files -z --cached --others --exclude-standard | "${RS[@]}" --from0 --files-from=- ./ "$HOST:$DIR/"
    # data the pipeline reads (~50 MB): eval sets, Loghub-2.0 2k, frozen split, SFT/DPO sets
    "${RS[@]}" --relative \
        data/raw/logeval data/raw/loghub-2.0 data/splits \
        $( [ -d data/sft ] && echo data/sft ) $( [ -d data/dpo ] && echo data/dpo ) \
        "$HOST:$DIR/"
    # filtered teacher pools (input to sft_data and failure mining)
    if [ -d outputs/filter_ablation ]; then
        "${RS[@]}" --relative --include='*/' --include='all_tasks.jsonl' --include='ablation.*' --exclude='*' \
            outputs/filter_ablation "$HOST:$DIR/"
    fi
    ;;
pull)
    "${RS[@]}" --exclude='checkpoint-*' "$HOST:$DIR/checkpoints/" checkpoints/
    "${RS[@]}" "$HOST:$DIR/outputs/eval/" outputs/eval/
    # injection runs on GPU nodes (inj-teacher, inj-3b-sft); --ignore-existing keeps local runs
    "${RS[@]}" --ignore-existing "$HOST:$DIR/outputs/injection/" outputs/injection/
    [ "${2:-}" = "--with-dpo-data" ] && "${RS[@]}" "$HOST:$DIR/data/dpo/" data/dpo/
    ;;
*)
    echo "usage: $0 push|pull [--with-dpo-data]" >&2; exit 2 ;;
esac
