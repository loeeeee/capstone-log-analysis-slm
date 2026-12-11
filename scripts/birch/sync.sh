#!/usr/bin/env bash
# Stage code + the data the post-training pipeline needs on birch, or pull results back.
# Same file set as scripts/accre/sync.sh.
#
#   ./scripts/birch/sync.sh push     # code (incl. uncommitted), eval sets, frozen split, SFT/DPO data, filtered pools
#   ./scripts/birch/sync.sh pull     # adapters + train summaries + eval and injection outputs back to this repo
#
# Env: BIRCH_HOST [birch]  BIRCH_DIR [Projects/slm-rca, relative to the remote home]
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT"
HOST="${BIRCH_HOST:-birch}"
DIR="${BIRCH_DIR:-Projects/slm-rca}"
RS=(rsync -az --info=stats1 --copy-links)

case "${1:-}" in
push)
    ssh "$HOST" "mkdir -p '$DIR'"
    git ls-files -z --cached --others --exclude-standard | "${RS[@]}" --from0 --files-from=- ./ "$HOST:$DIR/"
    "${RS[@]}" --relative \
        data/raw/logeval data/raw/loghub-2.0 data/splits \
        $( [ -d data/sft ] && echo data/sft ) $( [ -d data/dpo ] && echo data/dpo ) \
        "$HOST:$DIR/"
    if [ -d outputs/filter_ablation ]; then
        "${RS[@]}" --relative --include='*/' --include='all_tasks.jsonl' --include='ablation.*' --exclude='*' \
            outputs/filter_ablation "$HOST:$DIR/"
    fi
    ;;
pull)
    "${RS[@]}" --exclude='checkpoint-*' "$HOST:$DIR/checkpoints/" checkpoints/
    "${RS[@]}" "$HOST:$DIR/outputs/eval/" outputs/eval/
    "${RS[@]}" --ignore-existing "$HOST:$DIR/outputs/injection/" outputs/injection/
    [ "${2:-}" = "--with-dpo-data" ] && "${RS[@]}" "$HOST:$DIR/data/dpo/" data/dpo/
    ;;
*)
    echo "usage: $0 push|pull [--with-dpo-data]" >&2; exit 2 ;;
esac
