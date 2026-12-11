#!/usr/bin/env bash
# Pack the file set `sync.sh push` sends into one tarball, for when the gateway refuses SSH
# from this machine and the only way in is the Visualization Portal (https://viz.accre.vu).
# Upload it with the portal's Files app to ~ and unpack it in the portal's shell:
#
#   ./scripts/accre/bundle.sh [out.tar.gz]          # default /tmp/capstone-accre.tar.gz
#   # portal shell:  mkdir -p ~/capstone && tar xzf ~/capstone-accre.tar.gz -C ~/capstone
#
# Results come back the same way: tar them on ACCRE (see docs/accre/accre_cluster_resources.md §12)
# and download the tarball with the Files app.
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT"
OUT="$(realpath -m "${1:-/tmp/capstone-accre.tar.gz}")"
list="$(mktemp)"; trap 'rm -f "$list"' EXIT

# code/configs incl. uncommitted, minus gitignored (.env, .venv, checkpoints, data)
git ls-files -z --cached --others --exclude-standard > "$list"
# data the pipeline reads: eval sets, Loghub-2.0 2k, frozen split, SFT/DPO sets
for d in data/raw/logeval data/raw/loghub-2.0 data/splits data/sft data/dpo; do
    [ -d "$d" ] && find "$d" -type f -print0 >> "$list"
done
# filtered teacher pools (input to sft_data and failure mining)
[ -d outputs/filter_ablation ] && find outputs/filter_ablation -type f \
    \( -name all_tasks.jsonl -o -name 'ablation.*' \) -print0 >> "$list"

tar czf "$OUT" --null --dereference -T "$list"
echo "$OUT  $(du -h "$OUT" | cut -f1)  $(tr -cd '\0' < "$list" | wc -c) files"
