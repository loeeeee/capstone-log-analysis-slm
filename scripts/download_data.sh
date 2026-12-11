#!/usr/bin/env bash
#
# Download datasets for the capstone project into data/raw/.
# All downloads are gitignored; this script is the single source of truth.
#
# Usage:
#   ./scripts/download_data.sh              # core tier (repos + small Loghub logs, ~60 MB)
#   ./scripts/download_data.sh --full       # core + HDFS_v1 + BGL (~235 MB compressed, ~2.2 GB extracted)
#   ./scripts/download_data.sh --huge       # full + Thunderbird (raw 29.6 GiB)
#   ./scripts/download_data.sh --only BGL,HDFS_v1
#   ./scripts/download_data.sh --list
#   ./scripts/download_data.sh --force      # re-download / re-clone everything
#
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
RAW_DIR="${ROOT_DIR}/data/raw"
ARCHIVE_DIR="${RAW_DIR}/_archives"
ZENODO_RECORD="https://zenodo.org/records/8196385/files"
FORCE=0
TIER="core"
ONLY=""

# name|tier|url  (tier: core | full | huge)
ZENODO_DATASETS=(
  "Apache|core|${ZENODO_RECORD}/Apache.tar.gz?download=1"
  "Linux|core|${ZENODO_RECORD}/Linux.tar.gz?download=1"
  "Proxifier|core|${ZENODO_RECORD}/Proxifier.tar.gz?download=1"
  "Zookeeper|core|${ZENODO_RECORD}/Zookeeper.tar.gz?download=1"
  "Mac|core|${ZENODO_RECORD}/Mac.tar.gz?download=1"
  "HealthApp|core|${ZENODO_RECORD}/HealthApp.tar.gz?download=1"
  "BGL|full|${ZENODO_RECORD}/BGL.zip?download=1"
  "HDFS_v1|full|${ZENODO_RECORD}/HDFS_v1.zip?download=1"
  "Thunderbird|huge|${ZENODO_RECORD}/Thunderbird.tar.gz?download=1"
)

# name|tier|git url
GIT_REPOS=(
  "loghub|core|https://github.com/logpai/loghub.git"
  "loghub-2.0|core|https://github.com/logpai/loghub-2.0.git"
  "logeval|core|https://github.com/LinDuoming/LogEval.git"
  "openrca|core|https://github.com/microsoft/OpenRCA.git"
  "racaeval|core|https://github.com/phamquiluan/RCAEval.git"
)

TIER_RANK=1
[ "${TIER}" = "full" ] && TIER_RANK=2
[ "${TIER}" = "huge" ] && TIER_RANK=3

log()  { printf '\033[1;34m[%s]\033[0m %s\n' "download_data" "$*"; }
warn() { printf '\033[1;33m[%s] WARN:\033[0m %s\n' "download_data" "$*"; }

tier_rank() {
  case "$1" in
    core) echo 1 ;;
    full) echo 2 ;;
    huge) echo 3 ;;
    *) echo 1 ;;
  esac
}

should_fetch() { # $1=name $2=tier
  if [ -n "${ONLY}" ]; then
    [[ ",${ONLY}," == *",$1,"* ]] && return 0 || return 1
  fi
  [ "$(tier_rank "$2")" -le "${TIER_RANK}" ]
}

extract_archive() { # $1=archive path $2=dest dir
  mkdir -p "$2"
  case "$1" in
    *.tar.gz|*.tgz) tar -xzf "$1" -C "$2" ;;
    *.tar)          tar -xf "$1" -C "$2" ;;
    *.zip)          unzip -qo "$1" -d "$2" ;;
    *) warn "unknown archive type: $1"; return 1 ;;
  esac
}

fetch_zenodo() { # $1=name $2=url
  local name="$1" url="$2" archive dest
  dest="${RAW_DIR}/${name}"
  if [ -d "${dest}" ] && [ -n "$(ls -A "${dest}" 2>/dev/null)" ] && [ "${FORCE}" -eq 0 ]; then
    log "${name}: already present, skipping"
    return 0
  fi
  mkdir -p "${ARCHIVE_DIR}"
  archive="${ARCHIVE_DIR}/$(basename "${url%%\?*}")"
  if [ "${FORCE}" -eq 1 ]; then rm -f "${archive}"; fi
  if [ ! -f "${archive}" ]; then
    log "${name}: downloading ${url}"
    curl -L --fail --retry 3 --retry-delay 2 --continue-at - --progress-bar -o "${archive}" "${url}"
  else
    log "${name}: resuming existing archive"
    curl -L --fail --retry 3 --retry-delay 2 --continue-at - -o "${archive}" "${url}" 2>/dev/null || true
  fi
  log "${name}: extracting to data/raw/${name}/"
  rm -rf "${dest}"
  extract_archive "${archive}" "${dest}"
}

fetch_repo() { # $1=name $2=url
  local name="$1" url="$2" dest="${RAW_DIR}/$1"
  if [ -d "${dest}/.git" ]; then
    if [ "${FORCE}" -eq 1 ]; then
      log "${name}: --force, re-cloning"
      rm -rf "${dest}"
    else
      log "${name}: already cloned, skipping (use --force to refresh)"
      return 0
    fi
  fi
  log "${name}: cloning ${url}"
  git clone --depth 1 "${url}" "${dest}"
}

list_datasets() {
  echo "Available datasets (tier | name):"
  for entry in "${ZENODO_DATASETS[@]}"; do
    IFS='|' read -r name tier url <<<"${entry}"
    printf '  %s | %s | %s\n' "${tier}" "${name}" "${url}"
  done
  for entry in "${GIT_REPOS[@]}"; do
    IFS='|' read -r name tier url <<<"${entry}"
    printf '  %s | %s | %s\n' "${tier}" "${name}" "${url}"
  done
}

# ---- args ----
while [ $# -gt 0 ]; do
  case "$1" in
    --full) TIER="full" ;;
    --huge) TIER="huge" ;;
    --only) shift; ONLY="${1:-}" ;;
    --force) FORCE=1 ;;
    --list) list_datasets; exit 0 ;;
    -h|--help) sed -n '2,15p' "$0"; exit 0 ;;
    *) echo "Unknown option: $1"; exit 1 ;;
  esac
  shift
done
TIER_RANK=$(tier_rank "${TIER}")

mkdir -p "${RAW_DIR}" "${ARCHIVE_DIR}"

for entry in "${GIT_REPOS[@]}"; do
  IFS='|' read -r name tier url <<<"${entry}"
  if should_fetch "${name}" "${tier}"; then fetch_repo "${name}" "${url}"; fi
done

# LogEval ships its benchmark JSONs in a nested zip; unpack them once.
if [ -d "${RAW_DIR}/logeval/static" ] && [ ! -d "${RAW_DIR}/logeval/dataset" ]; then
  log "logeval: extracting static/dataset.zip"
  unzip -qo "${RAW_DIR}/logeval/static/dataset.zip" -d "${RAW_DIR}/logeval"
fi

for entry in "${ZENODO_DATASETS[@]}"; do
  IFS='|' read -r name tier url <<<"${entry}"
  if should_fetch "${name}" "${tier}"; then fetch_zenodo "${name}" "${url}"; fi
done

log "done (tier: ${TIER}${ONLY:+, only: ${ONLY}}). See data/README.md for provenance."
