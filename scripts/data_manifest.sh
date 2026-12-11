#!/usr/bin/env bash
# Regenerate data/MANIFEST.txt (pinned repo SHAs + archive checksums).
set -euo pipefail
ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
OUT="${ROOT_DIR}/data/MANIFEST.txt"
{
  echo "# Data provenance manifest - generated $(date -u +%Y-%m-%dT%H:%M:%SZ)"
  echo "# Sources: see data/README.md"
  echo
  echo "[git repos]"
  for d in "${ROOT_DIR}"/data/raw/*/; do
    if [ -d "${d}/.git" ]; then
      printf '%s %s %s\n' "$(basename "${d}")" \
        "$(git -C "${d}" rev-parse HEAD)" \
        "$(git -C "${d}" remote get-url origin)"
    fi
  done
  echo
  echo "[archives]"
  sha256sum "${ROOT_DIR}"/data/raw/_archives/* 2>/dev/null || true
} > "${OUT}"
echo "wrote ${OUT}"
