#!/usr/bin/env bash
# List the model aliases the LiteLLM gateway exposes to CAPSTONE_GATEWAY_API_KEY
# (internal open-weight models and public models alike). Use the ids printed
# here for CAPSTONE_TEACHER_MODEL / CAPSTONE_JUDGE_MODEL or configs/llm_gateway.yaml.
#
# Usage:
#   ./scripts/list_gateway_models.sh          # model ids, one per line
#   ./scripts/list_gateway_models.sh --info   # LiteLLM /model/info (provider, limits, cost)
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
BASE="${CAPSTONE_GATEWAY_BASE_URL:-$(sed -n 's/^base_url: *"\{0,1\}\([^"]*\)"\{0,1\}$/\1/p' "$ROOT/configs/llm_gateway.yaml")}"
BASE="${BASE%/}"
: "${CAPSTONE_GATEWAY_API_KEY:?set CAPSTONE_GATEWAY_API_KEY (shared gateway key)}"
AUTH="Authorization: Bearer $CAPSTONE_GATEWAY_API_KEY"

if [ "${1:-}" = "--info" ]; then
    curl -fsS -H "$AUTH" "$BASE/model/info"
else
    resp="$(curl -sS -H "$AUTH" -w '\n%{http_code}' "$BASE/v1/models")"
    code="${resp##*$'\n'}"; body="${resp%$'\n'*}"
    [ "$code" = 200 ] || { echo "error: HTTP $code from $BASE/v1/models: $body" >&2; exit 1; }
    printf '%s' "$body" | python3 -c 'import json,sys; [print(m["id"]) for m in json.load(sys.stdin)["data"]]'
fi
