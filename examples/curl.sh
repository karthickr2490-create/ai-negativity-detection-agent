#!/usr/bin/env sh
set -eu

API_URL="${NEGATIVITY_AGENT_URL:-http://localhost:8000/v1/analyze}"

if [ -n "${NEGATIVITY_AGENT_API_KEY:-}" ]; then
  AUTH_HEADER="-H X-API-Key:${NEGATIVITY_AGENT_API_KEY}"
else
  AUTH_HEADER=""
fi

# shellcheck disable=SC2086
curl --fail-with-body   -X POST "$API_URL"   -H "Content-Type: application/json"   $AUTH_HEADER   --data-binary @examples/request.json
