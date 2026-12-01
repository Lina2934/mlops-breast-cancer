#!/usr/bin/env bash
# Rollback manuel vers la version précédemment en production.
set -euo pipefail
PREV="$(cat deploy/.previous_version 2>/dev/null || echo v1)"
echo "==> Rollback vers bc-api:${PREV}"
API_TAG="$PREV" docker compose up -d --no-build api
for i in $(seq 1 30); do curl -fs localhost:8000/health >/dev/null 2>&1 && break; sleep 1; done
python3 deploy/smoke_test.py --expect "$PREV"
cp deploy/.current_version deploy/.previous_version 2>/dev/null || true
echo "$PREV" > deploy/.current_version
echo "==> OK : bc-api:${PREV} restauré"
