#!/usr/bin/env bash
# Déploie une version de l'API (image bc-api:<tag>) puis vérifie santé + inférence.
# En cas d'échec du smoke test → rollback automatique vers la version précédente.
#   ./deploy/deploy.sh v2
set -euo pipefail
TAG="${1:?usage: deploy.sh <tag>}"
STATE=deploy/.current_version
PREV="$(cat "$STATE" 2>/dev/null || echo v1)"

echo "==> Déploiement bc-api:${TAG} (version actuelle : ${PREV})"
API_TAG="$TAG" docker compose up -d --no-build api

for i in $(seq 1 30); do
  curl -fs localhost:8000/health >/dev/null 2>&1 && break; sleep 1
done

if python3 deploy/smoke_test.py --expect "$TAG"; then
  echo "$PREV" > deploy/.previous_version
  echo "$TAG"  > "$STATE"
  echo "==> OK : bc-api:${TAG} en production"
else
  echo "!! Smoke test KO → rollback automatique vers ${PREV}"
  API_TAG="$PREV" docker compose up -d --no-build api
  exit 1
fi
