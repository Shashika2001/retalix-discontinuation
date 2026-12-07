#!/usr/bin/env bash
# scripts/smoke_test.sh - Build the image, start a throw-away container,
# call /health and /predict, check the answers, then remove the container.
#
#   RETALIX_DATA_DIR=/path/to/data ./scripts/smoke_test.sh
set -euo pipefail
cd "$(dirname "$0")/.."
: "${RETALIX_DATA_DIR:?set RETALIX_DATA_DIR to the folder holding ProductDetails.csv}"
IMAGE=retalix-discontinuation:smoke
PORT="${SMOKE_PORT:-8099}"
NAME="retalix-smoke-$$"

docker build -q -t "$IMAGE" . >/dev/null
docker run -d --rm --name "$NAME" -p "$PORT:8000" -v "$RETALIX_DATA_DIR:/data:ro" "$IMAGE" >/dev/null
trap 'docker rm -f "$NAME" >/dev/null 2>&1 || true' EXIT

for _ in $(seq 1 60); do curl -sf "localhost:$PORT/health" >/dev/null && break; sleep 1; done

echo "GET /health";  HEALTH=$(curl -sf "localhost:$PORT/health"); echo "$HEALTH"
echo "POST /predict"
PRED=$(curl -sf -X POST "localhost:$PORT/predict" -H 'Content-Type: application/json' \
  -d '{"ProductKey":8108,"CatEdition":95,"SpringSummer":false,"history":[{"WeeksOut":-13,"Status":"RO","SalePriceIncVAT":39.99,"ForecastPerWeek":180,"ActualsPerWeek":240}]}')
echo "$PRED"
echo "POST /predict with a missing field -> expect 422"
CODE=$(curl -s -o /dev/null -w '%{http_code}' -X POST "localhost:$PORT/predict" -H 'Content-Type: application/json' -d '{"ProductKey":8108}')
echo "$CODE"

echo "$HEALTH" | grep -q '"status":"ok"'
echo "$PRED"   | grep -q '"probability_discontinued"'
[ "$CODE" = 422 ]
echo "SMOKE TEST PASSED"
