#!/usr/bin/env bash
# deploy_local.sh - Gate, then build and start the API with docker compose.
#
#   export RETALIX_DATA_DIR=/path/to/folder/with/the/csv/files
#   ./deploy_local.sh
#
# Stops BEFORE building if the evaluation gate fails (evaluate.py exits 1).
set -euo pipefail
cd "$(dirname "$0")"
PY="${PYTHON:-python}"

: "${RETALIX_DATA_DIR:?set RETALIX_DATA_DIR to the folder holding the coursework CSV files}"

echo "== 1/3 tests"
"$PY" -m pytest -q -p no:warnings

echo "== 2/3 evaluation gate"
if [ -f data/processed/features.parquet ]; then
  "$PY" evaluate.py
else
  echo "data/processed/features.parquet missing: re-checking the saved report (run python -m src.prepare for a full check)"
  "$PY" evaluate.py --gate-only
fi

echo "== 3/3 build and start"
docker compose up --build -d
for _ in $(seq 1 60); do
  if curl -sf "http://127.0.0.1:${SERVE_PORT:-8000}/health"; then echo; echo "API is up on port ${SERVE_PORT:-8000}"; exit 0; fi
  sleep 2
done
echo "API did not become healthy; see: docker compose logs api" >&2
exit 1
