#!/usr/bin/env bash
# Daily SC2 paper-trade settle. Pulls fresh aligulac matches (so yesterday's
# results are in) + rebuilds base + settles any open BETs against the
# aligulac result (with PM-resolution fallback for upstream lag).
# Called by paper-sc2-settle.timer.
set -euo pipefail
cd "$(dirname "$0")/.."

PYTHON="${PYTHON:-/opt/paper-rapm/.venv/bin/python}"
mkdir -p logs

echo "=== run_settle START $(date -u +%FT%TZ) ==="

echo "[1/3] fetch_aligulac (latest matches)"
"$PYTHON" scripts/fetch_aligulac.py

echo "[2/3] build_base_dataframe (refreshed)"
"$PYTHON" scripts/build_base_dataframe.py

echo "[3/3] settle_paper"
"$PYTHON" scripts/settle_paper.py

echo "=== run_settle DONE $(date -u +%FT%TZ) ==="
