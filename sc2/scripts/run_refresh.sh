#!/usr/bin/env bash
# Daily SC2 refresh: pull latest aligulac matches + rebuild features +
# fetch Polymarket events + retrain artifact. Called by paper-sc2-refresh.timer.
set -euo pipefail
cd "$(dirname "$0")/.."

PYTHON="${PYTHON:-/opt/paper-rapm/.venv/bin/python}"
mkdir -p logs

echo "=== run_refresh START $(date -u +%FT%TZ) ==="

echo "[1/7] fetch_aligulac (incremental from last cached match)"
"$PYTHON" scripts/fetch_aligulac.py

echo "[2/7] build_base_dataframe"
"$PYTHON" scripts/build_base_dataframe.py

echo "[3/7] build_form"
"$PYTHON" scripts/build_form.py

echo "[4/7] build_h2h"
"$PYTHON" scripts/build_h2h.py

echo "[5/7] fetch_polymarket (gamma events + clob prices)"
"$PYTHON" scripts/fetch_polymarket.py

echo "[6/7] build_pm_features"
"$PYTHON" scripts/build_pm_features.py

echo "[7/7] train_artifact (CatBoost rating-only + iso + α/γ)"
"$PYTHON" scripts/train_artifact.py

echo "=== run_refresh DONE $(date -u +%FT%TZ) ==="
