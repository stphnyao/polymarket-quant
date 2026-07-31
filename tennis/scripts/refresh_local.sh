#!/usr/bin/env bash
# Daily Sackmann refresh + feature parquet rebuild.
# Called by paper-tennis-refresh.timer (daily at ~15:00 UTC, before pretip).
set -euo pipefail
cd "$(dirname "$0")/.."

# Resolve Python: prefer this project's .venv, fall back to paper-rapm's
# venv, then system python3. Same pattern as paper-rapm/paper-mlb.
PY="${PYTHON:-$( [[ -x .venv/bin/python ]] && echo .venv/bin/python \
                  || ([[ -x /opt/paper-rapm/.venv/bin/python ]] \
                        && echo /opt/paper-rapm/.venv/bin/python \
                        || echo python3) )}"
PYTHON="$PY"
export PYTHON

echo "=== refresh_local START $(date -u +%FT%TZ) ==="

# 1. Sackmann data — git pull both repos, re-parse to parquet
echo "[1/10] fetch_historical (Sackmann ATP + WTA)"
$PYTHON scripts/fetch_historical.py

# 2. Base canonical-ordered dataframe
echo "[2/10] build_base_dataframe"
$PYTHON scripts/build_base_dataframe.py

# 3. Feature parquets in dependency order
echo "[3/10] build_elo"
$PYTHON scripts/build_elo.py
echo "[4/10] build_rolling_form"
$PYTHON scripts/build_rolling_form.py
echo "[5/10] build_h2h"
$PYTHON scripts/build_h2h.py
echo "[6/10] build_fatigue"
$PYTHON scripts/build_fatigue.py
echo "[7/10] build_serve_features"
$PYTHON scripts/build_serve_features.py
echo "[7b/10] build_injury_proxy"
$PYTHON scripts/build_injury_proxy.py
echo "[7c/10] build_motivation_features (retained for future use)"
$PYTHON scripts/build_motivation_features.py

# 4. PM data + join to Sackmann matches (required by train_artifact's
#    assemble_features). Fetch is idempotent; cheap if pretip already
#    ran in the last few hours.
#    Bug caught 2026-05-12: refresh was failing daily on missing
#    pm_features.parquet because build_pm_features.py was never run.
echo "[8/10] fetch_polymarket (refresh active events + new clob prices)"
$PYTHON scripts/fetch_polymarket.py --phase 3 --skip-closed
$PYTHON scripts/fetch_polymarket.py --phase 4
echo "[9/10] build_pm_features (join PM events to Sackmann matches)"
$PYTHON scripts/build_pm_features.py

# 5. Retrain artifact DAILY — walk-forward OOF cal panel rebuilds with
#    each new day's settled PM data. This is the closest production
#    approximation to the online walk-forward methodology that proved
#    most rigorous in eval. Cost: ~2-3 min per tour.
echo "[10/10] train_artifact (daily walk-forward retrain)"
$PYTHON scripts/train_artifact.py

echo "=== refresh_local DONE $(date -u +%FT%TZ) ==="
