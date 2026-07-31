#!/usr/bin/env bash
# Daily OE refresh + feature parquet rebuild for LoL.
# Called by paper-lol-refresh.timer (daily ~15:00 UTC, before evening pretip).
#
# IMPORTANT: This does NOT retrain the LightGBM model — v9 cadence sweep
# proved that per-patch / weekly retraining hurts. The production artifact
# (production_artifact.pkl) is frozen and refreshed manually via
# build_production_artifact.py.
#
# What IS refreshed daily:
#   - OE current-year CSV (Drive download)
#   - oe_games.parquet (concat)
#   - oe_games_clean.parquet (12-row→1-row collapse)
#   - series.parquet (canonical-ordered)
#   - player_elo.parquet + series_elo.parquet (walk-forward Elo update)
#   - features.parquet + telemetry_features.parquet
#   - lol_player_career_features.parquet (walk-forward starter career)
#   - feature_matrix.parquet (final joined view, base 86 feats)
#   - feature_matrix_v8b.parquet (104 feats — for v8c predict_today)

set -euo pipefail
cd "$(dirname "$0")/.."

# Resolve Python: prefer this project's .venv, fall back to paper-rapm's
# venv, then system python3. Fixed 2026-05-20.
PY="${PYTHON:-$( [[ -x .venv/bin/python ]] && echo .venv/bin/python \
                  || ([[ -x /opt/paper-rapm/.venv/bin/python ]] \
                        && echo /opt/paper-rapm/.venv/bin/python \
                        || echo python3) )}"
PYTHON="$PY"
export PYTHON
echo "=== refresh_local START $(date -u +%FT%TZ) ==="

# 1. Pull current-year OE CSV (Drive download)
echo "[1/8] fetch_historical (current year only)"
CURRENT_YEAR=$(date +%Y)
$PYTHON scripts/fetch_historical.py --years "$CURRENT_YEAR"

# 2. Build base + Elo
echo "[2/8] build_base_dataframe"
$PYTHON scripts/build_base_dataframe.py

echo "[3/8] build_player_rating"
$PYTHON scripts/build_player_rating.py

# 3. Derived features
echo "[4/8] build_features"
$PYTHON scripts/build_features.py

echo "[5/8] build_telemetry_features"
$PYTHON scripts/build_telemetry_features.py

# 4. Re-join feature_matrix.parquet WITHOUT retraining models. Just need
#    the matrix shape current for predict_today.
echo "[6/8] regenerate feature_matrix (no retrain, --skip ALL)"
$PYTHON scripts/train_artifact.py --skip ET_BAG,LOGREG,ET,CATBOOST,LIGHTGBM,XGBOOST

# Note: train_artifact.py with --skip <all-models> still writes
# feature_matrix.parquet + feature_cols.json. The production artifact
# stays untouched.

# 5. Rebuild player-career features, then extend feature_matrix → v8b by
#    merging them. The
#    v8c artifact loads feature_matrix_v8b.parquet for team-state lookup;
#    without this step, predict_today reads last week's player features.
echo "[7/8] build player career features"
$PYTHON scripts/build_player_career_features.py

echo "[8/8] build feature_matrix_v8b (merge player career features)"
$PYTHON scripts/build_feature_matrix_v8b.py

echo "=== refresh_local DONE $(date -u +%FT%TZ) ==="
