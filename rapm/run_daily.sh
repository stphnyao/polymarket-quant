#!/usr/bin/env bash
# Daily paper-trade cycle for the RAPM-CatBoost-blend model.
#
# Usage:
#   ./run_daily.sh                  # uses today's date (UTC), no retrain
#   ./run_daily.sh --retrain        # retrain artifact first (weekly)
#
# Flow:
#   1. Optionally retrain the artifact on all available history
#   2. Settle yesterday's pending trades against ESPN final scores
#   3. Predict today's games + log paper trades to data/paper_trades.csv
#
# Recommended cron entry (~12:00 ET = 16:00 UTC, before NBA tip-off):
#   0 16 * * *  cd /Users/stphnyao/polymarket_more_research && ./run_daily.sh >> logs/daily.log 2>&1
# Then weekly retrain:
#   0 9 * * 0   cd /Users/stphnyao/polymarket_more_research && ./run_daily.sh --retrain >> logs/daily.log 2>&1

set -euo pipefail
cd "$(dirname "$0")"
mkdir -p logs

# Pick the venv python if present (VPS), else system python (local dev).
PY="${PYTHON:-$( [[ -x .venv/bin/python ]] && echo .venv/bin/python || echo python3 )}"

# Source .env if present so PAPER_DISCORD_WEBHOOK etc. are visible.
if [[ -f .env ]]; then
    set -a
    . ./.env
    set +a
fi

if [[ "${1:-}" == "--retrain" ]]; then
    echo "[$(date -u '+%Y-%m-%d %H:%M:%S')] retraining artifact ..."
    "$PY" scripts/build_rapm.py
    "$PY" scripts/train_artifact.py
fi

echo "[$(date -u '+%Y-%m-%d %H:%M:%S')] settling pending trades ..."
"$PY" scripts/settle_paper.py --refresh

echo "[$(date -u '+%Y-%m-%d %H:%M:%S')] predicting today's games ..."
"$PY" scripts/predict_today.py
