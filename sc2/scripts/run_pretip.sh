#!/usr/bin/env bash
# Daily SC2 predict_today emit. Posts BET/PASS slate to Discord
# (sport channel via SC2_DISCORD_WEBHOOK + primary-bets channel via
# PRIMARY_BETS_DISCORD_WEBHOOK). Writes new rows to paper_trades.csv.
# Called by paper-sc2-pretip.timer.
set -euo pipefail
cd "$(dirname "$0")/.."

PYTHON="${PYTHON:-/opt/paper-rapm/.venv/bin/python}"
mkdir -p logs

echo "=== run_pretip START $(date -u +%FT%TZ) ==="

# Refresh PM events + CLOB prices since refresh may have run hours ago
echo "[1/2] fetch_polymarket (active only, fresh prices)"
"$PYTHON" scripts/fetch_polymarket.py --phase 3 --skip-closed
"$PYTHON" scripts/fetch_polymarket.py --phase 4

echo "[2/2] predict_today"
"$PYTHON" scripts/predict_today.py

echo "=== run_pretip DONE $(date -u +%FT%TZ) ==="
