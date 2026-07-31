#!/usr/bin/env bash
# Refresh Polymarket caches + run predict_today (every 2h during active window).
# Called by paper-lol-pretip.timer.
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

echo "=== run_pretip START $(date -u +%FT%TZ) ==="

# 1. Refresh gamma + clob price history (active events only, fast)
echo "[1/2] fetch_polymarket (active + new clob prices)"
$PYTHON scripts/fetch_polymarket.py --phase 3 --skip-closed
$PYTHON scripts/fetch_polymarket.py --phase 4

# 2. Predict + log + Discord
echo "[2/2] predict_today"
$PYTHON scripts/predict_today.py --hours-ahead 4

echo "=== run_pretip DONE $(date -u +%FT%TZ) ==="
