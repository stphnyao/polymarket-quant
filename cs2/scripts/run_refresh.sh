#!/usr/bin/env bash
# Refresh the CS2 PM-listed universe so the 60-day rolling calibration window
# always has data behind it. Without this the dataset froze at 2026-06-03 and
# the live model reported cal_rows=0 for 22 days.
set -euo pipefail
cd "$(dirname "$0")/.."
PY=/opt/paper-rapm/.venv/bin/python3
SINCE=$(date -u -d '120 days ago' +%Y-%m-%d)
UNTIL=$(date -u -d 'tomorrow' +%Y-%m-%d)
"$PY" scripts/fetch_polymarket.py --phase 3
"$PY" scripts/fetch_polymarket.py --phase 4 --since "$SINCE" --until "$UNTIL" --workers 12
"$PY" scripts/pm_universe_eval.py --price-buffer-sec 60
