#!/usr/bin/env bash
# Settle yesterday's paper trades after OE refresh.
# Called by paper-lol-settle.timer (daily ~13:00 UTC).
set -euo pipefail
cd "$(dirname "$0")/.."

# Resolve Python: prefer this project's .venv, fall back to paper-rapm's
# venv, then system python3. Fixed 2026-05-20 so manual invocation works
# identically to systemd.
PY="${PYTHON:-$( [[ -x .venv/bin/python ]] && echo .venv/bin/python \
                  || ([[ -x /opt/paper-rapm/.venv/bin/python ]] \
                        && echo /opt/paper-rapm/.venv/bin/python \
                        || echo python3) )}"
PYTHON="$PY"
export PYTHON

echo "=== run_settle START $(date -u +%FT%TZ) ==="

# 1. Pull current-year OE (yesterday's matches should be in by now)
echo "[1/3] fetch_historical (current year)"
CURRENT_YEAR=$(date +%Y)
$PYTHON scripts/fetch_historical.py --years "$CURRENT_YEAR"

# 2. Rebuild base + series.parquet so settle has fresh outcomes
echo "[2/3] build_base_dataframe"
$PYTHON scripts/build_base_dataframe.py

# 3. Settle
echo "[3/3] settle_paper"
$PYTHON scripts/settle_paper.py

echo "=== run_settle DONE $(date -u +%FT%TZ) ==="
