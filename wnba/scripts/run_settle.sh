#!/usr/bin/env bash
# WNBA settle cycle: backfill outcomes for yesterday's BETs + post summary.
# Called by paper-wnba-settle.service. Daily at ~14:00 UTC (~10am ET)
# — after all West Coast games are final.
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p logs
PY="${PYTHON:-$( [[ -x .venv/bin/python ]] && echo .venv/bin/python || echo /opt/paper-rapm/.venv/bin/python )}"
if [[ -f .env ]]; then set -a; . ./.env; set +a; fi

echo "[$(date -u '+%Y-%m-%d %H:%M:%S')] WNBA settle ..."
"$PY" scripts/settle_paper.py
