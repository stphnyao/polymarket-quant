#!/usr/bin/env bash
# Overnight cycle: settle anything that finalized + take the overnight
# price snapshot for today's slate. Called by paper-rapm-overnight.service.
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p logs
PY="${PYTHON:-$( [[ -x .venv/bin/python ]] && echo .venv/bin/python || echo python3 )}"
if [[ -f .env ]]; then set -a; . ./.env; set +a; fi

echo "[$(date -u '+%Y-%m-%d %H:%M:%S')] fetching new game summaries ..."
"$PY" scripts/fetch_summaries.py

echo "[$(date -u '+%Y-%m-%d %H:%M:%S')] settling pending trades ..."
"$PY" scripts/settle_paper.py --refresh

echo "[$(date -u '+%Y-%m-%d %H:%M:%S')] overnight snapshot ..."
"$PY" scripts/predict_today.py --snapshot overnight
