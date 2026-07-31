#!/usr/bin/env bash
# WNBA pretip cycle: snapshot prices + post BET/PASS embeds.
# Called by paper-wnba-pretip.service. Daily at ~22:30 UTC
# (~30 min before typical 7pm ET WNBA tips).
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p logs
PY="${PYTHON:-$( [[ -x .venv/bin/python ]] && echo .venv/bin/python || echo /opt/paper-rapm/.venv/bin/python )}"
if [[ -f .env ]]; then set -a; . ./.env; set +a; fi

echo "[$(date -u '+%Y-%m-%d %H:%M:%S')] WNBA pretip snapshot ..."
"$PY" scripts/predict_today.py --snapshot pretip
