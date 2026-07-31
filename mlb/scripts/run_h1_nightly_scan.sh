#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p logs
PY="${PYTHON:-$( [[ -x .venv/bin/python ]] && echo .venv/bin/python || echo /opt/paper-rapm/.venv/bin/python )}"
if [[ -f .env ]]; then set -a; . ./.env; set +a; fi

echo "[$(date -u '+%Y-%m-%d %H:%M:%S')] h1 nightly scan starting ..."
"$PY" scripts/h1_nightly_scan.py "$@"
echo "[$(date -u '+%Y-%m-%d %H:%M:%S')] h1 nightly scan exited"
