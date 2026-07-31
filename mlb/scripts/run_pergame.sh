#!/usr/bin/env bash
# Per-game T-15min scheduler. Launches once daily after the 22:00 pretip
# and stays alive until the last game's T-15 fire (typically ~04:00 UTC
# next morning for a West Coast night game). Each fire runs predict_today
# for a single game with snapshot=game_t15, picking up umpire assignments
# that aren't available at the 22:00 pretip time.
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p logs
PY="${PYTHON:-$( [[ -x .venv/bin/python ]] && echo .venv/bin/python || echo /opt/paper-rapm/.venv/bin/python )}"
if [[ -f .env ]]; then set -a; . ./.env; set +a; fi

VARIANT="${MLB_PERGAME_VARIANT:-h1}"
echo "[$(date -u '+%Y-%m-%d %H:%M:%S')] pergame scheduler starting variant=$VARIANT ..."
"$PY" scripts/run_pergame.py --variant "$VARIANT"
echo "[$(date -u '+%Y-%m-%d %H:%M:%S')] pergame scheduler exited"
