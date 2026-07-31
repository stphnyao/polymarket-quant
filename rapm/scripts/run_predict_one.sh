#!/usr/bin/env bash
# Wrapper for a single-game predict at a specific snapshot label.
# Called by transient systemd units that schedule_pretip.py registers.
#
# Usage:  run_predict_one.sh <espn_game_id> [<snapshot_label>]
#         snapshot_label defaults to "pretip" if omitted.

set -euo pipefail
GID="${1:?need game id}"
LABEL="${2:-pretip}"
cd "$(dirname "$0")/.."
mkdir -p logs

PY="${PYTHON:-$( [[ -x .venv/bin/python ]] && echo .venv/bin/python || echo python3 )}"

if [[ -f .env ]]; then
    set -a
    . ./.env
    set +a
fi

echo "[$(date -u '+%Y-%m-%d %H:%M:%S')] $LABEL predict for game $GID"
"$PY" scripts/predict_today.py --no-refresh --snapshot "$LABEL" --game-id "$GID"
