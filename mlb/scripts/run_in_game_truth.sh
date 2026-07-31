#!/usr/bin/env bash
# Live/paper-forward scanner for the MLB in-game truth-discount strategy.
#
# Defaults to Discord signal-only. To allow real orders, set BOTH:
#   MLB_IG_EXECUTE=1
#   MLB_DISABLE_IG_AUTOTRADE=0
set -euo pipefail

cd "$(dirname "$0")/.."
mkdir -p logs

PY="${PYTHON:-/opt/paper-rapm/.venv/bin/python}"

if [[ -f .env ]]; then
    set -a
    . ./.env
    set +a
fi

ARGS=(
    --loop
    --scan-interval-sec "${MLB_IG_SCAN_INTERVAL_SEC:-90}"
    --statcast-refresh-sec "${MLB_IG_STATCAST_REFRESH_SEC:-300}"
)

if [[ -n "${MLB_IG_DATE:-}" ]]; then
    ARGS+=(--date "${MLB_IG_DATE}")
fi

if [[ "${MLB_IG_EXECUTE:-0}" == "1" ]]; then
    ARGS+=(--execute)
fi

if [[ "${MLB_IG_VERBOSE:-0}" == "1" ]]; then
    ARGS+=(--verbose)
fi

echo "[$(date -u '+%Y-%m-%d %H:%M:%S')] in-game truth scanner starting ..."
"$PY" scripts/in_game_truth_live.py "${ARGS[@]}"
echo "[$(date -u '+%Y-%m-%d %H:%M:%S')] in-game truth scanner exited"
