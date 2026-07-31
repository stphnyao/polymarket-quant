#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p logs
if [[ -f .env ]]; then set -a; . ./.env; set +a; fi
. .venv/bin/activate

echo "[$(date -u '+%Y-%m-%d %H:%M:%S')] wx w1 nightly scan starting ..."
attempt=1
max_attempts=3
while true; do
    if python3 wx_w1_all_city_preflight.py --discord --discord-per-city "$@"; then
        break
    fi
    rc=$?
    if (( attempt >= max_attempts )); then
        echo "[$(date -u '+%Y-%m-%d %H:%M:%S')] wx w1 nightly scan failed after ${attempt} attempts rc=${rc}"
        exit "$rc"
    fi
    sleep_for=$((attempt * 180))
    echo "[$(date -u '+%Y-%m-%d %H:%M:%S')] wx w1 nightly scan attempt ${attempt} failed rc=${rc}; retrying in ${sleep_for}s"
    sleep "$sleep_for"
    attempt=$((attempt + 1))
done
echo "[$(date -u '+%Y-%m-%d %H:%M:%S')] wx w1 nightly scan exited"
