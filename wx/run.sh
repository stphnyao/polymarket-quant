#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"

# Source local .env if it exists (for Discord webhook etc.)
if [ -f .env ]; then
    set -a
    . ./.env
    set +a
fi

. .venv/bin/activate
python3 worker.py
