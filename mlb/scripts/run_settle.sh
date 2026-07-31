#!/usr/bin/env bash
# Settle cycle: settle yesterday's paper trades vs MLB Stats API final scores,
# then propagate paper outcomes onto live D12 positions + post results to
# Discord. Called by paper-mlb-settle.service. Runs at 14:00 UTC = 10:00 ET,
# by which time even late West Coast games (10:10pm PT start) have finished.
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p logs
PY="${PYTHON:-$( [[ -x .venv/bin/python ]] && echo .venv/bin/python || echo /opt/paper-rapm/.venv/bin/python )}"
if [[ -f .env ]]; then set -a; . ./.env; set +a; fi
# Source Polymarket creds + live-trade Discord webhook from the BTC bot env
# (same file run_pretip.sh sources). Safe-no-op when file missing.
if [[ -f /opt/polymarket-weather/btc5m.env ]]; then
    set -a; . /opt/polymarket-weather/btc5m.env; set +a
fi
ts() { date -u '+%Y-%m-%d %H:%M:%S'; }

echo "[$(ts)] settling pending paper trades ..."
"$PY" scripts/settle_paper.py

if [[ -f scripts/h1_sequential_monitor.py ]]; then
    echo "[$(ts)] H1 sequential monitor ..."
    "$PY" scripts/h1_sequential_monitor.py --discord \
        || echo "  WARN: H1 sequential monitor returned non-zero; settlement unaffected."
fi

# Settle live positions by querying PM directly for each token's resolution.
# Do not use gamePk as source-of-truth: doubleheaders/makeups can make MLB's
# game result disagree with the market that actually redeems.
if [[ -f scripts/mlb_live_pm_settle.py ]]; then
    for spec in \
        "H1:data/h1_live_trades.csv" \
        "D1:data/d1_live_trades.csv" \
        "D2:data/d2_live_trades.csv" \
        "D12:data/d12_live_trades.csv"
    do
        label="${spec%%:*}"
        csv="${spec#*:}"
        if [[ -f "$csv" ]]; then
            echo "[$(ts)] settling ${label} live positions (PM-aware) ..."
            "$PY" scripts/mlb_live_pm_settle.py \
                --live-csv "$csv" --label "MLB-${label}" \
                || echo "  WARN: ${label} PM live settle returned non-zero; paper trades unaffected."
        fi
    done
elif [[ -f scripts/d12_live_pm_settle.py ]]; then
    echo "[$(ts)] settling D12 live positions (PM-aware legacy) ..."
    "$PY" scripts/d12_live_pm_settle.py \
        || echo "  WARN: d12_live_pm_settle returned non-zero; paper trades unaffected."
fi
