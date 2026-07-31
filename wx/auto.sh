#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"

if [ -f .env ]; then
    set -a
    . ./.env
    set +a
fi

. .venv/bin/activate

# Live-order kill switch (added 2026-07-26). Settlement and the prediction
# logger are deliberately NOT gated — they cost nothing and keep the data
# stream alive while trading is paused.
#
# Paused because the forecast model shows no edge over the market. Across
# 4,002 logged buckets resolved against Polymarket settlement, the model is
# well calibrated but loses to the market on Brier score (0.05474 vs
# 0.05075), and the deployed BUY_NO rule returns -1.15%/bet (t=-0.28, n=293).
# The apparent per-city spread (Houston +135%, Chicago -80%) is what eleven
# cities produce by chance when there is no edge.
#
# Set WX_DISABLE_AUTOTRADE=0 in .env to resume.
if [[ "${1:-}" == "--settle" ]]; then
    python3 wx_live_trade.py "$@"
elif [[ "${WX_DISABLE_AUTOTRADE:-0}" == "1" ]]; then
    echo "[auto.sh] live trading SKIPPED (WX_DISABLE_AUTOTRADE=1)"
    exit 0
elif [[ "${1:-}" == "--w2" ]]; then
    python3 wx_w2_convergence.py --auto
else
    python3 wx_w1_live_trade.py "$@"
fi
