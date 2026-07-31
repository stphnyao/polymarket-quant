#!/usr/bin/env bash
# Refresh Polymarket caches + run predict_today.
# Called by paper-tennis-pretip.timer (every 3h during clay season).
set -euo pipefail
cd "$(dirname "$0")/.."

# Resolve Python: prefer this project's .venv, fall back to paper-rapm's
# venv, then system python3. Same pattern as paper-rapm/paper-mlb. Fixed
# 2026-05-20 so manual invocation works identically to systemd.
PY="${PYTHON:-$( [[ -x .venv/bin/python ]] && echo .venv/bin/python \
                  || ([[ -x /opt/paper-rapm/.venv/bin/python ]] \
                        && echo /opt/paper-rapm/.venv/bin/python \
                        || echo python3) )}"
PYTHON="$PY"
export PYTHON

# Tennis-specific env (Discord webhooks, kill switches) + Polymarket
# wallet credentials. Sourcing in-script (not just systemd
# EnvironmentFile=) means manual invocation picks them up too.
if [[ -f .env ]]; then set -a; . ./.env; set +a; fi
# Wallet credentials. Overridable via TENNIS_POLYMARKET_ENV (set it in
# ./.env) — same pattern as wx-paper-trade's WX_POLYMARKET_ENV.
#
# Default changed 2026-07-26 from btc5m.env to .env. btc5m.env funds
# 0x32D7aA40128fFA804f80BC8C1E15da1b6655c66f, which held $0.56 — below this
# trader's own MIN_WALLET_RESERVE of $2.00, so it could never have placed an
# order. .env funds <FUNDER_ADDRESS> ($5.74), the
# best-funded wallet on the box. Nothing else contends for it: the only other
# consumer, polymarket-weather.service, is inactive and disabled.
TENNIS_POLYMARKET_ENV="${TENNIS_POLYMARKET_ENV:-/opt/polymarket-weather/.env}"
if [[ -f "$TENNIS_POLYMARKET_ENV" ]]; then
    set -a; . "$TENNIS_POLYMARKET_ENV"; set +a
    echo "[wallet] credentials from $TENNIS_POLYMARKET_ENV (funder ${POLYMARKET_FUNDER:-unset})"
else
    echo "[wallet] WARNING: $TENNIS_POLYMARKET_ENV not found — live trading will fail" >&2
fi

echo "=== run_pretip START $(date -u +%FT%TZ) ==="

# 1. git pull Sackmann ATP + WTA repos so each pretip sees the freshest
#    matches.parquet + the most-recent weekly ranking snapshot. Cheap
#    (~2-3s) and ensures players in a multi-week gap (e.g. Indian
#    Wells → Madrid) get their current rank applied at predict time,
#    not their last-match rank.
echo "[1/3] fetch_historical (git pull Sackmann ATP+WTA)"
$PYTHON scripts/fetch_historical.py

# 2. Refresh gamma events (active only — fast) + pm_prices for new tokens
echo "[2/3] fetch_polymarket (active events + new clob prices)"
$PYTHON scripts/fetch_polymarket.py --phase 3 --skip-closed
$PYTHON scripts/fetch_polymarket.py --phase 4

# 3. Predict + log + Discord (deployed slice: WTA Clay; ATP paper-only)
echo "[3/4] predict_today"
SNAPSHOT="${SNAPSHOT:-pretip-$(date -u +%H)}"
$PYTHON scripts/predict_today.py --snapshot "$SNAPSHOT" --window-hours 4

# 4. Live auto-trade dispatch — placed AFTER paper logger so the
# autotrader can read freshly-logged BET rows from paper_trades.csv.
# Non-fatal: real-money execution failures don't unwind paper logging
# or Discord posts.
PY_TRADE="${PY_TRADE:-/opt/wx-paper-trade/.venv/bin/python}"
if [[ "${TENNIS_DISABLE_AUTOTRADE:-0}" == "1" ]]; then
    echo "[4/4] auto-trade SKIPPED (TENNIS_DISABLE_AUTOTRADE=1)"
elif [[ ! -x "$PY_TRADE" ]]; then
    echo "[4/4] auto-trade SKIPPED (py-clob-client-v2 venv missing at $PY_TRADE)"
else
    echo "[4/4] tennis_auto_trade (live, WTA Clay only)"
    "$PY_TRADE" scripts/tennis_auto_trade.py \
        || echo "  WARN: tennis_auto_trade returned non-zero; paper trades unaffected."
fi

echo "=== run_pretip DONE $(date -u +%FT%TZ) ==="
