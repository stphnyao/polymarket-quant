#!/usr/bin/env bash
# Pretip cycle: take the pretip price snapshot + post BET/PASS embeds +
# (optional) auto-execute D1/D2/D12 real-money BUYs on Polymarket.
# Called by paper-mlb-pretip.service. Single daily snapshot at 22:00 UTC
# (~1 hour before typical 7pm ET MLB starts).
#
# Auto-trading:
#   D2  — current live primary as of 2026-06-04; caps $2/pos, $15/run,
#         $2 wallet reserve.
#   D1  — shadow-only as of 2026-06-04 after D2 audit beat it on forward
#         stability/significance. It can still be re-enabled via kill switch.
#   D12 — added 2026-05-20; tighter caps $1/pos, $5/run, $2 reserve
#         (D12 promoted 2026-05-19; runs alongside D2 for now since
#         D12 has no forward paper-trade history yet).
#
# Kill switches (in /opt/paper-mlb/.env):
#   MLB_DISABLE_AUTOTRADE=1       — disables BOTH variants
#   MLB_DISABLE_D1_AUTOTRADE=1    — disables D1 only
#                                   defaults to 1 until you flip it OFF
#   MLB_DISABLE_D2_AUTOTRADE=1    — disables D2 only (D12 still runs)
#   MLB_DISABLE_D12_AUTOTRADE=1   — disables D12 only (D2 still runs)
#                                   defaults to 1 until you flip it OFF
#
# Wallet creds read from environment (POLYMARKET_PRIVATE_KEY,
# POLYMARKET_API_KEY, POLYMARKET_API_SECRET, POLYMARKET_PASSPHRASE,
# POLYMARKET_FUNDER). Both per-variant scripts will exit 2 with
# "missing required env" if any are absent.
#
# The py-clob-client-v2 lives in /opt/wx-paper-trade/.venv.
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p logs
PY="${PYTHON:-$( [[ -x .venv/bin/python ]] && echo .venv/bin/python || echo /opt/paper-rapm/.venv/bin/python )}"
PY_TRADE="/opt/wx-paper-trade/.venv/bin/python"
if [[ -f .env ]]; then set -a; . ./.env; set +a; fi
# Polymarket wallet credentials live alongside the BTC weather bot
# (/opt/polymarket-weather/btc5m.env). Source them here so d2/d12
# auto-traders can authenticate. Safe-no-op if the file is missing.
if [[ -f /opt/polymarket-weather/btc5m.env ]]; then
    set -a; . /opt/polymarket-weather/btc5m.env; set +a
fi
ts() { date -u '+%Y-%m-%d %H:%M:%S'; }

if [[ "${MLB_H1_ONLY:-0}" == "1" ]]; then
    echo "[$(ts)] pretip strategy cycle SKIPPED (MLB_H1_ONLY=1)"
    exit 0
fi

echo "[$(ts)] pretip snapshot ..."
# --variant=shadow → D12 + D2 + D1 signals. Live execution is controlled
# by per-variant kill switches below.
"$PY" scripts/predict_today.py --snapshot pretip --variant shadow

# AI review of each D2 BET — inform-only, posts a Discord embed per bet.
# Non-fatal: if DeepSeek/Tavily is down, the bet still flows through
# the normal auto-trade path. MLB_DISABLE_AI_REVIEW=1 to disable.
if [[ "${MLB_DISABLE_AI_REVIEW:-0}" == "1" ]]; then
    echo "[$(ts)] AI review SKIPPED (MLB_DISABLE_AI_REVIEW=1)"
elif [[ -z "${DEEPSEEK_API_KEY:-}" || -z "${TAVILY_API_KEY:-}" ]]; then
    # Note: extra keys live in TAVILY_API_KEY_2 / _3 / etc. for fallback rotation
    echo "[$(ts)] AI review SKIPPED (DEEPSEEK_API_KEY or TAVILY_API_KEY not set)"
else
    echo "[$(ts)] AI review (deepseek + tavily) ..."
    "$PY" scripts/d2_ai_review.py \
        || echo "  WARN: AI review returned non-zero; auto-trade unaffected."
fi

# Live auto-trade dispatch — non-fatal: if real-money execution fails,
# paper trades are already logged + posted to Discord.
if [[ "${MLB_DISABLE_AUTOTRADE:-0}" == "1" ]]; then
    echo "[$(ts)] auto-trade SKIPPED ALL (MLB_DISABLE_AUTOTRADE=1)"
elif [[ ! -x "$PY_TRADE" ]]; then
    echo "[$(ts)] auto-trade SKIPPED ALL (py-clob-client-v2 venv missing at $PY_TRADE)"
else
    # D1 live trader — defaults to disabled until you flip the .env flag
    if [[ "${MLB_DISABLE_D1_AUTOTRADE:-1}" == "1" ]]; then
        echo "[$(ts)] D1 auto-trade SKIPPED (MLB_DISABLE_D1_AUTOTRADE=1)"
    else
        echo "[$(ts)] D1 auto-trade (live) ..."
        "$PY_TRADE" scripts/d1_auto_trade.py \
            || echo "  WARN: D1 auto-trade returned non-zero; paper trades unaffected."
    fi

    # D2 live trader
    if [[ "${MLB_DISABLE_D2_AUTOTRADE:-0}" == "1" ]]; then
        echo "[$(ts)] D2 auto-trade SKIPPED (MLB_DISABLE_D2_AUTOTRADE=1)"
    else
        echo "[$(ts)] D2 auto-trade (live) ..."
        "$PY_TRADE" scripts/d2_auto_trade.py \
            || echo "  WARN: D2 auto-trade returned non-zero; paper trades unaffected."
    fi

    # D12 live trader — defaults to disabled until you flip the .env flag
    if [[ "${MLB_DISABLE_D12_AUTOTRADE:-1}" == "1" ]]; then
        echo "[$(ts)] D12 auto-trade SKIPPED (MLB_DISABLE_D12_AUTOTRADE=1)"
    else
        echo "[$(ts)] D12 auto-trade (live) ..."
        "$PY_TRADE" scripts/d12_auto_trade.py \
            || echo "  WARN: D12 auto-trade returned non-zero; paper trades unaffected."
    fi
fi
