#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/.."

if [[ -z "${PYTHON:-}" ]]; then
  for candidate in \
    "/opt/paper-cs2/.venv/bin/python3" \
    "/opt/paper-rapm/.venv/bin/python" \
    "/opt/paper-lol/.venv/bin/python3" \
    "/usr/bin/python3" \
    "$(command -v python3 2>/dev/null || true)"
  do
    if [[ -n "$candidate" && -x "$candidate" ]]; then
      PYTHON="$candidate"
      break
    fi
  done
fi

if [[ -z "${PYTHON:-}" ]]; then
  echo "No usable python found" >&2
  exit 1
fi

mkdir -p data logs data/historical

if [[ "${CS2_STRATEGY_MODE:-model_assisted}" == "model_assisted" ]]; then
  exec "$PYTHON" scripts/model_assisted_live_strategy.py scan \
    --hours-ahead "${CS2_HOURS_AHEAD:-168}" \
    --lookback-days "${CS2_LOOKBACK_DAYS:-60}" \
    --min-cal-rows "${CS2_MIN_CAL_ROWS:-500}" \
    --min-gamma "${CS2_MIN_GAMMA:-1.05}" \
    --threshold "${CS2_THRESHOLD:-0.02}" \
    --price-min "${CS2_PRICE_MIN:-0.75}" \
    --price-max "${CS2_PRICE_MAX:-0.90}" \
    --stake "${CS2_PAPER_STAKE:-1.00}" \
    --depth-fraction "${CS2_DEPTH_FRACTION:-0.25}" \
    --depth-budget-cents "${CS2_DEPTH_BUDGET_CENTS:-3}" \
    --model-name "${CS2_MODEL_NAME:-hist_gbdt}" \
    --model-cal-days "${CS2_MODEL_CAL_DAYS:-45}" \
    --min-core-rows "${CS2_MODEL_MIN_CORE_ROWS:-800}" \
    --blend-edge-threshold "${CS2_MODEL_BLEND_EDGE_THRESHOLD:-0.02}" \
    --notify "${CS2_NOTIFY:-bets}" \
    --write-csv \
    --quiet
fi

exec "$PYTHON" scripts/favorite_strategy.py scan \
  --hours-ahead "${CS2_HOURS_AHEAD:-168}" \
  --lookback-days "${CS2_LOOKBACK_DAYS:-60}" \
  --min-cal-rows "${CS2_MIN_CAL_ROWS:-500}" \
  --min-gamma "${CS2_MIN_GAMMA:-1.05}" \
  --threshold "${CS2_THRESHOLD:-0.02}" \
  --price-min "${CS2_PRICE_MIN:-0.75}" \
  --price-max "${CS2_PRICE_MAX:-0.90}" \
  --stake "${CS2_PAPER_STAKE:-1.00}" \
  --depth-fraction "${CS2_DEPTH_FRACTION:-0.25}" \
  --depth-budget-cents "${CS2_DEPTH_BUDGET_CENTS:-3}" \
  --notify "${CS2_NOTIFY:-bets}" \
  --write-csv \
  --quiet
