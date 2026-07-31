#!/usr/bin/env bash
# Build all season-vintage RAPM files using STRICT (Benter-aligned) convention:
#   rapm_<sy>_<sy+1>.parquet uses --date-lt=<sy>-09-01
#   → only stints from games strictly BEFORE season sy starts (i.e. only
#     prior-season stints). No future-of-row leak.
#
# This was reverted from LOOSE on 2026-05-08 after the eval showed γ < 0
# under loose RAPM — the smoking-gun symptom of the within-season leak
# letting the model "beat" market on the validation slice in a way that
# wouldn't replicate at live inference. Strict gives γ ≈ +0.56 and trains
# on a feature distribution that matches what live inference sees.
#
# Trade-off: lower headline α (+0.626) and Sharpe (~0.64), but trustworthy.
# Avoids cases where the model bets against current-season form (e.g. the
# SA @ MIN bet flip we caught when comparing strict vs loose convention).
#
# Usage: ./scripts/build_all_rapm.sh
set -e

cd "$(dirname "$0")/.."

for sy in 2019 2020 2021 2022 2023 2024 2025; do
  next=$((sy + 1))
  next_short=$(printf "%02d" $((next % 100)))
  out="data/historical/rapm_${sy}_${next_short}.parquet"
  echo ""
  echo "=== Building $out (date_lt=${sy}-09-01 — STRICT/Benter convention) ==="
  "${PYTHON:-python3}" scripts/build_rapm.py \
    --date-lt "${sy}-09-01" \
    --out "$out"
done

echo ""
echo "All season-vintage RAPM files built:"
ls -lh data/historical/rapm_*_*.parquet
