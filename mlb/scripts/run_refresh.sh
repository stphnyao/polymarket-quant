#!/usr/bin/env bash
# Nightly cache refresh on the VPS. Rebuilds all parquets so predict_today
# and settle_paper see fresh team form. Called by paper-mlb-refresh.service.
#
# Pipeline (incremental where possible, full rebuild otherwise):
#   1. fetch_historical.py     — appends new schedules + boxscores
#   2. cache_boxscores.py      — rebuilds box_cache.parquet via streaming
#   3. build_features.py       — features.parquet
#   4. build_kf_team.py        — kf_team.parquet
#   5. build_starter_features.py
#   6. build_bullpen_features.py
#   7. build_park_features.py
#   8. build_motivation_features.py
#   9. build_pitcher_recency_features.py
#  10. build_extra_features.py
#  11. build_schedule_extras.py
#  12. fetch_polymarket.py     — refreshes pm_prices.json + gamma_events.json
#
# Skipped from nightly (heavy or semi-static):
#   - build_umpire_features.py  — needs statcast scrape
#   - build_team_identity_features.py — semi-static
#   - build_weather_features.py — only weather for HISTORICAL games; today's
#     weather is fetched live by predict_today.py
#   - fetch_pitcher_handedness.py — semi-static
#
# Schedule: 16:00 UTC (between settle 14:00 and pretip 22:00). Takes ~5-15min
# depending on how many new games to ingest.
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p logs
PY="${PYTHON:-$( [[ -x .venv/bin/python ]] && echo .venv/bin/python || echo /opt/paper-rapm/.venv/bin/python )}"
if [[ -f .env ]]; then set -a; . ./.env; set +a; fi

TS() { date -u '+%Y-%m-%d %H:%M:%S'; }

echo "[$(TS)] === MLB nightly refresh starting ==="

echo "[$(TS)] (1/12) fetch_historical (schedules + boxscores) ..."
"$PY" scripts/fetch_historical.py

echo "[$(TS)] (2/12) cache_boxscores ..."
"$PY" scripts/cache_boxscores.py

echo "[$(TS)] (3/12) build_features ..."
"$PY" scripts/build_features.py

echo "[$(TS)] (4/12) build_kf_team ..."
"$PY" scripts/build_kf_team.py

echo "[$(TS)] (5/12) build_starter_features ..."
"$PY" scripts/build_starter_features.py

echo "[$(TS)] (6/12) build_bullpen_features ..."
"$PY" scripts/build_bullpen_features.py

echo "[$(TS)] (7/12) build_park_features ..."
"$PY" scripts/build_park_features.py

echo "[$(TS)] (8/12) build_motivation_features ..."
"$PY" scripts/build_motivation_features.py

echo "[$(TS)] (9/12) build_pitcher_recency_features ..."
"$PY" scripts/build_pitcher_recency_features.py

echo "[$(TS)] (10/12) build_extra_features ..."
"$PY" scripts/build_extra_features.py

echo "[$(TS)] (11/12) build_schedule_extras ..."
"$PY" scripts/build_schedule_extras.py

# Statcast PBP — incremental pull of current month only. Statcast usually
# publishes yesterday's games by ~6 AM ET; refresh runs at 16:00 UTC so
# all of yesterday is final. Cheap: ~5-10 MB / month / day. After the
# pull, rebuild the three derived PBP features so the model can see them.
# Skip if PBP cache dir doesn't exist yet (D2 doesn't use PBP features
# so this is non-fatal for current production).
if [[ -d data/historical/statcast_pbp ]]; then
    echo "[$(TS)] (11.5/12) fetch_statcast_pbp (current month, incremental) ..."
    "$PY" scripts/fetch_statcast_pbp.py --incremental \
        || echo "  WARN: statcast PBP fetch failed; continuing"
    echo "[$(TS)] (11.6/12) build_stuff_plus ..."
    "$PY" scripts/build_stuff_plus.py \
        || echo "  WARN: build_stuff_plus failed; continuing"
    echo "[$(TS)] (11.7/12) build_plate_discipline ..."
    "$PY" scripts/build_plate_discipline.py \
        || echo "  WARN: build_plate_discipline failed; continuing"
    echo "[$(TS)] (11.8/12) build_leverage_bullpen ..."
    "$PY" scripts/build_leverage_bullpen.py \
        || echo "  WARN: build_leverage_bullpen failed; continuing"
fi

echo "[$(TS)] (12/13) fetch_polymarket ..."
"$PY" scripts/fetch_polymarket.py || echo "  WARN: PM refresh failed; continuing"

# Variant D/D2/D12 retrain — online walk-forward analog: re-fit iso + α/γ
# on ALL settled PM data (now includes yesterday's outcomes). D2 is cheap;
# D12's MLP ensemble is currently ~10s on this VPS, so keep it in the daily
# refresh to prevent stale calibration from tripping the regime gate.
echo "[$(TS)] (13/14) retrain variants D/D2/D12 (online walk-forward analog) ..."
for variant in D D2 D12; do
    "$PY" scripts/train_artifact.py --variant "$variant" \
        || echo "  WARN: $variant retrain failed; continuing"
done

# Refresh the MLB holdout benchmark for the dashboard. Reruns online walk-
# forward to build the fresh OOS panel (~30s) + writes Δρ², CI, and the
# threshold sweep to /opt/shared/holdout_benchmarks.json. Only MLB is
# touched; other sports' entries are preserved.
echo "[$(TS)] (14/14) refresh holdout benchmarks (MLB only) ..."
"$PY" /opt/shared/compute_holdout_benchmarks.py --sport mlb \
    || echo "  WARN: holdout benchmarks refresh failed; continuing"

echo "[$(TS)] === MLB nightly refresh complete ==="

# Cross-sport regime health check — runs after the refresh + retrain
# so the artifact + recent settled bets are at their freshest state.
# Posts to MLB_LIVE_DISCORD_WEBHOOK if any sport tripped a hard
# failure or soft warning. Non-fatal — refresh succeeds even if the
# check raises an alert.
echo "[$(TS)] (15) cross-sport health check ..."
python3 /opt/shared/daily_health_check.py \
    || echo "  WARN: health check returned non-zero — check Discord"
