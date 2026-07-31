#!/usr/bin/env bash
# Nightly cache refresh — runs LOCALLY (where the 4.5GB boxscores.json
# lives) and then rsyncs the updated parquets to the VPS.
#
# Pipeline:
#   1. fetch_historical.py     — appends new schedules + boxscores incrementally
#   2. cache_boxscores.py      — rebuilds box_cache.parquet (1.1MB) via streaming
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
#  13. sync_to_vps.sh          — push updated parquets to /opt/paper-mlb
#
# Skipped from nightly (run weekly via separate job if needed):
#   - build_umpire_features.py — needs statcast scrape (heavy)
#   - build_team_identity_features.py — semi-static
#   - build_weather_features.py — backfills 11+ years of weather (slow)
#
# Usage (local cron at e.g. 11:00 UTC nightly):
#   0 11 * * *  cd /Users/stphnyao/polymarket_more_research && \
#                bash mlb/scripts/refresh_local.sh >> mlb/logs/refresh.log 2>&1

set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p logs

PY="${PYTHON:-python3}"
TS() { date -u '+%Y-%m-%d %H:%M:%S'; }

echo "[$(TS)] === MLB nightly refresh starting ==="

echo "[$(TS)] (1/12) fetch_historical (schedules + boxscores) ..."
"$PY" scripts/fetch_historical.py

echo "[$(TS)] (2/12) cache_boxscores (stream → box_cache.parquet) ..."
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

echo "[$(TS)] (12/12) fetch_polymarket (refresh price snapshots) ..."
"$PY" scripts/fetch_polymarket.py || echo "  WARN: PM refresh failed; continuing"

echo "[$(TS)] sync to VPS ..."
bash scripts/sync_to_vps.sh

echo "[$(TS)] === MLB nightly refresh complete ==="
