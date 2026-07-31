#!/usr/bin/env bash
# Nightly cache refresh: rebuild all WNBA feature parquets from latest data.
# Called by paper-wnba-refresh.service. Daily at ~16:00 UTC.
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p logs
PY="${PYTHON:-$( [[ -x .venv/bin/python ]] && echo .venv/bin/python || echo /opt/paper-rapm/.venv/bin/python )}"
if [[ -f .env ]]; then set -a; . ./.env; set +a; fi

echo "[$(date -u '+%Y-%m-%d %H:%M:%S')] === WNBA nightly refresh ==="
echo "[$(date -u '+%Y-%m-%d %H:%M:%S')] (1/9) fetch_historical (incremental) ..."
"$PY" scripts/fetch_historical.py

echo "[$(date -u '+%Y-%m-%d %H:%M:%S')] (2/9) build_base_dataframe ..."
"$PY" scripts/build_base_dataframe.py

echo "[$(date -u '+%Y-%m-%d %H:%M:%S')] (3/9) build_rolling_team ..."
"$PY" scripts/build_rolling_team.py

echo "[$(date -u '+%Y-%m-%d %H:%M:%S')] (4/9) build_schedule_features ..."
"$PY" scripts/build_schedule_features.py

echo "[$(date -u '+%Y-%m-%d %H:%M:%S')] (5/9) build_kf_team ..."
"$PY" scripts/build_kf_team.py

echo "[$(date -u '+%Y-%m-%d %H:%M:%S')] (6/9) build_prev_season ..."
"$PY" scripts/build_prev_season.py

echo "[$(date -u '+%Y-%m-%d %H:%M:%S')] (7/9) build_all_rapm (skip-if-exists) ..."
# Idempotent: each vintage's input is frozen after its cutoff, so this
# only does real work right after a monthly cutoff passes (typically
# the 1st of each in-season month). Required for build_rapm_lineup to
# pick fresher monthly vintages as the season progresses.
PYTHON="$PY" bash scripts/build_all_rapm.sh

echo "[$(date -u '+%Y-%m-%d %H:%M:%S')] (8/9) build_rapm_lineup ..."
"$PY" scripts/build_rapm_lineup.py

echo "[$(date -u '+%Y-%m-%d %H:%M:%S')] (9/10) build_injury + situational + tier1 ..."
"$PY" scripts/build_injury_features.py
"$PY" scripts/build_situational_features.py
"$PY" scripts/build_tier1_features.py

echo "[$(date -u '+%Y-%m-%d %H:%M:%S')] (10/10) retrain artifact ..."
"$PY" scripts/train_artifact.py \
    || echo "  WARN: artifact retrain failed; continuing"

echo "[$(date -u '+%Y-%m-%d %H:%M:%S')] === WNBA refresh complete ==="
