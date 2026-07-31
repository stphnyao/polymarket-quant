#!/usr/bin/env bash
# Morning cycle: take the morning price snapshot + queue per-game pretip
# jobs (each fires at tip - 30min). Called by paper-rapm-morning.service.
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p logs
PY="${PYTHON:-$( [[ -x .venv/bin/python ]] && echo .venv/bin/python || echo python3 )}"
export PYTHON="$PY"  # 2026-05-17: child scripts (build_all_rapm.sh) need venv python for ijson
if [[ -f .env ]]; then set -a; . ./.env; set +a; fi

# Refresh DARKO DPM (publishes daily ~07:00-09:00 PT)
echo "[$(date -u '+%Y-%m-%d %H:%M:%S')] refreshing DARKO DPM ..."
"$PY" scripts/fetch_darko.py || echo "  WARN: DARKO refresh failed; using last-good"

echo "[$(date -u '+%Y-%m-%d %H:%M:%S')] morning snapshot ..."
"$PY" scripts/predict_today.py --snapshot morning

echo "[$(date -u '+%Y-%m-%d %H:%M:%S')] queueing per-game pretip jobs ..."
"$PY" scripts/schedule_pretip.py

# Sunday morning: rebuild caches + RAPM + retrain artifact, then post a
# Discord summary. `date +%u` returns 7 on Sunday.
DOW=$(date +%u)
if [[ "$DOW" == "7" || "${1:-}" == "--retrain" ]]; then
    echo "[$(date -u '+%Y-%m-%d %H:%M:%S')] WEEKLY RETRAIN: caching summaries (ijson stream) ..."
    "$PY" scripts/cache_summaries.py

    echo "[$(date -u '+%Y-%m-%d %H:%M:%S')] WEEKLY RETRAIN: rebuilding 7 strict-convention RAPM files ..."
    bash scripts/build_all_rapm.sh

    echo "[$(date -u '+%Y-%m-%d %H:%M:%S')] WEEKLY RETRAIN: rebuilding features_dk.parquet ..."
    "$PY" scripts/build_features_dk.py

    echo "[$(date -u '+%Y-%m-%d %H:%M:%S')] WEEKLY RETRAIN: rebuilding roster_features.parquet ..."
    "$PY" scripts/build_roster_features.py

    echo "[$(date -u '+%Y-%m-%d %H:%M:%S')] WEEKLY RETRAIN: rebuilding kf_features.parquet ..."
    "$PY" scripts/build_kf_features.py

    echo "[$(date -u '+%Y-%m-%d %H:%M:%S')] WEEKLY RETRAIN: training TabPFN artifact (strict-Benter) ..."
    "$PY" scripts/train_artifact.py

    echo "[$(date -u '+%Y-%m-%d %H:%M:%S')] WEEKLY RETRAIN: posting summary ..."
    "$PY" scripts/post_retrain_summary.py
fi
