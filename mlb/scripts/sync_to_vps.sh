#!/usr/bin/env bash
# Sync local mlb/ artifacts + data to the VPS (paper-mlb production).
#
# Layout on VPS:
#   /opt/paper-mlb/scripts/    — production code (this directory's siblings)
#   /opt/paper-mlb/data/historical/  — feature parquets + artifact
#   /opt/paper-mlb/.env        — webhook + wallet (managed manually on host)
#
# What gets synced (in this order):
#   1. scripts/* — production code (predict_today.py, settle_paper.py, etc.)
#   2. data/historical/*.parquet — all feature caches
#   3. data/historical/{artifact.pkl, artifact_prev.pkl, venue_locations.json}
#   4. data/historical/pitcher_handedness.json
#
# Usage:
#   mlb/scripts/sync_to_vps.sh

set -euo pipefail
cd "$(dirname "$0")/.."

VPS=root@45.82.95.149
VPS_DIR=/opt/paper-mlb

echo "[1/3] syncing scripts ..."
rsync -az scripts/ "$VPS:$VPS_DIR/scripts/"
rsync -az systemd/ "$VPS:$VPS_DIR/systemd/"

echo "[2/3] syncing feature parquets ..."
rsync -az \
    data/historical/features.parquet \
    data/historical/kf_team.parquet \
    data/historical/bullpen_features.parquet \
    data/historical/starter_features.parquet \
    data/historical/park_features.parquet \
    data/historical/umpire_features.parquet \
    data/historical/motivation_features.parquet \
    data/historical/pitcher_recency_features.parquet \
    data/historical/extra_features.parquet \
    data/historical/schedule_extras.parquet \
    data/historical/team_identity.parquet \
    data/historical/weather.parquet \
    "$VPS:$VPS_DIR/data/historical/"

echo "[3/4] syncing artifacts (A + B + C + D variants + back-compat) + lookups ..."
# Note: artifact_C.pkl is ~290 MB (ET 72-config ensemble) — first sync
# will be slow; subsequent rsyncs are delta-based and fast.
rsync -az --progress \
    data/historical/artifact.pkl \
    data/historical/artifact_A.pkl \
    data/historical/artifact_B.pkl \
    data/historical/artifact_C.pkl \
    data/historical/artifact_D.pkl \
    data/historical/venue_locations.json \
    data/historical/pitcher_handedness.json \
    data/historical/team_rosters.json \
    data/historical/team_batter_features.parquet \
    "$VPS:$VPS_DIR/data/historical/"

echo "[4/4] syncing statcast directory (per-year batter/pitcher parquets) ..."
# These feed build_starter_features.py for sp_prev_year_xera/xwoba —
# without them every starter falls back to default xERA = 4.20.
rsync -az data/historical/statcast/ "$VPS:$VPS_DIR/data/historical/statcast/"

# Optional rotated artifact (only if it exists)
if [[ -f data/historical/artifact_prev.pkl ]]; then
    rsync -az data/historical/artifact_prev.pkl \
        "$VPS:$VPS_DIR/data/historical/"
fi

echo "[done] mlb sync complete"
echo
echo "  reminder: .env is managed on the VPS host (not synced)"
echo "  expected at: $VPS_DIR/.env"
