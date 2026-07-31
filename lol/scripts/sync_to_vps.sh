#!/usr/bin/env bash
# Push LoL paper-trade pipeline to VPS.
# Mirrors tennis/scripts/sync_to_vps.sh — same target host.
set -euo pipefail

VPS="${VPS:-root@45.82.95.149}"
REMOTE_DIR="${REMOTE_DIR:-/opt/paper-lol}"

cd "$(dirname "$0")/.."

echo "=== sync_to_vps START → $VPS:$REMOTE_DIR ==="

# Ensure remote dirs exist
ssh "$VPS" "mkdir -p $REMOTE_DIR/scripts $REMOTE_DIR/data/historical $REMOTE_DIR/logs $REMOTE_DIR/systemd"

# Scripts
rsync -avz --delete \
  --exclude '__pycache__' \
  scripts/ "$VPS:$REMOTE_DIR/scripts/"

# Production artifact + feature cols + cached parquets needed at runtime.
# v8c is the active artifact; v8 files kept around as fallback.
rsync -avz \
  data/historical/production_artifact.pkl \
  data/historical/production_metadata.json \
  data/historical/feature_cols.json \
  data/historical/feature_matrix.parquet \
  data/historical/production_artifact_v8c.pkl \
  data/historical/production_metadata_v8c.json \
  data/historical/feature_cols_v8b.json \
  data/historical/feature_matrix_v8b.parquet \
  data/historical/series_dataset_with_ask.parquet \
  data/historical/series.parquet \
  data/historical/series_elo.parquet \
  data/historical/oe_games_clean.parquet \
  data/historical/features.parquet \
  data/historical/telemetry_features.parquet \
  data/historical/player_elo.parquet \
  data/historical/lol_player_career_features.parquet \
  "$VPS:$REMOTE_DIR/data/historical/"

# Systemd units
rsync -avz \
  systemd/ \
  "$VPS:$REMOTE_DIR/systemd/"

# Make sure shell scripts are executable
ssh "$VPS" "chmod +x $REMOTE_DIR/scripts/*.sh"

echo ""
echo "=== sync_to_vps DONE ==="
echo "On the VPS, install / refresh systemd timers with:"
echo "  sudo cp $REMOTE_DIR/systemd/*.{service,timer} /etc/systemd/system/"
echo "  sudo systemctl daemon-reload"
echo "  sudo systemctl enable --now paper-lol-{refresh,pretip,settle}.timer"
