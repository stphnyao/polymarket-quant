#!/usr/bin/env bash
# Sync local wnba/ artifacts + data to the VPS (paper-wnba production).
#
# VPS layout expected:
#   /opt/paper-wnba/scripts/         — scripts
#   /opt/paper-wnba/data/historical/ — feature parquets + artifact
#   /opt/paper-wnba/data/paper_trades.csv — paper-trade log
#   /opt/paper-wnba/.env             — Discord webhook + secrets (managed on VPS, NOT synced)
#   /opt/paper-wnba/.venv/           — venv with required pkgs (managed on VPS)

set -euo pipefail
cd "$(dirname "$0")/.."

VPS=root@45.82.95.149
VPS_DIR=/opt/paper-wnba

echo "[1/4] syncing scripts ..."
rsync -az --delete \
    --include '*.py' --include '*.sh' --exclude '*' \
    scripts/ "$VPS:$VPS_DIR/scripts/"
chmod +x scripts/run_*.sh
rsync -az scripts/run_*.sh "$VPS:$VPS_DIR/scripts/"

echo "[2/4] syncing feature parquets ..."
rsync -az \
    data/historical/games.parquet \
    data/historical/team_rolling.parquet \
    data/historical/schedule_features.parquet \
    data/historical/kf_team.parquet \
    data/historical/prev_season.parquet \
    data/historical/rapm_lineup.parquet \
    data/historical/injury_features.parquet \
    data/historical/situational_features.parquet \
    data/historical/tier1_features.parquet \
    "$VPS:$VPS_DIR/data/historical/"

echo "[3/4] syncing artifacts + RAPM vintages + lookups ..."
rsync -az \
    data/historical/artifact.pkl \
    data/historical/artifact_A.pkl \
    "$VPS:$VPS_DIR/data/historical/"
rsync -az data/historical/rapm_2*.parquet "$VPS:$VPS_DIR/data/historical/"

echo "[4/4] syncing source JSON caches (incremental) ..."
rsync -az \
    data/historical/scoreboards.json \
    data/historical/espn_summaries.json \
    data/historical/gamma_events.json \
    data/historical/pm_prices.json \
    "$VPS:$VPS_DIR/data/historical/"

echo "[done] wnba sync complete"
echo
echo "  reminder: .env is managed on the VPS host (not synced)"
echo "  expected at: $VPS_DIR/.env"
echo
echo "  Required env vars:"
echo "    WNBA_DISCORD_WEBHOOK   primary channel (variant A pings here)"
echo "    WNBA_DISCORD_PREFIX    e.g. '[paper-wnba-A]'"
