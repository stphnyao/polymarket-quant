#!/usr/bin/env bash
# Sync local tennis/ artifacts + data to the VPS (paper-tennis production).
#
# Layout on VPS:
#   /opt/paper-tennis/scripts/      — production code (this directory's siblings)
#   /opt/paper-tennis/data/historical/  — feature parquets + artifacts
#   /opt/paper-tennis/.env          — webhook (managed on host, not synced)
#   /opt/paper-tennis/logs/         — pretip.log, settle.log, refresh.log
#
# What gets synced:
#   1. scripts/* — production code (predict_today.py, settle_paper.py, ...)
#   2. shared/_discord.py — reused helper
#   3. data/historical/*.parquet — all feature caches + raw Sackmann parquets
#   4. data/historical/artifact*.pkl — model artifacts
#   5. data/historical/{atp,wta}_players.parquet — name-id resolution
#
# Usage:
#   tennis/scripts/sync_to_vps.sh
#
# First-time setup on VPS (manual):
#   ssh root@45.82.95.149
#   mkdir -p /opt/paper-tennis/{scripts,data/historical,logs}
#   echo "TENNIS_CLAY_DISCORD_WEBHOOK=https://..." > /opt/paper-tennis/.env
#   echo "PAPER_DISCORD_PREFIX=[paper-tennis]" >> /opt/paper-tennis/.env
#   python3 -m venv /opt/paper-tennis/.venv
#   /opt/paper-tennis/.venv/bin/pip install -r requirements.txt
#   # then run this script

set -euo pipefail
cd "$(dirname "$0")/.."

VPS="${VPS:-root@45.82.95.149}"
VPS_DIR=/opt/paper-tennis

echo "[1/5] syncing scripts ..."
rsync -az --exclude='__pycache__' scripts/ "$VPS:$VPS_DIR/scripts/"

echo "[2/5] syncing shared/_discord.py ..."
rsync -az ../shared/_discord.py "$VPS:$VPS_DIR/scripts/_discord.py"

echo "[3/5] syncing systemd units ..."
rsync -az systemd/ "$VPS:$VPS_DIR/systemd/"

echo "[4/5] syncing feature parquets + raw Sackmann + PM caches ..."
rsync -az \
    data/historical/matches.parquet \
    data/historical/atp_matches.parquet \
    data/historical/wta_matches.parquet \
    data/historical/atp_players.parquet \
    data/historical/wta_players.parquet \
    data/historical/elo.parquet \
    data/historical/rolling_form.parquet \
    data/historical/h2h.parquet \
    data/historical/fatigue.parquet \
    data/historical/serve_features.parquet \
    data/historical/injury_proxy.parquet \
    data/historical/motivation_features.parquet \
    data/historical/gamma_events.json \
    data/historical/pm_prices.json \
    "$VPS:$VPS_DIR/data/historical/"

echo "[5/5] syncing artifacts ..."
rsync -az --progress \
    data/historical/artifact.pkl \
    data/historical/artifact_atp.pkl \
    data/historical/artifact_wta.pkl \
    "$VPS:$VPS_DIR/data/historical/"

# Optional previous-artifact rotation
if [[ -f data/historical/artifact_prev.pkl ]]; then
    rsync -az data/historical/artifact_prev.pkl \
        "$VPS:$VPS_DIR/data/historical/"
fi

echo "[done] tennis sync complete"
echo
echo "  Reminder: .env managed on VPS (not synced). Expected:"
echo "    $VPS_DIR/.env contains:"
echo "      TENNIS_CLAY_DISCORD_WEBHOOK=..."
echo "      PAPER_DISCORD_PREFIX=[paper-tennis]"
echo
echo "  systemd install (one-time):"
echo "    ssh $VPS"
echo "    cp $VPS_DIR/systemd/paper-tennis-*.{service,timer} /etc/systemd/system/"
echo "    systemctl daemon-reload"
echo "    systemctl enable --now paper-tennis-{refresh,settle,pretip}.timer"
