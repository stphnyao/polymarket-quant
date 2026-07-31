#!/usr/bin/env bash
# Sync local nba/ artifacts + data to the VPS (paper-rapm production).
#
# What gets synced (in this order):
#   1. scripts/* — production code (incl. cache_summaries.py, build_all_rapm.sh)
#   2. shared/_discord.py — webhook helper (lives at scripts/_discord.py on VPS)
#   3. data/historical/rapm_*_*.parquet — all 7 strict season-vintage RAPM
#   4. data/historical/{plog_cache.parquet, box_team_cache.parquet} — feature
#       caches consumed by build_features_dk.py + walk_forward.py + train_artifact
#   5. data/historical/{artifact.pkl, artifact_prev.pkl}
#   6. data/historical/{scoreboards.json, espn_summaries.json}  (--full only)
#
# Usage:
#   scripts/sync_to_vps.sh           # scripts + caches + small artifacts
#   scripts/sync_to_vps.sh --full    # also sync big data files (4.5+GB)

set -euo pipefail
cd "$(dirname "$0")/.."

VPS=root@45.82.95.149
VPS_DIR=/opt/paper-rapm

echo "[1/5] syncing scripts ..."
rsync -az scripts/ $VPS:$VPS_DIR/scripts/

echo "[2/5] syncing shared/_discord.py ..."
rsync -az ../shared/_discord.py $VPS:$VPS_DIR/scripts/_discord.py

echo "[3/5] syncing season-vintage RAPM files (7 strict-convention) ..."
rsync -az \
    data/historical/rapm_2019_20.parquet \
    data/historical/rapm_2020_21.parquet \
    data/historical/rapm_2021_22.parquet \
    data/historical/rapm_2022_23.parquet \
    data/historical/rapm_2023_24.parquet \
    data/historical/rapm_2024_25.parquet \
    data/historical/rapm_2025_26.parquet \
    $VPS:$VPS_DIR/data/historical/

echo "[4/5] syncing feature caches (plog + box-team + darko + roster + KF) ..."
rsync -az \
    data/historical/plog_cache.parquet \
    data/historical/box_team_cache.parquet \
    data/historical/darko_history.parquet \
    data/historical/roster_features.parquet \
    data/historical/kf_features.parquet \
    $VPS:$VPS_DIR/data/historical/

echo "[5/5] syncing artifact (TabPFN bundle, ~46 MB) + prev ..."
rsync -az \
    data/historical/artifact.pkl \
    data/historical/artifact_prev.pkl \
    $VPS:$VPS_DIR/data/historical/

if [[ "${1:-}" == "--full" ]]; then
    echo "[+] syncing large data files (espn_summaries + scoreboards, ~5 GB) ..."
    rsync -avz \
        data/historical/espn_summaries.json \
        data/historical/scoreboards.json \
        $VPS:$VPS_DIR/data/historical/
fi

echo "[done] sync complete"
