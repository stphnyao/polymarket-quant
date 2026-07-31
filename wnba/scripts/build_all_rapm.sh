#!/usr/bin/env bash
# Build per-season RAPM vintages.
#
# rapm_<S>.parquet = built from stints BEFORE season S starts.
#   → Used to rate players ENTERING season S without future leak.
#
# WNBA seasons are calendar years. May 1 is a safe pre-season cutoff
# (regular season starts mid-May historically).
#
# Idempotency: each vintage's input data is frozen (all stints strictly
# before its cutoff). Once a vintage exists, rebuilding it is a no-op,
# so the script skips existing parquets. Pass --force to rebuild all.
#
# Run nightly from run_refresh.sh — the script only does real work
# right after a cutoff date passes (typically the 1st of each month).
#
# Uses /usr/bin/env bash with portable indexed-array syntax (macOS
# default bash 3.x doesn't support `declare -A`).

set -euo pipefail
cd "$(dirname "$0")/.."

PY=${PYTHON:-python3}
FORCE=0
if [[ "${1:-}" == "--force" ]]; then
    FORCE=1
fi

build_one() {
    local out="$1"
    local cutoff="$2"
    if [[ "$FORCE" -eq 0 && -s "$out" ]]; then
        echo "skip $out (exists; --force to rebuild)"
        return 0
    fi
    if [[ "$cutoff" > "$(date -u +%Y-%m-%d)" ]]; then
        echo "skip $out (cutoff $cutoff > today)"
        return 0
    fi
    echo "=== building $out  (stints < $cutoff) ==="
    "$PY" scripts/build_rapm.py --date-lt "$cutoff" --out "$out"
    echo
}

# Parallel arrays of seasons and cutoff dates (everything < cutoff allowed)
SEASONS=(2019 2020 2021 2022 2023 2024 2025 2026)
CUTOFFS=("2019-05-01" "2020-05-01" "2021-05-01" "2022-05-01" \
              "2023-05-01" "2024-05-01" "2025-05-01" "2026-05-01")

for i in "${!SEASONS[@]}"; do
    build_one "data/historical/rapm_${SEASONS[$i]}.parquet" "${CUTOFFS[$i]}"
done

# Monthly vintages within the 2025 and 2026 seasons. A June 2025 game
# uses 2018-2024 + 2025-May data (cutoff = 2025-06-01). Leak-free for
# panel calibration — the panel month's games haven't been seen yet.
MONTH_CUTOFFS=("2025-06-01" "2025-07-01" "2025-08-01" "2025-09-01" \
                       "2025-10-01" "2026-06-01" "2026-07-01" "2026-08-01" \
                       "2026-09-01")
MONTH_TAGS=("2025_06" "2025_07" "2025_08" "2025_09" "2025_10" \
                  "2026_06" "2026_07" "2026_08" "2026_09")

for i in "${!MONTH_CUTOFFS[@]}"; do
    build_one "data/historical/rapm_${MONTH_TAGS[$i]}.parquet" \
                  "${MONTH_CUTOFFS[$i]}"
done

echo "done — built RAPM vintages for seasons + months"
ls -lh data/historical/rapm_2*.parquet | grep -v prev
