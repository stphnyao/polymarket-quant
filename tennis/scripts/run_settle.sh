#!/usr/bin/env bash
# Settle yesterday's paper trades using fresh Sackmann data.
# Called by paper-tennis-settle.timer (daily at ~13:00 UTC).
set -euo pipefail
cd "$(dirname "$0")/.."

# Resolve Python: prefer this project's .venv (has pyarrow + sklearn + catboost),
# fall back to paper-rapm's venv if our local one is missing, then to system
# python3. The fallback chain mirrors paper-rapm/paper-mlb run_*.sh so the
# script works identically under systemd AND manual invocation. Fixed
# 2026-05-20 after a manual settle hit ModuleNotFoundError on /usr/bin/python3.
PY="${PYTHON:-$( [[ -x .venv/bin/python ]] && echo .venv/bin/python \
                  || ([[ -x /opt/paper-rapm/.venv/bin/python ]] \
                        && echo /opt/paper-rapm/.venv/bin/python \
                        || echo python3) )}"
PYTHON="$PY"
export PYTHON

echo "=== run_settle START $(date -u +%FT%TZ) ==="

# 1. Ensure Sackmann fresh
echo "[1/3] fetch_historical (incremental Sackmann update)"
$PYTHON scripts/fetch_historical.py

# 2. Rebuild base dataframe so settle_paper.py has matches.parquet up to date
echo "[2/3] build_base_dataframe"
$PYTHON scripts/build_base_dataframe.py

# 3. Settle
echo "[3/4] settle_paper"
$PYTHON scripts/settle_paper.py

# 4. Post-fix deployed-slice report. Non-fatal: settlement itself is the
# critical path; this just summarizes WTA Clay evidence after the latest
# regime reset.
echo "[4/4] wta_clay_postfix_report"
$PYTHON scripts/wta_clay_postfix_report.py \
    || echo "  WARN: wta_clay_postfix_report returned non-zero; settle unaffected."

echo "=== run_settle DONE $(date -u +%FT%TZ) ==="
