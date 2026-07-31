#!/usr/bin/env python3
"""Idempotent per-month bulk fetch of Statcast pitch-by-pitch data.

Why: The existing statcast/*.parquet files are Baseball Savant
season-aggregate leaderboards (272 batters × 15 cols). That's enough
for the model's `sp_prev_year_xera` / `sp_prev_year_xwoba` features
but not for the next generation of features we want — Stuff+, plate
discipline rates, leverage-weighted bullpen, contact quality.

This script pulls the raw per-pitch data (118 cols × ~700K pitches/year)
via pybaseball.statcast(), writes one parquet per month.

Storage layout:
    data/historical/statcast_pbp/pbp_YYYY_MM.parquet

Each file is independent + atomic — daily incremental re-fetches the
CURRENT month and overwrites in place, so partial-month updates work
without append logic. Per-month means ~96 files for 8 seasons; loading
all of them takes ~10s and produces a ~5M-row DataFrame.

Resumable: skip months whose parquet already exists unless --force.

CLI:
    python3 scripts/fetch_statcast_pbp.py                      # 2019..today
    python3 scripts/fetch_statcast_pbp.py --years 2024 2025    # specific years
    python3 scripts/fetch_statcast_pbp.py --year 2026 --month 5  # one month
    python3 scripts/fetch_statcast_pbp.py --incremental        # current month only
    python3 scripts/fetch_statcast_pbp.py --force              # overwrite existing
"""
from __future__ import annotations

import argparse
import calendar
import sys
import time
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

import pandas as pd
import pybaseball as pyb

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data" / "historical"
OUT_DIR = DATA / "statcast_pbp"
OUT_DIR.mkdir(parents=True, exist_ok=True)

DEFAULT_START_YEAR = 2019
# MLB regular season runs ~Mar/Apr → Sep/Oct. We fetch all months from
# March through October to capture spring training (Mar) + postseason
# (Oct, sometimes early Nov). Nov-Feb are empty so we skip them.
SEASON_MONTHS = list(range(3, 12))   # 3..11 inclusive

# pybaseball caches its raw HTTP calls but we still want a per-call sleep
# to be nice to Baseball Savant (no published rate limit but they
# throttle aggressive scrapers).
SLEEP_BETWEEN_MONTHS = 1.0


def _month_path(year: int, month: int) -> Path:
    return OUT_DIR / f"pbp_{year}_{month:02d}.parquet"


def _month_bounds(year: int, month: int) -> tuple[date, date]:
    first = date(year, month, 1)
    last = date(year, month, calendar.monthrange(year, month)[1])
    # Don't fetch beyond today
    today = datetime.now(timezone.utc).date()
    if last > today:
        last = today
    return first, last


def _fetch_month(year: int, month: int) -> pd.DataFrame | None:
    start, end = _month_bounds(year, month)
    if start > end:
        return None  # future month
    print(f"  fetching {start}..{end} ...", flush=True)
    t0 = time.time()
    try:
        df = pyb.statcast(start_dt=start.isoformat(),
                          end_dt=end.isoformat(), verbose=False)
    except Exception as exc:
        print(f"    ! fetch failed: {exc}", file=sys.stderr)
        return None
    if df is None or len(df) == 0:
        print(f"    (empty — {start.year}-{start.month:02d} had no games)",
              file=sys.stderr)
        return None
    print(f"  {len(df):,} pitches in {time.time()-t0:.1f}s "
          f"({df.memory_usage(deep=True).sum()/1e6:.1f} MB in-memory)",
          file=sys.stderr)
    return df


def _atomic_write_parquet(path: Path, df: pd.DataFrame) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    df.to_parquet(tmp, index=False)
    tmp.replace(path)


def fetch(years: list[int], months: list[int] | None = None,
          force: bool = False) -> dict:
    """Pull Statcast PBP for the given years/months. Skip existing
    files unless force=True. Return a summary dict."""
    if months is None:
        months = SEASON_MONTHS
    summary = {"fetched": [], "skipped": [], "empty": [], "failed": []}
    today = datetime.now(timezone.utc).date()
    for y in years:
        for m in months:
            # Skip future months
            if date(y, m, 1) > today:
                continue
            out = _month_path(y, m)
            if out.exists() and not force:
                summary["skipped"].append(f"{y}-{m:02d}")
                continue
            df = _fetch_month(y, m)
            if df is None:
                summary["empty"].append(f"{y}-{m:02d}")
                continue
            try:
                _atomic_write_parquet(out, df)
                size_mb = out.stat().st_size / 1e6
                print(f"  wrote {out.name} ({size_mb:.1f} MB)",
                      file=sys.stderr)
                summary["fetched"].append(f"{y}-{m:02d}")
            except Exception as exc:
                print(f"  ! write failed for {y}-{m:02d}: {exc}",
                      file=sys.stderr)
                summary["failed"].append(f"{y}-{m:02d}")
            time.sleep(SLEEP_BETWEEN_MONTHS)
    return summary


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--years", type=int, nargs="+", default=None,
                    help="Years to fetch (e.g. 2019 2020 2021). "
                         f"Default: {DEFAULT_START_YEAR}..current.")
    ap.add_argument("--year", type=int, default=None,
                    help="Shorthand for --years <year>. Pairs with --month.")
    ap.add_argument("--month", type=int, default=None,
                    help="Single month to fetch. Requires --year.")
    ap.add_argument("--incremental", action="store_true",
                    help="Fetch only the current month (overwrites). "
                         "Use for daily refresh.")
    ap.add_argument("--force", action="store_true",
                    help="Overwrite existing parquets.")
    args = ap.parse_args()

    today = datetime.now(timezone.utc).date()

    if args.incremental:
        years = [today.year]
        months = [today.month]
        args.force = True
    elif args.year is not None:
        years = [args.year]
        months = [args.month] if args.month else None
    elif args.years:
        years = args.years
        months = None
    else:
        years = list(range(DEFAULT_START_YEAR, today.year + 1))
        months = None

    print(f"[fetch_statcast_pbp] years={years} months={months or 'season'}",
          file=sys.stderr)
    summary = fetch(years, months, force=args.force)
    print(f"\n  fetched: {len(summary['fetched'])}  "
          f"skipped: {len(summary['skipped'])}  "
          f"empty: {len(summary['empty'])}  "
          f"failed: {len(summary['failed'])}", file=sys.stderr)
    if summary['failed']:
        print(f"  FAILED months: {summary['failed']}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
