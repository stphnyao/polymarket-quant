#!/usr/bin/env python3
"""Idempotently fetch Oracle's Elixir per-year CSVs to a single parquet.

OE hosts public Google Drive folder
`drive.google.com/drive/folders/1gLSw0RLjBbtaNy0dgnGQDAZOHIgCe-HH`
with one CSV per year, 2014-current. File IDs probed 2026-05-11 and
hardcoded below. CSV schema: 165 columns, 12 rows per game (5 players
+ 1 team-summary, × 2 sides). Updated daily.

Strategy:
  - For the *current* year, always re-download (data changes daily).
  - For closed years (2014..year-1), download once and skip if cached
    (file size > 1MB sanity check).
  - Concatenate all years to data/historical/oe_games.parquet.

Run:
    python3 lol/scripts/fetch_historical.py
    python3 lol/scripts/fetch_historical.py --years 2024,2025,2026
    python3 lol/scripts/fetch_historical.py --refresh-all
"""

from __future__ import annotations

import argparse
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
import requests

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data" / "historical"
RAW = DATA / "oe_raw"
DATA.mkdir(parents=True, exist_ok=True)
RAW.mkdir(parents=True, exist_ok=True)
LOG_PATH = DATA / "fetch_historical.log"

UA = {"User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
                     "AppleWebKit/537.36"}
TIMEOUT = 120  # OE 2024 CSV is ~400MB; allow plenty of time

# Probed 2026-05-11 from the OE downloads page Drive folder
# `1gLSw0RLjBbtaNy0dgnGQDAZOHIgCe-HH`.
OE_FILE_IDS: dict[int, str] = {
    2014: "12syQsRH2QnKrQZTQQ6G5zyVeTG2pAYvu",
    2015: "1qyckLuw0-hJM8XqFhlV9l1xAbr3H78T_",
    2016: "1muyfpaIqk8_0BFkgLCWXDGNgWSXoPBwG",
    2017: "11fx3nNjSYB0X8vKxLAbYOrS2Bu6avm9A",
    2018: "1GsNetJQOMx0QJ6_FN8M1kwGvU_GPPcPZ",
    2019: "11eKtScnZcpfZcD3w3UrD7nnpfLHvj9_t",
    2020: "1dlSIczXShnv1vIfGNvBjgk-thMKA5j7d",
    2021: "1fzwTTz77hcnYjOnO9ONeoPrkWCoOSecA",
    2022: "1EHmptHyzY8owv0BAcNKtkQpMwfkURwRy",
    2023: "1XXk2LO0CsNADBB1LRGOV5rUpyZdEZ8s2",
    2024: "1IjIEhLc9n8eLKeY-yh_YigKVWbhgGBsN",
    2025: "1v6LRphp2kYciU4SXp0PCjEMuev1bDejc",
    2026: "1hnpbrUpBMS1TZI7IovfpKeZfWJH1Aptm",
}


def log(msg: str) -> None:
    line = f"{datetime.now(timezone.utc).isoformat(timespec='seconds')} {msg}"
    print(line, flush=True)
    with LOG_PATH.open("a") as f:
        f.write(line + "\n")


def _drive_download(file_id: str, dest: Path) -> int:
    """Download a public Drive file, handling Google's large-file
    confirm-token redirect. Returns bytes downloaded."""
    sess = requests.Session()
    url = "https://drive.usercontent.google.com/download"
    params = {"id": file_id, "export": "download", "authuser": "0"}
    # First request: may return HTML confirm page for big files
    r = sess.get(url, params=params, headers=UA, timeout=TIMEOUT, stream=True)
    ctype = r.headers.get("Content-Type", "")
    if "text/html" in ctype:
        # Parse the confirm token + form-action from the HTML
        body = r.text
        import re
        token_match = re.search(r'name="confirm" value="([^"]+)"', body)
        uuid_match = re.search(r'name="uuid" value="([^"]+)"', body)
        action_match = re.search(r'<form[^>]+action="([^"]+)"', body)
        if not (token_match and action_match):
            raise RuntimeError(f"Drive HTML response but no confirm token "
                                f"for {file_id}: {body[:300]}")
        action = action_match.group(1).replace("&amp;", "&")
        params2 = {"id": file_id, "export": "download", "authuser": "0",
                   "confirm": token_match.group(1)}
        if uuid_match:
            params2["uuid"] = uuid_match.group(1)
        r = sess.get(action, params=params2, headers=UA,
                     timeout=TIMEOUT, stream=True)
    r.raise_for_status()
    tmp = dest.with_suffix(dest.suffix + ".tmp")
    bytes_written = 0
    with tmp.open("wb") as f:
        for chunk in r.iter_content(chunk_size=1 << 20):  # 1MB
            if chunk:
                f.write(chunk)
                bytes_written += len(chunk)
    tmp.replace(dest)
    return bytes_written


def fetch_year(year: int, *, refresh: bool = False) -> Path:
    """Download (if needed) and return the local path for `year`."""
    fid = OE_FILE_IDS.get(year)
    if not fid:
        raise KeyError(f"No file ID known for year {year}")
    dest = RAW / f"{year}_oe_match_data.csv"
    if dest.exists() and not refresh:
        size = dest.stat().st_size
        if size > 1 << 20:  # >1MB sanity check
            return dest
        log(f"  {year} cached but suspiciously small ({size}B); re-downloading")
    log(f"  downloading {year} (Drive id={fid[:10]}...)")
    n = _drive_download(fid, dest)
    log(f"  {year} downloaded {n:,}B -> {dest.name}")
    return dest


def concat_years(years: list[int]) -> pd.DataFrame:
    frames = []
    for y in years:
        path = RAW / f"{y}_oe_match_data.csv"
        if not path.exists():
            continue
        log(f"  reading {path.name}")
        # Force string dtype for ID columns; everything else auto.
        df = pd.read_csv(path, low_memory=False, dtype={
            "gameid": "string", "playerid": "string", "teamid": "string",
            "patch": "string", "year": "Int64",
        })
        df["_year_csv"] = y
        frames.append(df)
    if not frames:
        raise RuntimeError("no per-year CSVs found to concat")
    return pd.concat(frames, ignore_index=True)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--years", default="all",
                    help="Comma-separated list (e.g. 2024,2025,2026) or 'all'")
    ap.add_argument("--refresh-all", action="store_true",
                    help="Force re-download of every year (default: only current year)")
    ap.add_argument("--no-concat", action="store_true",
                    help="Skip concat step; just download")
    args = ap.parse_args()

    if args.years == "all":
        years = sorted(OE_FILE_IDS.keys())
    else:
        years = sorted(int(y) for y in args.years.split(","))

    current_year = datetime.now(timezone.utc).year
    log(f"=== fetch_historical START years={years} ===")

    for y in years:
        force = args.refresh_all or (y == current_year)
        try:
            fetch_year(y, refresh=force)
        except Exception as exc:
            log(f"  {y} FAILED: {exc}")
        time.sleep(0.3)

    if args.no_concat:
        log("=== fetch_historical DONE (no-concat) ===")
        return 0

    # CRITICAL: concat ALL years that have CSVs cached in RAW/, not just
    # the years requested in --years. Otherwise daily refresh with
    # --years CURRENT_YEAR would silently truncate the parquet to one
    # year (the 2026-05-12 VPS data-loss incident).
    cached_years = sorted({
        int(p.stem.split("_")[0])
        for p in RAW.glob("*_oe_match_data.csv")
        if p.stem.split("_")[0].isdigit()
    })
    if cached_years != years:
        log(f"  NB: requested years={years}, but concating ALL cached "
            f"years from oe_raw/: {cached_years}")
    log("concatenating to oe_games.parquet")
    df = concat_years(cached_years)
    log(f"  total rows: {len(df):,}  unique gameid: {df['gameid'].nunique():,}")
    out = DATA / "oe_games.parquet"
    df.to_parquet(out, index=False)
    log(f"  wrote {out.name} ({out.stat().st_size / 1e6:.1f} MB)")
    log("=== fetch_historical DONE ===")
    return 0


if __name__ == "__main__":
    sys.exit(main())
