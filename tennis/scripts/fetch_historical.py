#!/usr/bin/env python3
"""Idempotently fetch historical tennis match data from Jeff Sackmann's
GitHub repositories.

Mirrors the structure of mlb/scripts/fetch_historical.py and
nba/scripts/fetch_historical.py. Phases:

  1. Sackmann ATP repo clone/pull -> data/historical/_sackmann_atp/
  2. Sackmann WTA repo clone/pull -> data/historical/_sackmann_wta/
  3. Parse atp_matches_YYYY.csv   -> data/historical/atp_matches.parquet
  4. Parse wta_matches_YYYY.csv   -> data/historical/wta_matches.parquet
  5. Parse atp_players.csv        -> data/historical/atp_players.parquet
  6. Parse wta_players.csv        -> data/historical/wta_players.parquet

Sackmann updates these repos daily within ~24h of a match completing.
For incremental refresh, we git-pull and re-parse only the year files
whose mtime changed.

We deliberately exclude qualifying and Challenger rounds for v0
(`atp_matches_qual_chall_*.csv` / `wta_matches_qual_itf_*.csv`). The
main-draw `atp_matches_YYYY.csv` and `wta_matches_YYYY.csv` files
cover all Slam / 1000 / 500 / 250 main draws, which is the Polymarket
coverage universe.

Default window: 2018 onwards. Pre-2018 has rule-regime drift (no
shot clock, different tiebreak rules) — see MODEL_FRAMEWORK.md §4.1.

Usage:
    python3 tennis/scripts/fetch_historical.py            # full refresh
    python3 tennis/scripts/fetch_historical.py --year 2026  # one year
    python3 tennis/scripts/fetch_historical.py --no-pull   # local only
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data" / "historical"
DATA.mkdir(parents=True, exist_ok=True)
LOG_PATH = DATA / "fetch.log"

ATP_REPO = "https://github.com/JeffSackmann/tennis_atp.git"
WTA_REPO = "https://github.com/JeffSackmann/tennis_wta.git"
ATP_DIR = DATA / "_sackmann_atp"
WTA_DIR = DATA / "_sackmann_wta"

# Default historical window. 2018 onwards per MODEL_FRAMEWORK §4.1.
START_YEAR = 2018

# Match CSV columns we keep (drop the per-set serve stats for v0 — they
# carry signal but are sparse for older years and not in v0 feature set).
# Comments mark what each column is used for downstream.
MATCH_COLUMNS = [
    # tourney
    "tourney_id", "tourney_name", "surface", "draw_size",
    "tourney_level", "tourney_date", "match_num",
    # winner
    "winner_id", "winner_seed", "winner_entry", "winner_name",
    "winner_hand", "winner_ht", "winner_ioc", "winner_age",
    # loser
    "loser_id", "loser_seed", "loser_entry", "loser_name",
    "loser_hand", "loser_ht", "loser_ioc", "loser_age",
    # outcome
    "score", "best_of", "round", "minutes",
    # rankings (entry-time)
    "winner_rank", "winner_rank_points",
    "loser_rank", "loser_rank_points",
    # serve stats (kept; used by future variants — small payload)
    "w_ace", "w_df", "w_svpt", "w_1stIn", "w_1stWon", "w_2ndWon",
    "w_SvGms", "w_bpSaved", "w_bpFaced",
    "l_ace", "l_df", "l_svpt", "l_1stIn", "l_1stWon", "l_2ndWon",
    "l_SvGms", "l_bpSaved", "l_bpFaced",
]

PLAYER_COLUMNS_RAW = [
    "player_id", "name_first", "name_last", "hand", "dob",
    "ioc", "height", "wikidata_id",
]


def log(msg: str) -> None:
    line = f"{datetime.now(timezone.utc).isoformat(timespec='seconds')} {msg}"
    print(line, flush=True)
    with LOG_PATH.open("a") as f:
        f.write(line + "\n")


def clone_or_pull(repo: str, dest: Path, *, allow_pull: bool = True) -> None:
    """Clone the Sackmann repo if missing; otherwise `git pull` when allowed.
    Initial clone always runs even when `allow_pull=False` (--no-pull only
    skips refreshing an existing checkout)."""
    if dest.exists() and (dest / ".git").is_dir():
        if not allow_pull:
            log(f"skip pull {dest.name} (--no-pull)")
            return
        log(f"git pull {dest.name}")
        res = subprocess.run(
            ["git", "-C", str(dest), "pull", "--ff-only"],
            capture_output=True, text=True,
        )
        if res.returncode != 0:
            log(f"WARN: pull failed for {dest.name}: {res.stderr.strip()}")
        return
    log(f"git clone {repo} {dest}")
    res = subprocess.run(
        ["git", "clone", "--depth", "1", repo, str(dest)],
        capture_output=True, text=True,
    )
    if res.returncode != 0:
        raise RuntimeError(f"git clone failed: {res.stderr.strip()}")


def _read_matches_csv(path: Path, tour: str) -> pd.DataFrame:
    """Read a single atp_matches_YYYY.csv / wta_matches_YYYY.csv with our
    canonical column subset. Tolerates missing columns (older years have
    fewer serve-stat columns)."""
    if not path.exists():
        return pd.DataFrame()
    df = pd.read_csv(path, low_memory=False)
    keep = [c for c in MATCH_COLUMNS if c in df.columns]
    df = df[keep].copy()
    df["tour"] = tour
    # Sackmann tourney_date is YYYYMMDD as int. Promote to a real date.
    df["tourney_date"] = pd.to_datetime(
        df["tourney_date"].astype(str).str.slice(0, 8),
        format="%Y%m%d", errors="coerce",
    )
    # Numeric coercion. Strict allowlist — tourney_id is a string like
    # "2024-580" (year-tournament), so we don't coerce by suffix.
    NUMERIC_COLS = {
        "draw_size", "match_num", "best_of", "minutes",
        "winner_id", "winner_ht", "winner_age",
        "winner_rank", "winner_rank_points",
        "loser_id", "loser_ht", "loser_age",
        "loser_rank", "loser_rank_points",
        "w_ace", "w_df", "w_svpt", "w_1stIn", "w_1stWon", "w_2ndWon",
        "w_SvGms", "w_bpSaved", "w_bpFaced",
        "l_ace", "l_df", "l_svpt", "l_1stIn", "l_1stWon", "l_2ndWon",
        "l_SvGms", "l_bpSaved", "l_bpFaced",
    }
    for col in df.columns:
        if col in NUMERIC_COLS:
            df[col] = pd.to_numeric(df[col], errors="coerce")
    # Seeds and entry tags are mixed string/numeric ("Q", "WC", "LL", "3").
    # Coerce to nullable string so pyarrow doesn't trip on the union type.
    for col in ("winner_seed", "loser_seed", "winner_entry", "loser_entry",
                "score", "round", "tourney_level", "tourney_name",
                "winner_name", "loser_name", "winner_hand", "loser_hand",
                "winner_ioc", "loser_ioc", "tourney_id", "surface"):
        if col in df.columns:
            df[col] = df[col].astype("string")
    return df


def _build_year_path(sackmann_dir: Path, tour: str, year: int) -> Path:
    fname = f"{tour}_matches_{year}.csv"
    return sackmann_dir / fname


def _build_challenger_year_path(sackmann_dir: Path, tour: str, year: int) -> Path:
    """ATP: atp_matches_qual_chall_YYYY.csv (mixed: tour-event qualifying
    + Challenger main-draws). WTA: wta_matches_qual_itf_YYYY.csv (mixed:
    qualifying + ITF + WTA-125 main-draws). In both cases the Challenger
    rows have tourney_level == 'C' which we filter to."""
    if tour == "atp":
        fname = f"atp_matches_qual_chall_{year}.csv"
    else:
        fname = f"wta_matches_qual_itf_{year}.csv"
    return sackmann_dir / fname


def phase_matches(tour: str, sackmann_dir: Path,
                  out_path: Path, year_filter: int | None) -> None:
    """Concatenate all yearly main-draw match CSVs into one parquet."""
    today_year = datetime.now(timezone.utc).year
    years = ([year_filter] if year_filter
             else list(range(START_YEAR, today_year + 1)))
    log(f"phase matches ({tour}): {len(years)} years from {years[0]} → {years[-1]}")

    frames = []
    for year in years:
        path = _build_year_path(sackmann_dir, tour, year)
        df = _read_matches_csv(path, tour)
        if df.empty:
            log(f"  skip {path.name}: missing or empty")
            continue
        log(f"  {path.name}: {len(df)} rows")
        frames.append(df)

    if not frames:
        log(f"WARN: no match data for {tour} — out_path not written")
        return

    big = pd.concat(frames, ignore_index=True)

    # When year_filter is None we rebuild the full file; when filter is set
    # we merge the new year into the existing parquet (idempotent on
    # (tour, tourney_id, match_num) which Sackmann guarantees unique).
    if year_filter is not None and out_path.exists():
        existing = pd.read_parquet(out_path)
        key = ["tour", "tourney_id", "match_num"]
        keep_existing = existing[~existing.set_index(key).index
                                  .isin(big.set_index(key).index)]
        big = pd.concat([keep_existing, big], ignore_index=True)

    big = big.sort_values(["tourney_date", "tourney_id", "match_num"],
                          kind="mergesort").reset_index(drop=True)
    big.to_parquet(out_path, index=False)
    log(f"wrote {out_path.name}: {len(big)} rows ({big['tourney_id'].nunique()} tourneys)")


def phase_challenger_matches(tour: str, sackmann_dir: Path,
                                       out_path: Path,
                                       year_filter: int | None) -> None:
    """Parse ATP Challenger / WTA-125 matches from the qual_chall (ATP) or
    qual_itf (WTA) CSVs. These files mix tour-event qualifying rounds with
    Challenger main-draws; we keep only the Challenger rows (tourney_level
    == 'C'). Output is a parallel parquet (atp_challenger_matches.parquet
    / wta_challenger_matches.parquet) that build_base_dataframe.py merges
    with the main tour parquet, tagging each row with match_tier."""
    today_year = datetime.now(timezone.utc).year
    years = ([year_filter] if year_filter
                else list(range(START_YEAR, today_year + 1)))
    log(f"phase challenger ({tour}): {len(years)} years from "
            f"{years[0]} → {years[-1]}")

    frames = []
    for year in years:
        path = _build_challenger_year_path(sackmann_dir, tour, year)
        if not path.exists():
            continue
        try:
            df = pd.read_csv(path, low_memory=False)
        except Exception as exc:
            log(f"  skip {path.name}: {exc}")
            continue
        if "tourney_level" not in df.columns:
            log(f"  skip {path.name}: no tourney_level column"); continue
        # Filter to Challenger (ATP) / WTA-125 (WTA) — both coded as 'C'
        df = df[df["tourney_level"] == "C"].copy()
        if df.empty:
            continue
        keep = [c for c in MATCH_COLUMNS if c in df.columns]
        df = df[keep].copy()
        df["tour"] = tour
        df["tourney_date"] = pd.to_datetime(
            df["tourney_date"].astype(str).str.slice(0, 8),
            format="%Y%m%d", errors="coerce")
        # Same numeric / string coercion as _read_matches_csv
        NUMERIC = {
            "draw_size", "match_num", "best_of", "minutes",
            "winner_id", "winner_ht", "winner_age",
            "winner_rank", "winner_rank_points",
            "loser_id", "loser_ht", "loser_age",
            "loser_rank", "loser_rank_points",
            "w_ace", "w_df", "w_svpt", "w_1stIn", "w_1stWon", "w_2ndWon",
            "w_SvGms", "w_bpSaved", "w_bpFaced",
            "l_ace", "l_df", "l_svpt", "l_1stIn", "l_1stWon", "l_2ndWon",
            "l_SvGms", "l_bpSaved", "l_bpFaced",
        }
        for col in df.columns:
            if col in NUMERIC:
                df[col] = pd.to_numeric(df[col], errors="coerce")
        for col in ("winner_seed", "loser_seed", "winner_entry",
                       "loser_entry", "score", "round", "tourney_level",
                       "tourney_name", "winner_name", "loser_name",
                       "winner_hand", "loser_hand", "winner_ioc",
                       "loser_ioc", "tourney_id", "surface"):
            if col in df.columns:
                df[col] = df[col].astype("string")
        log(f"  {path.name}: {len(df)} Challenger rows kept")
        frames.append(df)

    if not frames:
        log(f"WARN: no Challenger data for {tour}")
        return

    big = pd.concat(frames, ignore_index=True)
    if year_filter is not None and out_path.exists():
        existing = pd.read_parquet(out_path)
        key = ["tour", "tourney_id", "match_num"]
        keep_existing = existing[~existing.set_index(key).index
                                       .isin(big.set_index(key).index)]
        big = pd.concat([keep_existing, big], ignore_index=True)
    # Sackmann's wta_matches_qual_itf_*.csv contains exact duplicate rows
    # (same tourney_id + match_num + outcome appearing twice). Dedup by
    # the (tour, tourney_id, match_num) key — discovered 2026-05-21 when
    # WTA training panel ballooned 29k → 30k+ due to these dups.
    n_before = len(big)
    big = big.drop_duplicates(subset=["tour", "tourney_id", "match_num"],
                                  keep="first")
    if len(big) != n_before:
        log(f"  dropped {n_before - len(big)} duplicate (tourney_id, match_num) rows")
    big = big.sort_values(["tourney_date", "tourney_id", "match_num"],
                                kind="mergesort").reset_index(drop=True)
    big.to_parquet(out_path, index=False)
    log(f"wrote {out_path.name}: {len(big)} rows "
            f"({big['tourney_id'].nunique()} Challenger tourneys)")


def phase_players(tour: str, sackmann_dir: Path, out_path: Path) -> None:
    """Parse atp_players.csv / wta_players.csv into a parquet keyed by player_id."""
    fname = f"{tour}_players.csv"
    src = sackmann_dir / fname
    if not src.exists():
        log(f"WARN: {fname} missing in {sackmann_dir}")
        return
    df = pd.read_csv(src, low_memory=False)
    keep = [c for c in PLAYER_COLUMNS_RAW if c in df.columns]
    df = df[keep].copy()
    df["tour"] = tour
    df["dob"] = pd.to_datetime(
        df.get("dob").astype(str).str.slice(0, 8) if "dob" in df.columns else None,
        format="%Y%m%d", errors="coerce",
    )
    df["height"] = pd.to_numeric(df.get("height"), errors="coerce")
    df["player_id"] = pd.to_numeric(df["player_id"], errors="coerce").astype("Int64")
    df = df.dropna(subset=["player_id"])
    df["name"] = (df.get("name_first", "").fillna("").astype(str).str.strip() + " "
                  + df.get("name_last", "").fillna("").astype(str).str.strip()).str.strip()
    df.to_parquet(out_path, index=False)
    log(f"wrote {out_path.name}: {len(df)} players")


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--year", type=int, default=None,
                    help="Only ingest a single year (incremental update path)")
    p.add_argument("--no-pull", action="store_true",
                    help="Skip git pull; use local Sackmann checkouts as-is")
    p.add_argument("--tour", choices=["atp", "wta", "both"], default="both")
    args = p.parse_args()

    log(f"=== fetch_historical START year={args.year} pull={not args.no_pull} tour={args.tour} ===")

    if args.tour in ("atp", "both"):
        clone_or_pull(ATP_REPO, ATP_DIR, allow_pull=not args.no_pull)
        phase_matches("atp", ATP_DIR, DATA / "atp_matches.parquet", args.year)
        phase_challenger_matches("atp", ATP_DIR,
                                    DATA / "atp_challenger_matches.parquet",
                                    args.year)
        phase_players("atp", ATP_DIR, DATA / "atp_players.parquet")

    if args.tour in ("wta", "both"):
        clone_or_pull(WTA_REPO, WTA_DIR, allow_pull=not args.no_pull)
        phase_matches("wta", WTA_DIR, DATA / "wta_matches.parquet", args.year)
        phase_challenger_matches("wta", WTA_DIR,
                                    DATA / "wta_challenger_matches.parquet",
                                    args.year)
        phase_players("wta", WTA_DIR, DATA / "wta_players.parquet")

    log("=== fetch_historical DONE ===")
    return 0


if __name__ == "__main__":
    sys.exit(main())
