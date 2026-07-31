#!/usr/bin/env python3
"""Build per-(batter, asof_date) ROLLING-L60d bat-tracking features.

Available 2024+ (~88-92% of swings tracked). Provides a fundamentally
new signal that no existing feature encodes — measured by Hawk-Eye
cameras, not derived from outcomes.

Per batter per asof_date, trailing 60 days:
  bat_speed_mean      : mean MPH on tracked swings
  bat_speed_p90       : 90th-percentile — top-end power proxy
  swing_length_mean   : feet
  attack_angle_mean   : degrees (ideal hitting plane ~ 10-15°)
  good_swing_pct      : % swings with attack_angle in [5°, 20°] (optimal)
  n_swings_tracked    : sample size (downstream models can shrink)

For game-level integration:
  build_pbp_team_lineup_features.py reads this + today's starting lineup
  → aggregates to "team's expected bat-speed today" etc.

Output:
    data/historical/bat_tracking_rolling.parquet
    columns: batter_id, asof_date, n_swings_tracked, bat_speed_mean,
             bat_speed_p90, swing_length_mean, attack_angle_mean,
             good_swing_pct
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data" / "historical"
PBP_DIR = DATA / "statcast_pbp"
OUT_PATH = DATA / "bat_tracking_rolling.parquet"

ROLLING_DAYS = 60      # batter-level signal stabilizes slower than pitcher
MIN_TRACKED_SWINGS = 30  # below this we don't trust the metrics
SWING_DESC = {"hit_into_play", "foul", "foul_tip", "swinging_strike",
              "swinging_strike_blocked", "missed_bunt", "foul_bunt"}

# Optimal attack angle window per Driveline / Tom Tango research.
OPT_AA_LOW = 5.0
OPT_AA_HIGH = 20.0


def _load_pbp(years: list[int]) -> pd.DataFrame:
    paths = []
    for y in years:
        paths.extend(sorted(PBP_DIR.glob(f"pbp_{y}_*.parquet")))
    cols = ["batter", "game_date", "description",
            "bat_speed", "swing_length", "attack_angle"]
    dfs = []
    for p in paths:
        try:
            dfs.append(pd.read_parquet(p, columns=cols))
        except Exception as exc:
            print(f"  ! failed to load {p.name}: {exc}", file=sys.stderr)
    if not dfs:
        return pd.DataFrame()
    df = pd.concat(dfs, ignore_index=True)
    df["game_date"] = pd.to_datetime(df["game_date"])
    return df


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--years", type=int, nargs="+", default=None)
    args = ap.parse_args()

    if args.years is None:
        on_disk = set()
        for p in PBP_DIR.glob("pbp_*_*.parquet"):
            on_disk.add(int(p.stem.split("_")[1]))
        # Bat-tracking is 2023+ partial, 2024+ full. Skip pre-2023.
        args.years = sorted(y for y in on_disk if y >= 2023)
    print(f"[build_bat_tracking] years={args.years}", file=sys.stderr)

    df = _load_pbp(args.years)
    if df.empty:
        print("ERROR: no data", file=sys.stderr); return 1
    # Keep only tracked swings
    df = df[df["description"].isin(SWING_DESC)
              & df["bat_speed"].notna()].copy()
    print(f"  tracked swings: {len(df):,}", file=sys.stderr)

    df["good_swing"] = (df["attack_angle"].between(OPT_AA_LOW, OPT_AA_HIGH)
                         ).astype(int)

    # Per-(batter, day) daily aggregate
    print(f"  daily aggregates ...", file=sys.stderr)
    t0 = time.time()
    daily = df.groupby(["batter", "game_date"], dropna=True).agg(
        n_swings=("bat_speed", "size"),
        sum_bs=("bat_speed", "sum"),
        sum_sl=("swing_length", "sum"),
        sum_aa=("attack_angle", "sum"),
        sum_good=("good_swing", "sum"),
        # store top-1 / bottom-1 per day so we can roll p90 fast-ish
        bs_p90_day=("bat_speed", lambda s: float(np.percentile(s, 90))
                       if len(s) >= 3 else np.nan),
    ).reset_index()
    print(f"  {len(daily):,} (batter, day) rows in {time.time()-t0:.1f}s",
          file=sys.stderr)

    # Rolling 60d per batter (date-indexed)
    print(f"  rolling {ROLLING_DAYS}d per batter ...", file=sys.stderr)
    t0 = time.time()
    parts = []
    for bid, sub in daily.groupby("batter"):
        sub = sub.sort_values("game_date").set_index("game_date")
        # Rolling SUMS over a 60d trailing window, closed='left' for
        # leakproof inference (no same-day data).
        sums = sub.drop(columns=["batter", "bs_p90_day"]).rolling(
            f"{ROLLING_DAYS}D", closed="left").sum()
        sums["bs_p90_day_mean"] = (
            sub["bs_p90_day"].rolling(f"{ROLLING_DAYS}D",
                                          closed="left").mean())
        sums["batter_id"] = bid
        sums["asof_date"] = sub.index
        parts.append(sums.reset_index(drop=True))
    rolling = pd.concat(parts, ignore_index=True)
    print(f"  {len(rolling):,} rolling rows in {time.time()-t0:.1f}s",
          file=sys.stderr)

    n = rolling["n_swings"].clip(lower=1)
    rolling["n_swings_tracked"] = rolling["n_swings"]
    rolling["bat_speed_mean"] = rolling["sum_bs"] / n
    rolling["swing_length_mean"] = rolling["sum_sl"] / n
    rolling["attack_angle_mean"] = rolling["sum_aa"] / n
    rolling["good_swing_pct"] = rolling["sum_good"] / n
    # bat_speed_p90: average of daily-p90s in the window — coarse proxy
    rolling["bat_speed_p90"] = rolling["bs_p90_day_mean"]

    rolling = rolling[rolling["n_swings_tracked"] >= MIN_TRACKED_SWINGS]

    keep = ["batter_id", "asof_date", "n_swings_tracked",
            "bat_speed_mean", "bat_speed_p90", "swing_length_mean",
            "attack_angle_mean", "good_swing_pct"]
    rolling = rolling[keep]
    rolling.to_parquet(OUT_PATH, index=False)
    print(f"\nwrote {OUT_PATH} ({OUT_PATH.stat().st_size/1e6:.1f} MB, "
          f"{len(rolling):,} rows)", file=sys.stderr)

    # Leaderboard
    latest = rolling["asof_date"].max()
    print(f"\n  --- top 10 bat_speed_mean on {latest.date()} (n_swings≥80) ---",
          file=sys.stderr)
    recent = rolling[rolling["asof_date"] >= latest - pd.Timedelta(days=2)]
    top = recent[recent["n_swings_tracked"] >= 80].sort_values(
        "bat_speed_mean", ascending=False).head(10)
    for _, r in top.iterrows():
        print(f"    bid={int(r['batter_id']):>7d}  "
              f"n={int(r['n_swings_tracked']):>4d}  "
              f"bat_speed={r['bat_speed_mean']:.1f}mph  "
              f"p90={r['bat_speed_p90']:.1f}  "
              f"good%={r['good_swing_pct']*100:.0f}",
              file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
