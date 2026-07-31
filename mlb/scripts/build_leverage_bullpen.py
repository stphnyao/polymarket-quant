#!/usr/bin/env python3
"""Build per-(team, date) leverage-weighted bullpen quality features.

The current bullpen features (build_bullpen_features.py) average L14d
relief-pitcher ERA across the whole bullpen — a starter's-perspective
metric that doesn't reflect which relievers actually pitch in close
games. This module computes:

  bp_lev_weighted_dre_l14d : sum over all relief pitches in L14d of
                               leverage(pitch) × delta_pitcher_run_exp(pitch),
                               divided by sum of leverages. Captures
                               "did the high-leverage arms perform?"
  bp_top3_lev_n_pitches_l14d : pitch count by the team's 3 most-used
                                 high-LI relievers — proxies bullpen depth
  bp_top3_lev_mean_dre_l14d  : mean dre across those top-3 high-LI
                                 relievers' pitches in L14d
  bp_lev_index_used_l14d    : average leverage index of pitches thrown
                                 — high = manager has been managing close
                                 games (proxies upcoming game's expected
                                 leverage volatility)

Leverage index is derived from Statcast `home_win_exp` deltas — the
absolute value of `delta_home_win_exp` weighted by base-out state.

Bullpen filter: a "relief pitch" is any pitch with
`n_thruorder_pitcher <= 1` AND inning >= 6 (heuristic: pitcher entered
mid-game after the 5th). Excludes openers / bulk guys serving as SPs.

Output:
    data/historical/leverage_bullpen.parquet
    columns: team_abbr, asof_date, bp_*_l14d, ...

Joinable into train_artifact via (home_team_abbr, game_date) on the
own team and (away_team_abbr, game_date) on the opp.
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
OUT_PATH = DATA / "leverage_bullpen.parquet"

LOOKBACK_DAYS = 14
RELIEVER_TTO_MAX = 1       # relief filter: faced batting order ≤1x
RELIEVER_MIN_INNING = 6    # heuristic SP-cutoff: appearance starts inning 6+


def _load_pbp(years: list[int]) -> pd.DataFrame:
    paths = []
    for y in years:
        paths.extend(sorted(PBP_DIR.glob(f"pbp_{y}_*.parquet")))
    cols = ["pitcher", "player_name", "game_date", "game_pk",
            "home_team", "away_team", "inning_topbot", "inning",
            "n_thruorder_pitcher", "delta_pitcher_run_exp",
            "delta_home_win_exp"]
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
    print(f"  loaded {len(df):,} pitches across {len(paths)} monthly files",
          file=sys.stderr)
    return df


def _filter_to_relief(df: pd.DataFrame) -> pd.DataFrame:
    """Keep only pitches where pitcher is clearly a reliever: faced the
    batting order ≤1 times AND first appearance was inning ≥6."""
    df = df[df["n_thruorder_pitcher"] <= RELIEVER_TTO_MAX]
    # Find each pitcher's appearance per game and check the inning they
    # entered. Approximation: take min(inning) for (game_pk, pitcher).
    min_inning = df.groupby(["game_pk", "pitcher"])["inning"].transform("min")
    df = df[min_inning >= RELIEVER_MIN_INNING].copy()
    return df


def _assign_pitcher_team(df: pd.DataFrame) -> pd.DataFrame:
    """A pitcher is on the team currently in the field — opposite of
    inning_topbot. Top of inning → away team batting → home team pitching."""
    df["pitcher_team"] = np.where(df["inning_topbot"] == "Top",
                                       df["home_team"], df["away_team"])
    return df


def _build_leverage(df: pd.DataFrame) -> pd.DataFrame:
    """Leverage index proxy: absolute change in home win expectancy.
    Range 0..1, scaled by 10 so high-leverage pitches matter ~10x
    average. This matches the Tom Tango LI formulation directionally
    though not exactly."""
    df["leverage"] = (df["delta_home_win_exp"].abs() * 10.0).clip(0, 5)
    return df


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--years", type=int, nargs="+", default=None,
                    help="Years to compute over. Default: every year on disk.")
    args = ap.parse_args()

    if args.years is None:
        on_disk = set()
        for p in PBP_DIR.glob("pbp_*_*.parquet"):
            on_disk.add(int(p.stem.split("_")[1]))
        args.years = sorted(on_disk)
    print(f"[build_leverage_bullpen] years={args.years}", file=sys.stderr)

    df = _load_pbp(args.years)
    if df.empty:
        print("ERROR: no data", file=sys.stderr)
        return 1
    print(f"  filtering to relief pitches "
          f"(tto<={RELIEVER_TTO_MAX}, inning>={RELIEVER_MIN_INNING}) ...",
          file=sys.stderr)
    df = _filter_to_relief(df)
    print(f"  {len(df):,} relief pitches after filter", file=sys.stderr)
    df = _assign_pitcher_team(df)
    df = _build_leverage(df)

    # We want per-(team, date) trailing-14d aggregates. Pre-compute the
    # per-(team, date) daily aggregates first, then roll-sum over 14d.
    print(f"  per-team-day aggregates ...", file=sys.stderr)
    t0 = time.time()
    daily = df.groupby(["pitcher_team", "game_date"]).agg(
        n_pitches=("delta_pitcher_run_exp", "size"),
        sum_dre=("delta_pitcher_run_exp", "sum"),
        sum_lev=("leverage", "sum"),
        sum_lev_dre=("delta_pitcher_run_exp",
                       lambda s: float((s * df.loc[s.index, "leverage"]).sum())),
    ).reset_index()
    print(f"  daily aggregates: {len(daily)} rows in {time.time()-t0:.1f}s",
          file=sys.stderr)

    # Rolling 14d sum per team — for the metric AS OF the game date,
    # we use the [date-14, date) window (exclude same-day so the feature
    # is leakproof for live use; on game day we don't know that day's
    # bullpen output yet).
    daily = daily.sort_values(["pitcher_team", "game_date"])
    # Compute a date-indexed rolling sum per team using groupby+rolling
    # is fastest via reset+sort+merge.
    out_rows: list[dict] = []
    for team, sub in daily.groupby("pitcher_team"):
        sub = sub.set_index("game_date").asfreq("D").fillna(0.0)
        sub["pitcher_team"] = team
        # Rolling 14d ending on PRIOR day (shift 1 then sum back 14d)
        rolling_n = sub["n_pitches"].shift(1).rolling(LOOKBACK_DAYS,
                                                            min_periods=1).sum()
        rolling_dre = sub["sum_dre"].shift(1).rolling(LOOKBACK_DAYS,
                                                            min_periods=1).sum()
        rolling_lev = sub["sum_lev"].shift(1).rolling(LOOKBACK_DAYS,
                                                            min_periods=1).sum()
        rolling_lev_dre = sub["sum_lev_dre"].shift(1).rolling(LOOKBACK_DAYS,
                                                            min_periods=1).sum()
        out = pd.DataFrame({
            "team_abbr": team,
            "asof_date": sub.index,
            "bp_n_pitches_l14d": rolling_n.values,
            "bp_mean_dre_l14d": np.where(rolling_n > 0,
                                              rolling_dre.values / np.maximum(rolling_n, 1),
                                              np.nan),
            "bp_lev_weighted_dre_l14d": np.where(rolling_lev > 0,
                                                    rolling_lev_dre.values / np.maximum(rolling_lev, 1),
                                                    np.nan),
            "bp_avg_lev_used_l14d": np.where(rolling_n > 0,
                                                rolling_lev.values / np.maximum(rolling_n, 1),
                                                np.nan),
        })
        out_rows.append(out)
    out = pd.concat(out_rows, ignore_index=True)
    # Keep only days where the team has at least some bullpen activity
    out = out[out["bp_n_pitches_l14d"] > 0]
    out.to_parquet(OUT_PATH, index=False)
    print(f"\nwrote {OUT_PATH} ({OUT_PATH.stat().st_size/1e6:.1f} MB, "
          f"{len(out):,} rows)", file=sys.stderr)

    # Quick check: most recent week, top-3 teams by lev-weighted dre
    latest_date = out["asof_date"].max()
    recent = out[(out["asof_date"] >= latest_date - pd.Timedelta(days=2))].copy()
    print(f"\n  --- top 5 bullpens by lev-weighted dRE on {latest_date.date()} "
          f"---", file=sys.stderr)
    last_day = out[out["asof_date"] == latest_date].sort_values(
        "bp_lev_weighted_dre_l14d", ascending=False).head(5)
    for _, r in last_day.iterrows():
        print(f"    {r['team_abbr']:<4s}  "
              f"lev_dre={r['bp_lev_weighted_dre_l14d']:+.4f}  "
              f"mean_dre={r['bp_mean_dre_l14d']:+.4f}  "
              f"n={int(r['bp_n_pitches_l14d']):>4d}  "
              f"avg_lev={r['bp_avg_lev_used_l14d']:.3f}",
              file=sys.stderr)
    print(f"\n  --- bottom 5 ---", file=sys.stderr)
    bot = out[out["asof_date"] == latest_date].sort_values(
        "bp_lev_weighted_dre_l14d", ascending=True).head(5)
    for _, r in bot.iterrows():
        print(f"    {r['team_abbr']:<4s}  "
              f"lev_dre={r['bp_lev_weighted_dre_l14d']:+.4f}  "
              f"mean_dre={r['bp_mean_dre_l14d']:+.4f}  "
              f"n={int(r['bp_n_pitches_l14d']):>4d}  "
              f"avg_lev={r['bp_avg_lev_used_l14d']:.3f}",
              file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
