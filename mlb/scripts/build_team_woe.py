#!/usr/bin/env python3
"""Build per-(team, season) Weight-of-Evidence features. v2 — bug-fixed.

The residual analysis (2026-05-18) showed teams persistently over/under-
perform the market's implied home-win probability (TOR/CHC +9pp,
WSH/COL -9pp). WoE captures this structurally per team.

Fixes from v1:
  1. NaN-aware cumulative aggregation. v1 used cumsum() which treats
     NaN as 0, so 2019 games (with missing 2018 pythag) inflated the
     divisor and shifted all WoE values by ~+0.3 uniformly. v2 tracks
     non-NaN counts separately.
  2. Prior-only league baseline. v1 used the all-years league mean as
     the baseline for woe_rs/woe_ra (tiny leak from 2025-2026 data).
     v2 uses only seasons strictly before the current snapshot.
  3. Single-season YoY stability metric. v1's reported r=0.82-0.84
     was inflated by cumulative aggregation (consecutive seasons share
     most input data). v2 also reports SINGLE-SEASON-WoE stability —
     the honest skill-persistence metric.

Leak-prevention is identical to v1: per season S, only games in seasons
strictly < S contribute.

Output:
    data/historical/team_woe.parquet
    columns: team_id, season, n_home_g, woe_home_win, woe_rs_per_g,
             woe_ra_per_g
"""
from __future__ import annotations
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data" / "historical"
FEATURES_PATH = DATA / "features.parquet"
OUT_PATH = DATA / "team_woe.parquet"

EPS = 1e-9
MIN_PRIOR_HOME_GAMES = 80   # need ≥ ~half-season prior to compute WoE


def _logit(p):
    p = np.clip(p, EPS, 1 - EPS)
    return np.log(p / (1 - p))


def main() -> int:
    g = pd.read_parquet(FEATURES_PATH,
                            columns=["gamePk", "team_id", "opp_id", "season",
                                     "is_home", "rs", "ra", "game_date",
                                     "prev_pythag_winpct"])
    g["game_date"] = pd.to_datetime(g["game_date"])
    home = g[g["is_home"] == 1].copy()
    home["y"] = (home["rs"] > home["ra"]).astype(int)
    home = home.sort_values(["team_id", "season", "game_date"]).reset_index(drop=True)
    print(f"loaded {len(home):,} HOME game-team rows", file=sys.stderr)

    # ---- Prior-only league baseline per season (FIX #2) ----
    # For each season S, the baseline = mean over seasons < S.
    league_per_season = home.groupby("season").agg(
        rs_mean=("rs", "mean"), ra_mean=("ra", "mean"),
        n=("rs", "count"),
    ).reset_index()
    # Weighted-by-n cumulative mean over PRIOR seasons (shift 1)
    league_per_season["cum_rs_sum"] = (
        league_per_season["rs_mean"] * league_per_season["n"]).cumsum()
    league_per_season["cum_ra_sum"] = (
        league_per_season["ra_mean"] * league_per_season["n"]).cumsum()
    league_per_season["cum_n"] = league_per_season["n"].cumsum()
    league_per_season["prior_rs_mean"] = (
        league_per_season["cum_rs_sum"].shift(1)
        / league_per_season["cum_n"].shift(1))
    league_per_season["prior_ra_mean"] = (
        league_per_season["cum_ra_sum"].shift(1)
        / league_per_season["cum_n"].shift(1))
    # Map back: each team's row gets the league_baseline FROM SEASONS < THIS
    league_baseline_by_season = league_per_season.set_index("season")[
        ["prior_rs_mean", "prior_ra_mean"]].to_dict("index")

    # ---- Per-team WoE computation with NaN-aware aggregation (FIX #1) ----
    home["expected_home_win"] = home["prev_pythag_winpct"]
    rows = []
    for tid, sub in home.groupby("team_id"):
        sub = sub.sort_values(["season", "game_date"]).reset_index(drop=True)
        # Counts — every row counts toward n_prior
        sub["cum_n"] = (sub.index + 1).astype(float)
        sub["cum_w"] = sub["y"].cumsum().astype(float)
        sub["cum_rs"] = sub["rs"].cumsum().astype(float)
        sub["cum_ra"] = sub["ra"].cumsum().astype(float)
        # NaN-aware cumulative sums for expected_home_win:
        # SUM of non-NaN values + COUNT of non-NaN rows separately
        sub["cum_expected_sum"] = sub["expected_home_win"].fillna(0).cumsum()
        sub["cum_expected_n"] = sub["expected_home_win"].notna().cumsum().astype(float)
        # shift(1) to make pre-game
        for col in ["cum_n", "cum_w", "cum_rs", "cum_ra",
                     "cum_expected_sum", "cum_expected_n"]:
            sub[f"prior_{col.replace('cum_', '')}"] = sub[col].shift(1).fillna(0)

        # Per-season snapshot (first game of each season)
        for season, season_sub in sub.groupby("season"):
            r = season_sub.iloc[0]
            n_prior = float(r["prior_n"])
            if n_prior < MIN_PRIOR_HOME_GAMES:
                rows.append({
                    "team_id": int(tid), "season": int(season),
                    "n_home_g": int(n_prior),
                    "woe_home_win": np.nan,
                    "woe_rs_per_g": np.nan,
                    "woe_ra_per_g": np.nan,
                })
                continue
            actual_p = r["prior_w"] / n_prior
            # NaN-aware: only use rows where expected was non-NaN
            n_exp = float(r["prior_expected_n"])
            if n_exp < MIN_PRIOR_HOME_GAMES:
                expected_p = np.nan
            else:
                expected_p = r["prior_expected_sum"] / n_exp
            if not np.isnan(expected_p):
                woe_hw = _logit(actual_p) - _logit(expected_p)
            else:
                woe_hw = np.nan
            actual_rs = r["prior_rs"] / n_prior
            actual_ra = r["prior_ra"] / n_prior
            # Prior-only league baseline
            lb = league_baseline_by_season.get(int(season), {})
            lrs = lb.get("prior_rs_mean", np.nan)
            lra = lb.get("prior_ra_mean", np.nan)
            rows.append({
                "team_id": int(tid), "season": int(season),
                "n_home_g": int(n_prior),
                "woe_home_win": float(woe_hw) if not np.isnan(woe_hw) else np.nan,
                "woe_rs_per_g": float(actual_rs - lrs)
                                  if not np.isnan(lrs) else np.nan,
                "woe_ra_per_g": float(actual_ra - lra)
                                  if not np.isnan(lra) else np.nan,
            })

    woe = pd.DataFrame(rows)
    woe.to_parquet(OUT_PATH, index=False)
    print(f"  wrote {OUT_PATH}  ({len(woe):,} rows)", file=sys.stderr)

    # Sanity
    n_total = len(woe)
    n_have_woe = woe["woe_home_win"].notna().sum()
    n_pos = (woe["woe_home_win"] > 0).sum()
    n_neg = (woe["woe_home_win"] < 0).sum()
    print(f"\n  WoE distribution: {n_have_woe}/{n_total} non-NaN; "
          f"{n_pos} positive ({100*n_pos/n_have_woe:.0f}%), "
          f"{n_neg} negative ({100*n_neg/n_have_woe:.0f}%)",
          file=sys.stderr)
    print(f"  woe_home_win:  mean={woe['woe_home_win'].mean():+.4f}  "
          f"median={woe['woe_home_win'].median():+.4f}  "
          f"std={woe['woe_home_win'].std():.4f}", file=sys.stderr)
    print(f"  woe_rs_per_g:  mean={woe['woe_rs_per_g'].mean():+.4f}  "
          f"std={woe['woe_rs_per_g'].std():.4f}", file=sys.stderr)

    # 2026 leaderboard
    latest = woe["season"].max()
    print(f"\n  --- top 8 WoE home-win {latest} (n_home_g≥250) ---",
          file=sys.stderr)
    top = woe[(woe["season"] == latest) & (woe["n_home_g"] >= 250)
                & woe["woe_home_win"].notna()].sort_values(
                  "woe_home_win", ascending=False).head(8)
    for _, r in top.iterrows():
        print(f"    team_id={int(r['team_id']):>3d}  n={int(r['n_home_g']):>4d}  "
              f"woe_hw={r['woe_home_win']:+.4f}  "
              f"woe_rs={r['woe_rs_per_g']:+.3f}  "
              f"woe_ra={r['woe_ra_per_g']:+.3f}",
              file=sys.stderr)
    print(f"\n  --- bottom 5 ---", file=sys.stderr)
    bot = woe[(woe["season"] == latest) & (woe["n_home_g"] >= 250)
                & woe["woe_home_win"].notna()].sort_values(
                  "woe_home_win").head(5)
    for _, r in bot.iterrows():
        print(f"    team_id={int(r['team_id']):>3d}  n={int(r['n_home_g']):>4d}  "
              f"woe_hw={r['woe_home_win']:+.4f}  "
              f"woe_rs={r['woe_rs_per_g']:+.3f}  "
              f"woe_ra={r['woe_ra_per_g']:+.3f}",
              file=sys.stderr)

    # ---- Honest single-season YoY stability metric (FIX #3) ----
    # The OLD metric was r between cumulative-through-S-1 and
    # cumulative-through-S, which is mostly the same data → inflated r.
    # The HONEST metric: compute the WoE based on JUST THE PRIOR SEASON's
    # home games, and correlate adjacent years.
    print(f"\n=== YoY stability (HONEST single-season metric) ===",
          file=sys.stderr)
    single_season_woe = []
    for tid, sub in home.groupby("team_id"):
        for s, ssub in sub.groupby("season"):
            ssub = ssub[ssub["expected_home_win"].notna()]
            if len(ssub) < 60: continue
            ap = ssub["y"].mean()
            ep = ssub["expected_home_win"].mean()
            single_season_woe.append({
                "team_id": tid, "season": s, "n": len(ssub),
                "single_season_woe": _logit(ap) - _logit(ep),
            })
    ss_df = pd.DataFrame(single_season_woe)
    print(f"\n  Cumulative-WoE YoY r (the v1 INFLATED claim):",
          file=sys.stderr)
    for y1 in [2021, 2022, 2023, 2024]:
        y2 = y1 + 1
        piv = woe[(woe["season"].isin([y1, y2])) & woe["woe_home_win"].notna()
                       & (woe["n_home_g"] >= 200)].pivot_table(
                  index="team_id", columns="season",
                  values="woe_home_win").dropna()
        if y1 not in piv.columns or y2 not in piv.columns: continue
        r = piv[y1].corr(piv[y2])
        print(f"    {y1}→{y2}: n={len(piv):>3d}  r={r:+.3f}",
              file=sys.stderr)
    print(f"\n  Single-season-WoE YoY r (HONEST skill persistence):",
          file=sys.stderr)
    for y1 in [2021, 2022, 2023, 2024]:
        y2 = y1 + 1
        piv = ss_df[ss_df["season"].isin([y1, y2])].pivot_table(
            index="team_id", columns="season",
            values="single_season_woe").dropna()
        if y1 not in piv.columns or y2 not in piv.columns: continue
        r = piv[y1].corr(piv[y2])
        print(f"    {y1}→{y2}: n={len(piv):>3d}  r={r:+.3f}",
              file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
