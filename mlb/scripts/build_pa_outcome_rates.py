#!/usr/bin/env python3
"""Per-(player, season) plate-appearance outcome rates from Statcast PBP.

For the Monte Carlo game simulator (D11), each PA is sampled from a
multinomial over 8 outcomes:
  K, BB, HBP, single, double, triple, HR, out (BIP-out / sac)

We aggregate both batter-side and pitcher-side rates, then combine per
matchup via the log-odds Bayes prior (Tango/Tom's method):
  log(rate_AB) = log(rate_B) + log(rate_P) - log(rate_league)
This is the standard "matchup rate" formula and what FanGraphs sim
engines use.

Output:
    data/historical/pa_rates_batter.parquet
    data/historical/pa_rates_pitcher.parquet
    columns: player_id, season, n_pa, k_rate, bb_rate, hbp_rate,
             single_rate, double_rate, triple_rate, hr_rate, out_rate

Storage strategy: per (player_id, season). Lookup at game time uses
prev_season (to avoid leakage from current games).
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
OUT_BAT = DATA / "pa_rates_batter.parquet"
OUT_PIT = DATA / "pa_rates_pitcher.parquet"

MIN_PA_FOR_RATES = 50  # below this, batter is shrunk toward league
# Outcomes
OUTCOMES = ["K", "BB", "HBP", "single", "double", "triple", "HR", "out"]

# Map Statcast `events` → our 8 outcomes
EVENT_MAP = {
    "strikeout": "K", "strikeout_double_play": "K",
    "walk": "BB",
    "hit_by_pitch": "HBP",
    "single": "single",
    "double": "double",
    "triple": "triple",
    "home_run": "HR",
    # All outs (BIP and otherwise)
    "field_out": "out", "force_out": "out",
    "grounded_into_double_play": "out", "double_play": "out",
    "fielders_choice": "out", "fielders_choice_out": "out",
    "sac_fly": "out", "sac_bunt": "out", "sac_fly_double_play": "out",
    "field_error": "single",   # treat error as single for sim purposes
    "catcher_interf": "BB",     # rare; bucket with walks
}


def _load_pa_events(years: list[int]) -> pd.DataFrame:
    paths = []
    for y in years:
        paths.extend(sorted(PBP_DIR.glob(f"pbp_{y}_*.parquet")))
    cols = ["batter", "pitcher", "game_year", "events", "p_throws", "stand"]
    dfs = []
    for p in paths:
        try:
            dfs.append(pd.read_parquet(p, columns=cols))
        except Exception as exc:
            print(f"  ! failed to load {p.name}: {exc}", file=sys.stderr)
    if not dfs:
        return pd.DataFrame()
    df = pd.concat(dfs, ignore_index=True)
    df = df[df["events"].notna()].copy()
    df["outcome"] = df["events"].map(EVENT_MAP)
    df = df[df["outcome"].notna()].copy()
    return df


def _rates_per_player(df: pd.DataFrame, key_col: str) -> pd.DataFrame:
    """Aggregate per (key_col, game_year) → 8-outcome rates."""
    grp = df.groupby([key_col, "game_year", "outcome"]).size().reset_index(
        name="n")
    pivot = grp.pivot_table(index=[key_col, "game_year"], columns="outcome",
                                  values="n", fill_value=0).reset_index()
    pivot.columns.name = None
    pivot["n_pa"] = pivot[OUTCOMES].sum(axis=1)
    for o in OUTCOMES:
        pivot[f"{o.lower()}_rate"] = pivot[o] / pivot["n_pa"].clip(lower=1)
    pivot = pivot.rename(columns={key_col: "player_id", "game_year": "season"})
    return pivot[["player_id", "season", "n_pa"]
                  + [f"{o.lower()}_rate" for o in OUTCOMES]]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--years", type=int, nargs="+", default=None)
    args = ap.parse_args()
    if args.years is None:
        on_disk = set()
        for p in PBP_DIR.glob("pbp_*_*.parquet"):
            on_disk.add(int(p.stem.split("_")[1]))
        args.years = sorted(on_disk)
    print(f"[build_pa_outcome_rates] years={args.years}", file=sys.stderr)

    df = _load_pa_events(args.years)
    if df.empty:
        print("ERROR: no PA events", file=sys.stderr)
        return 1
    print(f"  total PAs: {len(df):,}", file=sys.stderr)

    print("\nbatter side ...", file=sys.stderr)
    bat = _rates_per_player(df, "batter")
    print(f"  {len(bat):,} (batter, season) rows", file=sys.stderr)
    bat.to_parquet(OUT_BAT, index=False)
    print(f"  wrote {OUT_BAT}", file=sys.stderr)

    print("\npitcher side ...", file=sys.stderr)
    pit = _rates_per_player(df, "pitcher")
    print(f"  {len(pit):,} (pitcher, season) rows", file=sys.stderr)
    pit.to_parquet(OUT_PIT, index=False)
    print(f"  wrote {OUT_PIT}", file=sys.stderr)

    # League rates per season — used for the Bayes prior
    league = df.groupby(["game_year", "outcome"]).size().reset_index(name="n")
    league_pivot = league.pivot_table(index="game_year", columns="outcome",
                                              values="n", fill_value=0).reset_index()
    league_pivot.columns.name = None
    league_pivot["n_pa"] = league_pivot[OUTCOMES].sum(axis=1)
    for o in OUTCOMES:
        league_pivot[f"{o.lower()}_rate"] = (
            league_pivot[o] / league_pivot["n_pa"].clip(lower=1))
    league_pivot = league_pivot.rename(columns={"game_year": "season"})
    OUT_LEAGUE = DATA / "pa_rates_league.parquet"
    league_pivot[["season", "n_pa"]
                    + [f"{o.lower()}_rate" for o in OUTCOMES]].to_parquet(
        OUT_LEAGUE, index=False)
    print(f"  wrote {OUT_LEAGUE}", file=sys.stderr)

    # Sanity: 2025 league rates
    print(f"\n  --- 2025 league rates ---", file=sys.stderr)
    l25 = league_pivot[league_pivot["season"] == 2025]
    if len(l25):
        for o in OUTCOMES:
            r = l25[f"{o.lower()}_rate"].iloc[0]
            print(f"    {o:<7s}  {r*100:5.2f}%", file=sys.stderr)

    # Top 5 K-rate pitchers + HR-rate batters in 2025 (n_pa ≥ 100)
    print(f"\n  --- top 5 K-rate pitchers in 2025 (n_pa≥300) ---",
          file=sys.stderr)
    top = pit[(pit["season"] == 2025) & (pit["n_pa"] >= 300)].sort_values(
        "k_rate", ascending=False).head(5)
    for _, r in top.iterrows():
        print(f"    pid={int(r['player_id'])}  n_pa={int(r['n_pa'])}  "
              f"K%={r['k_rate']*100:.1f}", file=sys.stderr)
    print(f"\n  --- top 5 HR-rate batters in 2025 (n_pa≥150) ---",
          file=sys.stderr)
    top = bat[(bat["season"] == 2025) & (bat["n_pa"] >= 150)].sort_values(
        "hr_rate", ascending=False).head(5)
    for _, r in top.iterrows():
        print(f"    pid={int(r['player_id'])}  n_pa={int(r['n_pa'])}  "
              f"HR%={r['hr_rate']*100:.1f}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
