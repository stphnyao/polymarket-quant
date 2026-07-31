#!/usr/bin/env python3
"""Build per-(pitcher, asof_date) ROLLING L30d Stuff+ / plate-discipline.

The D3 ablation (2026-05-18) showed prev-year season-aggregate
Stuff+ / plate-discipline regressed PnL/$ vs D2 baseline because:
 1. Coverage was only 68% (no 2018 PBP → 2019 entries empty)
 2. Prev-year aggregates miss in-season velocity / pitch-mix changes

This rebuild produces trailing-30-day aggregates per pitcher per game
date. Coverage approaches 100% (every active pitcher has 30 days of
pitches) and the metric updates in real time.

Computation strategy:
  1. Score every pitch with the Stuff+ physics → dRE model (re-trained
     each run on 2019-2023 — same as build_stuff_plus.py).
  2. Aggregate per (pitcher, game_date): sum of pred_dre, sum of dre,
     pitch count, swing / contact / whiff buckets.
  3. Per-pitcher: roll a 30-day time-based window over the appearance
     dates, summing.
  4. Output: per (pitcher_id, asof_date) the L30d metrics.

Output:
    data/historical/pbp_rolling.parquet
    columns: pitcher_id, asof_date, n_pitches_l30d,
             rolling_stuff_plus, rolling_results_plus,
             rolling_swstr_pct, rolling_csw_pct,
             rolling_z_whiff_pct, rolling_chase_pct,
             rolling_first_strike_pct

For each game in the train pipeline, lookup is:
    pbp_rolling[(pitcher_id, max_asof_date_before(game_date))]
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import xgboost as xgb

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data" / "historical"
PBP_DIR = DATA / "statcast_pbp"
OUT_PATH = DATA / "pbp_rolling.parquet"

PHYSICS_FEATS = [
    "release_speed", "pfx_x", "pfx_z",
    "release_pos_x", "release_pos_z", "release_extension",
    "release_spin_rate", "spin_axis", "arm_angle",
]
ROLLING_DAYS = 30
MIN_PITCHES_FOR_METRIC = 80   # need at least this many pitches in window
                                # to compute Stuff+ (else NaN)
TRAIN_YEARS_FOR_DRE_MODEL = [2019, 2021, 2022, 2023]


SWINGS = {"swinging_strike", "swinging_strike_blocked",
          "foul", "foul_tip", "foul_bunt",
          "hit_into_play", "missed_bunt"}
CONTACTS = {"foul", "foul_tip", "foul_bunt", "hit_into_play"}
WHIFFS = {"swinging_strike", "swinging_strike_blocked", "missed_bunt"}
SWSTR = {"swinging_strike", "swinging_strike_blocked"}
CALLED_STRIKES = {"called_strike"}


def _load_pbp(years: list[int]) -> pd.DataFrame:
    paths = []
    for y in years:
        paths.extend(sorted(PBP_DIR.glob(f"pbp_{y}_*.parquet")))
    cols = (PHYSICS_FEATS +
            ["pitcher", "game_date", "delta_pitcher_run_exp",
             "description", "zone", "pitch_number"])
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
    print(f"  loaded {len(df):,} pitches across {len(paths)} files",
          file=sys.stderr)
    return df


def _train_dre_model(years: list[int]) -> tuple[xgb.XGBRegressor, list[str]]:
    print(f"  training physics → dRE model on years {years} ...",
          file=sys.stderr)
    df = _load_pbp(years)
    feats = [c for c in PHYSICS_FEATS if c in df.columns]
    sub = df[df["delta_pitcher_run_exp"].notna()]
    X = sub[feats].astype(float).values
    y = sub["delta_pitcher_run_exp"].astype(float).values
    clf = xgb.XGBRegressor(
        n_estimators=400, max_depth=6, learning_rate=0.05,
        reg_lambda=1.0, random_state=42, n_jobs=-1,
        tree_method="hist", missing=np.nan,
    )
    t0 = time.time()
    clf.fit(X, y)
    print(f"  trained in {time.time()-t0:.1f}s on {len(sub):,} pitches",
          file=sys.stderr)
    return clf, feats


def _per_pitcher_daily(df: pd.DataFrame, model, feats) -> pd.DataFrame:
    """For each (pitcher, game_date) aggregate the per-pitch stats."""
    print(f"  scoring pitches with physics model ...", file=sys.stderr)
    X = df[feats].astype(float).values
    df["pred_dre"] = model.predict(X)

    df["is_swing"] = df["description"].isin(SWINGS)
    df["is_contact"] = df["description"].isin(CONTACTS)
    df["is_whiff"] = df["description"].isin(WHIFFS)
    df["is_swstr"] = df["description"].isin(SWSTR)
    df["is_strike"] = df["is_swing"] | df["description"].isin(CALLED_STRIKES)
    df["is_first_pitch"] = df["pitch_number"] == 1
    z = df["zone"]
    df["in_zone"] = z.between(1, 9, inclusive="both")
    df["out_zone"] = z.between(11, 14, inclusive="both")

    print(f"  per-(pitcher,date) daily aggregates ...", file=sys.stderr)
    t0 = time.time()
    g = df.groupby(["pitcher", "game_date"], dropna=True).agg(
        n_pitches=("delta_pitcher_run_exp", "size"),
        sum_dre=("delta_pitcher_run_exp", "sum"),
        sum_pred_dre=("pred_dre", "sum"),
        n_swing=("is_swing", "sum"),
        n_swstr=("is_swstr", "sum"),
        n_strike=("is_strike", "sum"),
        n_first_pitch=("is_first_pitch", "sum"),
        n_first_pitch_strike=("is_strike",
            lambda s: int((s & df.loc[s.index, "is_first_pitch"]).sum())),
        n_z_swing=("is_swing",
            lambda s: int((s & df.loc[s.index, "in_zone"]).sum())),
        n_z_contact=("is_contact",
            lambda s: int((s & df.loc[s.index, "in_zone"]).sum())),
        n_o_swing=("is_swing",
            lambda s: int((s & df.loc[s.index, "out_zone"]).sum())),
        n_in_zone=("in_zone", "sum"),
        n_out_zone=("out_zone", "sum"),
    ).reset_index()
    print(f"  {len(g):,} per-(pitcher,day) rows in {time.time()-t0:.1f}s",
          file=sys.stderr)
    return g


def _rolling_l30d(daily: pd.DataFrame) -> pd.DataFrame:
    """Per pitcher, roll a 30-day time-based window over their daily
    aggregates. Returns one row per (pitcher, asof_date) corresponding
    to days the pitcher actually appeared."""
    print(f"  rolling {ROLLING_DAYS}d window per pitcher ...", file=sys.stderr)
    t0 = time.time()
    parts = []
    for pid, sub in daily.groupby("pitcher"):
        sub = sub.sort_values("game_date").set_index("game_date")
        # Rolling SUM over a 30-day time window (date-indexed).
        # Use closed='left' so the window is [date-30d, date) — we use
        # ONLY pitches strictly BEFORE the current appearance to make
        # this feature usable as a pre-tip predictor without leakage.
        # 'pitcher' column is constant per group, restore after rolling.
        sums = sub.drop(columns=["pitcher"]).rolling(
            f"{ROLLING_DAYS}D", closed="left").sum()
        sums["pitcher_id"] = pid
        sums["asof_date"] = sub.index
        parts.append(sums.reset_index(drop=True))
    out = pd.concat(parts, ignore_index=True)
    print(f"  {len(out):,} rolling rows in {time.time()-t0:.1f}s",
          file=sys.stderr)
    return out


def _final_rates(rolling: pd.DataFrame, all_pitcher_dates: pd.DataFrame
                   ) -> pd.DataFrame:
    """Compute the final rate columns. Drop rows with too few pitches.
    Then z-score within the rolling 30d MLB context to produce Stuff+
    and Results+ scales (mean=100, sd=10)."""
    out = rolling.copy()
    n = out["n_pitches"].clip(lower=1)

    out["rolling_n_pitches"] = out["n_pitches"]
    out["rolling_mean_dre"] = out["sum_dre"] / n
    out["rolling_mean_pred_dre"] = out["sum_pred_dre"] / n
    out["rolling_swstr_pct"] = out["n_swstr"] / n
    out["rolling_csw_pct"] = out["n_strike"] / n
    out["rolling_z_swing_pct"] = (
        out["n_z_swing"] / out["n_in_zone"].clip(lower=1))
    out["rolling_z_whiff_pct"] = 1 - (
        out["n_z_contact"] / out["n_z_swing"].clip(lower=1))
    out["rolling_chase_pct"] = (
        out["n_o_swing"] / out["n_out_zone"].clip(lower=1))
    out["rolling_first_strike_pct"] = (
        out["n_first_pitch_strike"] / out["n_first_pitch"].clip(lower=1))

    # Drop rows with insufficient sample size
    out = out[out["n_pitches"] >= MIN_PITCHES_FOR_METRIC]

    # Z-score stuff_plus / results_plus by month bucket — this gives
    # ROLLING context normalization so the metric isn't pulled by an
    # MLB-wide trend (e.g., velocity inflation year-over-year).
    out["bucket"] = pd.to_datetime(out["asof_date"]).dt.to_period("M")

    def _zscore(g: pd.DataFrame) -> pd.DataFrame:
        if len(g) < 30:
            g["rolling_stuff_plus"] = np.nan
            g["rolling_results_plus"] = np.nan
            return g
        m_d = g["rolling_mean_dre"].mean()
        s_d = g["rolling_mean_dre"].std(ddof=1) or 1.0
        m_p = g["rolling_mean_pred_dre"].mean()
        s_p = g["rolling_mean_pred_dre"].std(ddof=1) or 1.0
        # Higher dRE = better pitcher (strikeouts give +dRE_pitcher)
        g["rolling_results_plus"] = 100 + 10 * (
            g["rolling_mean_dre"] - m_d) / s_d
        g["rolling_stuff_plus"] = 100 + 10 * (
            g["rolling_mean_pred_dre"] - m_p) / s_p
        return g

    out = out.groupby("bucket", group_keys=False).apply(_zscore)
    keep = ["pitcher_id", "asof_date", "rolling_n_pitches",
            "rolling_stuff_plus", "rolling_results_plus",
            "rolling_swstr_pct", "rolling_csw_pct",
            "rolling_z_whiff_pct", "rolling_chase_pct",
            "rolling_first_strike_pct"]
    return out[keep]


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
    print(f"[build_pbp_rolling] years={args.years}", file=sys.stderr)

    # Train physics→dRE model
    model, feats = _train_dre_model(TRAIN_YEARS_FOR_DRE_MODEL)
    # Score all pitches in the score years
    df = _load_pbp(args.years)
    if df.empty:
        print("ERROR: no data", file=sys.stderr)
        return 1
    daily = _per_pitcher_daily(df, model, feats)
    rolling = _rolling_l30d(daily)
    final = _final_rates(rolling, daily)

    final.to_parquet(OUT_PATH, index=False)
    print(f"\nwrote {OUT_PATH} ({OUT_PATH.stat().st_size/1e6:.1f} MB, "
          f"{len(final):,} rows)", file=sys.stderr)

    # Sanity: top 10 Stuff+ on most recent date
    latest = final["asof_date"].max()
    print(f"\n  --- top 10 rolling Stuff+ on {latest.date()} ---",
          file=sys.stderr)
    recent = final[final["asof_date"] >= latest - pd.Timedelta(days=2)]
    top = recent.dropna(subset=["rolling_stuff_plus"]).sort_values(
        "rolling_stuff_plus", ascending=False).head(10)
    for _, r in top.iterrows():
        print(f"    pid={int(r['pitcher_id']):>7d}  "
              f"asof={r['asof_date'].strftime('%Y-%m-%d')}  "
              f"n={int(r['rolling_n_pitches']):>4d}  "
              f"stuff+={r['rolling_stuff_plus']:6.1f}  "
              f"swstr%={r['rolling_swstr_pct']*100:4.1f}",
              file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
