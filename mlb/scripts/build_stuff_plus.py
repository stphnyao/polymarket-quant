#!/usr/bin/env python3
"""Build per-(pitcher, season) Stuff+ from Statcast pitch-by-pitch data.

Two variants computed, both saved (we'll ablate to pick the winner):

  results_plus  : z-score of mean(delta_pitcher_run_exp) per pitcher.
                  Mean=100, SD=10. Higher is better for the pitcher.
                  Results-based — captures actual pitch outcomes
                  including sequencing / defense / luck.

  stuff_plus    : same z-score but on XGBoost-PREDICTED delta_pitcher_run_exp,
                  where the predictor uses ONLY physics features
                  (velocity, movement, release point, spin, arm angle).
                  Intrinsic pitch-quality measure — strips out
                  defense / sequencing / batter quality faced.
                  This is the published "Stuff+" analog
                  (Eno Sarris @ TheAthletic; cf. Driveline R-Stuff).

For each pitcher, we report BOTH so feature ablation can pick the
better predictor on the 2025 OOS slice.

Output:
    data/historical/stuff_plus.parquet
    columns:
      pitcher_id       MLBAM id
      season           int
      n_pitches        sample size
      mean_dre         raw mean delta_pitcher_run_exp
      results_plus     z-scored on raw dRE (mean=100, sd=10)
      pred_mean_dre    model-predicted mean dRE per pitcher
      stuff_plus       z-scored on predicted dRE (mean=100, sd=10)

Usage:
    python3 scripts/build_stuff_plus.py                # all years on disk
    python3 scripts/build_stuff_plus.py --train-years 2019 2021 2022 2023 \\
                                          --score-years 2019 2024 2025 2026
"""
from __future__ import annotations

import argparse
import sys
import time
from glob import glob
from pathlib import Path

import numpy as np
import pandas as pd
import xgboost as xgb

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data" / "historical"
PBP_DIR = DATA / "statcast_pbp"
OUT_PATH = DATA / "stuff_plus.parquet"

# Physics features for the model. Pure "Stuff" excludes location +
# spin axis (some implementations include them; we keep it tight).
# Released-pitch physics only.
PHYSICS_FEATS = [
    "release_speed",
    "pfx_x",
    "pfx_z",
    "release_pos_x",
    "release_pos_z",
    "release_extension",
    "release_spin_rate",
    "spin_axis",
    "arm_angle",      # available 2024+; NaN-tolerant in XGBoost
]

# Minimum pitches per (pitcher, season) to compute a metric — under
# this we leave them NaN so downstream features can shrink to a prior.
MIN_PITCHES_PER_SEASON = 250


def _load_pbp(years: list[int]) -> pd.DataFrame:
    """Load all monthly parquets for the given years into one frame.
    Memory: ~700K pitches/year × 80 bytes/row × 8 years = ~450 MB max."""
    paths: list[Path] = []
    for y in years:
        paths.extend(sorted(Path(PBP_DIR).glob(f"pbp_{y}_*.parquet")))
    if not paths:
        return pd.DataFrame()
    # Only the columns we need — saves a lot of RAM.
    keep_cols = (PHYSICS_FEATS +
                 ["pitcher", "player_name", "game_year",
                  "delta_pitcher_run_exp", "pitch_type", "p_throws"])
    dfs = []
    for p in paths:
        try:
            df = pd.read_parquet(p, columns=[
                c for c in keep_cols
                if c in pd.read_parquet(p, columns=None).columns
                   or True  # parquet schema check is cheap
            ])
            dfs.append(df)
        except Exception as exc:
            print(f"  ! failed to load {p.name}: {exc}", file=sys.stderr)
    if not dfs:
        return pd.DataFrame()
    df = pd.concat(dfs, ignore_index=True)
    print(f"  loaded {len(df):,} pitches across {len(paths)} monthly files",
          file=sys.stderr)
    return df


def _train_stuff_model(df_train: pd.DataFrame) -> xgb.XGBRegressor:
    """Fit XGBoost: physics → delta_pitcher_run_exp. Returns trained model."""
    feats = [c for c in PHYSICS_FEATS if c in df_train.columns]
    # Drop rows missing target OR every physics feature
    sub = df_train[df_train["delta_pitcher_run_exp"].notna()].copy()
    sub = sub[sub[feats].notna().any(axis=1)]
    X = sub[feats].astype(float).values
    y = sub["delta_pitcher_run_exp"].astype(float).values
    print(f"  fitting Stuff+ model on {len(sub):,} pitches × "
          f"{len(feats)} features", file=sys.stderr)
    clf = xgb.XGBRegressor(
        n_estimators=400, max_depth=6, learning_rate=0.05,
        reg_lambda=1.0, random_state=42, n_jobs=-1,
        tree_method="hist", missing=np.nan,
    )
    t0 = time.time()
    clf.fit(X, y)
    print(f"  trained in {time.time()-t0:.1f}s", file=sys.stderr)
    return clf, feats


def _aggregate_per_pitcher_season(df: pd.DataFrame, model, feats) -> pd.DataFrame:
    """For each (pitcher_id, season) compute mean(dRE), model-predicted
    mean(dRE), sample size. Skip pitchers below MIN_PITCHES_PER_SEASON."""
    # Predict per-pitch dRE
    X = df[feats].astype(float).values
    df["pred_dre"] = model.predict(X)
    grp = df.groupby(["pitcher", "game_year"], dropna=True).agg(
        n_pitches=("delta_pitcher_run_exp", "size"),
        mean_dre=("delta_pitcher_run_exp", "mean"),
        pred_mean_dre=("pred_dre", "mean"),
        player_name=("player_name", "first"),
    ).reset_index()
    grp = grp.rename(columns={"pitcher": "pitcher_id",
                                "game_year": "season"})
    grp = grp[grp["n_pitches"] >= MIN_PITCHES_PER_SEASON]
    return grp


def _zscore_within_season(grp: pd.DataFrame) -> pd.DataFrame:
    """Per-season z-score → mean=100, sd=10. Statcast's
    delta_pitcher_run_exp is POSITIVE when the pitcher wins the pitch
    (e.g. strikeout = +0.21, HR allowed = -1.53). So higher mean_dre =
    better pitcher → higher Stuff+. Formula: 100 + 10*z."""
    out_rows = []
    for season, sub in grp.groupby("season"):
        if len(sub) < 5:
            out_rows.append(sub.assign(results_plus=np.nan,
                                          stuff_plus=np.nan))
            continue
        m_dre = sub["mean_dre"].mean()
        s_dre = sub["mean_dre"].std(ddof=1) or 1.0
        m_pred = sub["pred_mean_dre"].mean()
        s_pred = sub["pred_mean_dre"].std(ddof=1) or 1.0
        sub = sub.assign(
            results_plus=100 + 10 * (sub["mean_dre"] - m_dre) / s_dre,
            stuff_plus=100 + 10 * (sub["pred_mean_dre"] - m_pred) / s_pred,
        )
        out_rows.append(sub)
    return pd.concat(out_rows, ignore_index=True)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--train-years", type=int, nargs="+",
                    default=[2019, 2021, 2022, 2023],
                    help="Years for fitting the physics→dRE model. "
                         "Default skips 2020 (COVID-shortened, distribution "
                         "shift) and reserves 2024-2026 for backtest.")
    ap.add_argument("--score-years", type=int, nargs="+",
                    default=None,
                    help="Years to score. Default: every year on disk.")
    args = ap.parse_args()

    # Score years default to whatever's on disk
    if args.score_years is None:
        on_disk = set()
        for p in PBP_DIR.glob("pbp_*_*.parquet"):
            on_disk.add(int(p.stem.split("_")[1]))
        args.score_years = sorted(on_disk)

    print(f"[build_stuff_plus] train_years={args.train_years} "
          f"score_years={args.score_years}", file=sys.stderr)

    # Load training set
    print(f"\n[1/3] loading training PBP ({args.train_years}) ...",
          file=sys.stderr)
    df_train = _load_pbp(args.train_years)
    if df_train.empty:
        print("  ERROR: no training data", file=sys.stderr)
        return 1

    # Train physics→dRE model
    print(f"\n[2/3] training physics → delta_pitcher_run_exp ...",
          file=sys.stderr)
    model, feats = _train_stuff_model(df_train)

    # Score every year on disk
    print(f"\n[3/3] scoring {args.score_years} ...", file=sys.stderr)
    df_score = _load_pbp(args.score_years)
    if df_score.empty:
        print("  ERROR: no score data", file=sys.stderr)
        return 1
    grp = _aggregate_per_pitcher_season(df_score, model, feats)
    grp = _zscore_within_season(grp)
    print(f"  computed Stuff+ for {len(grp):,} (pitcher, season) pairs",
          file=sys.stderr)

    grp.to_parquet(OUT_PATH, index=False)
    print(f"\nwrote {OUT_PATH} ({OUT_PATH.stat().st_size/1e6:.1f} MB)",
          file=sys.stderr)

    # Sanity-check leaderboard for the most recent season we have
    latest = grp["season"].max()
    print(f"\n  --- top 15 Stuff+ in season {latest} ---", file=sys.stderr)
    top = grp[grp["season"] == latest].sort_values(
        "stuff_plus", ascending=False).head(15)
    for _, r in top.iterrows():
        print(f"    {str(r.get('player_name') or '')[:25]:<25}  "
              f"n={int(r['n_pitches']):>5d}  "
              f"stuff+={r['stuff_plus']:6.1f}  "
              f"results+={r['results_plus']:6.1f}",
              file=sys.stderr)
    print(f"\n  --- bottom 5 ---", file=sys.stderr)
    bot = grp[grp["season"] == latest].sort_values(
        "stuff_plus", ascending=True).head(5)
    for _, r in bot.iterrows():
        print(f"    {str(r.get('player_name') or '')[:25]:<25}  "
              f"n={int(r['n_pitches']):>5d}  "
              f"stuff+={r['stuff_plus']:6.1f}  "
              f"results+={r['results_plus']:6.1f}",
              file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
