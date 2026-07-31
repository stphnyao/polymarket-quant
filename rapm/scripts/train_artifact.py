#!/usr/bin/env python3
"""Train + freeze the inference artifact for paper trading.

Strict-Benter pipeline:
  1. Build feature dataframe from cached parquets (compare_models.build_dataframe
     + walk_forward.add_rapm_lineup_features + add_pm_prices)
  2. Sample 1 (train, 5 seasons): home rows with date < 2024-09-01.
                                   PM coverage NOT required.
                                   Fits the fundamental model (TabPFN).
  3. Sample 2 (validation): home rows in 2024-25 with PM coverage.
                            Fits isotonic + log-pool α/γ on iso-calibrated
                            fundamental predictions vs PM odds.
  4. Pickle the bundle to data/historical/artifact.pkl.

Sample 3 (test) is held out — used by benter_seasonal_eval.py for honest
forward-performance estimates, never seen by this training script.

Model: TabPFN (in-context-learning transformer, no hyperparams). Promoted
from CatBoost on 2026-05-08 after the strict Benter eval showed:
  TabPFN: α=+0.626 [CI +0.229, +1.154]  Sharpe ×√82 = 0.64  +88.5% PnL
  CatBoost: α=+0.442 [CI +0.035, +0.888]  Sharpe ×√82 = 0.17  −0.7% PnL

To revert to CatBoost, swap the model fit block + `--model catboost`.
"""

from __future__ import annotations

import argparse
import pickle
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import logit
from sklearn.isotonic import IsotonicRegression

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data" / "historical"
sys.path.insert(0, str(ROOT / "scripts"))
from compare_models import build_dataframe  # noqa: E402
from walk_forward import (  # noqa: E402
    CAP,
    add_pm_prices,
    add_rapm_lineup_features,
    get_features,
    neg_ll,
)
from build_residual_features import add_residual_features  # noqa: E402
from build_darko_features import add_darko_lineup_features  # noqa: E402
from build_roster_features import add_roster_features  # noqa: E402
from build_kf_features import add_kf_features  # noqa: E402

warnings.filterwarnings("ignore")


# Strict-Benter season boundaries. Train uses everything before
# TRAIN_END_DATE; validation uses PM-covered rows in [TRAIN_END_DATE,
# VAL_END_DATE).
TRAIN_END_DATE = "2024-09-01"  # start of 2024-25 season
VAL_END_DATE = "2025-09-01"    # start of 2025-26 season


def fit_catboost(X, y):
    import catboost as cb
    return cb.CatBoostClassifier(
        iterations=400, learning_rate=0.03, depth=4,
        l2_leaf_reg=5, verbose=False,
    ).fit(X, y)


def fit_tabpfn(X, y):
    from tabpfn import TabPFNClassifier
    clf = TabPFNClassifier(device="cpu", ignore_pretraining_limits=True)
    clf.fit(X, y)
    return clf


MODELS = {"tabpfn": fit_tabpfn, "catboost": fit_catboost}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=tuple(MODELS), default="tabpfn",
                    help="fundamental model class (default: tabpfn)")
    ap.add_argument("--out", default=str(DATA / "artifact.pkl"))
    args = ap.parse_args()

    print("building features ...", file=sys.stderr)
    df, _ = build_dataframe()
    df = add_rapm_lineup_features(df)
    df = add_darko_lineup_features(df)
    df = add_kf_features(df)
    # df = add_roster_features(df)  # disabled — A.5+A.7 added noise on this dataset
    df = add_pm_prices(df)
    df["game_id"] = df["game_id"].astype(str)
    df["y"] = df["won"].astype(int)
    df["date_dt"] = pd.to_datetime(df["game_date"])
    df = df[df["is_home"] == 1].copy()
    # Drop rows with no prev-season anchor — those are pre-2019-20 (anchor
    # source 2018-19 unavailable) or any other gap in scoreboards.
    df = df.dropna(subset=["won", "prev_net_rating",
                           "opp_prev_net_rating"]).copy()
    df = df.sort_values("date_dt").reset_index(drop=True)

    features = [f for f in get_features(df, "rapm") if f != "is_home"]

    train_end = pd.Timestamp(TRAIN_END_DATE)
    val_end = pd.Timestamp(VAL_END_DATE)
    df_train = df[df["date_dt"] < train_end].reset_index(drop=True)
    df_val = df[(df["date_dt"] >= train_end)
                & (df["date_dt"] < val_end)
                & df["pm_p"].notna()].reset_index(drop=True)

    print(f"  train (Sample 1, pre-{TRAIN_END_DATE[:7]}):  "
          f"{len(df_train)} rows  ({df_train['game_date'].min()} → "
          f"{df_train['game_date'].max()})", file=sys.stderr)
    print(f"  val   (Sample 2, 2024-25 PM):  {len(df_val)} rows  "
          f"({df_val['game_date'].min()} → {df_val['game_date'].max()})",
          file=sys.stderr)

    if len(df_val) < 50:
        raise SystemExit(f"val slice too small ({len(df_val)} rows) — "
                         "check pm_p coverage")

    X_train = df_train[features].fillna(0).values
    y_train = df_train["y"].values
    X_val = df_val[features].fillna(0).values
    y_val = df_val["y"].values

    print(f"\nfitting {args.model} on {len(X_train)} train rows ...",
          file=sys.stderr)
    booster = MODELS[args.model](X_train, y_train)

    # Stage 2: isotonic + log-pool α/γ on validation slice (2024-25 PM)
    p_val_raw = booster.predict_proba(X_val)[:, 1]
    iso = IsotonicRegression(out_of_bounds="clip").fit(p_val_raw, y_val)
    p_val = np.clip(iso.predict(p_val_raw), 1 - CAP, CAP)

    p_mk_val = np.clip(df_val["pm_p"].values, 1e-3, 1 - 1e-3)
    res = minimize(
        neg_ll, [0.0, 1.0],
        args=(logit(p_val), logit(p_mk_val), y_val),
        method="Nelder-Mead",
    )
    alpha, gamma = float(res.x[0]), float(res.x[1])
    print(f"  alpha = {alpha:+.3f}   gamma = {gamma:+.3f}", file=sys.stderr)

    bundle = {
        "model": args.model,
        "feature_set": "rapm",
        "features": features,
        "booster": booster,
        "isotonic": iso,
        "alpha": alpha,
        "gamma": gamma,
        "cap": CAP,
        "n_train": len(df_train),
        "n_val": len(df_val),
        "n_cal": len(df_val),  # back-compat alias
        "train_max_date": str(df_train["game_date"].iloc[-1]),
        "val_max_date": str(df_val["game_date"].iloc[-1]),
        "cal_max_date": str(df_val["game_date"].iloc[-1]),  # back-compat alias
        "partition": "strict-benter",
    }
    out = Path(args.out)
    if out.exists():
        prev = out.with_name(out.stem + "_prev" + out.suffix)
        prev.write_bytes(out.read_bytes())
    with open(out, "wb") as f:
        pickle.dump(bundle, f)
    print(f"\nwrote {out}", file=sys.stderr)
    print(f"  artifact size: {out.stat().st_size / 1024:.1f} KB",
          file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
