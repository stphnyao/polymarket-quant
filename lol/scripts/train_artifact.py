#!/usr/bin/env python3
"""Train multiple model types on S1, save artifacts.

Joins series_elo + features into a single feature matrix, trains five
model types, and saves each as a pickle for downstream Benter eval:
  - LogReg (L2-regularized baseline)
  - ExtraTrees (framework default, single-config + 72-config bag)
  - CatBoost
  - LightGBM
  - XGBoost

Train slice: 2018-01-15 → 2025-08-31 (S1 per framework §4).

Outputs:
  data/historical/feature_matrix.parquet  — full join (S1+S2+S3+forward)
  data/historical/artifact_{name}.pkl     — per-model pickles
  data/historical/feature_cols.json       — column order

Run:
    python3 lol/scripts/train_artifact.py
    python3 lol/scripts/train_artifact.py --skip ET_BAG  # skip slow 72-config
"""

from __future__ import annotations

import argparse
import itertools
import json
import pickle
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data" / "historical"
LOG_PATH = DATA / "train.log"

TRAIN_END_DATE = "2025-09-01"

# Categorical leagues we one-hot encode.
LEAGUE_ONEHOTS = ["LCK", "LPL", "LEC", "LCS", "LCP", "LTA", "LTA N",
                   "LTA S", "PCS", "MSI", "WLDs", "EWC"]


def log(msg: str) -> None:
    line = f"{datetime.now(timezone.utc).isoformat(timespec='seconds')} {msg}"
    print(line, flush=True)
    with LOG_PATH.open("a") as f:
        f.write(line + "\n")


def build_matrix(series_elo: pd.DataFrame,
                  features: pd.DataFrame,
                  telemetry: pd.DataFrame | None = None,
                  patch_features: pd.DataFrame | None = None,
                  glicko_region: pd.DataFrame | None = None) -> pd.DataFrame:
    """Join the parquets, one-hot leagues, derive context features."""
    df = series_elo.merge(features, on="series_id", how="left")
    if telemetry is not None:
        df = df.merge(telemetry, on="series_id", how="left")
    if patch_features is not None:
        df = df.merge(patch_features, on="series_id", how="left")
    if glicko_region is not None:
        df = df.merge(glicko_region, on="series_id", how="left")
    # League one-hots
    for lg in LEAGUE_ONEHOTS:
        df[f"league_{lg.replace(' ', '_')}"] = (df["league"] == lg).astype(int)
    # is_international
    df["is_international"] = df["league"].isin(
        ["MSI", "WLDs", "Worlds", "WCS", "First Stand", "FS", "EWC"]
    ).astype(int)
    # tourney_stage_ord (proxy from playoffs flag)
    df["tourney_stage_ord"] = df["playoffs"].astype(int)
    # bestof_5 / bestof_3 flags
    df["bestof_3"] = (df["bo_games"] >= 3).astype(int)
    df["bestof_5"] = (df["bo_games"] >= 5).astype(int)
    return df


FEATURE_COLS = [
    # Elo (5)
    "team_elo_diff", "team_a_elo", "team_b_elo",
    "team_a_elo_var", "team_b_elo_var",
    # Min games min (Elo uncertainty)
    "team_a_n_games_min", "team_b_n_games_min",
    # Roster stability (4)
    "roster_change_count_a", "roster_change_count_b",
    "roster_avg_games_together_a", "roster_avg_games_together_b",
    # Form (4)
    "series_winrate_l10_a", "series_winrate_l10_b",
    "game_winrate_l30_a", "game_winrate_l30_b",
    # H2H (3)
    "h2h_a_winrate", "h2h_recent_a_winrate", "h2h_n_priors",
    # Fatigue (5)
    "days_since_last_a", "days_since_last_b",
    "games_last_7d_a", "games_last_7d_b", "games_diff_last_7d",
    # International history (2)
    "intl_appearances_l2y_a", "intl_appearances_l2y_b",
    # Patch (1)
    "patch_age_days",
    # Context (3)
    "is_fearless_era", "tourney_stage_ord", "side_blue_g1_a",
    "bestof_3", "bestof_5",
    "is_international",
    # League one-hots
    *[f"league_{lg.replace(' ', '_')}" for lg in LEAGUE_ONEHOTS],
]

# Telemetry rolling features (added in v4). 14 cols × {a, b, diff} = 42 new
TELEMETRY_BASE = [
    "golddiffat15", "xpdiffat15", "firstblood", "firstdragon",
    "firstbaron", "firsttower", "dragons", "barons", "towers",
    "ckpm", "dpm", "wcpm", "gspd", "gamelength",
]
TELEMETRY_FEATURE_COLS = (
    [f"tlm_{c}_a" for c in TELEMETRY_BASE]
    + [f"tlm_{c}_b" for c in TELEMETRY_BASE]
    + [f"tlm_{c}_diff" for c in TELEMETRY_BASE]
)
FEATURE_COLS = FEATURE_COLS + TELEMETRY_FEATURE_COLS

# A2 (patch-specific features) was tested and REJECTED — regressed all
# 5 models including the LCK target slice. See project_lol_v5_patch_rejected.
# Build_patch_features.py still emits patch_features.parquet but it's
# NOT included in FEATURE_COLS. To A/B re-test, uncomment below:
#
# PATCH_BASE = ["winrate", "n_games", "winrate_delta",
#               "champ_pool", "days_active", "recent_trend"]
# PATCH_FEATURE_COLS = (
#     [f"pf_{c}_a" for c in PATCH_BASE]
#     + [f"pf_{c}_b" for c in PATCH_BASE]
#     + [f"pf_{c}_diff" for c in PATCH_BASE]
# )
# FEATURE_COLS = FEATURE_COLS + PATCH_FEATURE_COLS

# A3 (Glicko-2 staleness + region prior) was tested and REJECTED — mixed
# results, traded LCK signal for LPL signal at net-zero. See
# project_lol_v6_a3_rejected. Not in FEATURE_COLS. To A/B re-test:
#
# A3_BASE = ["player_staleness_avg", "player_staleness_max",
#            "player_form_l20", "region_prior"]
# A3_FEATURE_COLS = (
#     [f"{c}_a" for c in A3_BASE]
#     + [f"{c}_b" for c in A3_BASE]
#     + [f"{c}_diff" for c in A3_BASE]
# )
# FEATURE_COLS = FEATURE_COLS + A3_FEATURE_COLS


def make_train_matrix(df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray, list[str]]:
    cols = [c for c in FEATURE_COLS if c in df.columns]
    X = df[cols].fillna(0.0).astype(float).values
    y = df["won_by_team_a"].astype(int).values
    return X, y, cols


def train_logreg(X: np.ndarray, y: np.ndarray):
    scaler = StandardScaler().fit(X)
    Xs = scaler.transform(X)
    clf = LogisticRegression(C=0.5, max_iter=2000, solver="lbfgs")
    clf.fit(Xs, y)
    return {"scaler": scaler, "model": clf, "type": "logreg"}


def train_et_single(X: np.ndarray, y: np.ndarray):
    clf = ExtraTreesClassifier(
        n_estimators=500, max_depth=6, min_samples_leaf=30,
        max_features="sqrt", n_jobs=-1, random_state=42,
    )
    clf.fit(X, y)
    return {"model": clf, "type": "et"}


def train_et_bag(X: np.ndarray, y: np.ndarray):
    """Framework Variant C: arithmetic-mean of 72 HP configs."""
    grid = list(itertools.product(
        [300, 500, 1000],
        [4, 5, 6, 8],
        [20, 30, 50],
        ["sqrt", 0.5],
    ))
    models = []
    for i, (n_est, depth, leaf, mf) in enumerate(grid):
        clf = ExtraTreesClassifier(
            n_estimators=n_est, max_depth=depth, min_samples_leaf=leaf,
            max_features=mf, n_jobs=-1, random_state=42 + i,
        )
        clf.fit(X, y)
        models.append(clf)
    return {"models": models, "type": "et_bag"}


def train_catboost(X: np.ndarray, y: np.ndarray):
    from catboost import CatBoostClassifier
    clf = CatBoostClassifier(
        iterations=500, depth=5, learning_rate=0.05, l2_leaf_reg=3,
        verbose=0, random_seed=42,
    )
    clf.fit(X, y)
    return {"model": clf, "type": "catboost"}


def train_lightgbm(X: np.ndarray, y: np.ndarray):
    import lightgbm as lgb
    clf = lgb.LGBMClassifier(
        n_estimators=500, max_depth=6, learning_rate=0.05,
        num_leaves=31, min_child_samples=30, reg_lambda=1.0,
        random_state=42, verbose=-1,
    )
    clf.fit(X, y)
    return {"model": clf, "type": "lightgbm"}


def train_xgboost(X: np.ndarray, y: np.ndarray):
    import xgboost as xgb
    clf = xgb.XGBClassifier(
        n_estimators=500, max_depth=5, learning_rate=0.05,
        reg_lambda=1.0, min_child_weight=10,
        random_state=42, verbosity=0,
        objective="binary:logistic", eval_metric="logloss",
    )
    clf.fit(X, y)
    return {"model": clf, "type": "xgboost"}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--skip", default="ET_BAG",
                    help="Comma-separated model names to skip (e.g. ET_BAG,CATBOOST)")
    args = ap.parse_args()
    skip = set(s.strip().upper() for s in args.skip.split(",") if s.strip())

    log("=== train_artifact START ===")
    series_elo = pd.read_parquet(DATA / "series_elo.parquet")
    features = pd.read_parquet(DATA / "features.parquet")
    series_elo["date"] = pd.to_datetime(series_elo["date"])
    telemetry = None
    tlm_path = DATA / "telemetry_features.parquet"
    if tlm_path.exists():
        telemetry = pd.read_parquet(tlm_path)
        log(f"loaded telemetry: {telemetry.shape}")
    patch_features = None
    pf_path = DATA / "patch_features.parquet"
    if pf_path.exists():
        patch_features = pd.read_parquet(pf_path)
        log(f"loaded patch features: {patch_features.shape}")
    glicko_region = None
    gr_path = DATA / "glicko_region_features.parquet"
    if gr_path.exists():
        glicko_region = pd.read_parquet(gr_path)
        log(f"loaded glicko_region features: {glicko_region.shape}")

    log(f"loaded {len(series_elo):,} series_elo  {len(features):,} features")
    df = build_matrix(series_elo, features, telemetry, None, glicko_region)
    log(f"joined matrix: {df.shape}")

    # Persist matrix for downstream eval
    df.to_parquet(DATA / "feature_matrix.parquet", index=False)
    log("wrote feature_matrix.parquet")

    train = df[df["date"] < TRAIN_END_DATE].copy()
    log(f"train slice (S1 < {TRAIN_END_DATE}): {len(train):,} rows")
    X_tr, y_tr, cols = make_train_matrix(train)
    log(f"X_train: {X_tr.shape}  y mean: {y_tr.mean():.3f}")
    log(f"feature_cols ({len(cols)}): {cols}")

    (DATA / "feature_cols.json").write_text(json.dumps(cols))

    trainers: dict[str, callable] = {
        "LOGREG": train_logreg,
        "ET": train_et_single,
        "ET_BAG": train_et_bag,
        "CATBOOST": train_catboost,
        "LIGHTGBM": train_lightgbm,
        "XGBOOST": train_xgboost,
    }

    for name, fn in trainers.items():
        if name in skip:
            log(f"  SKIPPING {name}")
            continue
        t0 = time.time()
        try:
            art = fn(X_tr, y_tr)
            art["feature_cols"] = cols
            path = DATA / f"artifact_{name.lower()}.pkl"
            with path.open("wb") as f:
                pickle.dump(art, f)
            dt = time.time() - t0
            log(f"  {name:10s} trained in {dt:.1f}s -> {path.name}")
        except Exception as exc:
            log(f"  {name:10s} FAILED: {exc}")

    log("=== train_artifact DONE ===")
    return 0


if __name__ == "__main__":
    sys.exit(main())
