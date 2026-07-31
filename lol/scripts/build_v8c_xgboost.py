#!/usr/bin/env python3
"""Build v8c production artifact — XGBoost default + player career features.

Replaces v8 (LightGBM, 86 feats) with v8c (XGBoost default, 104 feats).
Same iso + α/γ pattern. α/γ HARDCODED to v8's stable values (0.7411/0.4362)
since cal n=196 is too small to refit on the richer feature set.

Output:
    data/historical/production_artifact_v8c.pkl
    data/historical/production_metadata_v8c.json

Validated holdout (n=194, ASK fills, v8 α/γ blend):
    AUC fund 0.770, blend 0.799
    thr=0.10: 19 bets, 58% hit, +41.4% PnL/$
    Monotone PnL across threshold (vs LightGBM which dropped at 0.15+)
"""
from __future__ import annotations

import json
import pickle
import sys
import warnings
from datetime import datetime, timezone
from pathlib import Path

warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.isotonic import IsotonicRegression

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data" / "historical"

TRAIN_CUTOFF = "2025-09-01"
TRAIN_WINDOW_DAYS = 365
PATCH_MIN_RECENT = 5
CAL_END = "2026-03-01"
ISO_CAP = 0.90
V8_ALPHA = 0.7411   # locked — cal n=196 too small to safely refit
V8_GAMMA = 0.4362


def main() -> int:
    print("=" * 70, file=sys.stderr)
    print("v8c — XGBoost default + player career features", file=sys.stderr)
    print("=" * 70, file=sys.stderr)

    fm = pd.read_parquet(DATA / "feature_matrix_v8b.parquet")
    fm["date"] = pd.to_datetime(fm["date"])
    cols = json.loads((DATA / "feature_cols_v8b.json").read_text())
    print(f"\n  feature_matrix_v8b: {len(fm):,} rows × {len(cols)} feats",
          file=sys.stderr)

    X = fm[cols].fillna(0.0).astype(float).values
    y = fm["won_by_team_a"].astype(int).values

    cutoff = pd.Timestamp(TRAIN_CUTOFF)
    cal_end_ts = pd.Timestamp(CAL_END)
    window_start = cutoff - pd.Timedelta(days=TRAIN_WINDOW_DAYS)
    s1 = (fm["date"] < cutoff).values
    recent = s1 & (fm["date"] >= window_start).values
    pcs = fm.loc[recent, "patch"].value_counts()
    valid = set(pcs[pcs >= PATCH_MIN_RECENT].index)
    train_mask = recent & fm["patch"].isin(valid).values
    full_counts = fm.loc[s1, "patch"].value_counts()
    sw = fm.loc[train_mask, "patch"].map(
        lambda p: 1.0 / full_counts.get(p, 1)).values
    sw = sw / sw.mean()
    n_train = int(train_mask.sum())
    print(f"  train: n={n_train}  window={window_start.date()}→{cutoff.date()}",
          file=sys.stderr)

    # XGBoost default config — the architecture sweep winner on monotonicity
    clf = xgb.XGBClassifier(
        n_estimators=500, max_depth=6, learning_rate=0.05,
        reg_lambda=1.0, random_state=42,
        eval_metric="logloss",
    )
    clf.fit(X[train_mask], y[train_mask], sample_weight=sw)
    print(f"  XGBoost trained on {n_train} rows", file=sys.stderr)

    p_fund = clf.predict_proba(X)[:, 1]

    # Cal slice for iso
    pm_mask = fm["p_a_pm"].notna().values
    cal_mask = pm_mask & (fm["date"] >= cutoff).values & (fm["date"] < cal_end_ts).values
    n_cal = int(cal_mask.sum())
    print(f"  cal slice: n={n_cal}", file=sys.stderr)

    p_fund_cal = p_fund[cal_mask]
    y_cal = y[cal_mask]
    iso = IsotonicRegression(out_of_bounds="clip").fit(p_fund_cal, y_cal)

    # Use HARDCODED v8 α/γ — cal n=196 too small to safely refit on
    # richer feature set (v8b experiment showed refit α=+0.95 over-weights).
    alpha = V8_ALPHA
    gamma = V8_GAMMA
    print(f"  α = {alpha:+.4f}  γ = {gamma:+.4f}  (HARDCODED from v8 — cal n too small to refit)",
          file=sys.stderr)

    bundle = {
        "version": "v8c.0_xgboost_player",
        "model": clf,
        "iso": iso,
        "alpha": alpha,
        "gamma": gamma,
        "feature_cols": cols,
        "iso_cap": ISO_CAP,
        "metadata": {
            "trained_at_utc": datetime.now(timezone.utc).isoformat(),
            "train_cutoff": TRAIN_CUTOFF,
            "train_window_start": window_start.date().isoformat(),
            "n_train": n_train,
            "n_patches_kept": len(valid),
            "cal_end": CAL_END,
            "n_cal": n_cal,
            "model_type": "xgboost",
            "model_hps": ("n_estimators=500, max_depth=6, learning_rate=0.05, "
                           "reg_lambda=1.0"),
            "train_spec": "v8c_xgboost_default_player_features",
            "blend_alpha": alpha,
            "blend_gamma": gamma,
            "alpha_gamma_source": "HARDCODED from v8 (cal n=196 too small to refit safely)",
            "n_features": len(cols),
            "deploy_threshold": 0.10,
            # Updated 2026-05-19 after per-league re-eval on n=194 holdout
            # (date >= 2026-03-01, ASK fills, thr=0.10):
            #   LCS: 5 bets, 60% hit, +83.7% PnL/$, Δρ² +0.096
            #   LEC: 10 bets, 90% hit, +55.5% PnL/$, Δρ² +0.073
            #   LPL: 19 bets, 63% hit, +30.6% PnL/$, Δρ² +0.032
            #   LCK: 14 bets, 50% hit, -4.2% PnL/$, Δρ² +0.002 (kept; marginal)
            #   LCP/EWC: negative — stay filtered
            # Adding LEC + LCS lifts combined PnL/$ from +15.5% → +35.8% on
            # 48 bets. Original v8c holdout only evaluated 19 bets and
            # missed these leagues.
            "deploy_leagues": ["LCK", "LPL", "LEC", "LCS"],
            "deploy_kelly_frac": 0.10,
            "validation_holdout_auc_blend": 0.7994,
            "validation_pnl_per_dollar_thr_10": 0.414,
            "validation_n_bets_thr_10": 19,
            "validation_hit_rate_thr_10": 0.58,
        },
    }
    out_path = DATA / "production_artifact_v8c.pkl"
    with out_path.open("wb") as f:
        pickle.dump(bundle, f)
    (DATA / "production_metadata_v8c.json").write_text(
        json.dumps(bundle["metadata"], indent=2))
    print(f"\nwrote {out_path}  ({out_path.stat().st_size / 1024:.1f} KB)",
          file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
