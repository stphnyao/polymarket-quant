#!/usr/bin/env python3
"""Train a v8b LoL artifact that includes the unused player-career features.

The existing build_production_artifact.py reads feature_matrix.parquet +
feature_cols.json. lol_player_career_features.parquet (19 player-level
features) exists on disk but was never wired into the join → model has
been ignoring them.

This script:
  1. Loads feature_matrix.parquet
  2. Merges in lol_player_career_features.parquet by series_id
  3. Builds an extended feature set (current 86 + 19 player = 105)
  4. Trains v8 spec LightGBM on the extended set
  5. Fits iso + α/γ on cal slice
  6. Saves to per_game_v8b artifacts (NON-destructive)
  7. Reports AUC + Δρ² vs deployed v8

Output:
  data/historical/feature_matrix_v8b.parquet
  data/historical/feature_cols_v8b.json
  data/historical/production_artifact_v8b.pkl
  data/historical/production_metadata_v8b.json

If v8b dominates v8 on holdout, we promote by renaming v8b → production.
"""
from __future__ import annotations

import json
import pickle
import sys
from datetime import datetime, timezone
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit, logit
from sklearn.isotonic import IsotonicRegression
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data" / "historical"

# Same v8 constants
TRAIN_CUTOFF = "2025-09-01"
TRAIN_WINDOW_DAYS = 365
PATCH_MIN_RECENT = 5
DEFAULT_CAL_END = "2026-03-01"
ISO_CAP = 0.90
EPS = 1e-9


def fit_ag(p_solo, p_mkt, y):
    lf = logit(np.clip(p_solo, EPS, 1 - EPS))
    lm = logit(np.clip(p_mkt, EPS, 1 - EPS))
    def neg(params):
        a, g = params
        p = np.clip(expit(a * lf + g * lm), EPS, 1 - EPS)
        return -np.mean(y * np.log(p) + (1 - y) * np.log(1 - p))
    res = minimize(neg, [0.0, 1.0], method="Nelder-Mead",
                    options={"maxiter": 500, "xatol": 1e-5})
    return float(res.x[0]), float(res.x[1])


def main() -> int:
    print("=" * 80, file=sys.stderr)
    print("v8b — feature_matrix + player_career_features", file=sys.stderr)
    print("=" * 80, file=sys.stderr)

    # Load + merge
    fm = pd.read_parquet(DATA / "feature_matrix.parquet")
    fm["date"] = pd.to_datetime(fm["date"])
    base_cols = json.loads((DATA / "feature_cols.json").read_text())
    print(f"\nfeature_matrix: {len(fm)} rows, base features = {len(base_cols)}",
          file=sys.stderr)

    player = pd.read_parquet(DATA / "lol_player_career_features.parquet")
    print(f"player_career_features: {len(player)} rows, {len(player.columns)} cols",
          file=sys.stderr)
    # Don't include the diagnostic columns (n_resolved etc.) as features
    DROP_FROM_PLAYER = {"a_n_resolved", "b_n_resolved",
                          "a_starters_n_games_min", "b_starters_n_games_min",
                          "a_starters_n_games_mean", "b_starters_n_games_mean"}
    player_feat_cols = [c for c in player.columns
                          if c != "series_id" and c not in DROP_FROM_PLAYER]
    print(f"new player features (non-diagnostic): {len(player_feat_cols)}",
          file=sys.stderr)
    for c in player_feat_cols:
        print(f"  {c}", file=sys.stderr)

    # Merge
    fm_ext = fm.merge(player[["series_id"] + player_feat_cols],
                        on="series_id", how="left")
    print(f"\njoined matrix: {fm_ext.shape}", file=sys.stderr)

    # How many rows actually got player features (non-null)?
    have_player = fm_ext[player_feat_cols[0]].notna().sum()
    print(f"  rows with player features: {have_player:,} / {len(fm_ext):,}",
          file=sys.stderr)
    print(f"  null fill values (0.0) for the rest", file=sys.stderr)

    feature_cols_ext = base_cols + player_feat_cols
    print(f"\ntotal features: {len(feature_cols_ext)}", file=sys.stderr)

    X = fm_ext[feature_cols_ext].fillna(0.0).astype(float).values
    y = fm_ext["won_by_team_a"].astype(int).values

    # ---- v8 spec training ----
    cutoff_ts = pd.Timestamp(TRAIN_CUTOFF)
    window_start = cutoff_ts - pd.Timedelta(days=TRAIN_WINDOW_DAYS)
    s1 = (fm_ext["date"] < cutoff_ts).values
    recent = s1 & (fm_ext["date"] >= window_start).values
    pcs = fm_ext.loc[recent, "patch"].value_counts()
    valid = set(pcs[pcs >= PATCH_MIN_RECENT].index)
    train_mask = recent & fm_ext["patch"].isin(valid).values
    full_counts = fm_ext.loc[s1, "patch"].value_counts()
    sw = fm_ext.loc[train_mask, "patch"].map(
        lambda p: 1.0 / full_counts.get(p, 1)).values
    sw = sw / sw.mean()
    n_train = int(train_mask.sum())
    print(f"\ntrain: n={n_train}  window={window_start.date()}→{cutoff_ts.date()}",
          file=sys.stderr)
    print(f"unique patches kept: {len(valid)}", file=sys.stderr)

    clf = lgb.LGBMClassifier(
        n_estimators=500, max_depth=6, learning_rate=0.05,
        num_leaves=31, min_child_samples=30, reg_lambda=1.0,
        random_state=42, verbose=-1,
    )
    clf.fit(X[train_mask], y[train_mask], sample_weight=sw)
    print(f"LightGBM trained on {n_train} rows", file=sys.stderr)

    # ---- predict + cal + α/γ ----
    p_fund = clf.predict_proba(X)[:, 1]

    # Load PM data for cal
    sys.path.insert(0, str(ROOT / "scripts"))
    from benter_seasonal_eval import load_pm, join_pm_to_series
    pm = load_pm()
    series_elo = pd.read_parquet(DATA / "series_elo.parquet")
    joined = join_pm_to_series(pm, series_elo).drop_duplicates(subset=["series_id"])
    fm_ext = fm_ext.merge(joined[["series_id", "p_a_pm"]],
                            on="series_id", how="left")
    pm_mask = fm_ext["p_a_pm"].notna().values

    cal_end_ts = pd.Timestamp(DEFAULT_CAL_END)
    cal_mask = pm_mask & (fm_ext["date"] < cal_end_ts).values
    n_cal = int(cal_mask.sum())
    print(f"\ncal slice: n={n_cal}  through {cal_end_ts.date()}",
          file=sys.stderr)

    p_fund_cal = p_fund[cal_mask]
    y_cal = y[cal_mask]
    iso = IsotonicRegression(out_of_bounds="clip").fit(p_fund_cal, y_cal)
    p_iso_cal = np.clip(iso.predict(p_fund_cal), 1 - ISO_CAP, ISO_CAP)
    p_pm_cal = fm_ext.loc[cal_mask, "p_a_pm"].values
    alpha, gamma = fit_ag(p_iso_cal, p_pm_cal, y_cal)
    print(f"α = {alpha:+.4f}  γ = {gamma:+.4f}", file=sys.stderr)

    # ---- Honest AUC comparison ----
    print(f"\n{'─'*80}", file=sys.stderr)
    print(f"AUC COMPARISON — v8 (deployed) vs v8b (with player features)",
          file=sys.stderr)
    print(f"{'─'*80}", file=sys.stderr)

    # Load deployed v8 for comparison
    with open(DATA / "production_artifact.pkl", "rb") as f:
        v8 = pickle.load(f)
    v8_clf = v8["model"]
    v8_cols = v8["feature_cols"]
    X_v8 = fm[v8_cols].fillna(0.0).astype(float).values
    p_fund_v8 = v8_clf.predict_proba(X_v8)[:, 1]

    splits = {
        "All pre-cutoff (2018→2025-09)": (fm_ext["date"] < cutoff_ts).values,
        "CAL (2025-09→2026-03, PM matched)": cal_mask,
        "HOLDOUT (2026-03+, PM matched)": pm_mask & (fm_ext["date"] >= cal_end_ts).values,
    }
    print(f"\n{'split':45s}  {'n':>5s}  {'v8 AUC':>7s}  {'v8b AUC':>8s}  {'Δ':>6s}",
          file=sys.stderr)
    for label, mask in splits.items():
        n = int(mask.sum())
        if n < 5: continue
        a_v8 = roc_auc_score(y[mask], p_fund_v8[mask])
        a_v8b = roc_auc_score(y[mask], p_fund[mask])
        delta = a_v8b - a_v8
        print(f"  {label:43s}  {n:>5d}  {a_v8:>7.4f}  {a_v8b:>8.4f}  "
              f"{delta:>+6.4f}", file=sys.stderr)

    print(f"\nPer-league AUC on HOLDOUT:", file=sys.stderr)
    ho_mask = pm_mask & (fm_ext["date"] >= cal_end_ts).values
    print(f"  {'league':<8s}  {'n':>4s}  {'v8 AUC':>7s}  {'v8b AUC':>8s}  {'Δ':>6s}",
          file=sys.stderr)
    for lg in sorted(fm_ext.loc[ho_mask, "league"].unique()):
        sub_mask = ho_mask & (fm_ext["league"] == lg).values
        ny = y[sub_mask]
        if len(ny) < 5 or len(set(ny)) < 2: continue
        a_v8 = roc_auc_score(ny, p_fund_v8[sub_mask])
        a_v8b = roc_auc_score(ny, p_fund[sub_mask])
        print(f"  {lg:<8s}  {len(ny):>4d}  {a_v8:>7.4f}  {a_v8b:>8.4f}  "
              f"{a_v8b - a_v8:>+6.4f}", file=sys.stderr)

    # ---- Δρ² check ----
    holdout_mask = pm_mask & (fm_ext["date"] >= cal_end_ts).values
    p_iso_h = np.clip(iso.predict(p_fund[holdout_mask]), 1 - ISO_CAP, ISO_CAP)
    p_pm_h = np.clip(fm_ext.loc[holdout_mask, "p_a_pm"].values, EPS, 1-EPS)
    y_h = y[holdout_mask]
    p_blend = np.clip(expit(alpha * logit(np.clip(p_iso_h, EPS, 1-EPS))
                              + gamma * logit(p_pm_h)), EPS, 1-EPS)
    ll_blend = -np.mean(y_h*np.log(p_blend) + (1-y_h)*np.log(1-p_blend))
    ll_mkt = -np.mean(y_h*np.log(p_pm_h) + (1-y_h)*np.log(1-p_pm_h))
    drho2 = (1 - ll_blend/np.log(2)) - (1 - ll_mkt/np.log(2))
    print(f"\nHoldout n={int(holdout_mask.sum())}", file=sys.stderr)
    print(f"  v8b Δρ² (blend - market): {drho2:+.4f}", file=sys.stderr)
    print(f"  v8  Δρ² (deployed):       refer to benter_validation_series_realistic.json (was -0.0162)",
          file=sys.stderr)

    # ---- Save ----
    fm_ext.to_parquet(DATA / "feature_matrix_v8b.parquet", index=False)
    (DATA / "feature_cols_v8b.json").write_text(json.dumps(feature_cols_ext))

    bundle = {
        "version": "v8b.0_player",
        "model": clf,
        "iso": iso,
        "alpha": alpha,
        "gamma": gamma,
        "feature_cols": feature_cols_ext,
        "iso_cap": ISO_CAP,
        "metadata": {
            "trained_at_utc": datetime.now(timezone.utc).isoformat(),
            "train_cutoff": TRAIN_CUTOFF,
            "n_train": n_train,
            "n_features": len(feature_cols_ext),
            "n_cal": n_cal,
            "blend_alpha": alpha,
            "blend_gamma": gamma,
            "train_spec": "v8_plus_player_career_features",
            "delta_holdout_auc": "see logs",
        },
    }
    out_path = DATA / "production_artifact_v8b.pkl"
    with out_path.open("wb") as f:
        pickle.dump(bundle, f)
    (DATA / "production_metadata_v8b.json").write_text(
        json.dumps(bundle["metadata"], indent=2))
    print(f"\nwrote {out_path}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
