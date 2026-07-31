#!/usr/bin/env python3
"""Architecture sweep: LightGBM (v8b baseline) vs CatBoost (tuned) vs
XGBoost (tuned) vs TabPFN, all on the v8b feature set (104 features
including player career features).

Same train/cal/holdout split as v8b. Same v8 α/γ (0.7411/0.4362) applied
to each model's fundamental output for fair blend comparison (since
cal n=196 is too small to stably refit per-model).

Output: console table + data/historical/v8c_architecture_sweep.json
"""
from __future__ import annotations

import json
import pickle
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import expit, logit
from sklearn.isotonic import IsotonicRegression
from sklearn.metrics import roc_auc_score

warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data" / "historical"

TRAIN_CUTOFF = "2025-09-01"
TRAIN_WINDOW_DAYS = 365
PATCH_MIN_RECENT = 5
CAL_END = "2026-03-01"
ISO_CAP = 0.90
EPS = 1e-9
V8_ALPHA = 0.7411
V8_GAMMA = 0.4362


def setup_data():
    fm = pd.read_parquet(DATA / "feature_matrix_v8b.parquet")
    fm["date"] = pd.to_datetime(fm["date"])
    cols = json.loads((DATA / "feature_cols_v8b.json").read_text())
    ask = pd.read_parquet(DATA / "series_dataset_with_ask.parquet")
    fm = fm.merge(ask[["series_id", "best_ask_a", "mid_a"]],
                    on="series_id", how="left")

    X = fm[cols].fillna(0.0).astype(float).values
    y = fm["won_by_team_a"].astype(int).values

    cutoff = pd.Timestamp(TRAIN_CUTOFF)
    cal_end = pd.Timestamp(CAL_END)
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
    pm_mask = fm["p_a_pm"].notna().values
    cal_mask = pm_mask & (fm["date"] >= cutoff).values & (fm["date"] < cal_end).values
    hold_mask = pm_mask & fm["best_ask_a"].notna() & (fm["date"] >= cal_end)
    hold_mask = hold_mask.values
    return X, y, cols, train_mask, cal_mask, hold_mask, sw, fm


def eval_model(name, p_fund, X, y, cols, train_mask, cal_mask, hold_mask, fm,
                  train_time):
    # Iso on cal
    iso = IsotonicRegression(out_of_bounds="clip").fit(
        p_fund[cal_mask], y[cal_mask])
    p_iso_h = np.clip(iso.predict(p_fund[hold_mask]), 1 - ISO_CAP, ISO_CAP)
    p_pm_h = np.clip(fm["p_a_pm"][hold_mask].values, EPS, 1 - EPS)
    y_h = y[hold_mask]

    # Blend with hardcoded v8 α/γ
    p_blend = np.clip(expit(V8_ALPHA * logit(np.clip(p_iso_h, EPS, 1-EPS))
                              + V8_GAMMA * logit(p_pm_h)), EPS, 1-EPS)

    auc_fund = roc_auc_score(y_h, p_fund[hold_mask])
    auc_blend = roc_auc_score(y_h, p_blend)
    hit_blend = float(np.mean((p_blend >= 0.5).astype(int) == y_h))

    # Δρ²
    ll_blend = -np.mean(y_h*np.log(p_blend) + (1-y_h)*np.log(1-p_blend))
    ll_mkt = -np.mean(y_h*np.log(p_pm_h) + (1-y_h)*np.log(1-p_pm_h))
    drho2 = (1 - ll_blend/np.log(2)) - (1 - ll_mkt/np.log(2))

    # PnL/$ at thr=0.10 (the best-evidence threshold)
    ask_h = fm["best_ask_a"][hold_mask].values
    p = np.clip(p_blend, EPS, 1-EPS); f = np.clip(ask_h, EPS, 1-EPS)
    bet = p > f + 0.10
    n_bet = int(bet.sum())
    if n_bet:
        won = y_h[bet] == 1
        pnl = np.where(won, (1.0/f[bet]) - 1.0, -1.0)
        ppd_10 = float(pnl.sum() / n_bet)
        hit_10 = float(won.mean())
    else:
        ppd_10 = 0.0; hit_10 = 0.0

    # PnL/$ at thr=0.06
    bet6 = p > f + 0.06
    n_bet6 = int(bet6.sum())
    if n_bet6:
        won6 = y_h[bet6] == 1
        pnl6 = np.where(won6, (1.0/f[bet6]) - 1.0, -1.0)
        ppd_06 = float(pnl6.sum() / n_bet6)
        hit_06 = float(won6.mean())
    else:
        ppd_06 = 0.0; hit_06 = 0.0

    print(f"\n  {name}")
    print(f"    train time:     {train_time:.1f}s")
    print(f"    AUC fund:       {auc_fund:.4f}")
    print(f"    AUC blend:      {auc_blend:.4f}")
    print(f"    hit (blend):    {hit_blend:.3f}")
    print(f"    Δρ² (blend-mkt):{drho2:+.4f}")
    print(f"    thr=0.06: n_bets={n_bet6:>3d} hit={hit_06:.2f} PnL/$={ppd_06:+.3f}")
    print(f"    thr=0.10: n_bets={n_bet:>3d} hit={hit_10:.2f} PnL/$={ppd_10:+.3f}")
    return {
        "name": name, "train_s": train_time,
        "auc_fund": auc_fund, "auc_blend": auc_blend,
        "hit_blend": hit_blend, "delta_rho2": drho2,
        "thr_06_bets": n_bet6, "thr_06_hit": hit_06, "thr_06_pnl_per_$": ppd_06,
        "thr_10_bets": n_bet, "thr_10_hit": hit_10, "thr_10_pnl_per_$": ppd_10,
    }


def main():
    X, y, cols, train_mask, cal_mask, hold_mask, sw, fm = setup_data()
    n_train = int(train_mask.sum())
    n_cal = int(cal_mask.sum())
    n_hold = int(hold_mask.sum())
    print(f"feature dim: {len(cols)}")
    print(f"n_train={n_train}  n_cal={n_cal}  n_hold={n_hold}")

    results = []

    # ===== 1. LightGBM baseline (v8b) =====
    import lightgbm as lgb
    print(f"\n{'='*70}\n1. LightGBM (v8b baseline)\n{'='*70}")
    t0 = time.time()
    clf = lgb.LGBMClassifier(
        n_estimators=500, max_depth=6, learning_rate=0.05,
        num_leaves=31, min_child_samples=30, reg_lambda=1.0,
        random_state=42, verbose=-1)
    clf.fit(X[train_mask], y[train_mask], sample_weight=sw)
    p = clf.predict_proba(X)[:, 1]
    results.append(eval_model("LightGBM v8b baseline", p, X, y, cols,
                                 train_mask, cal_mask, hold_mask, fm,
                                 time.time() - t0))

    # ===== 2. CatBoost (default) =====
    from catboost import CatBoostClassifier
    print(f"\n{'='*70}\n2. CatBoost default\n{'='*70}")
    t0 = time.time()
    cb = CatBoostClassifier(
        iterations=500, depth=6, learning_rate=0.05, l2_leaf_reg=3.0,
        random_state=42, verbose=False)
    cb.fit(X[train_mask], y[train_mask], sample_weight=sw)
    p = cb.predict_proba(X)[:, 1]
    results.append(eval_model("CatBoost default", p, X, y, cols,
                                 train_mask, cal_mask, hold_mask, fm,
                                 time.time() - t0))

    # ===== 3. CatBoost tuned (small grid) =====
    print(f"\n{'='*70}\n3. CatBoost tuned (small grid)\n{'='*70}")
    best_auc_cv = 0
    best_params = None
    best_clf = None
    best_p = None
    # Use cal slice as the inner-validation for tuning (proper: time-based)
    cb_grid = [
        # depth + iter + lr cross
        {"iterations": 200, "depth": 3, "learning_rate": 0.02, "l2_leaf_reg": 3.0},
        {"iterations": 200, "depth": 3, "learning_rate": 0.05, "l2_leaf_reg": 5.0},
        {"iterations": 300, "depth": 4, "learning_rate": 0.02, "l2_leaf_reg": 3.0},
        {"iterations": 300, "depth": 4, "learning_rate": 0.05, "l2_leaf_reg": 3.0},
        {"iterations": 500, "depth": 4, "learning_rate": 0.03, "l2_leaf_reg": 3.0},
        {"iterations": 500, "depth": 4, "learning_rate": 0.05, "l2_leaf_reg": 5.0},
        {"iterations": 500, "depth": 6, "learning_rate": 0.05, "l2_leaf_reg": 3.0},
        {"iterations": 800, "depth": 5, "learning_rate": 0.02, "l2_leaf_reg": 5.0},
        {"iterations": 800, "depth": 6, "learning_rate": 0.03, "l2_leaf_reg": 5.0},
        {"iterations": 300, "depth": 8, "learning_rate": 0.05, "l2_leaf_reg": 5.0},
        {"iterations": 500, "depth": 8, "learning_rate": 0.05, "l2_leaf_reg": 1.0},
        {"iterations": 1000, "depth": 4, "learning_rate": 0.02, "l2_leaf_reg": 3.0},
        {"iterations": 1500, "depth": 3, "learning_rate": 0.02, "l2_leaf_reg": 5.0},
    ]
    t0 = time.time()
    for params in cb_grid:
        cb = CatBoostClassifier(**params, random_state=42, verbose=False)
        cb.fit(X[train_mask], y[train_mask], sample_weight=sw)
        p_cal = cb.predict_proba(X[cal_mask])[:, 1]
        a = roc_auc_score(y[cal_mask], p_cal)
        if a > best_auc_cv:
            best_auc_cv = a
            best_params = params
            best_p = cb.predict_proba(X)[:, 1]
    print(f"    best cal AUC: {best_auc_cv:.4f}  params: {best_params}")
    results.append(eval_model("CatBoost tuned", best_p, X, y, cols,
                                 train_mask, cal_mask, hold_mask, fm,
                                 time.time() - t0))

    # ===== 4. XGBoost (default) =====
    import xgboost as xgb
    print(f"\n{'='*70}\n4. XGBoost default\n{'='*70}")
    t0 = time.time()
    xc = xgb.XGBClassifier(
        n_estimators=500, max_depth=6, learning_rate=0.05,
        reg_lambda=1.0, random_state=42,
        eval_metric="logloss")
    xc.fit(X[train_mask], y[train_mask], sample_weight=sw)
    p = xc.predict_proba(X)[:, 1]
    results.append(eval_model("XGBoost default", p, X, y, cols,
                                 train_mask, cal_mask, hold_mask, fm,
                                 time.time() - t0))

    # ===== 5. XGBoost tuned =====
    print(f"\n{'='*70}\n5. XGBoost tuned\n{'='*70}")
    best_auc_cv = 0
    best_params = None
    best_p = None
    xgb_grid = [
        {"n_estimators": 300, "max_depth": 4, "learning_rate": 0.05, "reg_lambda": 1.0},
        {"n_estimators": 500, "max_depth": 4, "learning_rate": 0.03, "reg_lambda": 3.0},
        {"n_estimators": 500, "max_depth": 6, "learning_rate": 0.05, "reg_lambda": 1.0},
        {"n_estimators": 800, "max_depth": 6, "learning_rate": 0.03, "reg_lambda": 5.0},
        {"n_estimators": 300, "max_depth": 8, "learning_rate": 0.05, "reg_lambda": 5.0},
        {"n_estimators": 1000, "max_depth": 4, "learning_rate": 0.02, "reg_lambda": 3.0},
    ]
    t0 = time.time()
    for params in xgb_grid:
        xc = xgb.XGBClassifier(**params, random_state=42,
                                  eval_metric="logloss")
        xc.fit(X[train_mask], y[train_mask], sample_weight=sw)
        p_cal = xc.predict_proba(X[cal_mask])[:, 1]
        a = roc_auc_score(y[cal_mask], p_cal)
        if a > best_auc_cv:
            best_auc_cv = a
            best_params = params
            best_p = xc.predict_proba(X)[:, 1]
    print(f"    best cal AUC: {best_auc_cv:.4f}  params: {best_params}")
    results.append(eval_model("XGBoost tuned", best_p, X, y, cols,
                                 train_mask, cal_mask, hold_mask, fm,
                                 time.time() - t0))

    # ===== 6. TabPFN =====
    print(f"\n{'='*70}\n6. TabPFN\n{'='*70}")
    try:
        from tabpfn import TabPFNClassifier
        t0 = time.time()
        # TabPFN limit ~10k training rows; we have 1107 → fine.
        # Note: TabPFN doesn't accept sample_weight, so this is unweighted.
        # Force CPU — Mac MPS OOM'd even with 500-row batches.
        # CPU is slower but reliable; ~1-2 min on 1100 train + 9k predict.
        tab = TabPFNClassifier(ignore_pretraining_limits=True,
                                 random_state=42, device="cpu")
        tab.fit(X[train_mask], y[train_mask])
        batch = 200
        preds = []
        for i in range(0, len(X), batch):
            preds.append(tab.predict_proba(X[i:i+batch])[:, 1])
        p = np.concatenate(preds)
        results.append(eval_model("TabPFN", p, X, y, cols,
                                     train_mask, cal_mask, hold_mask, fm,
                                     time.time() - t0))
    except Exception as exc:
        print(f"    TabPFN failed: {exc}")

    # ===== Summary table =====
    print(f"\n{'='*98}")
    print(f"{'model':27s} {'train':>6s} {'fund':>6s} {'blend':>6s} "
          f"{'hit':>5s} {'Δρ²':>7s} {'bet6':>4s} {'$06':>7s} {'bet10':>5s} {'$10':>7s}")
    print(f"{'-'*98}")
    for r in sorted(results, key=lambda r: -r["thr_10_pnl_per_$"]):
        print(f"{r['name']:27s} {r['train_s']:>5.1f}s "
              f"{r['auc_fund']:>6.4f} {r['auc_blend']:>6.4f} "
              f"{r['hit_blend']:>5.3f} {r['delta_rho2']:>+7.4f} "
              f"{r['thr_06_bets']:>4d} {r['thr_06_pnl_per_$']:>+7.3f} "
              f"{r['thr_10_bets']:>5d} {r['thr_10_pnl_per_$']:>+7.3f}")

    (DATA / "v8c_architecture_sweep.json").write_text(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
