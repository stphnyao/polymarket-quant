#!/usr/bin/env python3
"""Model architecture sweep on MLB D2 / D8 feature sets.

Hold features constant; vary architecture. Each arch goes through the
same pipeline: fit on train → predict val → iso-calibrate → fit α/γ
blend with market → report AUC + Brier + log-loss + PnL/$ at thr=0.02.

Output:
    stdout summary table sorted by blend AUC
    data/historical/arch_sweep_mlb.json    (full results)

Architectures tested:
  CatBoost variants — shallow + deeper
  XGBoost          — separate gradient boosting implementation
  LightGBM         — same family, different regularization
  ExtraTrees       — bagging (variant C uses this)
  RandomForest     — bagging baseline
  LogisticRegression  — linear ridge baseline
  HistGradientBoosting — sklearn's gradient boosting (different impl)

All architectures get the SAME train/val split + same iso + same α/γ
fit method (ev.fit_alpha_gamma w/ 300 bootstrap). No HP tuning here —
this sweep is about ARCHITECTURE, not HP space.
"""
from __future__ import annotations
import json
import sys
import time
from pathlib import Path

import catboost as cb
import lightgbm as lgb
import numpy as np
import pandas as pd
import xgboost as xgb
from scipy.special import expit, logit
from sklearn.ensemble import (ExtraTreesClassifier, HistGradientBoostingClassifier,
                                  RandomForestClassifier)
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data" / "historical"
OUT_PATH = DATA / "arch_sweep_mlb.json"

sys.path.insert(0, str(ROOT / "scripts"))
import benter_seasonal_eval as ev      # noqa: E402
import train_artifact as ta            # noqa: E402

EPS = 1e-9
CAP = 0.90
SEED = 42

# Architectures to test (callable factories returning (clf, needs_scaling))
ARCHS = {
    "CatBoost d3 i50 (D2 baseline)":
        lambda: (cb.CatBoostClassifier(iterations=50, depth=3,
                                          learning_rate=0.05, l2_leaf_reg=3,
                                          verbose=False, random_seed=SEED), False),
    "CatBoost d4 i200":
        lambda: (cb.CatBoostClassifier(iterations=200, depth=4,
                                          learning_rate=0.05, l2_leaf_reg=3,
                                          verbose=False, random_seed=SEED), False),
    "CatBoost d5 i500":
        lambda: (cb.CatBoostClassifier(iterations=500, depth=5,
                                          learning_rate=0.03, l2_leaf_reg=3,
                                          verbose=False, random_seed=SEED), False),
    "XGBoost d3 i200":
        lambda: (xgb.XGBClassifier(n_estimators=200, max_depth=3,
                                        learning_rate=0.05, reg_lambda=1.0,
                                        random_state=SEED, n_jobs=-1,
                                        eval_metric="logloss",
                                        use_label_encoder=False), False),
    "XGBoost d5 i500":
        lambda: (xgb.XGBClassifier(n_estimators=500, max_depth=5,
                                        learning_rate=0.03, reg_lambda=1.0,
                                        random_state=SEED, n_jobs=-1,
                                        eval_metric="logloss",
                                        use_label_encoder=False), False),
    "LightGBM d-1 i200":
        lambda: (lgb.LGBMClassifier(n_estimators=200, max_depth=-1,
                                         num_leaves=15, learning_rate=0.05,
                                         min_child_samples=30, reg_lambda=1.0,
                                         random_state=SEED, n_jobs=-1,
                                         verbose=-1), False),
    "LightGBM d-1 i500 leaves31":
        lambda: (lgb.LGBMClassifier(n_estimators=500, max_depth=-1,
                                         num_leaves=31, learning_rate=0.03,
                                         min_child_samples=30, reg_lambda=1.0,
                                         random_state=SEED, n_jobs=-1,
                                         verbose=-1), False),
    "ExtraTrees 500/d6":
        lambda: (ExtraTreesClassifier(n_estimators=500, max_depth=6,
                                            min_samples_leaf=30,
                                            max_features="sqrt",
                                            random_state=SEED, n_jobs=-1), False),
    "RandomForest 500/d10":
        lambda: (RandomForestClassifier(n_estimators=500, max_depth=10,
                                              min_samples_leaf=20,
                                              max_features="sqrt",
                                              random_state=SEED, n_jobs=-1), False),
    "HistGBC d6 i200":
        lambda: (HistGradientBoostingClassifier(max_iter=200, max_depth=6,
                                                      learning_rate=0.05,
                                                      l2_regularization=1.0,
                                                      random_state=SEED), False),
    "LogisticReg L2 C=0.1":
        lambda: (LogisticRegression(C=0.1, penalty="l2", max_iter=2000,
                                          random_state=SEED), True),
    "LogisticReg L2 C=1":
        lambda: (LogisticRegression(C=1.0, penalty="l2", max_iter=2000,
                                          random_state=SEED), True),
}


def _pnl_at(thr, trap, p_blend, pm, y):
    edge = p_blend - pm
    bet = np.abs(edge) >= thr
    if trap:
        bet &= ~((np.abs(edge) >= trap[0]) & (np.abs(edge) < trap[1]))
    if bet.sum() == 0:
        return {"n_bets": 0, "hit": float("nan"),
                "pnl_per_dollar": float("nan")}
    side_h = edge > 0
    fill = np.where(side_h[bet], pm[bet], 1 - pm[bet])
    won = np.where(side_h[bet], y[bet] == 1, y[bet] == 0)
    pnl = np.where(won, 1.0 / fill - 1, -1)
    return {"n_bets": int(bet.sum()),
            "hit": float(won.mean()),
            "pnl_per_dollar": float(pnl.sum() / bet.sum())}


def _evaluate(name, factory, X_train, y_train, X_val, val_meta):
    """Train arch on train, predict val, fit iso, fit α/γ blend, eval."""
    clf, needs_scale = factory()
    t0 = time.time()
    if needs_scale:
        scaler = StandardScaler()
        X_tr = scaler.fit_transform(np.nan_to_num(X_train, nan=0.0))
        X_va = scaler.transform(np.nan_to_num(X_val, nan=0.0))
    else:
        X_tr = X_train
        X_va = X_val
    try:
        clf.fit(X_tr, y_train)
        p_raw = clf.predict_proba(X_va)[:, 1]
    except Exception as exc:
        print(f"  [{name}] FAILED: {exc}", file=sys.stderr)
        return None
    fit_time = time.time() - t0

    y_val = val_meta["y"].values
    pm = val_meta["pm_p"].clip(EPS, 1 - EPS).values

    # Iso fit on val (in-sample, same as production train_artifact does)
    iso = IsotonicRegression(out_of_bounds="clip").fit(p_raw, y_val)
    p_iso = np.clip(iso.predict(p_raw), 1 - CAP, CAP)
    # Fit α/γ on val
    a, gm, a_lo, a_hi = ev.fit_alpha_gamma(p_iso, pm, y_val, n_bootstrap=200)
    p_blend = expit(a * logit(np.clip(p_iso, EPS, 1 - EPS))
                     + gm * logit(pm))

    pnl = _pnl_at(0.02, (0.06, 0.08), p_blend, pm, y_val)
    return {
        "name": name, "fit_time_s": round(fit_time, 1),
        "auc_fund": float(roc_auc_score(y_val, p_raw)),
        "auc_iso": float(roc_auc_score(y_val, p_iso)),
        "auc_blend": float(roc_auc_score(y_val, p_blend)),
        "brier_blend": float(brier_score_loss(y_val, p_blend)),
        "logloss_blend": float(log_loss(y_val, p_blend)),
        "alpha": float(a), "gamma": float(gm),
        "alpha_ci": [float(a_lo), float(a_hi)],
        "pnl_n_bets": pnl["n_bets"],
        "pnl_hit": pnl["hit"],
        "pnl_per_dollar": pnl["pnl_per_dollar"],
    }


def main() -> int:
    print("preparing dataframe ...", file=sys.stderr)
    g = ev._prep_dataframe()
    g = ta._merge_career_splits(g.copy(), n_pa_threshold=1500)

    # Set up D2 features
    cfg = ta.VARIANTS["D2"]
    feats_d2 = ev.get_features(**cfg["feature_kwargs"]) + cfg["extra_features"]

    # Set up D8 features
    g_d8 = ta._merge_pbp_advanced(g.copy())
    g_d8 = ta._merge_lineup_pbp(g_d8)
    cfg_d8 = ta.VARIANTS["D8"]
    feats_d8 = ev.get_features(**cfg_d8["feature_kwargs"]) + cfg_d8["extra_features"]
    print(f"  D2 features: {len(feats_d2)}  D8 features: {len(feats_d8)}",
          file=sys.stderr)

    train_seasons = cfg.get("train_seasons", range(2019, 2025))

    # Build val for each feature set (they have different join paths)
    def split(g_in, feats):
        train = g_in[g_in["season"].isin(train_seasons)].dropna(
            subset=["prev_pythag_winpct", "opp_prev_pythag_winpct"]).copy()
        train["y"] = (train["rs"] > train["ra"]).astype(int)
        val = g_in[g_in["pm_p"].notna()].dropna(
            subset=["rolling_rs", "rolling_ra"]).copy()
        val["y"] = (val["rs"] > val["ra"]).astype(int)
        val = val.sort_values(["game_date", "gamePk"]).reset_index(drop=True)
        Xt = train[feats].fillna(0).astype(float).values
        yt = train["y"].values
        Xv = val[feats].fillna(0).astype(float).values
        return Xt, yt, Xv, val

    print("\n=== D2 feature set (93 + 5 splits) ===\n", file=sys.stderr)
    Xt, yt, Xv, val = split(g, feats_d2)
    print(f"  train n={len(Xt)}, val n={len(Xv)}", file=sys.stderr)
    results_d2 = []
    for name, factory in ARCHS.items():
        r = _evaluate(name, factory, Xt, yt, Xv, val)
        if r:
            r["feature_set"] = "D2"
            results_d2.append(r)
            print(f"  {name:<35s}  "
                  f"AUCblend={r['auc_blend']:.4f}  "
                  f"PnL/$={r['pnl_per_dollar']:+.3f}  "
                  f"n={r['pnl_n_bets']}  "
                  f"({r['fit_time_s']:.1f}s)", file=sys.stderr)

    print("\n=== D8 feature set (108 cleaned PBP features) ===\n",
          file=sys.stderr)
    Xt, yt, Xv, val = split(g_d8, feats_d8)
    print(f"  train n={len(Xt)}, val n={len(Xv)}", file=sys.stderr)
    results_d8 = []
    for name, factory in ARCHS.items():
        r = _evaluate(name, factory, Xt, yt, Xv, val)
        if r:
            r["feature_set"] = "D8"
            results_d8.append(r)
            print(f"  {name:<35s}  "
                  f"AUCblend={r['auc_blend']:.4f}  "
                  f"PnL/$={r['pnl_per_dollar']:+.3f}  "
                  f"n={r['pnl_n_bets']}  "
                  f"({r['fit_time_s']:.1f}s)", file=sys.stderr)

    all_results = results_d2 + results_d8

    # Tables sorted by PnL/$ then by blend AUC
    print("\n" + "=" * 100, file=sys.stderr)
    print("=== SUMMARY: sorted by PnL/$ at thr=0.02 ===", file=sys.stderr)
    print("=" * 100, file=sys.stderr)
    print(f"{'arch':<35s}  {'feats':<5s}  "
          f"{'AUC blend':>10s}  {'logloss':>9s}  "
          f"{'PnL/$':>9s}  {'n_bets':>7s}  {'hit':>6s}  {'α':>6s}  {'γ':>6s}",
          file=sys.stderr)
    print("-" * 100, file=sys.stderr)
    for r in sorted(all_results, key=lambda r: -r["pnl_per_dollar"]):
        print(f"{r['name']:<35s}  {r['feature_set']:<5s}  "
              f"{r['auc_blend']:>10.4f}  {r['logloss_blend']:>9.4f}  "
              f"{r['pnl_per_dollar']:>+9.3f}  {r['pnl_n_bets']:>7d}  "
              f"{r['pnl_hit']*100:>5.1f}%  {r['alpha']:>+6.3f}  "
              f"{r['gamma']:>+6.3f}", file=sys.stderr)

    OUT_PATH.write_text(json.dumps(all_results, indent=2, default=str))
    print(f"\nwrote {OUT_PATH}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
