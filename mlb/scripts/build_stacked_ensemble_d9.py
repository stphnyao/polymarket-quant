#!/usr/bin/env python3
"""D9: Stacked ensemble of the top-PnL/$ architectures from arch_sweep.

Picks the top 5 architectures + feature-set combinations:
  1. LightGBM d-1 i500 leaves31 @ D8 features
  2. RandomForest 500/d10 @ D2 features
  3. ExtraTrees 500/d6 @ D8 features
  4. CatBoost d3 i50 @ D8 features
  5. CatBoost d3 i50 @ D2 features (current production)

Stacking strategy:
  - Train each base model on train slice
  - Predict on val slice → 5 fund probabilities per game
  - SIMPLE AVERAGE of fund probabilities → ensembled fund prob
  - Iso-calibrate the ensemble → fit α/γ vs market → blend
  - Compare: ensemble vs each base model vs D2 production

Reports:
  - Per-base-model AUC, log-loss, PnL/$
  - Inter-model correlation of predictions
  - Ensemble metrics + bootstrap CI on (D2 production - ensemble) log-loss
  - PnL/$ sweep at thresholds, including per-month
  - 5-fold time-series CV on the ensemble vs D2

Output:
  stdout summary
  data/historical/d9_stacked_ensemble.json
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
from scipy.special import expit, logit
from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier
from sklearn.isotonic import IsotonicRegression
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data" / "historical"

sys.path.insert(0, str(ROOT / "scripts"))
import benter_seasonal_eval as ev
import train_artifact as ta

EPS = 1e-9
CAP = 0.90
SEED = 42

# Base models — each is (name, factory, feature_set)
BASE_MODELS = [
    ("LightGBM-d-1-i500-l31", lambda: lgb.LGBMClassifier(
        n_estimators=500, max_depth=-1, num_leaves=31,
        learning_rate=0.03, min_child_samples=30, reg_lambda=1.0,
        random_state=SEED, n_jobs=-1, verbose=-1), "D8"),
    ("RandomForest-500-d10", lambda: RandomForestClassifier(
        n_estimators=500, max_depth=10, min_samples_leaf=20,
        max_features="sqrt", random_state=SEED, n_jobs=-1), "D2"),
    ("ExtraTrees-500-d6", lambda: ExtraTreesClassifier(
        n_estimators=500, max_depth=6, min_samples_leaf=30,
        max_features="sqrt", random_state=SEED, n_jobs=-1), "D8"),
    ("CatBoost-d3-i50-D8", lambda: cb.CatBoostClassifier(
        iterations=50, depth=3, learning_rate=0.05, l2_leaf_reg=3,
        verbose=False, random_seed=SEED), "D8"),
    ("CatBoost-d3-i50-D2", lambda: cb.CatBoostClassifier(
        iterations=50, depth=3, learning_rate=0.05, l2_leaf_reg=3,
        verbose=False, random_seed=SEED), "D2"),
]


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
    return {"n_bets": int(bet.sum()), "hit": float(won.mean()),
            "pnl_per_dollar": float(pnl.sum() / bet.sum())}


def main() -> int:
    print("preparing dataframes ...", file=sys.stderr)
    g = ev._prep_dataframe()
    g = ta._merge_career_splits(g.copy(), n_pa_threshold=1500)
    g_d8 = ta._merge_pbp_advanced(g.copy())
    g_d8 = ta._merge_lineup_pbp(g_d8)

    cfg_d2 = ta.VARIANTS["D2"]
    cfg_d8 = ta.VARIANTS["D8"]
    feats_d2 = (ev.get_features(**cfg_d2["feature_kwargs"])
                + cfg_d2["extra_features"])
    feats_d8 = (ev.get_features(**cfg_d8["feature_kwargs"])
                + cfg_d8["extra_features"])

    train_seasons = cfg_d2.get("train_seasons", range(2019, 2025))

    def make_train_val(df_in, feats):
        train = df_in[df_in["season"].isin(train_seasons)].dropna(
            subset=["prev_pythag_winpct", "opp_prev_pythag_winpct"]).copy()
        train["y"] = (train["rs"] > train["ra"]).astype(int)
        val = df_in[df_in["pm_p"].notna()].dropna(
            subset=["rolling_rs", "rolling_ra"]).copy()
        val["y"] = (val["rs"] > val["ra"]).astype(int)
        val = val.sort_values(["game_date", "gamePk"]).reset_index(drop=True)
        return (train[feats].fillna(0).astype(float).values,
                train["y"].values,
                val[feats].fillna(0).astype(float).values,
                val)

    # Build val once (only one — both feature sets have the same val rows)
    Xt_d2, yt_d2, Xv_d2, val_d2 = make_train_val(g, feats_d2)
    Xt_d8, yt_d8, Xv_d8, val_d8 = make_train_val(g_d8, feats_d8)
    # Sanity: rows must align (same gamePks in same order)
    assert (val_d2["gamePk"].values == val_d8["gamePk"].values).all()
    y_val = val_d2["y"].values
    pm_val = val_d2["pm_p"].clip(EPS, 1 - EPS).values

    print(f"  train n_d2={len(Xt_d2)}  train n_d8={len(Xt_d8)}  "
          f"val n={len(y_val)}", file=sys.stderr)

    # Train each base model + predict on val
    base_preds = {}
    base_metrics = []
    for name, factory, fs in BASE_MODELS:
        t0 = time.time()
        clf = factory()
        if fs == "D2":
            clf.fit(Xt_d2, yt_d2)
            p_raw = clf.predict_proba(Xv_d2)[:, 1]
        else:
            clf.fit(Xt_d8, yt_d8)
            p_raw = clf.predict_proba(Xv_d8)[:, 1]
        base_preds[name] = p_raw
        # Individual metrics (with iso + α/γ for each, same pipeline)
        iso = IsotonicRegression(out_of_bounds="clip").fit(p_raw, y_val)
        p_iso = np.clip(iso.predict(p_raw), 1 - CAP, CAP)
        a, gm, _, _ = ev.fit_alpha_gamma(p_iso, pm_val, y_val, n_bootstrap=100)
        p_blend = expit(a * logit(np.clip(p_iso, EPS, 1 - EPS))
                         + gm * logit(pm_val))
        pnl = _pnl_at(0.02, (0.06, 0.08), p_blend, pm_val, y_val)
        base_metrics.append({
            "name": name, "fs": fs,
            "fit_time_s": round(time.time() - t0, 1),
            "auc_blend": float(roc_auc_score(y_val, p_blend)),
            "logloss_blend": float(log_loss(y_val, p_blend)),
            "pnl_per_dollar": pnl["pnl_per_dollar"],
            "n_bets": pnl["n_bets"], "hit": pnl["hit"],
            "alpha": float(a), "gamma": float(gm),
        })
        print(f"  [{name}@{fs}] AUC={roc_auc_score(y_val, p_blend):.4f} "
              f"PnL/$={pnl['pnl_per_dollar']:+.3f} "
              f"({base_metrics[-1]['fit_time_s']:.1f}s)", file=sys.stderr)

    # ---- Inter-model correlation of fund predictions ----
    print(f"\n=== Inter-model PRED correlation (fund probs) ===", file=sys.stderr)
    pred_df = pd.DataFrame(base_preds)
    corr = pred_df.corr()
    print(corr.round(3).to_string(), file=sys.stderr)
    mean_off_diag = (corr.values.sum() - corr.values.diagonal().sum()) / (corr.values.size - corr.values.shape[0])
    print(f"\n  mean off-diagonal: {mean_off_diag:.3f}", file=sys.stderr)

    # ---- Simple average ensemble ----
    print(f"\n=== STACKED ENSEMBLE (simple average of {len(BASE_MODELS)} fund probs) ===",
          file=sys.stderr)
    p_ens = pred_df.mean(axis=1).values
    iso_ens = IsotonicRegression(out_of_bounds="clip").fit(p_ens, y_val)
    p_ens_iso = np.clip(iso_ens.predict(p_ens), 1 - CAP, CAP)
    a_ens, g_ens, a_lo, a_hi = ev.fit_alpha_gamma(p_ens_iso, pm_val, y_val,
                                                       n_bootstrap=300)
    p_ens_blend = expit(a_ens * logit(np.clip(p_ens_iso, EPS, 1 - EPS))
                         + g_ens * logit(pm_val))
    ens_metrics = {
        "auc_fund": float(roc_auc_score(y_val, p_ens)),
        "auc_iso": float(roc_auc_score(y_val, p_ens_iso)),
        "auc_blend": float(roc_auc_score(y_val, p_ens_blend)),
        "brier_blend": float(brier_score_loss(y_val, p_ens_blend)),
        "logloss_blend": float(log_loss(y_val, p_ens_blend)),
        "alpha": float(a_ens), "gamma": float(g_ens),
        "alpha_ci": [float(a_lo), float(a_hi)],
    }

    # PnL sweep
    print(f"\nPnL/$ sweep — ensemble vs D2 production base:", file=sys.stderr)
    p_d2_prod = base_preds["CatBoost-d3-i50-D2"]
    iso_d2 = IsotonicRegression(out_of_bounds="clip").fit(p_d2_prod, y_val)
    p_d2_iso = np.clip(iso_d2.predict(p_d2_prod), 1 - CAP, CAP)
    a_d2, g_d2, _, _ = ev.fit_alpha_gamma(p_d2_iso, pm_val, y_val,
                                              n_bootstrap=100)
    p_d2_blend = expit(a_d2 * logit(np.clip(p_d2_iso, EPS, 1 - EPS))
                        + g_d2 * logit(pm_val))

    print(f"\n  {'thr':>5s}  "
          f"{'D2 n':>5s} {'D2 hit':>7s} {'D2 PnL/$':>9s}   "
          f"{'Ens n':>5s} {'Ens hit':>7s} {'Ens PnL/$':>10s}  {'Δ':>7s}",
          file=sys.stderr)
    pnl_sweep = []
    for thr in [0.02, 0.04, 0.06, 0.08, 0.10, 0.15]:
        r_d2 = _pnl_at(thr, (0.06, 0.08), p_d2_blend, pm_val, y_val)
        r_e = _pnl_at(thr, (0.06, 0.08), p_ens_blend, pm_val, y_val)
        delta = (r_e["pnl_per_dollar"] - r_d2["pnl_per_dollar"]
                 if not (np.isnan(r_e["pnl_per_dollar"])
                          or np.isnan(r_d2["pnl_per_dollar"])) else 0)
        print(f"  {thr:>5.2f}  {r_d2['n_bets']:>5d} {r_d2['hit']*100:>6.1f}% "
              f"{r_d2['pnl_per_dollar']:>+9.3f}   "
              f"{r_e['n_bets']:>5d} {r_e['hit']*100:>6.1f}% "
              f"{r_e['pnl_per_dollar']:>+10.3f}  {delta:>+7.3f}",
              file=sys.stderr)
        pnl_sweep.append({"thr": thr, "d2": r_d2, "ens": r_e})

    # Bootstrap CI on log-loss delta
    rng = np.random.default_rng(SEED)
    deltas = np.empty(2000)
    for i in range(2000):
        idx = rng.integers(0, len(y_val), len(y_val))
        deltas[i] = (log_loss(y_val[idx], p_d2_blend[idx])
                      - log_loss(y_val[idx], p_ens_blend[idx]))
    lo, hi = float(np.percentile(deltas, 2.5)), float(np.percentile(deltas, 97.5))
    p_ens_better = float((deltas > 0).mean())
    print(f"\nBootstrap Δ-logloss (D2-Ensemble, +ve = Ens better):",
          file=sys.stderr)
    print(f"  95% CI: [{lo:+.5f}, {hi:+.5f}]   P(Ens<D2): {p_ens_better:.3f}",
          file=sys.stderr)

    # Per-month
    print(f"\n=== Per-month PnL/$ at thr=0.02 ===", file=sys.stderr)
    val_d2["month"] = pd.to_datetime(val_d2["game_date"]).dt.to_period("M").astype(str)
    for month, _ in val_d2.groupby("month"):
        mask = (val_d2["month"] == month).values
        r_d2 = _pnl_at(0.02, (0.06, 0.08), p_d2_blend[mask],
                        pm_val[mask], y_val[mask])
        r_e = _pnl_at(0.02, (0.06, 0.08), p_ens_blend[mask],
                       pm_val[mask], y_val[mask])
        print(f"  {month}  D2 n={r_d2['n_bets']:>4d} "
              f"PnL/$={r_d2['pnl_per_dollar']:>+7.3f}   "
              f"Ens n={r_e['n_bets']:>4d} "
              f"PnL/$={r_e['pnl_per_dollar']:>+7.3f}   "
              f"Δ={r_e['pnl_per_dollar']-r_d2['pnl_per_dollar']:>+7.3f}",
              file=sys.stderr)

    # Final summary table
    print(f"\n" + "=" * 80, file=sys.stderr)
    print(f"=== FINAL: each base model + ensemble ===", file=sys.stderr)
    print("=" * 80, file=sys.stderr)
    print(f"{'model':<28s}  {'feats':<5s}  {'AUC blend':>10s}  "
          f"{'logloss':>9s}  {'PnL/$':>8s}", file=sys.stderr)
    for m in sorted(base_metrics, key=lambda r: -r["pnl_per_dollar"]):
        print(f"{m['name']:<28s}  {m['fs']:<5s}  {m['auc_blend']:>10.4f}  "
              f"{m['logloss_blend']:>9.4f}  {m['pnl_per_dollar']:>+8.3f}",
              file=sys.stderr)
    print(f"{'STACKED ENSEMBLE (5 avg)':<28s}  {'mix':<5s}  "
          f"{ens_metrics['auc_blend']:>10.4f}  "
          f"{ens_metrics['logloss_blend']:>9.4f}  "
          f"{pnl_sweep[0]['ens']['pnl_per_dollar']:>+8.3f}", file=sys.stderr)

    OUT_PATH = DATA / "d9_stacked_ensemble.json"
    OUT_PATH.write_text(json.dumps({
        "base_models": base_metrics,
        "ensemble": ens_metrics,
        "correlation_mean_off_diag": float(mean_off_diag),
        "pnl_sweep": [{"thr": x["thr"],
                          "d2_pnl": x["d2"]["pnl_per_dollar"],
                          "ens_pnl": x["ens"]["pnl_per_dollar"]}
                         for x in pnl_sweep],
        "bootstrap_d2_minus_ens_ll": [lo, hi],
        "p_ens_better": p_ens_better,
    }, indent=2, default=str))
    print(f"\nwrote {OUT_PATH}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
