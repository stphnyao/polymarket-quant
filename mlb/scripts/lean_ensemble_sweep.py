#!/usr/bin/env python3
"""Sweep multi-model ensembles to find the lean configuration that beats
the full 5-model stack.

Trains the same 5 base models as build_stacked_ensemble_d9.py once,
then evaluates every 2-, 3-, 4-, and 5-model averaging combination.
For each ensemble:
  - average fund probs across members
  - fit iso on val
  - fit α/γ vs market on val
  - report AUC blend, log-loss, PnL/$ at thr=0.02 with trap_band

Output:
  stdout summary sorted by PnL/$
  data/historical/lean_ensemble_sweep.json
"""
from __future__ import annotations
import itertools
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
from sklearn.metrics import log_loss, roc_auc_score

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data" / "historical"
sys.path.insert(0, str(ROOT / "scripts"))
import benter_seasonal_eval as ev
import train_artifact as ta

EPS = 1e-9
CAP = 0.90
SEED = 42

# Same 5 base models. Short codes for ensemble naming.
BASE = [
    ("LGBM", lambda: lgb.LGBMClassifier(
        n_estimators=500, max_depth=-1, num_leaves=31,
        learning_rate=0.03, min_child_samples=30, reg_lambda=1.0,
        random_state=SEED, n_jobs=-1, verbose=-1), "D8"),
    ("RF",   lambda: RandomForestClassifier(
        n_estimators=500, max_depth=10, min_samples_leaf=20,
        max_features="sqrt", random_state=SEED, n_jobs=-1), "D2"),
    ("ET",   lambda: ExtraTreesClassifier(
        n_estimators=500, max_depth=6, min_samples_leaf=30,
        max_features="sqrt", random_state=SEED, n_jobs=-1), "D8"),
    ("CB8",  lambda: cb.CatBoostClassifier(
        iterations=50, depth=3, learning_rate=0.05, l2_leaf_reg=3,
        verbose=False, random_seed=SEED), "D8"),
    ("CB2",  lambda: cb.CatBoostClassifier(
        iterations=50, depth=3, learning_rate=0.05, l2_leaf_reg=3,
        verbose=False, random_seed=SEED), "D2"),
]


def _pnl(thr, trap, p_blend, pm, y):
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


def _eval_ensemble(member_preds, y_val, pm_val):
    p_avg = np.mean(member_preds, axis=0)
    iso = IsotonicRegression(out_of_bounds="clip").fit(p_avg, y_val)
    p_iso = np.clip(iso.predict(p_avg), 1 - CAP, CAP)
    a, gm, _, _ = ev.fit_alpha_gamma(p_iso, pm_val, y_val, n_bootstrap=80)
    p_blend = expit(a * logit(np.clip(p_iso, EPS, 1 - EPS))
                     + gm * logit(pm_val))
    return {
        "auc_blend": float(roc_auc_score(y_val, p_blend)),
        "logloss_blend": float(log_loss(y_val, p_blend)),
        "alpha": float(a), "gamma": float(gm),
        **{f"pnl_{int(thr*100):02d}": _pnl(thr, (0.06, 0.08), p_blend, pm_val, y_val)
           for thr in [0.02, 0.04, 0.06, 0.10]},
    }


def main() -> int:
    print("preparing dataframes ...", file=sys.stderr)
    g = ev._prep_dataframe()
    g = ta._merge_career_splits(g.copy(), n_pa_threshold=1500)
    g_d8 = ta._merge_pbp_advanced(g.copy())
    g_d8 = ta._merge_lineup_pbp(g_d8)
    cfg_d2 = ta.VARIANTS["D2"]; cfg_d8 = ta.VARIANTS["D8"]
    feats_d2 = ev.get_features(**cfg_d2["feature_kwargs"]) + cfg_d2["extra_features"]
    feats_d8 = ev.get_features(**cfg_d8["feature_kwargs"]) + cfg_d8["extra_features"]
    train_seasons = cfg_d2.get("train_seasons", range(2019, 2025))

    def make_xy(df_in, feats):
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

    Xt_d2, yt_d2, Xv_d2, val = make_xy(g, feats_d2)
    Xt_d8, yt_d8, Xv_d8, _ = make_xy(g_d8, feats_d8)
    y_val = val["y"].values
    pm = val["pm_p"].clip(EPS, 1 - EPS).values

    # Train base models, store predictions
    print(f"\n=== training 5 base models ===", file=sys.stderr)
    preds = {}
    for code, factory, fs in BASE:
        t0 = time.time()
        clf = factory()
        if fs == "D2":
            clf.fit(Xt_d2, yt_d2)
            preds[code] = clf.predict_proba(Xv_d2)[:, 1]
        else:
            clf.fit(Xt_d8, yt_d8)
            preds[code] = clf.predict_proba(Xv_d8)[:, 1]
        print(f"  {code} ({fs})  {time.time()-t0:.1f}s", file=sys.stderr)

    # Baseline D2 production (single model)
    base_metrics = {}
    for code in preds:
        base_metrics[f"single:{code}"] = _eval_ensemble([preds[code]], y_val, pm)
    # D2 production = single CB2
    print(f"\n  D2 production (single CB2):  "
          f"AUC={base_metrics['single:CB2']['auc_blend']:.4f}  "
          f"PnL/$={base_metrics['single:CB2']['pnl_02']['pnl_per_dollar']:+.3f}",
          file=sys.stderr)

    # Sweep all 2-, 3-, 4-, 5-model ensembles
    codes = list(preds.keys())
    results = dict(base_metrics)
    for k in (2, 3, 4, 5):
        for combo in itertools.combinations(codes, k):
            name = "+".join(combo)
            results[name] = _eval_ensemble(
                [preds[c] for c in combo], y_val, pm)

    # Print sorted by PnL/$ at thr=0.02
    print(f"\n" + "=" * 110, file=sys.stderr)
    print(f"=== ENSEMBLE SWEEP SORTED BY PnL/$ AT THR=0.02 (top 20 + bottom 5) ===", file=sys.stderr)
    print("=" * 110, file=sys.stderr)
    print(f"{'config':<28s}  {'k':>2s}  {'AUC blend':>10s}  {'logloss':>9s}  "
          f"{'PnL/$ 02':>9s}  {'PnL/$ 04':>9s}  {'PnL/$ 06':>9s}  {'n_02':>5s}",
          file=sys.stderr)
    print("-" * 110, file=sys.stderr)
    sorted_results = sorted(results.items(),
                                 key=lambda kv: -kv[1]["pnl_02"]["pnl_per_dollar"])
    for name, m in sorted_results[:20]:
        k = name.count("+") + 1 if "single:" not in name else 1
        n02 = m["pnl_02"]["n_bets"]
        print(f"{name:<28s}  {k:>2d}  {m['auc_blend']:>10.4f}  "
              f"{m['logloss_blend']:>9.4f}  "
              f"{m['pnl_02']['pnl_per_dollar']:>+9.3f}  "
              f"{m['pnl_04']['pnl_per_dollar']:>+9.3f}  "
              f"{m['pnl_06']['pnl_per_dollar']:>+9.3f}  "
              f"{n02:>5d}", file=sys.stderr)
    print(f"\n  ... (skipping middle) ...\n", file=sys.stderr)
    for name, m in sorted_results[-5:]:
        k = name.count("+") + 1 if "single:" not in name else 1
        n02 = m["pnl_02"]["n_bets"]
        print(f"{name:<28s}  {k:>2d}  {m['auc_blend']:>10.4f}  "
              f"{m['logloss_blend']:>9.4f}  "
              f"{m['pnl_02']['pnl_per_dollar']:>+9.3f}  "
              f"{m['pnl_04']['pnl_per_dollar']:>+9.3f}  "
              f"{m['pnl_06']['pnl_per_dollar']:>+9.3f}  "
              f"{n02:>5d}", file=sys.stderr)

    # Best config summary
    best = sorted_results[0]
    print(f"\n=== BEST CONFIG: {best[0]} ===", file=sys.stderr)
    print(f"  AUC blend:    {best[1]['auc_blend']:.4f}",
          file=sys.stderr)
    print(f"  logloss:      {best[1]['logloss_blend']:.4f}",
          file=sys.stderr)
    print(f"  PnL/$ at 0.02: {best[1]['pnl_02']['pnl_per_dollar']:+.3f}  "
          f"(n={best[1]['pnl_02']['n_bets']}, "
          f"hit={best[1]['pnl_02']['hit']*100:.1f}%)", file=sys.stderr)
    print(f"  α = {best[1]['alpha']:+.3f}  γ = {best[1]['gamma']:+.3f}",
          file=sys.stderr)

    # vs D2 production (single CB2)
    d2 = base_metrics["single:CB2"]
    print(f"\n  vs D2 PRODUCTION:", file=sys.stderr)
    print(f"    AUC blend:    {d2['auc_blend']:.4f} → {best[1]['auc_blend']:.4f}  "
          f"Δ = {best[1]['auc_blend']-d2['auc_blend']:+.4f}", file=sys.stderr)
    print(f"    PnL/$ 0.02:   {d2['pnl_02']['pnl_per_dollar']:+.3f} → "
          f"{best[1]['pnl_02']['pnl_per_dollar']:+.3f}  "
          f"Δ = {best[1]['pnl_02']['pnl_per_dollar']-d2['pnl_02']['pnl_per_dollar']:+.3f}",
          file=sys.stderr)
    print(f"    PnL/$ 0.06:   {d2['pnl_06']['pnl_per_dollar']:+.3f} → "
          f"{best[1]['pnl_06']['pnl_per_dollar']:+.3f}  "
          f"Δ = {best[1]['pnl_06']['pnl_per_dollar']-d2['pnl_06']['pnl_per_dollar']:+.3f}",
          file=sys.stderr)

    (DATA / "lean_ensemble_sweep.json").write_text(
        json.dumps(results, indent=2, default=str))
    return 0


if __name__ == "__main__":
    sys.exit(main())
