#!/usr/bin/env python3
"""Benter validation for the deployed series-winner LoL model with
realistic ask-price fills from Predexon orderbook history.

Compares two views of the same holdout:
  - LEGACY: market price = last-trade (what the deployed model used)
  - REAL:   market price = mid (ask+bid)/2; fills at best_ask

If α/γ and Δρ² move significantly, the deployed strategy has been
operating on optimistic price assumptions. If they barely move, the
deployment is validated.

Output: console table + data/historical/benter_validation_series_realistic.json
"""
from __future__ import annotations

import json
import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit, logit
from sklearn.isotonic import IsotonicRegression
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data" / "historical"

EPS = 1e-9
ISO_CAP = 0.90
CAL_END = "2026-03-01"
TRAIN_CUTOFF = "2025-09-01"
N_BOOTSTRAP = 1000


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


def rho2(p, y):
    p = np.clip(p, EPS, 1 - EPS)
    ll = -np.mean(y * np.log(p) + (1 - y) * np.log(1 - p))
    return 1 - ll / np.log(2)


def bootstrap_drho2(p_blend, p_mkt, y, n=1000, seed=42):
    rng = np.random.default_rng(seed)
    N = len(y)
    deltas = np.empty(n)
    for i in range(n):
        idx = rng.integers(0, N, N)
        deltas[i] = rho2(p_blend[idx], y[idx]) - rho2(p_mkt[idx], y[idx])
    return float(np.percentile(deltas, 2.5)), float(np.percentile(deltas, 97.5))


def pnl_per_dollar(p_blend, fill, y, threshold):
    p = np.clip(p_blend, EPS, 1 - EPS)
    f = np.clip(fill, EPS, 1 - EPS)
    bet = p > f + threshold
    if bet.sum() == 0:
        return 0.0, 0, 0
    won = y[bet] == 1
    pnl = np.where(won, (1.0 / f[bet]) - 1.0, -1.0)
    return float(pnl.sum() / bet.sum()), int(bet.sum()), int(won.sum())


def main() -> int:
    print("=" * 80)
    print("BENTER VALIDATION — SERIES-WINNER LoL MODEL")
    print("    last-trade vs realistic-fill (Predexon orderbook)")
    print("=" * 80)

    # Load deployed series-winner artifact
    with open(DATA / "production_artifact.pkl", "rb") as f:
        bundle = pickle.load(f)
    clf = bundle["model"]
    cols = bundle["feature_cols"]
    deployed_alpha = bundle["alpha"]
    deployed_gamma = bundle["gamma"]
    print(f"\nDeployed model: {bundle['metadata']['train_spec']}")
    print(f"  Features: {len(cols)}")
    print(f"  Deployed α = {deployed_alpha:+.4f}  γ = {deployed_gamma:+.4f}")

    # Load feature matrix + ask-augmented series dataset
    fm = pd.read_parquet(DATA / "feature_matrix.parquet")
    fm["date"] = pd.to_datetime(fm["date"])
    ask = pd.read_parquet(DATA / "series_dataset_with_ask.parquet")
    ask["date"] = pd.to_datetime(ask["date"])
    print(f"\n  feature_matrix:               {len(fm):,} series")
    print(f"  series_dataset_with_ask:      {len(ask):,} rows")

    # Merge: each ask row joins to a feature_matrix row by series_id
    fm_ask = fm.merge(
        ask[["series_id", "p_a_pm", "best_ask_a", "best_bid_a", "mid_a", "spread_a"]],
        on="series_id", how="left",
    )
    have_book = fm_ask["best_ask_a"].notna().values
    print(f"  feature_matrix rows w/ book:  {int(have_book.sum()):,}")

    X_all = fm_ask[cols].fillna(0.0).astype(float).values
    y_all = fm_ask["won_by_team_a"].astype(int).values
    p_fund_all = clf.predict_proba(X_all)[:, 1]

    cutoff = pd.Timestamp(TRAIN_CUTOFF)
    cal_end_ts = pd.Timestamp(CAL_END)

    # 3-way Benter split (same as deployed)
    cal_mask = have_book & (fm_ask["date"] >= cutoff).values & (fm_ask["date"] < cal_end_ts).values
    hold_mask = have_book & (fm_ask["date"] >= cal_end_ts).values
    n_cal = int(cal_mask.sum())
    n_hold = int(hold_mask.sum())
    print(f"\n  cal slice (with book):       n = {n_cal}")
    print(f"  holdout slice (with book):   n = {n_hold}")

    if n_cal < 30 or n_hold < 20:
        print("⚠ Sample too small — limited statistical power")

    # Fit iso on cal slice
    p_fund_cal = p_fund_all[cal_mask]
    y_cal = y_all[cal_mask]
    iso = IsotonicRegression(out_of_bounds="clip").fit(p_fund_cal, y_cal)
    p_iso_cal = np.clip(iso.predict(p_fund_cal), 1 - ISO_CAP, ISO_CAP)

    # Two α/γ fits: last-trade and mid
    p_lt_cal = fm_ask.loc[cal_mask, "p_a_pm"].values
    p_mid_cal = fm_ask.loc[cal_mask, "mid_a"].values
    alpha_lt, gamma_lt = fit_ag(p_iso_cal, p_lt_cal, y_cal)
    alpha_mid, gamma_mid = fit_ag(p_iso_cal, p_mid_cal, y_cal)
    print(f"\n{'─'*80}")
    print(f"α/γ FITS — cal slice (n={n_cal})")
    print(f"{'─'*80}")
    print(f"  Deployed (legacy fit):       α={deployed_alpha:+.4f}  γ={deployed_gamma:+.4f}")
    print(f"  Refit on last-trade snap:    α={alpha_lt:+.4f}  γ={gamma_lt:+.4f}")
    print(f"  Refit on mid price:          α={alpha_mid:+.4f}  γ={gamma_mid:+.4f}")
    if gamma_lt < 0 or gamma_mid < 0:
        print(f"  ⚠ γ<0 — Benter leak alarm")
    else:
        print(f"  ✓ γ > 0 on both — Benter leak check passes")

    # Holdout eval
    p_iso_h = np.clip(iso.predict(p_fund_all[hold_mask]), 1 - ISO_CAP, ISO_CAP)
    p_lt_h = fm_ask.loc[hold_mask, "p_a_pm"].values
    p_mid_h = fm_ask.loc[hold_mask, "mid_a"].values
    p_ask_h = fm_ask.loc[hold_mask, "best_ask_a"].values
    y_h = y_all[hold_mask]

    def eval_at(p_iso, p_mkt, alpha, gamma, label):
        out = {"label": label}
        p_iso_c = np.clip(p_iso, EPS, 1-EPS)
        p_mkt_c = np.clip(p_mkt, EPS, 1-EPS)
        p_blend = np.clip(expit(alpha * logit(p_iso_c) + gamma * logit(p_mkt_c)),
                            EPS, 1-EPS)
        out["n"] = int(len(y_h))
        out["base_rate"] = float(y_h.mean())
        out["auc_fund"] = float(roc_auc_score(y_h, p_fund_all[hold_mask]))
        out["auc_blend"] = float(roc_auc_score(y_h, p_blend))
        out["auc_mkt"] = float(roc_auc_score(y_h, p_mkt_c))
        out["hit_blend"] = float(np.mean((p_blend >= 0.5).astype(int) == y_h))
        out["ll_blend"] = float(-np.mean(y_h*np.log(p_blend) + (1-y_h)*np.log(1-p_blend)))
        out["ll_mkt"] = float(-np.mean(y_h*np.log(p_mkt_c) + (1-y_h)*np.log(1-p_mkt_c)))
        out["rho2_blend"] = rho2(p_blend, y_h)
        out["rho2_mkt"] = rho2(p_mkt_c, y_h)
        out["delta_rho2"] = out["rho2_blend"] - out["rho2_mkt"]
        lo, hi = bootstrap_drho2(p_blend, p_mkt_c, y_h, n=N_BOOTSTRAP)
        out["delta_rho2_ci_lo"] = lo
        out["delta_rho2_ci_hi"] = hi
        out["p_blend"] = p_blend
        return out

    res_deployed = eval_at(p_iso_h, p_lt_h, deployed_alpha, deployed_gamma,
                              "DEPLOYED (legacy α/γ on last-trade)")
    res_lt = eval_at(p_iso_h, p_lt_h, alpha_lt, gamma_lt,
                       "REFIT last-trade")
    res_mid = eval_at(p_iso_h, p_mid_h, alpha_mid, gamma_mid,
                        "REFIT mid (realistic)")

    print(f"\n{'─'*80}")
    print(f"HOLDOUT BENTER TABLE  (n_holdout = {n_hold})")
    print(f"{'─'*80}")
    print(f"{'metric':22s}  {'deployed':>14s}  {'refit-LT':>14s}  {'refit-MID':>14s}")
    print(f"{'-'*72}")
    for k in ("base_rate", "auc_fund", "auc_blend", "auc_mkt",
                "hit_blend", "rho2_mkt", "rho2_blend", "delta_rho2"):
        d = res_deployed.get(k); lt = res_lt.get(k); mid = res_mid.get(k)
        def f(v): return f"{v:.4f}" if isinstance(v, float) else f"{v}"
        print(f"  {k:22s}  {f(d):>14s}  {f(lt):>14s}  {f(mid):>14s}")
    print(f"  {'Δρ² 95% CI':22s}  "
          f"[{res_deployed['delta_rho2_ci_lo']:+.4f}, "
          f"{res_deployed['delta_rho2_ci_hi']:+.4f}]")

    # PnL/$ sweep, both with last-trade and ask fills
    print(f"\n{'─'*80}")
    print(f"PnL/$ SWEEP — using DEPLOYED α/γ blend, ASK fills (realistic)")
    print(f"{'─'*80}")
    print(f"{'threshold':>10s}  {'n_bets':>7s}  {'n_wins':>7s}  "
          f"{'hit':>7s}  {'PnL/$':>10s}")
    pnl_table = []
    for thr in (0.0, 0.02, 0.04, 0.06, 0.08, 0.10, 0.15):
        ppd, n, w = pnl_per_dollar(res_deployed["p_blend"], p_ask_h, y_h, thr)
        hit_s = f"{w/n:.3f}" if n else "—"
        pnl_table.append({"threshold": thr, "n_bets": n, "n_wins": w,
                            "pnl_per_dollar": ppd,
                            "hit_rate": w/n if n else None})
        print(f"  {thr:>8.2f}  {n:>7d}  {w:>7d}  {hit_s:>7s}  {ppd:+10.4f}")

    print(f"\n{'─'*80}")
    print(f"PnL/$ SWEEP — using DEPLOYED α/γ blend, LAST-TRADE fills (legacy view)")
    print(f"{'─'*80}")
    print(f"{'threshold':>10s}  {'n_bets':>7s}  {'n_wins':>7s}  "
          f"{'hit':>7s}  {'PnL/$':>10s}")
    pnl_table_lt = []
    for thr in (0.0, 0.02, 0.04, 0.06, 0.08, 0.10, 0.15):
        ppd, n, w = pnl_per_dollar(res_deployed["p_blend"], p_lt_h, y_h, thr)
        hit_s = f"{w/n:.3f}" if n else "—"
        pnl_table_lt.append({"threshold": thr, "n_bets": n, "n_wins": w,
                                "pnl_per_dollar": ppd,
                                "hit_rate": w/n if n else None})
        print(f"  {thr:>8.2f}  {n:>7d}  {w:>7d}  {hit_s:>7s}  {ppd:+10.4f}")

    # Save
    out = {
        "deployed_alpha": deployed_alpha,
        "deployed_gamma": deployed_gamma,
        "alpha_refit_last_trade": alpha_lt,
        "gamma_refit_last_trade": gamma_lt,
        "alpha_refit_mid": alpha_mid,
        "gamma_refit_mid": gamma_mid,
        "n_cal": n_cal,
        "n_holdout": n_hold,
        "holdout_deployed": {k: v for k, v in res_deployed.items() if k != "p_blend"},
        "holdout_refit_lt": {k: v for k, v in res_lt.items() if k != "p_blend"},
        "holdout_refit_mid": {k: v for k, v in res_mid.items() if k != "p_blend"},
        "pnl_ask": pnl_table,
        "pnl_last_trade": pnl_table_lt,
    }
    out_path = DATA / "benter_validation_series_realistic.json"
    out_path.write_text(json.dumps(out, indent=2))
    print(f"\nwrote {out_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
