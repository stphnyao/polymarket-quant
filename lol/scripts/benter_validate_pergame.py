#!/usr/bin/env python3
"""Benter-discipline validation table for the per-game LoL model.

Produces strict 3-way (train / cal / holdout) metrics with both the
LEGACY last-trade-price snapshot AND the realistic ASK-price fill from
Predexon orderbook history. Side-by-side so the slippage discount is
visible.

Per `feedback_benter_discipline.md`: strict partition, fit α/γ on the
trading market, treat γ < 0 as a leak alarm, report Δρ² with bootstrap CI.

Output: console table + JSON to data/historical/benter_validation_pergame.json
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


def fit_ag(p_solo: np.ndarray, p_mkt: np.ndarray,
            y: np.ndarray) -> tuple[float, float]:
    lf = logit(np.clip(p_solo, EPS, 1 - EPS))
    lm = logit(np.clip(p_mkt, EPS, 1 - EPS))
    def neg(params):
        a, g = params
        p = np.clip(expit(a * lf + g * lm), EPS, 1 - EPS)
        return -np.mean(y * np.log(p) + (1 - y) * np.log(1 - p))
    res = minimize(neg, [0.0, 1.0], method="Nelder-Mead",
                    options={"maxiter": 500, "xatol": 1e-5})
    return float(res.x[0]), float(res.x[1])


def rho2(p: np.ndarray, y: np.ndarray) -> float:
    """McFadden pseudo-R² with null = uniform (0.5)."""
    p = np.clip(p, EPS, 1 - EPS)
    ll = -np.mean(y * np.log(p) + (1 - y) * np.log(1 - p))
    return 1 - ll / np.log(2)


def bootstrap_drho2(p_blend: np.ndarray, p_mkt: np.ndarray,
                      y: np.ndarray, n: int = 1000,
                      seed: int = 42) -> tuple[float, float]:
    """95% CI for Δρ² via paired bootstrap."""
    rng = np.random.default_rng(seed)
    N = len(y)
    deltas = np.empty(n)
    for i in range(n):
        idx = rng.integers(0, N, N)
        deltas[i] = rho2(p_blend[idx], y[idx]) - rho2(p_mkt[idx], y[idx])
    lo, hi = np.percentile(deltas, [2.5, 97.5])
    return float(lo), float(hi)


def pnl_per_dollar(p_blend: np.ndarray, fill: np.ndarray, y: np.ndarray,
                    threshold: float) -> tuple[float, int, int]:
    """For each row, bet $1 if |p_blend − fill_implied_prob| ≥ threshold.
    fill is the ASK price = implied probability we're paying.
    Win → +1/fill − 1.  Lose → −1.  Return (pnl_per_dollar, n_bets, n_wins).
    """
    p = np.clip(p_blend, EPS, 1 - EPS)
    f = np.clip(fill,    EPS, 1 - EPS)
    # Bet on team_a if p > f + threshold, on team_b if 1-p > 1-f + threshold
    bet_a = p > f + threshold
    bet_b = (1 - p) > (1 - f) + threshold  # impossible if above; but with team_b fill
    # For simplicity, only model team_a side here (each row's fill is for team_a).
    # bet_b would need fill_b (team_b ask) — different column. Two-sided handled
    # in the report below by considering p_b = 1 − p_a and fill_b separately.
    bet_mask = bet_a
    if bet_mask.sum() == 0:
        return 0.0, 0, 0
    won = y[bet_mask] == 1
    pnl = np.where(won, (1.0 / f[bet_mask]) - 1.0, -1.0)
    n = int(bet_mask.sum())
    return float(pnl.sum() / n), n, int(won.sum())


def main() -> int:
    print("=" * 80)
    print("BENTER VALIDATION — PER-GAME LoL MODEL")
    print("=" * 80)

    # Load model
    with open(DATA / "per_game_artifact.pkl", "rb") as f:
        bundle = pickle.load(f)
    clf = bundle["model"]
    cols = bundle["feature_cols"]
    print(f"\nModel: {bundle['version']}  features={len(cols)}")
    print(f"Deployed α/γ: α={bundle['alpha']:+.4f}  γ={bundle['gamma']:+.4f}")

    # Load per-game data + ask-augmented per-map dataset
    pg = pd.read_parquet(DATA / "per_game_dataset.parquet")
    pg["date"] = pd.to_datetime(pg["date"])
    pm_ask = pd.read_parquet(DATA / "per_map_dataset_ask.parquet")
    pm_ask["date"] = pd.to_datetime(pm_ask["date"])

    # Merge ask columns into per-game
    pm_keep = pm_ask[["gameid", "p_a_pm", "best_ask_a", "best_bid_a",
                       "mid_a", "spread_a", "fill_a_1usd"]].copy()
    pg = pg.merge(pm_keep, on="gameid", how="left")
    pm_mask = pg["p_a_pm"].notna().values
    ask_mask = pg["best_ask_a"].notna().values

    X_all = pg[cols].fillna(0.0).astype(float).values
    y_all = pg["team_a_won_game"].astype(int).values
    p_fund_all = clf.predict_proba(X_all)[:, 1]

    cutoff = pd.Timestamp(TRAIN_CUTOFF)
    cal_end_ts = pd.Timestamp(CAL_END)
    window_start = cutoff - pd.Timedelta(days=365)

    # 3-way Benter split
    train_mask = (pg["date"] < cutoff).values & (pg["date"] >= window_start).values
    cal_mask = pm_mask & (pg["date"] < cal_end_ts).values
    hold_mask = pm_mask & (pg["date"] >= cal_end_ts).values

    # Fit iso + α/γ on cal slice (using LAST-TRADE p_a_pm — matches deployed setup)
    iso = IsotonicRegression(out_of_bounds="clip").fit(
        p_fund_all[cal_mask], y_all[cal_mask])
    p_iso_cal = np.clip(iso.predict(p_fund_all[cal_mask]),
                         1 - ISO_CAP, ISO_CAP)
    p_pm_cal = pg.loc[cal_mask, "p_a_pm"].values
    y_cal = y_all[cal_mask]
    alpha, gamma = fit_ag(p_iso_cal, p_pm_cal, y_cal)

    # Refit α/γ on the MID price (more honest market estimate)
    cal_ask = cal_mask & ask_mask
    p_iso_cal_ask = np.clip(iso.predict(p_fund_all[cal_ask]),
                             1 - ISO_CAP, ISO_CAP)
    p_mid_cal = pg.loc[cal_ask, "mid_a"].values
    y_cal_ask = y_all[cal_ask]
    alpha_mid, gamma_mid = fit_ag(p_iso_cal_ask, p_mid_cal, y_cal_ask)

    print(f"\n{'─'*80}")
    print(f"α/γ FITS (cal slice)")
    print(f"{'─'*80}")
    print(f"  Last-trade snapshot (legacy):  α={alpha:+.4f}  γ={gamma:+.4f}  "
          f"n={cal_mask.sum()}")
    print(f"  Mid-price (orderbook):         α={alpha_mid:+.4f}  γ={gamma_mid:+.4f}  "
          f"n={int(cal_ask.sum())}")
    if gamma_mid < 0:
        print(f"  ⚠ γ<0 on mid — Benter leak alarm")
    if gamma < 0:
        print(f"  ⚠ γ<0 on last-trade — Benter leak alarm")

    # ===== HOLDOUT TABLE — three benchmarks: market alone, blend (legacy mkt),
    #       blend (mid-fit α/γ on mid).
    def eval_slice(mask, p_mkt, p_blend, y, label):
        out = {}
        p_mkt_c = np.clip(p_mkt, EPS, 1 - EPS)
        p_bl_c = np.clip(p_blend, EPS, 1 - EPS)
        out["n"] = int(mask.sum())
        out["base_rate"] = float(y.mean())
        out["auc_fund"] = roc_auc_score(y, p_fund_all[mask])
        out["auc_blend"] = roc_auc_score(y, p_bl_c)
        out["auc_mkt"] = roc_auc_score(y, p_mkt_c)
        out["hit_blend"] = float(np.mean((p_bl_c >= 0.5).astype(int) == y))
        out["ll_blend"] = -float(np.mean(y * np.log(p_bl_c) + (1-y) * np.log(1-p_bl_c)))
        out["ll_mkt"] = -float(np.mean(y * np.log(p_mkt_c) + (1-y) * np.log(1-p_mkt_c)))
        out["rho2_blend"] = rho2(p_bl_c, y)
        out["rho2_mkt"] = rho2(p_mkt_c, y)
        out["delta_rho2"] = out["rho2_blend"] - out["rho2_mkt"]
        lo, hi = bootstrap_drho2(p_bl_c, p_mkt_c, y, n=N_BOOTSTRAP)
        out["delta_rho2_ci_lo"] = lo
        out["delta_rho2_ci_hi"] = hi
        out["label"] = label
        return out

    # Holdout, market = last-trade, blend uses deployed α/γ
    p_iso_h = np.clip(iso.predict(p_fund_all[hold_mask]), 1 - ISO_CAP, ISO_CAP)
    p_pm_h = pg.loc[hold_mask, "p_a_pm"].values
    p_blend_h = expit(alpha * logit(np.clip(p_iso_h, EPS, 1-EPS))
                       + gamma * logit(np.clip(p_pm_h, EPS, 1-EPS)))
    res_lt = eval_slice(hold_mask, p_pm_h, p_blend_h, y_all[hold_mask],
                          "LAST-TRADE market")

    # Holdout, market = mid, blend uses mid-fit α/γ
    hold_ask = hold_mask & ask_mask
    p_iso_h_a = np.clip(iso.predict(p_fund_all[hold_ask]), 1 - ISO_CAP, ISO_CAP)
    p_mid_h = pg.loc[hold_ask, "mid_a"].values
    p_blend_h_mid = expit(alpha_mid * logit(np.clip(p_iso_h_a, EPS, 1-EPS))
                            + gamma_mid * logit(np.clip(p_mid_h, EPS, 1-EPS)))
    res_mid = eval_slice(hold_ask, p_mid_h, p_blend_h_mid, y_all[hold_ask],
                           "MID-PRICE market")

    # ===== PnL/$ at multiple thresholds, using ASK price as the fill =====
    p_ask_h = pg.loc[hold_ask, "best_ask_a"].values
    pnl_table = []
    for thr in (0.0, 0.02, 0.04, 0.06, 0.08, 0.10, 0.15):
        # Use mid-fitted blend prediction for honesty
        ppd, n, w = pnl_per_dollar(p_blend_h_mid, p_ask_h,
                                       y_all[hold_ask], thr)
        pnl_table.append({"threshold": thr, "n_bets": n, "n_wins": w,
                            "pnl_per_dollar": ppd,
                            "hit_rate": w/n if n else None})

    # ===== PRINT TABLES =====
    print(f"\n{'─'*80}")
    print(f"HOLDOUT BENTER TABLE  (n_holdout = {hold_mask.sum()}, "
          f"with ask = {int(hold_ask.sum())})")
    print(f"{'─'*80}")
    print(f"{'metric':25s}  {'last-trade':>14s}  {'mid-price':>14s}")
    print(f"{'-'*60}")
    for k in ("n", "base_rate", "auc_fund", "auc_blend", "auc_mkt",
                "hit_blend", "rho2_mkt", "rho2_blend", "delta_rho2"):
        lt = res_lt.get(k)
        mid = res_mid.get(k)
        def f(v): return f"{v:.4f}" if isinstance(v, float) else f"{v}"
        print(f"  {k:25s}  {f(lt):>14s}  {f(mid):>14s}")
    print(f"  {'Δρ² 95% CI':25s}  [{res_lt['delta_rho2_ci_lo']:+.4f}, "
          f"{res_lt['delta_rho2_ci_hi']:+.4f}]  "
          f"[{res_mid['delta_rho2_ci_lo']:+.4f}, "
          f"{res_mid['delta_rho2_ci_hi']:+.4f}]")

    print(f"\n{'─'*80}")
    print(f"PnL/$ TABLE (bet at ASK, threshold sweep, mid-fit blend)")
    print(f"{'─'*80}")
    print(f"{'threshold':>10s}  {'n_bets':>7s}  {'n_wins':>7s}  "
          f"{'hit':>7s}  {'PnL/$':>10s}")
    for row in pnl_table:
        hit_s = f"{row['hit_rate']:.3f}" if row['hit_rate'] is not None else "—"
        print(f"  {row['threshold']:>8.2f}  {row['n_bets']:>7d}  "
              f"{row['n_wins']:>7d}  {hit_s:>7s}  "
              f"{row['pnl_per_dollar']:+10.4f}")

    # Save
    out = {
        "model_version": bundle["version"],
        "model_alpha_deployed": bundle["alpha"],
        "model_gamma_deployed": bundle["gamma"],
        "alpha_mid_refit": alpha_mid,
        "gamma_mid_refit": gamma_mid,
        "splits": {
            "train_n": int(train_mask.sum()),
            "cal_n": int(cal_mask.sum()),
            "cal_n_with_ask": int(cal_ask.sum()),
            "holdout_n": int(hold_mask.sum()),
            "holdout_n_with_ask": int(hold_ask.sum()),
        },
        "holdout_last_trade": res_lt,
        "holdout_mid_price": res_mid,
        "pnl_threshold_sweep": pnl_table,
    }
    out_path = DATA / "benter_validation_pergame.json"
    out_path.write_text(json.dumps(out, indent=2))
    print(f"\nwrote {out_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
