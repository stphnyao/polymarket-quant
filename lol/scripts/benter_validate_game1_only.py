#!/usr/bin/env python3
"""Benter validation — GAME 1 ONLY.

Score state is always 0-0 going into Game 1, so the score-state features
(games_won_a_before, games_won_b_before, score_state_diff, is_elimination)
are definitionally constant. This audit answers: "Without the structural
Game-2 PM market staleness, does the per-game model still have edge?"

If +0.64 PnL/$ from the all-maps validation holds at all on Game 1, it's
real model skill. If it collapses to ~0, the entire edge comes from the
PM per-map market not updating after Game 1 ends.

Output: console table + JSON to data/historical/benter_validation_game1.json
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
    print("BENTER VALIDATION — GAME 1 ONLY  (score-state irrelevant)")
    print("=" * 80)

    with open(DATA / "per_game_artifact.pkl", "rb") as f:
        bundle = pickle.load(f)
    clf = bundle["model"]
    cols = bundle["feature_cols"]
    print(f"\nModel: {bundle['version']}  features={len(cols)}")
    print(f"Deployed α/γ (fit on ALL maps): "
          f"α={bundle['alpha']:+.4f}  γ={bundle['gamma']:+.4f}")

    pg = pd.read_parquet(DATA / "per_game_dataset.parquet")
    pg["date"] = pd.to_datetime(pg["date"])
    pm_ask = pd.read_parquet(DATA / "per_map_dataset_ask.parquet")

    pm_keep = pm_ask[["gameid", "p_a_pm", "best_ask_a", "mid_a"]].copy()
    pg = pg.merge(pm_keep, on="gameid", how="left")
    pm_mask = pg["p_a_pm"].notna().values
    ask_mask = pg["best_ask_a"].notna().values
    g1_mask_all = (pg["game_idx_in_series"] == 1).values

    cutoff = pd.Timestamp(TRAIN_CUTOFF)
    cal_end_ts = pd.Timestamp(CAL_END)

    X_all = pg[cols].fillna(0.0).astype(float).values
    y_all = pg["team_a_won_game"].astype(int).values
    p_fund_all = clf.predict_proba(X_all)[:, 1]

    # FILTER: Game-1 only PM-matched rows
    cal_mask = pm_mask & ask_mask & g1_mask_all & (pg["date"] < cal_end_ts).values
    hold_mask = pm_mask & ask_mask & g1_mask_all & (pg["date"] >= cal_end_ts).values

    n_cal = int(cal_mask.sum())
    n_hold = int(hold_mask.sum())
    print(f"\nSlice sizes (Game 1 only, with ask data):")
    print(f"  cal:     n={n_cal}")
    print(f"  holdout: n={n_hold}")
    if n_cal < 10 or n_hold < 10:
        print("⚠ Sample too small for meaningful Game-1-only validation")
        return 1

    # Fit iso + α/γ on Game-1 cal slice
    p_fund_cal = p_fund_all[cal_mask]
    y_cal = y_all[cal_mask]
    iso = IsotonicRegression(out_of_bounds="clip").fit(p_fund_cal, y_cal)
    p_iso_cal = np.clip(iso.predict(p_fund_cal), 1 - ISO_CAP, ISO_CAP)

    # Two fits: vs last-trade and vs mid
    p_lt_cal = pg.loc[cal_mask, "p_a_pm"].values
    p_mid_cal = pg.loc[cal_mask, "mid_a"].values
    alpha_lt, gamma_lt = fit_ag(p_iso_cal, p_lt_cal, y_cal)
    alpha_mid, gamma_mid = fit_ag(p_iso_cal, p_mid_cal, y_cal)
    print(f"\n{'─'*80}")
    print(f"α/γ FITS — Game-1-only cal (n={n_cal})")
    print(f"{'─'*80}")
    print(f"  Last-trade snapshot: α={alpha_lt:+.4f}  γ={gamma_lt:+.4f}")
    print(f"  Mid-price (ask/bid): α={alpha_mid:+.4f}  γ={gamma_mid:+.4f}")
    leak = []
    if gamma_lt < 0: leak.append("last-trade γ<0")
    if gamma_mid < 0: leak.append("mid γ<0")
    if leak:
        print(f"  ⚠ Benter leak alarm: {leak}")
    else:
        print(f"  ✓ γ > 0 on both — Benter leak check passes")

    # Holdout eval
    def eval_slice(p_mkt, p_blend, y, label):
        out = {"label": label}
        p_mkt_c = np.clip(p_mkt, EPS, 1 - EPS)
        p_bl_c = np.clip(p_blend, EPS, 1 - EPS)
        out["n"] = int(len(y))
        out["base_rate"] = float(y.mean())
        out["auc_fund"] = float(roc_auc_score(y, p_fund_all[hold_mask]))
        out["auc_blend"] = float(roc_auc_score(y, p_bl_c))
        out["auc_mkt"] = float(roc_auc_score(y, p_mkt_c))
        out["hit_blend"] = float(np.mean((p_bl_c >= 0.5).astype(int) == y))
        out["ll_blend"] = float(-np.mean(y * np.log(p_bl_c) + (1-y) * np.log(1-p_bl_c)))
        out["ll_mkt"] = float(-np.mean(y * np.log(p_mkt_c) + (1-y) * np.log(1-p_mkt_c)))
        out["rho2_blend"] = rho2(p_bl_c, y)
        out["rho2_mkt"] = rho2(p_mkt_c, y)
        out["delta_rho2"] = out["rho2_blend"] - out["rho2_mkt"]
        lo, hi = bootstrap_drho2(p_bl_c, p_mkt_c, y, n=N_BOOTSTRAP)
        out["delta_rho2_ci_lo"] = lo
        out["delta_rho2_ci_hi"] = hi
        return out

    p_iso_h = np.clip(iso.predict(p_fund_all[hold_mask]), 1 - ISO_CAP, ISO_CAP)
    p_lt_h = pg.loc[hold_mask, "p_a_pm"].values
    p_mid_h = pg.loc[hold_mask, "mid_a"].values
    p_ask_h = pg.loc[hold_mask, "best_ask_a"].values
    y_h = y_all[hold_mask]

    p_blend_lt = expit(alpha_lt * logit(np.clip(p_iso_h, EPS, 1-EPS))
                         + gamma_lt * logit(np.clip(p_lt_h, EPS, 1-EPS)))
    p_blend_mid = expit(alpha_mid * logit(np.clip(p_iso_h, EPS, 1-EPS))
                          + gamma_mid * logit(np.clip(p_mid_h, EPS, 1-EPS)))
    res_lt = eval_slice(p_lt_h, p_blend_lt, y_h, "LAST-TRADE")
    res_mid = eval_slice(p_mid_h, p_blend_mid, y_h, "MID-PRICE")

    print(f"\n{'─'*80}")
    print(f"HOLDOUT BENTER TABLE — Game 1 only (n={n_hold})")
    print(f"{'─'*80}")
    print(f"{'metric':25s}  {'last-trade':>14s}  {'mid-price':>14s}")
    print(f"{'-'*60}")
    for k in ("n", "base_rate", "auc_fund", "auc_blend", "auc_mkt",
                "hit_blend", "rho2_mkt", "rho2_blend", "delta_rho2"):
        lt = res_lt.get(k); mid = res_mid.get(k)
        def f(v): return f"{v:.4f}" if isinstance(v, float) else f"{v}"
        print(f"  {k:25s}  {f(lt):>14s}  {f(mid):>14s}")
    print(f"  {'Δρ² 95% CI':25s}  [{res_lt['delta_rho2_ci_lo']:+.4f}, "
          f"{res_lt['delta_rho2_ci_hi']:+.4f}]  "
          f"[{res_mid['delta_rho2_ci_lo']:+.4f}, "
          f"{res_mid['delta_rho2_ci_hi']:+.4f}]")

    pnl_table = []
    for thr in (0.0, 0.02, 0.04, 0.06, 0.08, 0.10, 0.15):
        ppd, n, w = pnl_per_dollar(p_blend_mid, p_ask_h, y_h, thr)
        pnl_table.append({"threshold": thr, "n_bets": n, "n_wins": w,
                            "pnl_per_dollar": ppd,
                            "hit_rate": w/n if n else None})
    print(f"\n{'─'*80}")
    print(f"PnL/$ TABLE (Game 1, bet at ASK, threshold sweep)")
    print(f"{'─'*80}")
    print(f"{'threshold':>10s}  {'n_bets':>7s}  {'n_wins':>7s}  "
          f"{'hit':>7s}  {'PnL/$':>10s}")
    for row in pnl_table:
        hit_s = f"{row['hit_rate']:.3f}" if row['hit_rate'] is not None else "—"
        print(f"  {row['threshold']:>8.2f}  {row['n_bets']:>7d}  "
              f"{row['n_wins']:>7d}  {hit_s:>7s}  "
              f"{row['pnl_per_dollar']:+10.4f}")

    out = {
        "model_version": bundle["version"],
        "alpha_lt_g1": alpha_lt, "gamma_lt_g1": gamma_lt,
        "alpha_mid_g1": alpha_mid, "gamma_mid_g1": gamma_mid,
        "n_cal": n_cal, "n_holdout": n_hold,
        "holdout_last_trade": res_lt,
        "holdout_mid_price": res_mid,
        "pnl_threshold_sweep": pnl_table,
        "comment": ("Game-1-only audit. Score-state features are constant "
                    "(0-0 going into game 1), so any edge here is independent "
                    "of the PM-doesn't-update-between-games inefficiency."),
    }
    out_path = DATA / "benter_validation_game1.json"
    out_path.write_text(json.dumps(out, indent=2))
    print(f"\nwrote {out_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
