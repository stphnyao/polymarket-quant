#!/usr/bin/env python3
"""A/B: does the new surf_pref_t_diff feature improve OOS Δρ²/PnL?

Quick walk-forward evaluation on the existing PM panel. Compares:
  BASELINE  — current FEATURES list
  + DP6A    — FEATURES + [surf_pref_t_diff, surf_pref_t_p1, surf_pref_t_p2,
                            n_p1_history, n_p2_history]
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit, logit
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.isotonic import IsotonicRegression
from sklearn.metrics import log_loss

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data" / "historical"
sys.path.insert(0, str(ROOT / "scripts"))
from benter_seasonal_eval import assemble_features, _impute_and_drop, FEATURES, EPS  # noqa: E402

DP6A_COLS = ["surf_pref_t_diff", "surf_pref_t_p1", "surf_pref_t_p2",
                "n_p1_history", "n_p2_history"]

INIT_CAL = 200  # tennis cal panels are smaller than MLB


def fit_ag(p_fund, p_mk, y):
    lf = logit(np.clip(p_fund, EPS, 1-EPS))
    lm = logit(np.clip(p_mk, EPS, 1-EPS))
    def nll(params):
        a, g = params
        p = np.clip(expit(a*lf + g*lm), EPS, 1-EPS)
        return float(-np.mean(y*np.log(p) + (1-y)*np.log(1-p)))
    res = minimize(nll, [0.0, 1.0], method='Nelder-Mead',
                    options={"maxiter": 150, "xatol": 1e-3})
    return float(res.x[0]), float(res.x[1])


def run_panel(df: pd.DataFrame, feats: list[str], label: str) -> dict:
    df = df.copy()
    # Use the project's standard impute+drop (matches what production uses)
    df = _impute_and_drop(df, FEATURES + ["p_pm_p1"])
    # NaN-fill DP6A columns with 0.0 (the "no evidence" neutral value).
    # Without this, rows with thin player history get dropped, which would
    # confound the A/B by changing the sample.
    for c in [c for c in feats if c not in FEATURES]:
        if c in df.columns:
            df[c] = df[c].fillna(0.0)
    df = df.dropna(subset=["won_by_p1"]).copy()
    pre_pm = df[df["p_pm_p1"].isna()].copy()
    pm = df[df["p_pm_p1"].notna()].sort_values("match_date").reset_index(drop=True)
    if len(pm) < INIT_CAL + 50:
        return {"error": f"insufficient PM rows: {len(pm)}"}
    # Use pre-PM matches as training. If pre_pm too small, fall back to
    # first 70% of PM data as training.
    if len(pre_pm) >= 1000:
        train = pre_pm
    else:
        cut = int(len(pm) * 0.30)
        train = pm.iloc[:cut].copy()
        pm = pm.iloc[cut:].reset_index(drop=True)

    et = ExtraTreesClassifier(n_estimators=300, max_depth=8, n_jobs=-1,
                                  random_state=42)
    et.fit(train[feats].fillna(0).to_numpy(),
              train["won_by_p1"].astype(int).to_numpy())
    p_fund = et.predict_proba(pm[feats].fillna(0).to_numpy())[:, 1]
    pm["p_fund"] = p_fund

    p_blend_arr = np.full(len(pm), np.nan)
    for i in range(INIT_CAL, len(pm)):
        cal = pm.iloc[:i]
        iso = IsotonicRegression(out_of_bounds="clip").fit(
            cal.p_fund.to_numpy(),
            cal["won_by_p1"].astype(int).to_numpy())
        p_cal_cal = np.clip(iso.predict(cal.p_fund.to_numpy()), 0.01, 0.99)
        a, gm = fit_ag(p_cal_cal,
                          np.clip(cal.p_pm_p1.to_numpy(), EPS, 1-EPS),
                          cal["won_by_p1"].astype(int).to_numpy())
        p_cal_t = float(np.clip(iso.predict([pm.p_fund.iloc[i]])[0], 0.01, 0.99))
        p_pm_t = float(np.clip(pm.p_pm_p1.iloc[i], EPS, 1-EPS))
        p_blend_arr[i] = float(expit(a*logit(p_cal_t) + gm*logit(p_pm_t)))
    pm["p_blend"] = p_blend_arr
    panel = pm.dropna(subset=["p_blend"]).copy()

    y = panel["won_by_p1"].astype(int).values
    p_pm = np.clip(panel.p_pm_p1.values, EPS, 1-EPS)
    p_bl = np.clip(panel.p_blend.values, EPS, 1-EPS)
    base = y.mean()
    ll_null = log_loss(y, np.full(len(y), base))
    drho = (1 - log_loss(y, p_bl) / ll_null) - (1 - log_loss(y, p_pm) / ll_null)
    # Bootstrap CI
    rng = np.random.default_rng(42)
    drhos = []
    for _ in range(500):
        idx = rng.integers(0, len(y), len(y))
        bs = y[idx].mean()
        if not 0 < bs < 1: continue
        lln = log_loss(y[idx], np.full(len(y[idx]), bs))
        drhos.append((1 - log_loss(y[idx], p_bl[idx]) / lln) -
                       (1 - log_loss(y[idx], p_pm[idx]) / lln))
    ci = (float(np.percentile(drhos, 2.5)), float(np.percentile(drhos, 97.5)))
    print(f"\n[{label}]  n_panel={len(panel)}  "
            f"Δρ²={drho:+.4f}  CI=[{ci[0]:+.4f}, {ci[1]:+.4f}]")
    return {"label": label, "n": len(panel), "drho": drho, "ci": ci}


def main() -> int:
    print("loading surface_pref_tstat.parquet ...", file=sys.stderr)
    sp = pd.read_parquet(DATA / "surface_pref_tstat.parquet")

    for tour in ("atp", "wta"):
        print(f"\n========== TOUR: {tour.upper()} ==========")
        df = assemble_features(tour)
        df = df.merge(sp, on="match_id", how="left")
        run_panel(df, FEATURES, label=f"{tour} BASELINE")
        run_panel(df, FEATURES + DP6A_COLS, label=f"{tour} + DP6A")
    return 0


if __name__ == "__main__":
    sys.exit(main())
