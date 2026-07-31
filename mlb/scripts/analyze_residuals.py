#!/usr/bin/env python3
"""OOS residual analysis: find features predictive of our errors.

For each PM-covered row (post init_cal), compute:
  resid_blend = y - p_blend  (signed)
  resid_mkt   = y - p_pm     (market's residual)
  miss_gap    = |resid_blend| - |resid_mkt|
                positive  → blend misses MORE than market on this game
                negative  → blend misses LESS than market

Then for every feature available in the prepped dataframe:
  - Correlation with resid_blend (signed bias)
  - Correlation with |resid_blend| (predictive of error magnitude)
  - Correlation with miss_gap (where blend underperforms market)
  - Quartile breakdown: mean resid in each quartile

The features with strong miss_gap correlation are the candidates that
could close the model-vs-market gap.

Usage:
    python3 mlb/scripts/analyze_residuals.py
    python3 mlb/scripts/analyze_residuals.py --top 30
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit, logit
from sklearn.isotonic import IsotonicRegression

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
import benter_seasonal_eval as ev  # noqa: E402

EPS, CAP, INIT_CAL = 1e-9, 0.90, 1000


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


def build_residual_panel() -> pd.DataFrame:
    """Run online walk-forward and return rows with features + predictions
    + residuals for every PM-covered row after init_cal."""
    g = ev._prep_dataframe()
    feats = ev.get_features()
    train = g[g.season.isin(range(2019, 2025))].dropna(
        subset=["prev_pythag_winpct","opp_prev_pythag_winpct"]).copy()
    print(f"  training CatBoost on {len(train)} rows ...", file=sys.stderr)
    model = ev.fit_catboost(train[feats].fillna(0).values, train.y.values)

    pm = g[g.pm_p.notna()].copy().sort_values(
        ["game_date","gamePk"]).reset_index(drop=True)
    print(f"  PM-covered rows: {len(pm)}  init_cal: {INIT_CAL}", file=sys.stderr)
    p_fund = model.predict_proba(pm[feats].fillna(0).values)[:, 1]
    pm["p_fund"] = p_fund

    p_cal_arr = np.full(len(pm), np.nan)
    p_blend_arr = np.full(len(pm), np.nan)
    alpha_arr = np.full(len(pm), np.nan)
    gamma_arr = np.full(len(pm), np.nan)

    for i in range(INIT_CAL, len(pm)):
        cal = pm.iloc[:i]
        iso = IsotonicRegression(out_of_bounds="clip").fit(
            cal.p_fund.to_numpy(), cal.y.to_numpy())
        p_cal_cal = np.clip(iso.predict(cal.p_fund.to_numpy()), 1-CAP, CAP)
        a, gm = fit_ag(p_cal_cal,
                          np.clip(cal.pm_p.to_numpy(), EPS, 1-EPS),
                          cal.y.to_numpy())
        target = pm.iloc[i]
        p_cal_t = float(np.clip(iso.predict([target.p_fund])[0], 1-CAP, CAP))
        p_pm_t = float(np.clip(target.pm_p, EPS, 1-EPS))
        p_blend = float(expit(a*logit(p_cal_t) + gm*logit(p_pm_t)))
        p_cal_arr[i] = p_cal_t
        p_blend_arr[i] = p_blend
        alpha_arr[i] = a
        gamma_arr[i] = gm

    pm["p_cal"] = p_cal_arr
    pm["p_blend"] = p_blend_arr
    pm["alpha"] = alpha_arr
    pm["gamma"] = gamma_arr
    pm = pm.dropna(subset=["p_blend"]).copy()
    pm["resid_blend"] = pm["y"] - pm["p_blend"]
    pm["resid_mkt"] = pm["y"] - pm["pm_p"]
    pm["abs_resid_blend"] = pm["resid_blend"].abs()
    pm["abs_resid_mkt"] = pm["resid_mkt"].abs()
    # miss_gap > 0  → blend misses MORE than market on this game (bad)
    pm["miss_gap"] = pm["abs_resid_blend"] - pm["abs_resid_mkt"]
    return pm


def analyze_features(panel: pd.DataFrame, top_n: int = 25):
    feats = ev.get_features()
    # Also include common derived/non-feature columns for exploration
    extra_cols = ["park_factor_runs_1y", "kf_strength_diff", "kf_strength_opp",
                    "opp_rolling_run_diff", "rolling_run_diff", "prev_pythag_diff",
                    "team_pace_vs_500_ytd", "opp_team_pace_vs_500_ytd",
                    "team_pythag_residual_ytd", "opp_team_pythag_residual_ytd"]
    candidate_cols = list(set(feats + extra_cols)
                            & set(panel.columns))
    candidate_cols = [c for c in candidate_cols
                        if pd.api.types.is_numeric_dtype(panel[c])
                        and panel[c].std() > 0]

    print(f"\n=== Residual panel: n={len(panel)} OOS predictions ===")
    print(f"  date range: {panel.game_date.min().date()} → "
            f"{panel.game_date.max().date()}")
    print(f"  E[y] = {panel.y.mean():.4f}  E[p_blend] = {panel.p_blend.mean():.4f}  "
            f"E[p_pm] = {panel.pm_p.mean():.4f}")
    print(f"  E[resid_blend] = {panel.resid_blend.mean():+.4f}  "
            f"(positive = model under-predicts home win)")
    print(f"  RMS(resid_blend) = {np.sqrt((panel.resid_blend**2).mean()):.4f}  "
            f"vs market RMS = {np.sqrt((panel.resid_mkt**2).mean()):.4f}")
    print(f"  miss_gap mean = {panel.miss_gap.mean():+.4f}  "
            f"(positive = blend loses to market on avg)")

    # ============================================================
    # Section 1: Signed residual correlations (model bias)
    # ============================================================
    rows_signed = []
    for c in candidate_cols:
        corr = panel[c].corr(panel["resid_blend"])
        rows_signed.append((c, corr, panel[c].std()))
    rows_signed.sort(key=lambda r: abs(r[1]), reverse=True)
    print(f"\n=== Top {top_n} features by |corr(feature, resid_blend)|  "
            f"(signed bias) ===")
    print(f"  {'feature':<40} {'corr':>8} {'feature_std':>10}")
    print("  " + "-"*65)
    for c, corr, std in rows_signed[:top_n]:
        print(f"  {c:<40} {corr:>+8.4f} {std:>10.4f}")

    # ============================================================
    # Section 2: |residual| correlations (error magnitude)
    # ============================================================
    rows_mag = []
    for c in candidate_cols:
        corr = panel[c].corr(panel["abs_resid_blend"])
        rows_mag.append((c, corr))
    rows_mag.sort(key=lambda r: abs(r[1]), reverse=True)
    print(f"\n=== Top {top_n} features by |corr(feature, |resid_blend|)|  "
            f"(predicts error magnitude) ===")
    print(f"  {'feature':<40} {'corr':>8}")
    print("  " + "-"*55)
    for c, corr in rows_mag[:top_n]:
        print(f"  {c:<40} {corr:>+8.4f}")

    # ============================================================
    # Section 3: miss_gap correlations (where blend loses to market)
    # ============================================================
    rows_gap = []
    for c in candidate_cols:
        corr = panel[c].corr(panel["miss_gap"])
        rows_gap.append((c, corr))
    rows_gap.sort(key=lambda r: abs(r[1]), reverse=True)
    print(f"\n=== Top {top_n} features by |corr(feature, miss_gap)|  "
            f"(blend loses to market on these dims) ===")
    print(f"  {'feature':<40} {'corr':>8}")
    print("  " + "-"*55)
    for c, corr in rows_gap[:top_n]:
        print(f"  {c:<40} {corr:>+8.4f}")

    # ============================================================
    # Section 4: Top-feature quartile breakdowns (signed residual)
    # ============================================================
    print(f"\n=== Quartile residual breakdowns (top 6 by miss_gap |corr|) ===")
    top_for_buckets = [c for c, _ in rows_gap[:6]]
    for c in top_for_buckets:
        try:
            buckets = pd.qcut(panel[c], 4, labels=["Q1 (low)", "Q2", "Q3", "Q4 (hi)"],
                                duplicates="drop")
        except Exception:
            continue
        g = panel.groupby(buckets, observed=True).agg(
            n=("y", "size"),
            E_y=("y", "mean"),
            E_blend=("p_blend", "mean"),
            E_pm=("pm_p", "mean"),
            resid_blend=("resid_blend", "mean"),
            miss_gap=("miss_gap", "mean"),
        ).reset_index()
        print(f"\n  feature: {c}")
        print(f"    {'bucket':<10} {'n':>5} {'E[y]':>6} {'E_blend':>8} {'E_pm':>6} "
                f"{'resid':>8} {'miss_gap':>9}")
        for _, r in g.iterrows():
            print(f"    {str(r.iloc[0]):<10} {int(r['n']):>5} {r['E_y']:>6.3f} "
                    f"{r['E_blend']:>8.3f} {r['E_pm']:>6.3f} "
                    f"{r['resid_blend']:>+8.4f} {r['miss_gap']:>+9.4f}")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--top", type=int, default=20)
    args = ap.parse_args()
    panel = build_residual_panel()
    panel.to_csv(ROOT / "data" / "residual_panel.csv", index=False)
    print(f"\n  saved residual panel ({len(panel)} rows) to data/residual_panel.csv",
            file=sys.stderr)
    analyze_features(panel, top_n=args.top)
    return 0


if __name__ == "__main__":
    sys.exit(main())
