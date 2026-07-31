#!/usr/bin/env python3
"""Diagnostic A — calibration + joint regression on walk-forward predictions.

Two structural diagnostics that should run BEFORE adding more features
or segmenting (per the external review):

  1. Reliability table: predicted-bin → actual-rate, separately for
     market p_pm and blend p_blend. Tells us whether the blend is
     adding information OR just being mis-calibrated.

  2. Joint logistic regression: y ~ β_mk·logit(p_mk) + β_bl·logit(p_bl).
     If β_bl is statistically meaningful (z > 1.96) the model is adding
     orthogonal info even if Δρ² point-estimate is near zero. If β_bl ≈ 0,
     the model has no signal beyond market and segmentation won't help.

Uses the same walk-forward TabPFN ensemble pipeline as walk_forward_eval.py
to ensure fair comparison.

Run:
    python3 mlb/scripts/diagnostic_calibration.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import expit, logit
from scipy.stats import norm
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss
from tabpfn import TabPFNClassifier

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data" / "historical"
sys.path.insert(0, str(ROOT / "scripts"))
import benter_seasonal_eval as ev  # noqa: E402

CAP = 0.90
SEEDS = (42, 7, 99)
SUBSAMPLE = 1500
MIN_CAL_GAMES = 600


def reliability_table(p, y, n_bins=10, label="model"):
    """Predicted-bin → actual-rate diagnostic (Hosmer-Lemeshow style).
    Returns df with bin, n, mean_predicted, actual_rate, residual."""
    bins = np.linspace(0, 1, n_bins + 1)
    df = pd.DataFrame({"p": p, "y": y})
    df["bin"] = pd.cut(df["p"], bins, include_lowest=True)
    g = df.groupby("bin", observed=True).agg(
        n=("y", "size"),
        mean_p=("p", "mean"),
        actual_rate=("y", "mean"),
    ).reset_index()
    g["residual"] = g["actual_rate"] - g["mean_p"]
    # Z-score for residual under binomial
    g["z"] = g["residual"] * np.sqrt(g["n"]) / np.sqrt(
        g["mean_p"] * (1 - g["mean_p"]).clip(1e-9))
    return g


def main() -> int:
    print("preparing dataframe + walk-forward predictions ...", file=sys.stderr)
    g = ev._prep_dataframe()
    train = g[g.season.isin(range(2019, 2025))].dropna(
        subset=["prev_pythag_winpct", "opp_prev_pythag_winpct"]).copy()
    pm = g[(g.season.isin([2025, 2026])) & g.pm_p.notna()].copy()
    pm = pm.sort_values(["game_date", "gamePk"]).reset_index(drop=True)

    feats = ev.get_features()
    X_tr_full = train[feats].fillna(0).values
    y_tr_full = train["y"].values

    # Train + ensemble predict
    p_pm_per_seed = []
    for s in SEEDS:
        rng = np.random.default_rng(s)
        idx = rng.choice(len(train), SUBSAMPLE, replace=False)
        m = TabPFNClassifier(device="cpu", ignore_pretraining_limits=True)
        m.fit(X_tr_full[idx], y_tr_full[idx])
        p_pm_per_seed.append(m.predict_proba(pm[feats].fillna(0).values)[:, 1])
    p_pm_raw = np.mean(p_pm_per_seed, axis=0)
    pm["p_raw"] = p_pm_raw
    pm["ym"] = pm.game_date.dt.to_period("M").astype(str)
    pm["y"] = pm["y"].astype(int)
    p_mk = np.clip(pm["pm_p"].values, 1e-3, 1 - 1e-3)

    months = sorted(pm.ym.unique())
    cum_blend = np.full(len(pm), np.nan)
    cum_solo_cal = np.full(len(pm), np.nan)
    for i, mo in enumerate(months):
        cal_mask = pm.ym.isin(months[:i])
        te_mask = pm.ym == mo
        n_cal, n_te = int(cal_mask.sum()), int(te_mask.sum())
        if n_cal < MIN_CAL_GAMES or n_te < 30:
            continue
        cal_idx = np.where(cal_mask)[0]
        te_idx = np.where(te_mask)[0]
        p_cal_raw = pm["p_raw"].values[cal_idx]
        y_cal = pm["y"].values[cal_idx]
        p_mk_cal = p_mk[cal_idx]
        iso = IsotonicRegression(out_of_bounds="clip").fit(p_cal_raw, y_cal)
        p_cal_cal = np.clip(iso.predict(p_cal_raw), 1 - CAP, CAP)
        a, gm, *_ = ev.fit_alpha_gamma(p_cal_cal, p_mk_cal, y_cal,
                                       n_bootstrap=50)
        p_te_cal = np.clip(iso.predict(pm["p_raw"].values[te_idx]),
                           1 - CAP, CAP)
        p_blend = np.clip(expit(a * logit(p_te_cal) + gm * logit(p_mk[te_idx])),
                          1e-3, 1 - 1e-3)
        cum_blend[te_idx] = p_blend
        cum_solo_cal[te_idx] = p_te_cal

    keep = ~np.isnan(cum_blend)
    p_blend = cum_blend[keep]
    p_solo = cum_solo_cal[keep]
    p_mkt = p_mk[keep]
    y = pm["y"].values[keep]
    print(f"  walk-forward test n: {len(y)}", file=sys.stderr)

    # ---------------- Diagnostic 1: reliability tables ----------------
    print(f"\n{'='*70}\nDIAGNOSTIC 1 — RELIABILITY TABLES (10 bins)\n{'='*70}")
    print("(actual_rate vs mean_predicted — perfectly calibrated has residual ≈ 0)")
    for label, p in [("MARKET p_pm", p_mkt), ("BLEND p_blend", p_blend),
                     ("SOLO p_te_cal (model only)", p_solo)]:
        rt = reliability_table(p, y, n_bins=10, label=label)
        print(f"\n{label}  (overall log-loss = {log_loss(y, np.clip(p,1e-3,1-1e-3)):.4f}):")
        print(f"  {'bin':<14}  {'n':>5}  {'mean_p':>8}  {'actual':>8}  "
              f"{'residual':>9}  {'z':>6}")
        for _, r in rt.iterrows():
            print(f"  {str(r['bin']):<14}  {int(r['n']):>5}  "
                  f"{r['mean_p']:>8.4f}  {r['actual_rate']:>8.4f}  "
                  f"{r['residual']:>+9.4f}  {r['z']:>+6.2f}")

    # ---------------- Diagnostic 2: joint logistic regression ----------------
    print(f"\n{'='*70}\nDIAGNOSTIC 2 — JOINT LOGISTIC REGRESSION (Benter alpha-gamma)\n{'='*70}")
    print("y ~ α · logit(p_solo) + γ · logit(p_mk)  (no intercept; standard Benter form)")
    print("Bootstrap 95% CI on coefficients (1000 iters); 'sig' = CI excludes 0.")

    def fit_a_g(p_solo, p_mk, y):
        from scipy.optimize import minimize
        x_solo = logit(p_solo); x_mk = logit(p_mk)
        def nll(params):
            a, g = params
            z = a*x_solo + g*x_mk
            p = expit(z); p = np.clip(p, 1e-9, 1-1e-9)
            return float(-np.mean(y*np.log(p) + (1-y)*np.log(1-p)))
        res = minimize(nll, [1.0, 1.0], method="Nelder-Mead")
        return float(res.x[0]), float(res.x[1])

    a, g = fit_a_g(p_solo, p_mkt, y)
    rng = np.random.default_rng(42)
    boots_a = []; boots_g = []
    for _ in range(1000):
        idx = rng.integers(0, len(y), len(y))
        ab, gb = fit_a_g(p_solo[idx], p_mkt[idx], y[idx])
        boots_a.append(ab); boots_g.append(gb)
    a_lo, a_hi = np.percentile(boots_a, [2.5, 97.5])
    g_lo, g_hi = np.percentile(boots_g, [2.5, 97.5])
    a_sig = "*" if (a_lo > 0 or a_hi < 0) else " "
    g_sig = "*" if (g_lo > 0 or g_hi < 0) else " "

    print(f"\n  α (model weight)  = {a:+.4f}  [95% CI {a_lo:+.4f}, {a_hi:+.4f}]  {a_sig}")
    print(f"  γ (market weight) = {g:+.4f}  [95% CI {g_lo:+.4f}, {g_hi:+.4f}]  {g_sig}")
    print()
    print("Interpretation:")
    print("  - α CI excludes 0 → model adds info beyond market")
    print("  - α CI straddles 0 → no signal beyond market; no segmentation will save us")
    print("  - γ near 1.0 → market weight as if pure market; γ near 0 → leak/strange fit")

    # Compare baselines (log-likelihood)
    print(f"\nLog-likelihood comparison (lower = better fit):")
    for label, p in [("market only ", p_mkt),
                     ("solo only   ", p_solo),
                     ("blend (α,γ) ", expit(a*logit(p_solo) + g*logit(p_mkt)))]:
        ll = log_loss(y, np.clip(p, 1e-9, 1-1e-9))
        print(f"  {label} log-loss = {ll:.4f}")

    # ---------------- Diagnostic 3: blend vs market log-loss by bin ----------------
    print(f"\n{'='*70}\nDIAGNOSTIC 3 — WHERE DOES BLEND BEAT/LOSE TO MARKET?\n{'='*70}")
    print("(per market-prob bin)")
    bins = np.linspace(0, 1, 11)
    df = pd.DataFrame({"p_mkt": p_mkt, "p_blend": p_blend, "y": y})
    df["bin"] = pd.cut(df["p_mkt"], bins, include_lowest=True)
    g = df.groupby("bin", observed=True)
    print(f"  {'bin':<14}  {'n':>5}  {'mk_ll':>7}  {'bl_ll':>7}  {'diff':>8}")
    for name, sub in g:
        if len(sub) < 5:
            continue
        ll_mk = log_loss(sub["y"], np.clip(sub["p_mkt"], 1e-3, 1-1e-3))
        ll_bl = log_loss(sub["y"], np.clip(sub["p_blend"], 1e-3, 1-1e-3))
        diff = ll_bl - ll_mk
        marker = "  ← model better" if diff < 0 else ""
        print(f"  {str(name):<14}  {len(sub):>5}  {ll_mk:>7.4f}  {ll_bl:>7.4f}  "
              f"{diff:>+8.4f}{marker}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
