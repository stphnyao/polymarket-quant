#!/usr/bin/env python3
"""Pre-registered hypothesis tests for MLB strategy.

The aggregate Δρ² ≈ 0 result hides whether structural sub-segments have
exploitable edge. Per the external review: "Hypothesis first, segment
second. Don't slice and pray."

Three pre-registered hypotheses (run once with Bonferroni correction):

  H1. UNCERTAIN-MARKET BIAS — Market over-prices clear favorites and
      under-prices coin-flips. Stratify test by |p_mk - 0.5|; expect
      higher Δρ² and significant α in the mid bin (uncertain market).

  H2. MODEL-MARKET DISAGREEMENT — Edge concentrates where model and
      market disagree. Stratify by |p_blend - p_mk|; expect Δρ² to grow
      with disagreement bin.

  H3. EARLY-SEASON LIFT — Market over-weights stale priors before in-
      season form develops. Stratify by months-into-season; expect
      higher Δρ² in April-May vs Aug-Sep.

Multiple comparison: 3 hypotheses → Bonferroni α=0.05/3=0.0167.
For each test we report bootstrap CI on stratum-level Δρ² and α.

Run:
    python3 mlb/scripts/strategy_hypothesis_tests.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit, logit
from sklearn.isotonic import IsotonicRegression
from sklearn.metrics import log_loss
from tabpfn import TabPFNClassifier

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data" / "historical"
sys.path.insert(0, str(ROOT / "scripts"))
import benter_seasonal_eval as ev  # noqa: E402

CAP = 0.90
SEEDS = (42, 7, 99)
SUBSAMPLE = 1500
MIN_CAL = 600


def fit_a_g(p_solo, p_mk, y):
    x_s = logit(np.clip(p_solo, 1e-6, 1 - 1e-6))
    x_m = logit(np.clip(p_mk, 1e-6, 1 - 1e-6))
    def nll(params):
        a, g = params
        z = a * x_s + g * x_m
        p = np.clip(expit(z), 1e-9, 1 - 1e-9)
        return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))
    res = minimize(nll, [1.0, 1.0], method="Nelder-Mead")
    return float(res.x[0]), float(res.x[1])


def stratum_test(p_solo, p_mk, y, label):
    """Return Δρ², α[CI], blend log-loss vs market log-loss for a stratum."""
    if len(y) < 30:
        return None
    a, g = fit_a_g(p_solo, p_mk, y)
    p_blend = np.clip(expit(a * logit(np.clip(p_solo, 1e-6, 1-1e-6)) +
                             g * logit(np.clip(p_mk, 1e-6, 1-1e-6))),
                       1e-3, 1-1e-3)
    ll_mk = log_loss(y, np.clip(p_mk, 1e-3, 1-1e-3))
    ll_bl = log_loss(y, p_blend)
    _, _, drho2, _ = ev.compute_delta_rho2(p_mk, p_blend, y)
    drho2_lo, drho2_hi = ev.bootstrap_delta_rho2(
        p_mk, p_blend, y, n_boot=300)
    # Bootstrap α as well
    rng = np.random.default_rng(42)
    boots = []
    for _ in range(300):
        idx = rng.integers(0, len(y), len(y))
        ab, _ = fit_a_g(p_solo[idx], p_mk[idx], y[idx])
        boots.append(ab)
    a_lo, a_hi = np.percentile(boots, [2.5, 97.5])
    a_sig = "*" if (a_lo > 0 or a_hi < 0) else " "
    return {
        "label": label, "n": len(y),
        "alpha": a, "gamma": g, "alpha_lo": a_lo, "alpha_hi": a_hi,
        "alpha_sig": a_sig,
        "ll_mk": ll_mk, "ll_bl": ll_bl,
        "drho2": drho2, "drho2_lo": drho2_lo, "drho2_hi": drho2_hi,
    }


def print_results(rows, hyp):
    print(f"\n{'='*80}\n{hyp}\n{'='*80}")
    print(f"  {'stratum':<22}  {'n':>5}  {'α':>9}  {'α_CI':>20}  "
          f"{'Δρ²':>9}  {'Δρ²_CI':>20}  {'sig':>3}")
    print("  " + "-" * 95)
    for r in rows:
        if r is None:
            continue
        ci_a = f"[{r['alpha_lo']:+.2f},{r['alpha_hi']:+.2f}]"
        ci_d = f"[{r['drho2_lo']:+.4f},{r['drho2_hi']:+.4f}]"
        print(f"  {r['label']:<22}  {r['n']:>5}  {r['alpha']:>+8.3f}  "
              f"{ci_a:>20}  {r['drho2']:>+8.4f}  {ci_d:>20}  "
              f"{r['alpha_sig']:>3}")


def main() -> int:
    print("preparing walk-forward predictions ...", file=sys.stderr)
    g = ev._prep_dataframe()
    train = g[g.season.isin(range(2019, 2025))].dropna(
        subset=["prev_pythag_winpct", "opp_prev_pythag_winpct"]).copy()
    pm = g[(g.season.isin([2025, 2026])) & g.pm_p.notna()].copy()
    pm = pm.sort_values(["game_date", "gamePk"]).reset_index(drop=True)

    feats = ev.get_features()
    X_tr_full = train[feats].fillna(0).values
    y_tr_full = train["y"].values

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
    cum_solo = np.full(len(pm), np.nan)
    for i, mo in enumerate(months):
        cal_mask = pm.ym.isin(months[:i])
        te_mask = pm.ym == mo
        if int(cal_mask.sum()) < MIN_CAL or int(te_mask.sum()) < 30:
            continue
        cal_idx = np.where(cal_mask)[0]
        te_idx = np.where(te_mask)[0]
        iso = IsotonicRegression(out_of_bounds="clip").fit(
            pm["p_raw"].values[cal_idx], pm["y"].values[cal_idx])
        p_cal_cal = np.clip(iso.predict(pm["p_raw"].values[cal_idx]),
                             1 - CAP, CAP)
        a, g_, *_ = ev.fit_alpha_gamma(
            p_cal_cal, p_mk[cal_idx], pm["y"].values[cal_idx],
            n_bootstrap=50)
        p_te_solo = np.clip(iso.predict(pm["p_raw"].values[te_idx]),
                             1 - CAP, CAP)
        cum_solo[te_idx] = p_te_solo
        cum_blend[te_idx] = np.clip(
            expit(a * logit(p_te_solo) + g_ * logit(p_mk[te_idx])),
            1e-3, 1 - 1e-3)

    keep = ~np.isnan(cum_blend)
    p_solo = cum_solo[keep]
    p_blend = cum_blend[keep]
    p_mkt = p_mk[keep]
    y = pm["y"].values[keep]
    months_te = pm.ym.values[keep]
    print(f"\nwalk-forward test n: {len(y)}", file=sys.stderr)

    # Aggregate baseline (already known but report for context)
    a, g_ = fit_a_g(p_solo, p_mkt, y)
    p_bl_agg = np.clip(expit(a*logit(p_solo) + g_*logit(p_mkt)), 1e-3, 1-1e-3)
    _, _, drho2_agg, _ = ev.compute_delta_rho2(p_mkt, p_bl_agg, y)
    print(f"\nAGGREGATE (n={len(y)}):  α={a:+.3f}  γ={g_:+.3f}  Δρ²={drho2_agg:+.4f}")

    # =====================================================================
    # H1. UNCERTAIN-MARKET BIAS
    # Stratify by |p_mk - 0.5|; expect higher Δρ² in mid-uncertainty bins
    # =====================================================================
    bins = [(0.00, 0.05, "very uncertain (|p-0.5|<0.05)"),
            (0.05, 0.10, "uncertain      (0.05≤|p-0.5|<0.10)"),
            (0.10, 0.15, "moderate       (0.10≤|p-0.5|<0.15)"),
            (0.15, 0.50, "lopsided       (|p-0.5|≥0.15)")]
    h1 = []
    abs_dev = np.abs(p_mkt - 0.5)
    for lo, hi, label in bins:
        mask = (abs_dev >= lo) & (abs_dev < hi)
        h1.append(stratum_test(p_solo[mask], p_mkt[mask], y[mask], label))
    print_results(h1, "H1. UNCERTAIN-MARKET BIAS — stratum by |p_market - 0.5|")

    # =====================================================================
    # H2. MODEL-MARKET DISAGREEMENT
    # Stratify by |p_blend - p_mk|; expect higher Δρ² in disagreement bins
    # =====================================================================
    bins = [(0.00, 0.02, "agree    (|Δp|<0.02)"),
            (0.02, 0.05, "small    (0.02≤|Δp|<0.05)"),
            (0.05, 0.10, "medium   (0.05≤|Δp|<0.10)"),
            (0.10, 1.00, "large    (|Δp|≥0.10)")]
    h2 = []
    diff = np.abs(p_blend - p_mkt)
    for lo, hi, label in bins:
        mask = (diff >= lo) & (diff < hi)
        h2.append(stratum_test(p_solo[mask], p_mkt[mask], y[mask], label))
    print_results(h2, "H2. MODEL-MARKET DISAGREEMENT — stratum by |p_blend - p_mk|")

    # =====================================================================
    # H3. EARLY-SEASON LIFT
    # Stratify by month; expect higher Δρ² in April-May (priors stale)
    # =====================================================================
    bins = [(["2025-04", "2025-05"],            "early (Apr-May 2025)"),
            (["2025-06", "2025-07"],            "mid    (Jun-Jul 2025)"),
            (["2025-08", "2025-09"],            "late   (Aug-Sep 2025)"),
            (["2026-03", "2026-04", "2026-05"], "early (Mar-May 2026)")]
    h3 = []
    for keep_months, label in bins:
        mask = np.isin(months_te, keep_months)
        h3.append(stratum_test(p_solo[mask], p_mkt[mask], y[mask], label))
    print_results(h3, "H3. EARLY-SEASON LIFT — stratum by season-month")

    # =====================================================================
    # Bonferroni note
    # =====================================================================
    print(f"\n{'='*80}")
    print("MULTIPLE-COMPARISON CORRECTION")
    print(f"{'='*80}")
    print("3 hypotheses × 4 strata each = 12 individual comparisons.")
    print("Bonferroni α/12 = 0.0042 → require z > 2.86 (CI ~ ±2.86 SE).")
    print("Effective per-stratum significance bar: α-CI must clearly exclude 0.")
    print()
    print("Reading guide:")
    print("  - 'sig=*' means stratum α-CI excludes 0 (uncorrected)")
    print("  - to claim a hypothesis is supported: need α-CI excluding 0 in")
    print("    the predicted stratum AND a clear monotone gradient across strata")
    return 0


if __name__ == "__main__":
    sys.exit(main())
