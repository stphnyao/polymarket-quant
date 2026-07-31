#!/usr/bin/env python3
"""Benter (1994) full model-quality validation suite.

Disregards threshold/PnL — focuses on whether the COMBINED MODEL is
fundamentally good, per Benter p. 187-191:

  (1) Δρ² (delta pseudo-R²) — does combined model add information over
      public? Benter's threshold for "significant profits possible" was
      Δρ² ≈ +0.0178. Bootstrap CI required to confirm > 0.

  (2) Joint α/γ regression — when fitting blend, is α (fundamental
      weight) statistically distinguishable from zero? If α-CI straddles
      zero, fundamental adds nothing beyond market.

  (3) Tables 1 + 2 — overall calibration of fundamental and public
      individually (sanity check; both should track act ≈ exp).

  (4) Tables 3 + 4 — fundamental model bias when public > fund / public
      < fund. Per Benter, fundamental models typically show large |Z|
      here (hence the need to combine with public).

  (5) Tables 5 — combined model overall calibration. Bins should have
      MORE SPREAD than public alone (Table 2), indicating combined model
      is more informative.

  (6) Tables 6 + 7 — combined model bias when public > combined /
      public < combined. Benter explicitly checks: "Observe that the
      above tables show no significant bias one way or the other."
      Most |Z| should be < 2.

Test partition: walk-forward across 2025+2026 PM-covered slice (n=2059
test games × 2 sides = 4118 horse-equivalent observations).

Run:
    python3 mlb/scripts/benter_full_validation.py
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit, logit
from sklearn.isotonic import IsotonicRegression
from sklearn.metrics import log_loss
import catboost as cb

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data" / "historical"
sys.path.insert(0, str(ROOT / "scripts"))
import benter_seasonal_eval as ev  # noqa: E402

CAP = 0.90
MIN_CAL = 600

# Benter's exact disagreement bins
BENTER_BINS = [
    (0.000, 0.010), (0.010, 0.025), (0.025, 0.050), (0.050, 0.100),
    (0.100, 0.150), (0.150, 0.200), (0.200, 0.250), (0.250, 0.300),
    (0.300, 0.400), (0.400, 1.000),
]

# Benter's overall-calibration bins (Tables 1, 2, 5)
OVERALL_BINS = [
    (0.000, 0.025), (0.025, 0.050), (0.050, 0.100), (0.100, 0.150),
    (0.150, 0.200), (0.200, 0.300), (0.300, 0.400), (0.400, 0.600),
    (0.600, 0.800), (0.800, 1.000),
]


def calibration_table(p, y, bins, label):
    """Tables 1, 2, 5 style: predicted-bin → actual rate."""
    rows = []
    for lo, hi in bins:
        mask = (p >= lo) & (p < hi)
        n = int(mask.sum())
        if n < 5:
            continue
        exp = float(p[mask].mean())
        act = float(y[mask].mean())
        se = math.sqrt(exp * (1 - exp) / n) if 0 < exp < 1 else 0
        z = (act - exp) / se if se > 0 else 0
        rows.append({"range": f"{lo:.3f}-{hi:.3f}", "n": n,
                     "exp": exp, "act": act, "z": z})
    return rows


def bias_table(p_model, p_public, y, direction):
    """Tables 3, 4, 6, 7: bias when public > model / public < model."""
    if direction == "model<public":
        mask = p_model < p_public
    else:
        mask = p_model > p_public
    pm = p_model[mask]; pp = p_public[mask]; yy = y[mask]
    diff = np.abs(pm - pp)
    rows = []
    for lo, hi in BENTER_BINS:
        m = (diff >= lo) & (diff < hi)
        n = int(m.sum())
        if n < 5:
            continue
        exp = float(pm[m].mean())
        act = float(yy[m].mean())
        se = math.sqrt(exp * (1 - exp) / n) if 0 < exp < 1 else 0
        z = (act - exp) / se if se > 0 else 0
        rows.append({"range": f"{lo:.3f}-{hi:.3f}", "n": n,
                     "exp": exp, "act": act, "z": z})
    return rows


def print_table(rows, total):
    print(f"  {'range':<14}  {'n':>5}  {'exp':>6}  {'act':>6}  {'Z':>6}")
    sig = 0
    for r in rows:
        marker = " ←" if abs(r["z"]) >= 2.0 else ""
        if abs(r["z"]) >= 2.0:
            sig += 1
        print(f"  {r['range']:<14}  {int(r['n']):>5}  {r['exp']:>6.3f}  "
              f"{r['act']:>6.3f}  {r['z']:>+6.2f}{marker}")
    print(f"  total: {total}  |  bins with |Z|≥2: {sig}/{len(rows)}")


def fit_a_g_regression(p_solo, p_mk, y, n_boot=500):
    """Joint α/γ regression with bootstrap CI."""
    x_s = logit(np.clip(p_solo, 1e-6, 1 - 1e-6))
    x_m = logit(np.clip(p_mk, 1e-6, 1 - 1e-6))

    def nll(params):
        a, g = params
        z = a * x_s + g * x_m
        p = np.clip(expit(z), 1e-9, 1 - 1e-9)
        return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))

    res = minimize(nll, [1.0, 1.0], method="Nelder-Mead")
    a, g = float(res.x[0]), float(res.x[1])
    rng = np.random.default_rng(42)
    boots = []
    for _ in range(n_boot):
        idx = rng.integers(0, len(y), len(y))
        rb = minimize(nll, [1.0, 1.0],
                       args=(),  # closure captures via wrapper below
                       method="Nelder-Mead",
                       options={"maxiter": 100, "xatol": 1e-3})
        # Local NLL for bootstrap sample
        def nll_bs(params, xs=x_s[idx], xm=x_m[idx], yy=y[idx]):
            a, g = params
            z = a * xs + g * xm
            p = np.clip(expit(z), 1e-9, 1 - 1e-9)
            return float(-np.mean(yy * np.log(p) + (1 - yy) * np.log(1 - p)))
        rb = minimize(nll_bs, [1.0, 1.0], method="Nelder-Mead",
                       options={"maxiter": 100, "xatol": 1e-3})
        boots.append((float(rb.x[0]), float(rb.x[1])))
    a_lo, a_hi = np.percentile([b[0] for b in boots], [2.5, 97.5])
    g_lo, g_hi = np.percentile([b[1] for b in boots], [2.5, 97.5])
    return a, g, a_lo, a_hi, g_lo, g_hi


def main() -> int:
    print("preparing walk-forward predictions ...", file=sys.stderr)
    g = ev._prep_dataframe()
    train = g[g.season.isin(range(2019, 2025))].dropna(
        subset=["prev_pythag_winpct", "opp_prev_pythag_winpct"]).copy()
    pm = g[(g.season.isin([2025, 2026])) & g.pm_p.notna()].copy()
    pm = pm.sort_values(["game_date", "gamePk"]).reset_index(drop=True)
    pm["ym"] = pm.game_date.dt.to_period("M").astype(str)
    pm["y"] = pm["y"].astype(int)

    feats = ev.get_features()
    print(f"  canonical features: {len(feats)}", file=sys.stderr)

    m = cb.CatBoostClassifier(iterations=50, depth=3, learning_rate=0.05,
                                loss_function="Logloss", verbose=0,
                                random_seed=42)
    m.fit(train[feats].fillna(0).values, train["y"].values)
    p_pm_raw = m.predict_proba(pm[feats].fillna(0).values)[:, 1]
    p_mk_full = np.clip(pm["pm_p"].values, 1e-3, 1 - 1e-3)

    months = sorted(pm.ym.unique())
    cum_blend = np.full(len(pm), np.nan)
    cum_solo = np.full(len(pm), np.nan)
    for i, mo in enumerate(months):
        cal = pm.ym.isin(months[:i]); te = pm.ym == mo
        if int(cal.sum()) < MIN_CAL or int(te.sum()) < 30:
            continue
        ci = np.where(cal)[0]; ti = np.where(te)[0]
        iso = IsotonicRegression(out_of_bounds="clip").fit(
            p_pm_raw[ci], pm["y"].values[ci])
        p_cc = np.clip(iso.predict(p_pm_raw[ci]), 1 - CAP, CAP)
        a, g_, *_ = ev.fit_alpha_gamma(
            p_cc, p_mk_full[ci], pm["y"].values[ci], n_bootstrap=50)
        p_te_solo = np.clip(iso.predict(p_pm_raw[ti]), 1 - CAP, CAP)
        cum_solo[ti] = p_te_solo
        cum_blend[ti] = np.clip(
            expit(a * logit(p_te_solo) + g_ * logit(p_mk_full[ti])),
            1e-3, 1 - 1e-3)

    keep = ~np.isnan(cum_blend)
    p_solo = cum_solo[keep]; p_blend = cum_blend[keep]
    p_mk = p_mk_full[keep]; y = pm["y"].values[keep]

    # Two-sided arrays for Benter bias tables (each game = 2 horse observations)
    p_solo_2 = np.concatenate([p_solo, 1 - p_solo])
    p_blend_2 = np.concatenate([p_blend, 1 - p_blend])
    p_mk_2 = np.concatenate([p_mk, 1 - p_mk])
    y_2 = np.concatenate([y, 1 - y])

    print(f"  test n: {len(y)} games × 2 sides = {len(y_2)} observations",
          file=sys.stderr)

    # =====================================================================
    # PRIMARY: Δρ² + joint α/γ
    # =====================================================================
    print(f"\n{'='*72}")
    print("PRIMARY MODEL-QUALITY METRICS (Benter p. 188-189)")
    print(f"{'='*72}")
    rho2_mk, rho2_bl, drho2, _ = ev.compute_delta_rho2(p_mk, p_blend, y)
    drho2_lo, drho2_hi = ev.bootstrap_delta_rho2(
        p_mk, p_blend, y, n_boot=1000)
    print(f"\n  ρ²(market)  = {rho2_mk:.4f}")
    print(f"  ρ²(blend)   = {rho2_bl:.4f}")
    print(f"  Δρ² = ρ²(blend) − ρ²(market) = {drho2:+.4f}")
    print(f"     95% CI: [{drho2_lo:+.4f}, {drho2_hi:+.4f}]")
    if drho2_lo > 0:
        print(f"     ✓ CI excludes 0 — model adds info beyond market")
    else:
        print(f"     ⚠ CI straddles 0 — cannot reject 'no info beyond market'")
    print(f"\n  Benter's reported Δρ² = +0.0178 (his combined HK model)")

    # Joint α/γ
    a, g_, a_lo, a_hi, g_lo, g_hi = fit_a_g_regression(p_solo, p_mk, y, n_boot=500)
    print(f"\n  Joint α/γ regression (no intercept; pure Benter form):")
    print(f"    α (model weight)  = {a:+.3f}  [95% CI {a_lo:+.3f}, {a_hi:+.3f}]")
    print(f"    γ (market weight) = {g_:+.3f}  [95% CI {g_lo:+.3f}, {g_hi:+.3f}]")
    if a_lo > 0:
        print(f"    ✓ α-CI excludes 0 — model has real signal beyond market")
    else:
        print(f"    ⚠ α-CI straddles 0 — model signal not statistically significant")

    # Log-losses
    ll_mk = log_loss(y, p_mk)
    ll_solo = log_loss(y, p_solo)
    ll_bl = log_loss(y, p_blend)
    print(f"\n  Log-losses on test:")
    print(f"    market: {ll_mk:.4f}")
    print(f"    solo:   {ll_solo:.4f}")
    print(f"    blend:  {ll_bl:.4f}  (gain over market: {ll_mk-ll_bl:+.4f})")

    # =====================================================================
    # CALIBRATION (Tables 1, 2, 5)
    # =====================================================================
    print(f"\n{'='*72}")
    print("OVERALL CALIBRATION (Tables 1, 2, 5)")
    print(f"{'='*72}")
    print("\nTable 1 — Fundamental (p_solo) overall calibration:")
    print_table(calibration_table(p_solo_2, y_2, OVERALL_BINS, "solo"),
                len(p_solo_2))
    print("\nTable 2 — Public (p_market) overall calibration:")
    print_table(calibration_table(p_mk_2, y_2, OVERALL_BINS, "market"),
                len(p_mk_2))
    print("\nTable 5 — Combined (p_blend) overall calibration:")
    print_table(calibration_table(p_blend_2, y_2, OVERALL_BINS, "blend"),
                len(p_blend_2))

    # SPREAD comparison: Table 5 should have more entries in extreme bins
    # than Table 2
    blend_spread = ((p_blend_2 < 0.2).sum() + (p_blend_2 > 0.8).sum()) / len(p_blend_2)
    market_spread = ((p_mk_2 < 0.2).sum() + (p_mk_2 > 0.8).sum()) / len(p_mk_2)
    print(f"\n  SPREAD (% in extreme bins, |p-0.5|>0.3):")
    print(f"    market: {market_spread*100:.2f}%")
    print(f"    blend:  {blend_spread*100:.2f}%")
    if blend_spread > market_spread:
        print(f"    ✓ blend has MORE spread (combined model is more informative)")
    else:
        print(f"    ⚠ blend has LESS spread than market (model is just regressing to market)")

    # =====================================================================
    # BIAS TABLES (3, 4, 6, 7)
    # =====================================================================
    print(f"\n{'='*72}")
    print("FUNDAMENTAL BIAS DIAGNOSTIC (Tables 3, 4)")
    print(f"{'='*72}")
    t3 = bias_table(p_solo_2, p_mk_2, y_2, "model<public")
    t4 = bias_table(p_solo_2, p_mk_2, y_2, "model>public")
    print("\nTable 3 — fundamental when public > model:")
    print_table(t3, sum(r["n"] for r in t3))
    print("\nTable 4 — fundamental when public < model:")
    print_table(t4, sum(r["n"] for r in t4))

    print(f"\n{'='*72}")
    print("COMBINED BIAS DIAGNOSTIC (Tables 6, 7) — THE KEY CHECK")
    print(f"{'='*72}")
    t6 = bias_table(p_blend_2, p_mk_2, y_2, "model<public")
    t7 = bias_table(p_blend_2, p_mk_2, y_2, "model>public")
    print("\nTable 6 — combined when public > blend:")
    print_table(t6, sum(r["n"] for r in t6))
    print("\nTable 7 — combined when public < blend:")
    print_table(t7, sum(r["n"] for r in t7))

    # =====================================================================
    # SUMMARY
    # =====================================================================
    print(f"\n{'='*72}")
    print("MODEL QUALITY VERDICT (Benter discipline)")
    print(f"{'='*72}")
    fund_sig = (sum(1 for r in t3 if abs(r["z"]) >= 2) +
                 sum(1 for r in t4 if abs(r["z"]) >= 2))
    comb_sig = (sum(1 for r in t6 if abs(r["z"]) >= 2) +
                 sum(1 for r in t7 if abs(r["z"]) >= 2))
    fund_n = len(t3) + len(t4)
    comb_n = len(t6) + len(t7)

    checks = []
    if drho2 > 0:
        checks.append(("Δρ² > 0 (point estimate)", "✓"))
    else:
        checks.append(("Δρ² > 0 (point estimate)", "✗"))
    checks.append(("Δρ² CI excludes 0", "✓" if drho2_lo > 0 else "✗"))
    checks.append(("α-CI excludes 0 (joint regression)", "✓" if a_lo > 0 else "✗"))
    checks.append(("blend log-loss < market log-loss", "✓" if ll_bl < ll_mk else "✗"))
    checks.append(("blend has more spread than market", "✓" if blend_spread > market_spread else "✗"))
    checks.append((f"combined |Z|≥2 bins reduced ({fund_sig}→{comb_sig} of {fund_n}/{comb_n})",
                    "✓" if comb_sig < fund_sig else "✗"))
    checks.append((f"combined |Z|≥2 bins ≤ 2 (Benter standard)",
                    "✓" if comb_sig <= 2 else "✗"))

    print()
    for check, mark in checks:
        print(f"  {mark}  {check}")
    n_pass = sum(1 for _, m in checks if m == "✓")
    print(f"\n  Passed: {n_pass}/{len(checks)} Benter quality checks")

    return 0


if __name__ == "__main__":
    sys.exit(main())
