#!/usr/bin/env python3
"""Benter (1994) bias diagnostic — Tables 3, 4, 6, 7.

Tests whether the FUNDAMENTAL model and the COMBINED (blend) model
have systematic bias relative to the public market price.

Procedure (from Benter 1994 p. 188):
  - For each side of each game, compute expected = model's prob for that
    side, public = market's prob for that side, actual = 1 if won else 0.
  - Disagreement = expected - public. Bin by |disagreement|.
  - In each bin, compute mean(expected) vs mean(actual).
  - Z-score = (actual - expected) * sqrt(n) / sqrt(expected*(1-expected))

Table 3 (FUNDAMENTAL): rows where p_model < p_market
        ("public is higher" — model fades the public favorite)
Table 4 (FUNDAMENTAL): rows where p_model > p_market
        ("public is lower" — model boosts the public underdog)

Table 6 (COMBINED): same as Table 3 but with p_blend instead of p_model
Table 7 (COMBINED): same as Table 4 but with p_blend instead of p_model

Reading guide:
  - Fundamental tables 3/4 show the model's RAW bias. Per Benter, an
    unbiased fundamental model is rare; significant |Z| is normal.
  - Combined tables 6/7 should have |Z| ≈ 0 if the α/γ blend fixed the
    bias. This validates the framework.

Run:
    python3 mlb/scripts/benter_bias_tables.py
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

BENTER_BINS = [
    (0.000, 0.010), (0.010, 0.025), (0.025, 0.050), (0.050, 0.100),
    (0.100, 0.150), (0.150, 0.200), (0.200, 0.250), (0.250, 0.300),
    (0.300, 0.400), (0.400, 1.000),
]


def bias_table(p_model, p_public, y, direction):
    """Build one bias table (Table 3, 4, 6, or 7).

    direction = "model<public": only rows where p_model < p_public  (Tables 3, 6)
    direction = "model>public": only rows where p_model > p_public  (Tables 4, 7)
    """
    if direction == "model<public":
        mask = p_model < p_public
    elif direction == "model>public":
        mask = p_model > p_public
    else:
        raise ValueError(direction)

    pm = p_model[mask]; pp = p_public[mask]; yy = y[mask]
    diff = np.abs(pm - pp)

    rows = []
    for lo, hi in BENTER_BINS:
        bin_mask = (diff >= lo) & (diff < hi)
        n = int(bin_mask.sum())
        if n == 0:
            continue
        exp = float(pm[bin_mask].mean())
        act = float(yy[bin_mask].mean())
        # Binomial Z-score
        se = math.sqrt(exp * (1 - exp) / n) if 0 < exp < 1 else 0
        z = (act - exp) / se if se > 0 else 0
        rows.append({
            "range": f"{lo:.3f}-{hi:.3f}",
            "n": n,
            "exp": exp,
            "act": act,
            "z": z,
        })
    return rows


def print_table(label, rows, total_n):
    print(f"\n{label}")
    print(f"  {'range':<14}  {'n':>6}  {'exp':>6}  {'act':>6}  {'z':>6}")
    for r in rows:
        marker = " ←" if abs(r["z"]) >= 2.0 else ""
        print(f"  {r['range']:<14}  {r['n']:>6}  {r['exp']:>6.3f}  "
              f"{r['act']:>6.3f}  {r['z']:>+6.2f}{marker}")
    print(f"  total horses (sides) = {total_n}")
    sig_count = sum(1 for r in rows if abs(r["z"]) >= 2)
    print(f"  bins with |Z| ≥ 2: {sig_count} of {len(rows)}  "
          f"(at α=0.05, expect ~0.5 by chance)")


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
    print(f"  features: {len(feats)}", file=sys.stderr)
    X_tr = train[feats].fillna(0).values
    y_tr = train["y"].values
    X_pm = pm[feats].fillna(0).values

    m = cb.CatBoostClassifier(iterations=50, depth=3, learning_rate=0.05,
                                loss_function="Logloss", verbose=0)
    m.fit(X_tr, y_tr)
    p_pm_raw = m.predict_proba(X_pm)[:, 1]
    p_mk_full = np.clip(pm["pm_p"].values, 1e-3, 1 - 1e-3)

    # Walk-forward iso + α/γ
    months = sorted(pm.ym.unique())
    cum_blend = np.full(len(pm), np.nan)
    cum_solo = np.full(len(pm), np.nan)
    for i, mo in enumerate(months):
        cal_mask = pm.ym.isin(months[:i]); te_mask = pm.ym == mo
        if int(cal_mask.sum()) < MIN_CAL or int(te_mask.sum()) < 30:
            continue
        ci = np.where(cal_mask)[0]; ti = np.where(te_mask)[0]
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
    p_solo = cum_solo[keep]
    p_blend = cum_blend[keep]
    p_mk = p_mk_full[keep]
    y = pm["y"].values[keep]

    # Build "two-sided" arrays — Benter's tables count BOTH home and away
    # sides as separate observations ("horses"). Each game contributes 2.
    p_solo_2 = np.concatenate([p_solo, 1 - p_solo])
    p_blend_2 = np.concatenate([p_blend, 1 - p_blend])
    p_mk_2 = np.concatenate([p_mk, 1 - p_mk])
    y_2 = np.concatenate([y, 1 - y])
    n_total = len(p_solo_2)

    print(f"\nWalk-forward test: {len(y)} games × 2 sides = {n_total} 'horses'")
    print(f"Aggregate Δρ²: {ev.compute_delta_rho2(p_mk, p_blend, y)[2]:+.4f}")

    # =====================================================================
    # FUNDAMENTAL MODEL bias (Tables 3 & 4)
    # =====================================================================
    print(f"\n{'='*72}")
    print("FUNDAMENTAL MODEL (p_solo) — raw model bias diagnostics")
    print(f"{'='*72}")

    t3 = bias_table(p_solo_2, p_mk_2, y_2, "model<public")
    print_table(
        "Table 3 — FUNDAMENTAL when public > model (model fades public)",
        t3, sum(r["n"] for r in t3))

    t4 = bias_table(p_solo_2, p_mk_2, y_2, "model>public")
    print_table(
        "Table 4 — FUNDAMENTAL when public < model (model boosts underdog)",
        t4, sum(r["n"] for r in t4))

    # =====================================================================
    # COMBINED MODEL bias (Tables 6 & 7)
    # =====================================================================
    print(f"\n{'='*72}")
    print("COMBINED MODEL (p_blend) — bias after α/γ blend")
    print(f"{'='*72}")

    t6 = bias_table(p_blend_2, p_mk_2, y_2, "model<public")
    print_table(
        "Table 6 — COMBINED when public > blend",
        t6, sum(r["n"] for r in t6))

    t7 = bias_table(p_blend_2, p_mk_2, y_2, "model>public")
    print_table(
        "Table 7 — COMBINED when public < blend",
        t7, sum(r["n"] for r in t7))

    # Summary diagnostic
    print(f"\n{'='*72}")
    print("DIAGNOSIS")
    print(f"{'='*72}")
    fund_sig = (sum(1 for r in t3 if abs(r["z"]) >= 2) +
                sum(1 for r in t4 if abs(r["z"]) >= 2))
    comb_sig = (sum(1 for r in t6 if abs(r["z"]) >= 2) +
                sum(1 for r in t7 if abs(r["z"]) >= 2))
    fund_n_bins = len(t3) + len(t4)
    comb_n_bins = len(t6) + len(t7)
    print(f"  Fundamental model (Tables 3+4): {fund_sig}/{fund_n_bins} bins with |Z|≥2")
    print(f"  Combined model    (Tables 6+7): {comb_sig}/{comb_n_bins} bins with |Z|≥2")
    print()
    if comb_sig <= fund_sig:
        print(f"  ✓ Combined model has FEWER significant biases — α/γ blend "
              f"is doing real work")
    else:
        print(f"  ⚠ Combined model has MORE significant biases — α/γ may not "
              f"be optimal; investigate")

    return 0


if __name__ == "__main__":
    sys.exit(main())
