#!/usr/bin/env python3
"""Diagnostic B — feed p_market as an INPUT feature to TabPFN.

The standard Benter framework uses market odds as a regressor inside
the fundamental model (not just as a post-hoc blend). Our current
pipeline:

  TabPFN(fundamental_features only) → p_solo → α/γ blend with p_mk → p_blend

doesn't let the fundamental model see p_market. So TabPFN can't learn
context-specific corrections like "market under-prices Pirates in May
games when starter X pitches" — it's constrained to fundamentals.

This script tests: what if TabPFN sees p_market as one of its inputs?

  TabPFN(fundamental + p_market) → p_solo' → α/γ blend (still useful?)

  We expect:
    - p_solo' itself should beat p_market (since it strictly dominates info)
    - α may shift (model is more market-aligned)
    - γ may collapse (most market info already inside model)
    - Δρ² and joint-regression α-CI tell the real story

Constraint: the TRAIN slice (2019-2024) has NO PM coverage. So we
can't put p_market into TabPFN's training context without imputing.

Solutions tested:
  1. Train ONLY on PM-covered rows (2025 H1 ≈ 1100 train, much smaller).
     Predict 2025 H2 (test). Same partition shape but less train data.
  2. Train on full 2019-2024 with p_market = 0.5 imputed for rows without
     PM coverage. p_market only meaningful in val/test forward windows.

Both have weaknesses. We try Option 1 (clean, less data) and Option 2
(more data, contaminated). Compare to the canonical Phase B + α/γ blend.

Run:
    python3 mlb/scripts/diagnostic_market_as_feature.py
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


def fit_a_g(p_solo, p_mk, y, n_boot=500):
    x_s = logit(np.clip(p_solo, 1e-6, 1-1e-6))
    x_m = logit(np.clip(p_mk, 1e-6, 1-1e-6))
    def nll(params):
        a, g = params
        z = a*x_s + g*x_m
        p = np.clip(expit(z), 1e-9, 1-1e-9)
        return float(-np.mean(y*np.log(p) + (1-y)*np.log(1-p)))
    res = minimize(nll, [1.0, 1.0], method="Nelder-Mead")
    a, g = float(res.x[0]), float(res.x[1])
    rng = np.random.default_rng(42)
    boots = []
    for _ in range(n_boot):
        idx = rng.integers(0, len(y), len(y))
        ab, gb = (lambda r: (float(r.x[0]), float(r.x[1])))(
            minimize(lambda p: nll_bs(p, x_s[idx], x_m[idx], y[idx]),
                     [1.0, 1.0], method="Nelder-Mead",
                     options={"maxiter": 100, "xatol": 1e-3}))
        boots.append((ab, gb))
    a_lo, a_hi = np.percentile([b[0] for b in boots], [2.5, 97.5])
    g_lo, g_hi = np.percentile([b[1] for b in boots], [2.5, 97.5])
    return a, g, a_lo, a_hi, g_lo, g_hi


def nll_bs(params, x_s, x_m, y):
    a, g = params
    z = a*x_s + g*x_m
    p = np.clip(expit(z), 1e-9, 1-1e-9)
    return float(-np.mean(y*np.log(p) + (1-y)*np.log(1-p)))


def ensemble_predict(X_tr, y_tr, X_test, seeds=SEEDS, subsample=1500):
    """Train multiple TabPFN models with random subsamples and average."""
    if subsample is None or subsample >= len(X_tr):
        ps = []
        for s in seeds:
            m = TabPFNClassifier(device="cpu", ignore_pretraining_limits=True)
            m.fit(X_tr, y_tr)
            ps.append(m.predict_proba(X_test)[:, 1])
        return np.mean(ps, axis=0)
    ps = []
    for s in seeds:
        rng = np.random.default_rng(s)
        idx = rng.choice(len(X_tr), subsample, replace=False)
        m = TabPFNClassifier(device="cpu", ignore_pretraining_limits=True)
        m.fit(X_tr[idx], y_tr[idx])
        ps.append(m.predict_proba(X_test)[:, 1])
    return np.mean(ps, axis=0)


def report(label, y_te, p_solo, p_mk):
    """Print Δρ² + α/γ joint regression for a candidate p_solo."""
    print(f"\n--- {label} ---")
    ll_mk = log_loss(y_te, np.clip(p_mk, 1e-3, 1-1e-3))
    ll_solo = log_loss(y_te, np.clip(p_solo, 1e-3, 1-1e-3))
    print(f"  log-loss:  market={ll_mk:.4f}  solo'={ll_solo:.4f}  "
          f"diff={ll_mk-ll_solo:+.4f}")
    a, g, a_lo, a_hi, g_lo, g_hi = fit_a_g(p_solo, p_mk, y_te, n_boot=500)
    a_sig = "*" if (a_lo > 0 or a_hi < 0) else " "
    g_sig = "*" if (g_lo > 0 or g_hi < 0) else " "
    print(f"  α={a:+.3f} [{a_lo:+.3f},{a_hi:+.3f}] {a_sig}   "
          f"γ={g:+.3f} [{g_lo:+.3f},{g_hi:+.3f}] {g_sig}")
    p_blend = np.clip(expit(a*logit(np.clip(p_solo,1e-6,1-1e-6)) +
                            g*logit(np.clip(p_mk,1e-6,1-1e-6))), 1e-3, 1-1e-3)
    ll_bl = log_loss(y_te, p_blend)
    _, _, drho2, _ = ev.compute_delta_rho2(p_mk, p_blend, y_te)
    print(f"  blend log-loss = {ll_bl:.4f}    Δρ² = {drho2:+.4f}")


def main() -> int:
    print("preparing data ...", file=sys.stderr)
    g = ev._prep_dataframe()
    train = g[g.season.isin(range(2019, 2025))].dropna(
        subset=["prev_pythag_winpct", "opp_prev_pythag_winpct"]).copy()
    pm = g[(g.season == 2025) & g.pm_p.notna()].copy()
    pm = pm.sort_values(["game_date", "gamePk"]).reset_index(drop=True)
    half = len(pm) // 2
    val = pm.iloc[:half].copy()
    test = pm.iloc[half:].copy()
    print(f"  train={len(train)}  val={len(val)}  test={len(test)}",
          file=sys.stderr)

    feats = ev.get_features()
    p_mk_test = np.clip(test["pm_p"].values, 1e-3, 1-1e-3)
    p_mk_val = np.clip(val["pm_p"].values, 1e-3, 1-1e-3)
    y_test = test["y"].values
    y_val = val["y"].values

    # ============================================================
    # BASELINE: current pipeline (TabPFN on fundamentals → α/γ blend)
    # ============================================================
    print(f"\n{'='*70}\nBASELINE — fundamentals → α/γ blend\n{'='*70}",
          file=sys.stderr)
    X_tr_full = train[feats].fillna(0).values
    y_tr_full = train["y"].values
    p_te_raw = ensemble_predict(X_tr_full, y_tr_full,
                                  test[feats].fillna(0).values)
    p_val_raw = ensemble_predict(X_tr_full, y_tr_full,
                                   val[feats].fillna(0).values)
    iso = IsotonicRegression(out_of_bounds="clip").fit(p_val_raw, y_val)
    p_te_solo = np.clip(iso.predict(p_te_raw), 1-CAP, CAP)
    report("BASELINE p_solo (fundamentals only)", y_test, p_te_solo, p_mk_test)

    # ============================================================
    # OPTION 1: Train only on PM-covered val (Sample 2 = 1100 rows),
    # include p_market as a feature. Predict on test.
    # ============================================================
    print(f"\n{'='*70}\nOPTION 1 — train on PM-covered val with p_market feature\n"
          f"  (Sample 2 = 1100 train rows; severely undertrained)\n{'='*70}",
          file=sys.stderr)
    feats_with_mkt = feats + ["pm_p_logit"]  # add market logit as feature
    val_mkt = val.copy()
    val_mkt["pm_p_logit"] = logit(np.clip(val["pm_p"].values, 1e-6, 1-1e-6))
    test_mkt = test.copy()
    test_mkt["pm_p_logit"] = logit(np.clip(test["pm_p"].values, 1e-6, 1-1e-6))

    # Train a fresh TabPFN on val (with p_market feature)
    X_tr1 = val_mkt[feats_with_mkt].fillna(0).values
    y_tr1 = y_val
    X_te1 = test_mkt[feats_with_mkt].fillna(0).values
    p_te_raw1 = ensemble_predict(X_tr1, y_tr1, X_te1, subsample=None)
    # Calibrate on val itself (in-sample, but only for monotonic mapping)
    # Use 5-fold-style approach: fit iso on val with k-fold p_solo, then apply to test
    # For simplicity here use raw output (TabPFN tends to be self-calibrated)
    p_te_solo1 = np.clip(p_te_raw1, 1-CAP, CAP)
    report("OPTION 1 p_solo (val-trained w/ p_market input)",
           y_test, p_te_solo1, p_mk_test)

    # ============================================================
    # OPTION 2: Train on full 2019-2024 + val PM, with p_market = 0.5
    # imputed for non-PM rows. Imperfect: train rows have noise,
    # but model can still learn ratios.
    # ============================================================
    print(f"\n{'='*70}\nOPTION 2 — train on 2019-2024 + val with p_market imputed (0.5 for non-PM)\n"
          f"  (full ~10k train; p_market is a constant 0.5 for those rows)\n{'='*70}",
          file=sys.stderr)
    train_imp = train.copy()
    train_imp["pm_p_logit"] = 0.0  # logit(0.5)
    val_imp = val_mkt.copy()
    test_imp = test_mkt.copy()
    big_train = pd.concat([train_imp, val_imp], ignore_index=True)
    X_tr2 = big_train[feats_with_mkt].fillna(0).values
    y_tr2 = big_train["y"].values
    X_te2 = test_imp[feats_with_mkt].fillna(0).values
    p_te_raw2 = ensemble_predict(X_tr2, y_tr2, X_te2)
    iso2 = IsotonicRegression(out_of_bounds="clip").fit(
        ensemble_predict(X_tr2, y_tr2, val_imp[feats_with_mkt].fillna(0).values),
        y_val)
    p_te_solo2 = np.clip(iso2.predict(p_te_raw2), 1-CAP, CAP)
    report("OPTION 2 p_solo (full train w/ 0.5 imputed market)",
           y_test, p_te_solo2, p_mk_test)

    print(f"\n{'='*70}\nDIAGNOSIS")
    print("If OPTION 1 or OPTION 2 has α-CI excluding 0 → adding p_market as input")
    print("  unlocked signal that the post-hoc blend missed. Switch architecture.")
    print("If both still straddle 0 → the model truly has no signal beyond market;")
    print("  forward paper-trade is the only honest test.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
