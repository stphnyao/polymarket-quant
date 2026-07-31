#!/usr/bin/env python3
"""Comprehensive calibration diagnostics — Benter validation suite.

Goes deeper than benter_full_validation.py on the calibration question.
For each of (market p_pm, solo p_solo, blend p_blend), reports:

  (A) Reliability table at FINE bins (5pp wide) — what does each model
      predict, and what actually happens? Closer to act ≈ exp = better
      calibration.

  (B) Decile binning — split predictions into 10 equal-count deciles,
      show actual win rate per decile. Monotonic increase = model
      ranks games correctly. Slope of (actual_rate by decile) measures
      INFORMATION CONTENT.

  (C) Sharpness — how spread out are the predictions? More spread =
      more confident model (good if calibrated).

  (D) Brier score decomposition (Murphy 1973):
        Brier = Reliability − Resolution + Uncertainty
      Lower reliability = better calibrated.
      Higher resolution = more informative (separating winners/losers).
      Uncertainty = data-only variance (same for all models).

Run:
    python3 mlb/scripts/calibration_diagnostics.py
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd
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


def fine_bins():
    """20 bins of 5pp each, 0.0 to 1.0."""
    return [(round(0.05 * i, 2), round(0.05 * (i + 1), 2)) for i in range(20)]


def reliability_at_bins(p, y, bins, label):
    """Predicted-bin → actual rate."""
    rows = []
    for lo, hi in bins:
        m = (p >= lo) & (p < hi) if hi < 1.0 else (p >= lo) & (p <= hi)
        n = int(m.sum())
        if n < 5:
            continue
        exp = float(p[m].mean())
        act = float(y[m].mean())
        se = math.sqrt(exp * (1 - exp) / n) if 0 < exp < 1 else 0
        z = (act - exp) / se if se > 0 else 0
        rows.append({"bin": f"[{lo:.2f},{hi:.2f})",
                     "n": n, "exp": exp, "act": act, "z": z})
    return rows


def decile_table(p, y):
    """Quantile binning: 10 equal-count deciles. Tests RANKING ability."""
    df = pd.DataFrame({"p": p, "y": y})
    df = df.sort_values("p").reset_index(drop=True)
    df["decile"] = pd.qcut(df["p"], 10, labels=False, duplicates="drop")
    rows = []
    for d in sorted(df["decile"].unique()):
        sub = df[df["decile"] == d]
        n = len(sub)
        exp = float(sub["p"].mean())
        act = float(sub["y"].mean())
        se = math.sqrt(exp * (1 - exp) / n) if 0 < exp < 1 else 0
        z = (act - exp) / se if se > 0 else 0
        rows.append({"decile": int(d) + 1, "n": n,
                     "p_min": float(sub["p"].min()),
                     "p_max": float(sub["p"].max()),
                     "exp": exp, "act": act, "z": z})
    return rows


def brier_decomposition(p, y, n_bins=10):
    """Murphy (1973) decomposition:
       Brier = Reliability − Resolution + Uncertainty
       where:
         Reliability = E[(p - actual_rate_in_bin)²]   (lower = better cal)
         Resolution = E[(actual_rate_in_bin - base_rate)²]  (higher = better)
         Uncertainty = base_rate * (1 - base_rate)   (data-only)
    """
    base = float(np.mean(y))
    bins = np.linspace(0, 1, n_bins + 1)
    df = pd.DataFrame({"p": p, "y": y})
    df["bin"] = pd.cut(df["p"], bins, include_lowest=True)
    g = df.groupby("bin", observed=True).agg(
        n=("y", "size"), mean_p=("p", "mean"), rate=("y", "mean"),
    ).reset_index()
    n = len(df)
    reliability = float(((g["mean_p"] - g["rate"]) ** 2 * g["n"]).sum() / n)
    resolution = float(((g["rate"] - base) ** 2 * g["n"]).sum() / n)
    uncertainty = base * (1 - base)
    brier = float(np.mean((p - y) ** 2))
    return {
        "brier": brier,
        "reliability": reliability,
        "resolution": resolution,
        "uncertainty": uncertainty,
        "base_rate": base,
    }


def sharpness(p):
    """How spread out are predictions? Higher = more confident model."""
    return {
        "std": float(np.std(p)),
        "iqr": float(np.percentile(p, 75) - np.percentile(p, 25)),
        "pct_below_0.4": float((p < 0.4).mean() * 100),
        "pct_above_0.6": float((p > 0.6).mean() * 100),
        "pct_in_extremes": float(((p < 0.3) | (p > 0.7)).mean() * 100),
    }


def main() -> int:
    print("preparing predictions ...", file=sys.stderr)
    g = ev._prep_dataframe()
    train = g[g.season.isin(range(2019, 2025))].dropna(
        subset=["prev_pythag_winpct", "opp_prev_pythag_winpct"]).copy()
    pm = g[(g.season.isin([2025, 2026])) & g.pm_p.notna()].copy()
    pm = pm.sort_values(["game_date", "gamePk"]).reset_index(drop=True)
    pm["ym"] = pm.game_date.dt.to_period("M").astype(str)
    pm["y"] = pm["y"].astype(int)

    feats = ev.get_features()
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

    # Two-sided observations (each game = 2)
    p_solo_2 = np.concatenate([p_solo, 1 - p_solo])
    p_blend_2 = np.concatenate([p_blend, 1 - p_blend])
    p_mk_2 = np.concatenate([p_mk, 1 - p_mk])
    y_2 = np.concatenate([y, 1 - y])

    n = len(y_2)
    base = y_2.mean()
    print(f"  test n: {len(y)} games × 2 sides = {n} obs",
          file=sys.stderr)
    print(f"  base rate: {base:.4f}", file=sys.stderr)

    # =====================================================================
    # (A) Reliability at fine bins
    # =====================================================================
    print(f"\n{'='*72}\nA. RELIABILITY AT FINE BINS (5pp wide)\n{'='*72}")
    print(f"\n{'bin':<14} {'n_mk':>6} {'mk_act':>7} {'mk_z':>5} | "
          f"{'n_solo':>6} {'solo_act':>8} {'solo_z':>6} | "
          f"{'n_bl':>6} {'bl_act':>7} {'bl_z':>5}")
    print("-" * 100)
    bins = fine_bins()
    mk_rt = {r["bin"]: r for r in reliability_at_bins(p_mk_2, y_2, bins, "mk")}
    so_rt = {r["bin"]: r for r in reliability_at_bins(p_solo_2, y_2, bins, "solo")}
    bl_rt = {r["bin"]: r for r in reliability_at_bins(p_blend_2, y_2, bins, "bl")}
    for lo, hi in bins:
        bin_label = f"[{lo:.2f},{hi:.2f})"
        mk = mk_rt.get(bin_label)
        so = so_rt.get(bin_label)
        bl = bl_rt.get(bin_label)
        # Skip if all 3 missing
        if not (mk or so or bl):
            continue
        def fmt(r):
            if r is None:
                return f"{'-':>6} {'-':>7} {'-':>5}"
            return f"{r['n']:>6d} {r['act']:>7.3f} {r['z']:>+5.2f}"
        print(f"{bin_label:<14} {fmt(mk)} | {fmt(so)} | {fmt(bl)}")

    # =====================================================================
    # (B) Decile binning — ranking ability
    # =====================================================================
    print(f"\n{'='*72}\nB. DECILE BINNING (10 equal-count groups; tests ranking)\n{'='*72}")
    print(f"  Monotonic increase in 'act' = model ranks games correctly")
    for label, p in [("MARKET (p_pm)", p_mk_2),
                     ("SOLO (p_solo)", p_solo_2),
                     ("BLEND (p_blend)", p_blend_2)]:
        print(f"\n  {label}:")
        print(f"    {'decile':>7} {'p_min':>7} {'p_max':>7} {'mean_p':>7} "
              f"{'actual':>7} {'Z':>5}")
        for r in decile_table(p, y_2):
            print(f"    {r['decile']:>7} {r['p_min']:>7.3f} {r['p_max']:>7.3f} "
                  f"{r['exp']:>7.3f} {r['act']:>7.3f} {r['z']:>+5.2f}")

    # =====================================================================
    # (C) Sharpness
    # =====================================================================
    print(f"\n{'='*72}\nC. SHARPNESS (how confident does each model get?)\n{'='*72}")
    print(f"  {'metric':<20} {'market':>8} {'solo':>8} {'blend':>8}")
    sh_mk = sharpness(p_mk_2)
    sh_so = sharpness(p_solo_2)
    sh_bl = sharpness(p_blend_2)
    print(f"  {'std':<20} {sh_mk['std']:>8.4f} {sh_so['std']:>8.4f} "
          f"{sh_bl['std']:>8.4f}")
    print(f"  {'iqr':<20} {sh_mk['iqr']:>8.4f} {sh_so['iqr']:>8.4f} "
          f"{sh_bl['iqr']:>8.4f}")
    print(f"  {'% below 0.4':<20} {sh_mk['pct_below_0.4']:>7.2f}% "
          f"{sh_so['pct_below_0.4']:>7.2f}% "
          f"{sh_bl['pct_below_0.4']:>7.2f}%")
    print(f"  {'% above 0.6':<20} {sh_mk['pct_above_0.6']:>7.2f}% "
          f"{sh_so['pct_above_0.6']:>7.2f}% "
          f"{sh_bl['pct_above_0.6']:>7.2f}%")
    print(f"  {'% extreme (|p-0.5|>0.2)':<20} "
          f"{sh_mk['pct_in_extremes']:>7.2f}% "
          f"{sh_so['pct_in_extremes']:>7.2f}% "
          f"{sh_bl['pct_in_extremes']:>7.2f}%")

    # =====================================================================
    # (D) Brier decomposition
    # =====================================================================
    print(f"\n{'='*72}\nD. BRIER SCORE DECOMPOSITION (Murphy 1973)\n{'='*72}")
    print("  Brier = Reliability − Resolution + Uncertainty")
    print(f"  {'metric':<14} {'market':>10} {'solo':>10} {'blend':>10}")
    bd_mk = brier_decomposition(p_mk_2, y_2)
    bd_so = brier_decomposition(p_solo_2, y_2)
    bd_bl = brier_decomposition(p_blend_2, y_2)
    print(f"  {'Brier':<14} {bd_mk['brier']:>10.5f} {bd_so['brier']:>10.5f} "
          f"{bd_bl['brier']:>10.5f}")
    print(f"  {'Reliability':<14} {bd_mk['reliability']:>10.5f} "
          f"{bd_so['reliability']:>10.5f} {bd_bl['reliability']:>10.5f}")
    print(f"  {'Resolution':<14} {bd_mk['resolution']:>10.5f} "
          f"{bd_so['resolution']:>10.5f} {bd_bl['resolution']:>10.5f}")
    print(f"  {'Uncertainty':<14} {bd_mk['uncertainty']:>10.5f} "
          f"{bd_so['uncertainty']:>10.5f} {bd_bl['uncertainty']:>10.5f}")
    print()
    print("  Lower Reliability = better calibrated")
    print("  Higher Resolution = more informative (separates winners/losers)")
    print("  Uncertainty is data-only (same across models)")

    # =====================================================================
    # Summary
    # =====================================================================
    print(f"\n{'='*72}\nSUMMARY DIAGNOSTIC\n{'='*72}")
    market_better = []
    blend_better = []
    if bd_bl["reliability"] < bd_mk["reliability"]:
        blend_better.append("better calibrated than market")
    else:
        market_better.append("better calibrated")
    if bd_bl["resolution"] > bd_mk["resolution"]:
        blend_better.append("higher resolution (more informative)")
    else:
        market_better.append("higher resolution")
    if bd_bl["brier"] < bd_mk["brier"]:
        blend_better.append("lower Brier score")
    else:
        market_better.append("lower Brier score")
    if sh_bl["std"] > sh_mk["std"]:
        blend_better.append("more spread (sharper)")
    else:
        market_better.append("more spread")

    print(f"\n  Blend wins on: {', '.join(blend_better) if blend_better else 'nothing'}")
    print(f"  Market wins on: {', '.join(market_better) if market_better else 'nothing'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
