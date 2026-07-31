#!/usr/bin/env python3
"""Reliability side-by-side: market vs solo vs blend.

Per Benter's Tables 1 (fundamental), 2 (public), 5 (combined):
  - bin predictions into ranges
  - in each bin: n, mean(p), actual_rate, residual, Z-score
  - show all 3 models in one row to compare directly which is closer
    to actual win rate

Each game contributes TWO observations (one per side). At [0.40, 0.50)
home p_blend matches with [0.50, 0.60) opp p_blend, etc. — so the bin
is symmetric.

Key summary metrics:
  - Reliability (lower = better calibrated):
        REL = Σ_i n_i (act_i - exp_i)² / N
  - Mean absolute residual (alt metric)
  - "Win" count: number of bins where each model is closer to actual

Run:
    python3 mlb/scripts/calibration_side_by_side.py
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import expit, logit
from sklearn.isotonic import IsotonicRegression
import catboost as cb

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data" / "historical"
sys.path.insert(0, str(ROOT / "scripts"))
import benter_seasonal_eval as ev  # noqa: E402

CAP = 0.90
MIN_CAL = 600


def reliability_per_bin(p, y, bins):
    rows = {}
    for lo, hi in bins:
        m = (p >= lo) & (p < hi) if hi < 1.0 else (p >= lo) & (p <= 1.0)
        n = int(m.sum())
        if n == 0:
            rows[(lo, hi)] = None
            continue
        exp = float(p[m].mean())
        act = float(y[m].mean())
        se = math.sqrt(exp * (1 - exp) / n) if 0 < exp < 1 else 0
        z = (act - exp) / se if se > 0 else 0
        rows[(lo, hi)] = {"n": n, "exp": exp, "act": act, "z": z}
    return rows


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

    # Two-sided arrays
    p_solo_2 = np.concatenate([p_solo, 1 - p_solo])
    p_blend_2 = np.concatenate([p_blend, 1 - p_blend])
    p_mk_2 = np.concatenate([p_mk, 1 - p_mk])
    y_2 = np.concatenate([y, 1 - y])
    N = len(y_2)
    print(f"  total observations: {N} (each of {len(y)} games × 2 sides)\n",
          file=sys.stderr)

    # Use 10pp bins as user requested (uniform, Benter's tables used variable
    # but for MLB 2-side markets uniform is fine)
    bins = [(round(0.10 * i, 2), round(0.10 * (i + 1), 2)) for i in range(10)]

    print(f"{'='*112}")
    print("RELIABILITY SIDE-BY-SIDE — predicted-bin → actual rate")
    print(f"{'='*112}")
    print()
    print(f"{'bin':<14} | {'MARKET':<28} | {'SOLO':<28} | {'BLEND':<28} | closer")
    print(f"{'':14} | {'n':>5} {'exp':>6} {'act':>6} {'Z':>6} | "
          f"{'n':>5} {'exp':>6} {'act':>6} {'Z':>6} | "
          f"{'n':>5} {'exp':>6} {'act':>6} {'Z':>6} |")
    print("-" * 130)

    mk_bins = reliability_per_bin(p_mk_2, y_2, bins)
    so_bins = reliability_per_bin(p_solo_2, y_2, bins)
    bl_bins = reliability_per_bin(p_blend_2, y_2, bins)

    closer_count = {"market": 0, "solo": 0, "blend": 0}
    for (lo, hi) in bins:
        mk = mk_bins.get((lo, hi))
        so = so_bins.get((lo, hi))
        bl = bl_bins.get((lo, hi))

        def fmt(r):
            if r is None:
                return f"{'-':>5} {'-':>6} {'-':>6} {'-':>6}"
            return f"{r['n']:>5d} {r['exp']:>6.3f} {r['act']:>6.3f} {r['z']:>+5.2f}"

        # Determine which is closest by absolute residual
        candidates = []
        if mk: candidates.append(("market", abs(mk["act"] - mk["exp"])))
        if so: candidates.append(("solo", abs(so["act"] - so["exp"])))
        if bl: candidates.append(("blend", abs(bl["act"] - bl["exp"])))
        if candidates:
            winner = min(candidates, key=lambda x: x[1])[0]
            closer_count[winner] += 1
            winner_short = {"market": "MK", "solo": "SO", "blend": "BL"}[winner]
        else:
            winner_short = "-"

        bin_str = f"[{lo:.2f},{hi:.2f})"
        print(f"{bin_str:<14} | {fmt(mk)} | {fmt(so)} | {fmt(bl)} | {winner_short}")

    # =====================================================================
    # SUMMARY METRICS
    # =====================================================================
    print(f"\n{'='*112}")
    print("SUMMARY METRICS (Benter style)")
    print(f"{'='*112}")

    # Overall reliability: REL = Σ n*(act - exp)^2 / N (lower = better cal)
    def overall_reliability(p, y):
        # Use 10 bins as in the table above
        df = pd.DataFrame({"p": p, "y": y})
        df["bin"] = pd.cut(df["p"], np.linspace(0, 1, 11), include_lowest=True)
        g = df.groupby("bin", observed=True).agg(
            n=("y", "size"), mean_p=("p", "mean"), rate=("y", "mean"),
        ).reset_index()
        N = len(df)
        return float(((g["mean_p"] - g["rate"]) ** 2 * g["n"]).sum() / N)

    def mean_abs_residual(p, y):
        df = pd.DataFrame({"p": p, "y": y})
        df["bin"] = pd.cut(df["p"], np.linspace(0, 1, 11), include_lowest=True)
        g = df.groupby("bin", observed=True).agg(
            n=("y", "size"), mean_p=("p", "mean"), rate=("y", "mean"),
        ).reset_index()
        N = len(df)
        return float((np.abs(g["mean_p"] - g["rate"]) * g["n"]).sum() / N)

    rel_mk = overall_reliability(p_mk_2, y_2)
    rel_so = overall_reliability(p_solo_2, y_2)
    rel_bl = overall_reliability(p_blend_2, y_2)
    mar_mk = mean_abs_residual(p_mk_2, y_2)
    mar_so = mean_abs_residual(p_solo_2, y_2)
    mar_bl = mean_abs_residual(p_blend_2, y_2)

    print(f"\n  {'metric':<35} {'market':>10} {'solo':>10} {'blend':>10}")
    print(f"  {'-'*35} {'-'*10} {'-'*10} {'-'*10}")
    print(f"  {'Reliability  Σn(act-exp)²/N':<35} "
          f"{rel_mk:>10.5f} {rel_so:>10.5f} {rel_bl:>10.5f}")
    print(f"  {'Mean |act-exp|':<35} "
          f"{mar_mk:>10.5f} {mar_so:>10.5f} {mar_bl:>10.5f}")

    print(f"\n  Bins where each model is CLOSEST to actual rate:")
    print(f"  {'-'*35}")
    for k, v in closer_count.items():
        print(f"  {k:<35} {v:>3} / {len(bins)}")

    # Identify the bins where blend BEATS market (where deployment matters)
    print(f"\n{'='*112}")
    print("WHERE DOES BLEND BEAT MARKET? (per-bin residual comparison)")
    print(f"{'='*112}")
    print(f"\n  {'bin':<14}  {'mk_resid':>9} {'bl_resid':>9} {'improvement':>12}")
    print("  " + "-" * 55)
    for (lo, hi) in bins:
        mk = mk_bins.get((lo, hi))
        bl = bl_bins.get((lo, hi))
        if mk is None or bl is None:
            continue
        mk_resid = abs(mk["act"] - mk["exp"])
        bl_resid = abs(bl["act"] - bl["exp"])
        improvement = mk_resid - bl_resid  # positive = blend closer
        marker = "  ← blend wins" if improvement > 0 else ("  ← market wins"
                                                              if improvement < 0 else "  tie")
        print(f"  [{lo:.2f},{hi:.2f})  "
              f"{mk_resid:>+8.4f} {bl_resid:>+8.4f} "
              f"{improvement:>+11.4f}{marker}")

    # Reading guide
    print(f"\n{'='*112}\nREADING GUIDE\n{'='*112}")
    print(f"""
  - 'Reliability' = weighted mean squared residual; LOWER = better calibrated
    Benter's combined model would be very low (his Δρ²=+0.018 implies tight
    calibration). Ours: market {rel_mk:.5f}, blend {rel_bl:.5f}.

  - Per-bin: blend's residual should ideally be closer to 0 than market's
    in MOST bins. Our results show blend closer in {closer_count['blend']} of
    {sum(closer_count.values())} non-empty bins.

  - The bins where blend BEATS market are the deployment-relevant ones —
    those are the games where our model says "market is mispricing this"
    and is correct. The bins where market beats blend tell us where the
    model's confidence is wrong.

  - Z-score interpretation: |Z| < 2 is well-calibrated; |Z| ≥ 2 = systematic
    bias in that bin. Benter's combined Tables had mostly |Z| < 2.
""")
    return 0


if __name__ == "__main__":
    sys.exit(main())
