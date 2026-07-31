#!/usr/bin/env python3
"""Stress-test edge_vs_breakeven (frequency edge) across CatBoost seeds.

The PnL/\$ view can be Kelly-magnified by a tiny true edge. The HONEST
question is: at each threshold, does the bet side actually win MORE
OFTEN than the break-even rate (avg fill)? That's the calibration test
in Benter Tables 6/7 form.

Stress test: 7 CatBoost seeds × 7 thresholds. For each (seed, threshold)
report:
  n_bets, model_predicted_p, actual_freq, break_even, edge_vs_BE, Z

Then aggregate: which thresholds have the MOST CONSISTENT positive
edge_vs_BE across seeds? Those are the honest deployment candidates.

Run:
    python3 mlb/scripts/stress_test_frequency.py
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
TAKER_COST = 0.01
SEEDS = [42, 7, 99, 1, 137, 2024, 31415]
THRESHOLDS = [0.02, 0.03, 0.04, 0.05, 0.06, 0.08, 0.10]


def freq_metrics(p_blend, p_mk, y, threshold):
    """Compute Benter-style frequency metrics for one (seed, threshold)."""
    bets = []
    for i in range(len(y)):
        bl = float(p_blend[i]); mm = float(p_mk[i])
        eh = bl - mm; ea = -eh
        if eh >= threshold:
            won = int(y[i]); fill = mm + TAKER_COST; p_bl = bl
        elif ea >= threshold:
            won = 1 - int(y[i]); fill = (1 - mm) + TAKER_COST; p_bl = 1 - bl
        else:
            continue
        if fill >= 0.99 or fill <= 0.05:
            continue
        bets.append({"won": won, "fill": fill, "p_bl": p_bl})
    if not bets:
        return None
    n = len(bets)
    actual = np.mean([b["won"] for b in bets])
    avg_fill = np.mean([b["fill"] for b in bets])
    avg_p_bl = np.mean([b["p_bl"] for b in bets])
    edge = actual - avg_fill
    se = math.sqrt(avg_fill * (1 - avg_fill) / n) if 0 < avg_fill < 1 else 0
    z = edge / se if se > 0 else 0
    return {"n": n, "actual": actual, "break_even": avg_fill,
            "model_p": avg_p_bl, "edge_vs_be": edge, "z": z}


def run_walk_forward(seed):
    """Run the canonical walk-forward pipeline with given CatBoost seed."""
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
                                random_seed=seed)
    m.fit(train[feats].fillna(0).values, train["y"].values)
    p_pm_raw = m.predict_proba(pm[feats].fillna(0).values)[:, 1]
    p_mk_full = np.clip(pm["pm_p"].values, 1e-3, 1 - 1e-3)

    months = sorted(pm.ym.unique())
    cum_blend = np.full(len(pm), np.nan)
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
        p_ts = np.clip(iso.predict(p_pm_raw[ti]), 1 - CAP, CAP)
        cum_blend[ti] = np.clip(
            expit(a * logit(p_ts) + g_ * logit(p_mk_full[ti])),
            1e-3, 1 - 1e-3)

    keep = ~np.isnan(cum_blend)
    return cum_blend[keep], p_mk_full[keep], pm["y"].values[keep]


def main() -> int:
    print(f"Stress-testing frequency edge across {len(SEEDS)} CatBoost seeds ...",
          file=sys.stderr)

    # Per-(seed, threshold) results
    results = []  # list of {seed, threshold, n, actual, break_even, edge, z}
    for s in SEEDS:
        print(f"  seed={s} ...", file=sys.stderr)
        p_b, p_m, y = run_walk_forward(s)
        for thr in THRESHOLDS:
            m = freq_metrics(p_b, p_m, y, thr)
            if m:
                results.append({"seed": s, "threshold": thr, **m})

    df = pd.DataFrame(results)

    # =====================================================================
    # Per-threshold summary across seeds
    # =====================================================================
    print(f"\n{'='*100}")
    print("FREQUENCY EDGE BY THRESHOLD (across 7 CatBoost seeds)")
    print(f"{'='*100}")
    print(f"{'thresh':>7}  {'mean_n':>7}  {'mean_actual':>11}  "
          f"{'mean_BE':>9}  {'mean_edge':>10}  {'std_edge':>9}  "
          f"{'P(edge>0)':>10}  {'mean_Z':>7}")
    print("-" * 100)
    for thr in THRESHOLDS:
        sub = df[df["threshold"] == thr]
        if len(sub) == 0:
            continue
        p_pos = (sub["edge_vs_be"] > 0).mean()
        print(f"  {thr:.2f}    {sub['n'].mean():>6.0f}      "
              f"{sub['actual'].mean():>9.4f}    "
              f"{sub['break_even'].mean():>7.4f}    "
              f"{sub['edge_vs_be'].mean():>+9.4f}    "
              f"{sub['edge_vs_be'].std():>7.4f}    "
              f"{p_pos:>9.2f}    "
              f"{sub['z'].mean():>+6.2f}")
    print()
    print("  Reading: P(edge>0) = fraction of seeds where edge_vs_BE was positive")
    print("           mean_Z = mean of per-seed Z scores (vs 0 break-even)")

    # =====================================================================
    # Per-(seed, threshold) detail
    # =====================================================================
    print(f"\n{'='*100}")
    print("PER-SEED DETAIL: edge_vs_BE at each threshold")
    print(f"{'='*100}")
    pivot = df.pivot(index="seed", columns="threshold", values="edge_vs_be")
    print(pivot.to_string(float_format=lambda x: f"{x*100:+.2f}%"))

    # =====================================================================
    # Diagnosis
    # =====================================================================
    print(f"\n{'='*100}")
    print("WHICH THRESHOLDS ARE MOST RELIABLE?")
    print(f"{'='*100}")
    summary = df.groupby("threshold").agg(
        mean_n=("n", "mean"),
        mean_edge=("edge_vs_be", "mean"),
        std_edge=("edge_vs_be", "std"),
        p_pos=("edge_vs_be", lambda s: (s > 0).mean()),
        mean_z=("z", "mean"),
    ).reset_index()
    # "Reliability score" = mean_edge × p_pos (positive AND consistent)
    summary["reliability"] = summary["mean_edge"] * summary["p_pos"]
    summary = summary.sort_values("reliability", ascending=False)
    print("Ranked by reliability (mean_edge × P(edge>0)):")
    print(summary.to_string(index=False, float_format=lambda x: f"{x:.4f}"))

    return 0


if __name__ == "__main__":
    sys.exit(main())
