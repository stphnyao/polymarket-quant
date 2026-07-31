#!/usr/bin/env python3
"""Slice the SC2 v0 panel by PM market volume to test the
'thin-markets-are-less-efficient' hypothesis. Uses the rating_only
feature set per the 2026-05-17 ablation finding.

Splits S2+S3 PM-covered matches into terciles by pm_volume_num and
reports Δρ² per slice. If thin markets dominate the edge, the bottom
tercile should dwarf the top tercile.
"""
from __future__ import annotations

import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import expit, logit
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.isotonic import IsotonicRegression

ROOT = Path(__file__).resolve().parent.parent
SCRIPTS_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPTS_DIR))
from benter_seasonal_eval import (   # type: ignore
    assemble_features, partition,
    fit_alpha_gamma, compute_delta_rho2, bootstrap_delta_rho2,
    CAP, EPS,
)

warnings.filterwarnings("ignore")

# Per-ablation winner: keep only the 7 aligulac rating features
RATING_FEATURES = [
    "rt1_rating", "rt2_rating", "rating_diff",
    "rt1_matchup_rating", "rt2_matchup_rating", "rating_diff_matchup",
    "dev_max",
]


def slice_eval():
    df = assemble_features()
    s1, s2, s3 = partition(df)
    bulk = pd.concat([s2, s3], ignore_index=True)
    print(f"\n  bulk panel: {len(bulk)}  median vol=${bulk.pm_volume_num.median():.0f}  "
          f"max vol=${bulk.pm_volume_num.max():.0f}")

    # Train once on S1 with the rating-only feature set
    Xtr = s1[RATING_FEATURES].values
    ytr = s1.won_by_p1.astype(int).values
    et = ExtraTreesClassifier(
        n_estimators=300, max_depth=10, min_samples_leaf=20,
        n_jobs=-1, random_state=42).fit(Xtr, ytr)

    # Calibrate iso + α/γ on S2 only
    X2 = s2[RATING_FEATURES].values
    y2 = s2.won_by_p1.astype(int).values
    p_fund_2 = et.predict_proba(X2)[:, 1]
    iso = IsotonicRegression(out_of_bounds="clip").fit(p_fund_2, y2)
    p_cal_2 = np.clip(iso.predict(p_fund_2), 1 - CAP, CAP)
    p_pm_2 = np.clip(s2.p_pm_p1.astype(float).values, EPS, 1 - EPS)
    a, g, *_ = fit_alpha_gamma(p_cal_2, p_pm_2, y2, n_bootstrap=100)
    print(f"  rating_only α={a:+.3f}  γ={g:+.3f}")

    # Score full bulk with the frozen blend
    Xb = bulk[RATING_FEATURES].values
    yb = bulk.won_by_p1.astype(int).values
    p_fund_b = et.predict_proba(Xb)[:, 1]
    p_cal_b = np.clip(iso.predict(p_fund_b), 1 - CAP, CAP)
    p_pm_b = np.clip(bulk.p_pm_p1.astype(float).values, EPS, 1 - EPS)
    p_blend_b = np.clip(
        expit(a * logit(np.clip(p_cal_b, EPS, 1-EPS)) + g * logit(p_pm_b)),
        EPS, 1 - EPS)

    # Volume-tercile split
    bulk = bulk.copy()
    bulk["p_pm"] = p_pm_b
    bulk["p_blend"] = p_blend_b
    bulk["y"] = yb
    # Use volumeNum quantiles; drop 0-volume just in case
    nonzero_mask = bulk.pm_volume_num > 0
    qs = bulk.loc[nonzero_mask, "pm_volume_num"].quantile([0.33, 0.66]).values
    print(f"  vol terciles split at: ${qs[0]:.0f}, ${qs[1]:.0f}\n")

    def _slice_label(v):
        if v <= 0: return "zero"
        if v < qs[0]: return f"low  (≤${qs[0]:.0f})"
        if v < qs[1]: return f"mid  (${qs[0]:.0f}–${qs[1]:.0f})"
        return f"high (>${qs[1]:.0f})"
    bulk["slice"] = bulk.pm_volume_num.apply(_slice_label)

    # Per-slice Δρ²
    print(f"  {'slice':<22} {'n':>4} {'mean$':>9} "
          f"{'Δρ²':>9} {'95% CI':>22} {'p_pm acc':>10} {'blend acc':>10} {'disagree':>10}")
    for slc, sub in bulk.groupby("slice", sort=False):
        if len(sub) < 3:
            continue
        p_pm = sub.p_pm.values
        p_blend = sub.p_blend.values
        y = sub.y.values
        _, _, d_rho2 = compute_delta_rho2(p_pm, p_blend, y)
        d_lo, d_hi = bootstrap_delta_rho2(p_pm, p_blend, y, n_boot=200)
        disagree = (np.sign(p_pm - 0.5) != np.sign(p_blend - 0.5)).mean()
        pm_acc = (np.where(p_pm > 0.5, 1, 0) == y).mean()
        bl_acc = (np.where(p_blend > 0.5, 1, 0) == y).mean()
        print(f"  {slc:<22} {len(sub):>4d} ${sub.pm_volume_num.mean():>7.0f}  "
              f"{d_rho2:>+8.4f}  [{d_lo:>+6.3f}, {d_hi:>+6.3f}]  "
              f"{pm_acc:>9.3f} {bl_acc:>10.3f} {disagree:>10.3f}")


def main() -> int:
    print(f"\n{'='*100}")
    print(f"  SC2 v0 — volume-tercile slice (rating_only feature set, n=7)")
    print(f"{'='*100}")
    slice_eval()
    return 0


if __name__ == "__main__":
    sys.exit(main())
