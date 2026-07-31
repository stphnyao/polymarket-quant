#!/usr/bin/env python3
"""Feature-group ablation for the SC2 v0 baseline.

For each ablation config (a feature-group dropped from the full 25-feature
set), runs the same Sample 1/2/3 pipeline as benter_seasonal_eval.py and
prints Δρ². Lets us measure how much of the +0.126 bulk Δρ² is carried
by each feature group.

Ablation groups:
  base                  — full 25 features (baseline)
  no_matchup_rating     — drop rt{1,2}_matchup_rating, rating_diff_matchup
  no_overall_rating     — drop rt{1,2}_rating, rating_diff
  no_any_rating         — drop ALL aligulac rating features (both groups)
  no_form               — drop winrate / matchup_winrate / streak / career
  no_h2h                — drop h2h_*
  no_context            — drop mirror, bo_canon, is_premier_strict, offline
  rating_only           — keep ONLY the 7 aligulac rating features

Results table goes to stdout in markdown; also written to
sc2/data/historical/ablation_v0.csv for the dashboard / memory.
"""
from __future__ import annotations

import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit, logit
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.isotonic import IsotonicRegression
from sklearn.metrics import log_loss

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data" / "historical"
SCRIPTS_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPTS_DIR))
from benter_seasonal_eval import (   # type: ignore
    FEATURES, assemble_features, partition,
    fit_alpha_gamma, compute_delta_rho2, bootstrap_delta_rho2,
    CAP, EPS,
)

warnings.filterwarnings("ignore")

GROUPS = {
    "rating_matchup":  ["rt1_matchup_rating", "rt2_matchup_rating",
                          "rating_diff_matchup"],
    "rating_overall":  ["rt1_rating", "rt2_rating", "rating_diff",
                          "dev_max"],
    "form":            ["winrate_l30_p1", "winrate_l30_p2",
                          "winrate_l90_p1", "winrate_l90_p2",
                          "matchup_winrate_l90_p1", "matchup_winrate_l90_p2",
                          "days_since_last_match_p1", "days_since_last_match_p2",
                          "current_streak_p1", "current_streak_p2",
                          "career_winrate_p1", "career_winrate_p2"],
    "h2h":             ["h2h_p1_winrate", "h2h_total_matches"],
    "context":         ["mirror", "bo_canon", "is_premier_strict",
                          "offline_int"],
}


def _features_for(config: str) -> list[str]:
    base = list(FEATURES)
    if config == "base":
        return base
    if config == "rating_only":
        return GROUPS["rating_matchup"] + GROUPS["rating_overall"]
    if config == "no_any_rating":
        drop = set(GROUPS["rating_matchup"]) | set(GROUPS["rating_overall"])
    elif config.startswith("no_"):
        key = config[3:]  # e.g. "no_form" → "form"
        # Map aliases used in the table
        alias = {
            "matchup_rating": "rating_matchup",
            "overall_rating": "rating_overall",
        }
        key = alias.get(key, key)
        if key not in GROUPS:
            raise ValueError(f"unknown ablation key: {config!r}")
        drop = set(GROUPS[key])
    else:
        raise ValueError(f"unknown config: {config!r}")
    return [f for f in base if f not in drop]


def evaluate(config: str, df: pd.DataFrame) -> dict:
    feats = _features_for(config)
    s1, s2, s3 = partition(df)
    X1 = s1[feats].values
    y1 = s1.won_by_p1.astype(int).values

    et = ExtraTreesClassifier(
        n_estimators=300, max_depth=10, min_samples_leaf=20,
        n_jobs=-1, random_state=42)
    et.fit(X1, y1)

    X2 = s2[feats].values
    y2 = s2.won_by_p1.astype(int).values
    p_fund_2 = et.predict_proba(X2)[:, 1]
    iso = IsotonicRegression(out_of_bounds="clip").fit(p_fund_2, y2)
    p_cal_2 = np.clip(iso.predict(p_fund_2), 1 - CAP, CAP)
    p_pm_2 = np.clip(s2.p_pm_p1.astype(float).values, EPS, 1 - EPS)
    a, g, a_lo, a_hi, g_lo, g_hi = fit_alpha_gamma(
        p_cal_2, p_pm_2, y2, n_bootstrap=200)

    X3 = s3[feats].values
    y3 = s3.won_by_p1.astype(int).values
    p_fund_3 = et.predict_proba(X3)[:, 1]
    p_cal_3 = np.clip(iso.predict(p_fund_3), 1 - CAP, CAP)
    p_pm_3 = np.clip(s3.p_pm_p1.astype(float).values, EPS, 1 - EPS)
    p_blend_3 = np.clip(
        expit(a * logit(np.clip(p_cal_3, EPS, 1-EPS)) + g * logit(p_pm_3)),
        EPS, 1 - EPS)
    _, _, d_rho2_s3 = compute_delta_rho2(p_pm_3, p_blend_3, y3)
    d_lo_s3, d_hi_s3 = bootstrap_delta_rho2(p_pm_3, p_blend_3, y3, n_boot=200)

    bulk = pd.concat([s2, s3], ignore_index=True)
    Xb = bulk[feats].values
    yb = bulk.won_by_p1.astype(int).values
    p_fund_b = et.predict_proba(Xb)[:, 1]
    p_cal_b = np.clip(iso.predict(p_fund_b), 1 - CAP, CAP)
    p_pm_b = np.clip(bulk.p_pm_p1.astype(float).values, EPS, 1 - EPS)
    p_blend_b = np.clip(
        expit(a * logit(np.clip(p_cal_b, EPS, 1-EPS)) + g * logit(p_pm_b)),
        EPS, 1 - EPS)
    _, _, d_rho2_b = compute_delta_rho2(p_pm_b, p_blend_b, yb)
    d_lo_b, d_hi_b = bootstrap_delta_rho2(p_pm_b, p_blend_b, yb, n_boot=200)

    return {
        "config": config,
        "n_features": len(feats),
        "alpha": a,
        "alpha_lo": a_lo, "alpha_hi": a_hi,
        "gamma": g,
        "gamma_lo": g_lo, "gamma_hi": g_hi,
        "d_rho2_s3": d_rho2_s3,
        "d_rho2_s3_lo": d_lo_s3, "d_rho2_s3_hi": d_hi_s3,
        "d_rho2_bulk": d_rho2_b,
        "d_rho2_bulk_lo": d_lo_b, "d_rho2_bulk_hi": d_hi_b,
    }


def main() -> int:
    print(f"\n{'='*92}")
    print(f"  SC2 v0 ablation — Δρ² by feature group drop")
    print(f"{'='*92}")
    df = assemble_features()
    print(f"  base panel: {len(df):,} aligulac, {int(df.p_pm_p1.notna().sum())} PM-covered\n")

    configs = ["base", "no_matchup_rating", "no_overall_rating",
                 "no_any_rating", "no_form", "no_h2h", "no_context",
                 "rating_only"]
    rows = []
    for c in configs:
        r = evaluate(c, df)
        rows.append(r)
        print(f"  {c:<22} n_feat={r['n_features']:>2}  "
              f"α={r['alpha']:+.3f} [{r['alpha_lo']:+.2f}, {r['alpha_hi']:+.2f}]  "
              f"γ={r['gamma']:+.3f} [{r['gamma_lo']:+.2f}, {r['gamma_hi']:+.2f}]  "
              f"S3 Δρ²={r['d_rho2_s3']:+.4f}  "
              f"bulk Δρ²={r['d_rho2_bulk']:+.4f} "
              f"[{r['d_rho2_bulk_lo']:+.4f}, {r['d_rho2_bulk_hi']:+.4f}]")

    out_csv = DATA / "ablation_v0.csv"
    pd.DataFrame(rows).to_csv(out_csv, index=False)
    print(f"\n  wrote {out_csv}")

    # Quick analysis: which drop hurts the most?
    base_row = next(r for r in rows if r["config"] == "base")
    print(f"\n  Δ(bulk Δρ²) vs base ({base_row['d_rho2_bulk']:+.4f}):")
    for r in rows:
        if r["config"] == "base":
            continue
        delta = r["d_rho2_bulk"] - base_row["d_rho2_bulk"]
        print(f"    {r['config']:<22} {delta:+.4f}  "
              f"{'★ helps' if delta > 0 else '✗ hurts' if delta < -0.01 else '~ neutral'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
