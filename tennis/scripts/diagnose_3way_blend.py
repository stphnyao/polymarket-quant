#!/usr/bin/env python3
"""3-way log-pool experiment: split the fundamental model into a rating
sub-model and an "everything else" sub-model, blend both with the market.

p_blend = σ( α·logit(p_other) + β·logit(p_rating) + γ·logit(p_pm) )

Rationale (Benter 1994's original multi-model architecture):
  - Force the non-rating features to find signal orthogonal to Elo
  - Let the blend weight rating influence dynamically via β
  - Iso-calibrate each sub-model independently before pooling

A/B vs the current 2-way blend baseline. Track:
  - α, β, γ + CI95
  - α-CI and β-CI gates (both must exclude 0 for a real 3-component edge)
  - Δρ² bulk (vs market) and on WTA Clay
  - Disagreement hit rate (the diagnostic smoking gun)
"""

from __future__ import annotations

import argparse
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
sys.path.insert(0, str(ROOT / "scripts"))

from benter_seasonal_eval import (  # noqa: E402
    assemble_features, partition, _impute_and_drop,
    FEATURES as ALL_FEATURES, fit_alpha_gamma, compute_delta_rho2, EPS, CAP,
)

warnings.filterwarnings("ignore")

# "Rating" features — everything that's a snapshot of long-term relative skill.
RATING_FEATURES = [
    "elo_overall_diff", "elo_surf_diff",
    "elo_surf_p1", "elo_surf_p2",
    "n_surf_min", "n_overall_min",
    "rank_log_diff", "p1_rank", "p2_rank",
]

# "Other" features = everything else (form, h2h, fatigue, serve, composites,
# injury proxy, surface/context indicators).
OTHER_FEATURES = [f for f in ALL_FEATURES if f not in RATING_FEATURES]


def neg_ll_3way(params, lf_other, lf_rating, lf_market, y):
    a, b, g = params
    p = expit(a * lf_other + b * lf_rating + g * lf_market)
    p = np.clip(p, EPS, 1 - EPS)
    return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))


def fit_abg(p_other, p_rating, p_market, y, n_bootstrap=200, seed=42):
    """Fit α, β, γ on Sample 2 via Nelder-Mead with bootstrap CI on α and β."""
    lf_o = logit(np.clip(p_other,  EPS, 1-EPS))
    lf_r = logit(np.clip(p_rating, EPS, 1-EPS))
    lf_m = logit(np.clip(p_market, EPS, 1-EPS))
    res = minimize(neg_ll_3way, [0.0, 0.0, 1.0],
                   args=(lf_o, lf_r, lf_m, y), method="Nelder-Mead")
    a, b, g = float(res.x[0]), float(res.x[1]), float(res.x[2])
    rng = np.random.default_rng(seed)
    a_boots, b_boots = [], []
    n = len(y)
    for _ in range(n_bootstrap):
        idx = rng.integers(0, n, n)
        rb = minimize(neg_ll_3way, [0.0, 0.0, 1.0],
                      args=(lf_o[idx], lf_r[idx], lf_m[idx], y[idx]),
                      method="Nelder-Mead",
                      options={"maxiter": 200, "xatol": 1e-3})
        a_boots.append(rb.x[0]); b_boots.append(rb.x[1])
    a_lo, a_hi = float(np.percentile(a_boots, 2.5)), float(np.percentile(a_boots, 97.5))
    b_lo, b_hi = float(np.percentile(b_boots, 2.5)), float(np.percentile(b_boots, 97.5))
    return a, b, g, (a_lo, a_hi), (b_lo, b_hi)


def fit_pipeline(tour: str):
    df = assemble_features(tour)
    s1, s2, s3 = partition(df)
    s1 = _impute_and_drop(s1, ALL_FEATURES)
    s2 = _impute_and_drop(s2, ALL_FEATURES + ["p_pm_p1"]).dropna(subset=["p_pm_p1"])
    s3 = _impute_and_drop(s3, ALL_FEATURES + ["p_pm_p1"]).dropna(subset=["p_pm_p1"])

    y1 = s1["won_by_p1"].to_numpy()
    y2 = s2["won_by_p1"].to_numpy()
    y3 = s3["won_by_p1"].to_numpy()
    p_pm_2 = s2["p_pm_p1"].to_numpy().clip(EPS, 1-EPS)
    p_pm_3 = s3["p_pm_p1"].to_numpy().clip(EPS, 1-EPS)

    # --- TWO-WAY (current baseline) ---
    X1_all = s1[ALL_FEATURES].to_numpy()
    X2_all = s2[ALL_FEATURES].to_numpy()
    X3_all = s3[ALL_FEATURES].to_numpy()
    et_all = ExtraTreesClassifier(n_estimators=500, max_depth=6,
                                    min_samples_leaf=30, max_features="sqrt",
                                    random_state=42, n_jobs=-1)
    et_all.fit(X1_all, y1)
    p2_raw_a = et_all.predict_proba(X2_all)[:, 1]
    p3_raw_a = et_all.predict_proba(X3_all)[:, 1]
    iso_a = IsotonicRegression(out_of_bounds="clip").fit(p2_raw_a, y2)
    p2_cal_a = np.clip(iso_a.predict(p2_raw_a), 1-CAP, CAP)
    p3_cal_a = np.clip(iso_a.predict(p3_raw_a), 1-CAP, CAP)
    a2, g2, a2_lo, a2_hi = fit_alpha_gamma(p2_cal_a, p_pm_2, y2, n_bootstrap=200)
    p3_blend_2way = expit(a2*logit(p3_cal_a) + g2*logit(p_pm_3))

    # --- THREE-WAY (proposed) ---
    X1_other = s1[OTHER_FEATURES].to_numpy()
    X2_other = s2[OTHER_FEATURES].to_numpy()
    X3_other = s3[OTHER_FEATURES].to_numpy()
    X1_rate  = s1[RATING_FEATURES].to_numpy()
    X2_rate  = s2[RATING_FEATURES].to_numpy()
    X3_rate  = s3[RATING_FEATURES].to_numpy()

    et_other = ExtraTreesClassifier(n_estimators=500, max_depth=6,
                                      min_samples_leaf=30, max_features="sqrt",
                                      random_state=42, n_jobs=-1)
    et_other.fit(X1_other, y1)
    p2_raw_o = et_other.predict_proba(X2_other)[:, 1]
    p3_raw_o = et_other.predict_proba(X3_other)[:, 1]
    iso_o = IsotonicRegression(out_of_bounds="clip").fit(p2_raw_o, y2)
    p2_cal_o = np.clip(iso_o.predict(p2_raw_o), 1-CAP, CAP)
    p3_cal_o = np.clip(iso_o.predict(p3_raw_o), 1-CAP, CAP)

    et_rate = ExtraTreesClassifier(n_estimators=500, max_depth=4,
                                    min_samples_leaf=30, max_features="sqrt",
                                    random_state=42, n_jobs=-1)
    et_rate.fit(X1_rate, y1)
    p2_raw_r = et_rate.predict_proba(X2_rate)[:, 1]
    p3_raw_r = et_rate.predict_proba(X3_rate)[:, 1]
    iso_r = IsotonicRegression(out_of_bounds="clip").fit(p2_raw_r, y2)
    p2_cal_r = np.clip(iso_r.predict(p2_raw_r), 1-CAP, CAP)
    p3_cal_r = np.clip(iso_r.predict(p3_raw_r), 1-CAP, CAP)

    a3, b3, g3, (a3_lo, a3_hi), (b3_lo, b3_hi) = fit_abg(
        p2_cal_o, p2_cal_r, p_pm_2, y2, n_bootstrap=200)
    p3_blend_3way = expit(a3*logit(p3_cal_o) + b3*logit(p3_cal_r)
                          + g3*logit(p_pm_3))

    return {
        "s3": s3, "y3": y3, "p_pm_3": p_pm_3,
        "p3_blend_2way": p3_blend_2way,
        "p3_blend_3way": p3_blend_3way,
        "p3_other_cal": p3_cal_o,
        "p3_rating_cal": p3_cal_r,
        "two_way": {"a": a2, "g": g2, "a_lo": a2_lo, "a_hi": a2_hi},
        "three_way": {"a": a3, "b": b3, "g": g3,
                        "a_lo": a3_lo, "a_hi": a3_hi,
                        "b_lo": b3_lo, "b_hi": b3_hi},
    }


def disagreement_hit(p_blend, p_pm, y) -> tuple[int, float, int, float]:
    blend_side = (p_blend > 0.5).astype(int)
    market_side = (p_pm > 0.5).astype(int)
    same_side = (blend_side == market_side)
    diff_side = ~same_side
    n_agree = int(same_side.sum())
    n_disagree = int(diff_side.sum())
    if n_agree:
        ym = y[same_side]; sx = blend_side[same_side]
        hit_agree = float(np.where(sx == 1, ym, 1 - ym).mean())
    else:
        hit_agree = float("nan")
    if n_disagree:
        ym = y[diff_side]; sx = blend_side[diff_side]
        hit_disagree = float(np.where(sx == 1, ym, 1 - ym).mean())
    else:
        hit_disagree = float("nan")
    return n_agree, hit_agree, n_disagree, hit_disagree


def evaluate(tour: str) -> None:
    print(f"\n{'='*84}\n  TOUR: {tour.upper()} — 2-way vs 3-way blend\n{'='*84}")
    out = fit_pipeline(tour)
    s3 = out["s3"]; y3 = out["y3"]; p_pm = out["p_pm_3"]
    p2 = out["p3_blend_2way"]; p3 = out["p3_blend_3way"]

    print(f"\n  2-way: α={out['two_way']['a']:+.3f} "
            f"[{out['two_way']['a_lo']:+.3f}, {out['two_way']['a_hi']:+.3f}] "
            f"γ={out['two_way']['g']:+.3f}")
    print(f"  3-way: α(other)={out['three_way']['a']:+.3f} "
            f"[{out['three_way']['a_lo']:+.3f}, {out['three_way']['a_hi']:+.3f}]  "
            f"β(rate)={out['three_way']['b']:+.3f} "
            f"[{out['three_way']['b_lo']:+.3f}, {out['three_way']['b_hi']:+.3f}]  "
            f"γ(mkt)={out['three_way']['g']:+.3f}")

    # Bulk Δρ²
    _, _, drho2 = compute_delta_rho2(p_pm, p2, y3)
    _, _, drho3 = compute_delta_rho2(p_pm, p3, y3)

    # WTA Clay segment (only meaningful for WTA but cheap to compute)
    clay = (s3.surface == "Clay").to_numpy()
    drho2_clay = compute_delta_rho2(p_pm[clay], p2[clay], y3[clay])[2] if clay.sum() >= 20 else np.nan
    drho3_clay = compute_delta_rho2(p_pm[clay], p3[clay], y3[clay])[2] if clay.sum() >= 20 else np.nan
    # big_fav
    bf = p_pm >= 0.8
    drho2_bf = compute_delta_rho2(p_pm[bf], p2[bf], y3[bf])[2] if bf.sum() >= 20 else np.nan
    drho3_bf = compute_delta_rho2(p_pm[bf], p3[bf], y3[bf])[2] if bf.sum() >= 20 else np.nan

    print(f"\n  {'metric':<32} {'2-way':>10} {'3-way':>10} {'Δ':>10}")
    print(f"  {'Δρ² bulk':<32} {drho2:>+10.4f} {drho3:>+10.4f} {drho3-drho2:>+10.4f}")
    print(f"  {'Δρ² Clay':<32} {drho2_clay:>+10.4f} {drho3_clay:>+10.4f} {drho3_clay-drho2_clay:>+10.4f}")
    print(f"  {'Δρ² big_fav (p_pm≥0.8)':<32} {drho2_bf:>+10.4f} {drho3_bf:>+10.4f} {drho3_bf-drho2_bf:>+10.4f}")

    na, ha, nd, hd = disagreement_hit(p2, p_pm, y3)
    print(f"\n  2-way disagree: n={nd} hit={hd*100:.1f}% | agree: n={na} hit={ha*100:.1f}%")
    na, ha, nd, hd = disagreement_hit(p3, p_pm, y3)
    print(f"  3-way disagree: n={nd} hit={hd*100:.1f}% | agree: n={na} hit={ha*100:.1f}%")

    # Edge-magnitude disagreement table (3-way only)
    blend_side = (p3 > 0.5).astype(int)
    market_side = (p_pm > 0.5).astype(int)
    diff_side = blend_side != market_side
    edge = p3 - p_pm
    print(f"\n  3-way disagreement by edge magnitude:")
    for lo, hi, name in [(0.06, 0.10, "0.06–0.10"),
                          (0.10, 0.20, "0.10–0.20"),
                          (0.20, 1.00, ">0.20")]:
        m = diff_side & (np.abs(edge) >= lo) & (np.abs(edge) < hi)
        n = int(m.sum())
        if not n:
            continue
        sx = blend_side[m]; ym = y3[m]
        hit = float(np.where(sx == 1, ym, 1 - ym).mean())
        print(f"    edge {name:<10} n={n:>3} hit={hit*100:.1f}%")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--tour", choices=("atp", "wta", "both"), default="both")
    args = ap.parse_args()
    tours = ("atp", "wta") if args.tour == "both" else (args.tour,)
    for t in tours:
        evaluate(t)
    print(f"\n  RATING_FEATURES ({len(RATING_FEATURES)}): {RATING_FEATURES}")
    print(f"  OTHER_FEATURES count: {len(OTHER_FEATURES)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
