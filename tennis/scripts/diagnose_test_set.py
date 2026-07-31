#!/usr/bin/env python3
"""Test-set diagnostic deep-dive.

Per tour, fits the production ExtraTrees + iso + α/γ pipeline and then dumps:
  1. Calibration table (10 bins) — predicted vs actual win rate
  2. Residual by segment (tier, surface, round, rank gap, age gap, h2h
     history, market band, injury flag) — mean residual + Z-stat
  3. Disagreement profitability — when blend disagrees with market on
     side, who's right? (the core "Tables 6/7" Benter check)
  4. ExtraTrees impurity-based feature importance with std
  5. Worst-error specific matches (top 10 per tour)

Run:
    python3 tennis/scripts/diagnose_test_set.py
    python3 tennis/scripts/diagnose_test_set.py --tour wta
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import expit, logit
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.isotonic import IsotonicRegression

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))

from benter_seasonal_eval import (  # noqa: E402
    assemble_features, partition, _impute_and_drop,
    FEATURES, fit_alpha_gamma, EPS, CAP,
)

pd.set_option("display.float_format", lambda v: f"{v:+.4f}")
pd.set_option("display.width", 140)
pd.set_option("display.max_columns", 30)


def fit_pipeline(tour: str):
    df = assemble_features(tour)
    s1, s2, s3 = partition(df)
    s1 = _impute_and_drop(s1, FEATURES)
    s2 = _impute_and_drop(s2, FEATURES + ["p_pm_p1"]).dropna(subset=["p_pm_p1"])
    s3 = _impute_and_drop(s3, FEATURES + ["p_pm_p1"]).dropna(subset=["p_pm_p1"])

    X1, y1 = s1[FEATURES].to_numpy(), s1["won_by_p1"].to_numpy()
    X2, y2 = s2[FEATURES].to_numpy(), s2["won_by_p1"].to_numpy()
    X3, y3 = s3[FEATURES].to_numpy(), s3["won_by_p1"].to_numpy()
    p_pm_2 = s2["p_pm_p1"].to_numpy().clip(EPS, 1-EPS)
    p_pm_3 = s3["p_pm_p1"].to_numpy().clip(EPS, 1-EPS)

    et = ExtraTreesClassifier(
        n_estimators=500, max_depth=6, min_samples_leaf=30,
        max_features="sqrt", random_state=42, n_jobs=-1)
    et.fit(X1, y1)
    p2_raw = et.predict_proba(X2)[:, 1]
    p3_raw = et.predict_proba(X3)[:, 1]
    iso = IsotonicRegression(out_of_bounds="clip").fit(p2_raw, y2)
    p2_cal = np.clip(iso.predict(p2_raw), 1-CAP, CAP)
    p3_cal = np.clip(iso.predict(p3_raw), 1-CAP, CAP)
    a, g, _, _ = fit_alpha_gamma(p2_cal, p_pm_2, y2, n_bootstrap=200)
    p3_blend = expit(a*logit(p3_cal) + g*logit(p_pm_3))

    return s3, p_pm_3, p3_cal, p3_blend, y3, a, g, et


def calibration_table(s3, p_blend, y, n_bins: int = 10) -> pd.DataFrame:
    bins = np.linspace(0, 1, n_bins + 1)
    df = pd.DataFrame({"p": p_blend, "y": y})
    df["bin"] = pd.cut(df["p"], bins=bins, include_lowest=True)
    g = df.groupby("bin", observed=True).agg(
        n=("y", "size"),
        actual=("y", "mean"),
        predicted=("p", "mean"),
    ).reset_index()
    g["delta"] = g["predicted"] - g["actual"]
    # Z-stat for binomial deviation
    g["z"] = (g["actual"] - g["predicted"]) / np.sqrt(
        g["predicted"] * (1 - g["predicted"]) / g["n"].clip(lower=1))
    return g


def residual_by_segment(s3, p_blend, p_pm, y) -> pd.DataFrame:
    """For each segment definition, report n, mean |residual|, blend-Brier,
    market-Brier, and the diff (negative = blend better)."""
    res_blend = (p_blend - y) ** 2
    res_market = (p_pm - y) ** 2

    rows = []
    def _add(name, mask):
        m = np.asarray(mask)
        n = int(m.sum())
        if n < 10:
            return
        rows.append({
            "segment": name, "n": n,
            "blend_brier": float(res_blend[m].mean()),
            "market_brier": float(res_market[m].mean()),
            "diff": float(res_blend[m].mean() - res_market[m].mean()),
            "mean_residual": float((p_blend[m] - y[m]).mean()),  # bias direction
        })

    _add("all", np.ones(len(y), dtype=bool))
    # Tournament tier
    for lvl in ("G", "M", "PM", "P", "A", "I", "F", "D", "O"):
        _add(f"level={lvl}", (s3.tourney_level == lvl).to_numpy())
    # Surface
    for surf in ("Hard", "Clay", "Grass"):
        _add(f"surface={surf}", (s3.surface == surf).to_numpy())
    # Round
    for rnd in ("R128", "R64", "R32", "R16", "QF", "SF", "F"):
        _add(f"round={rnd}", (s3["round"] == rnd).to_numpy())
    # Rank gap (using p1_rank - p2_rank; positive = p1 higher-ranked-number = worse)
    rk_diff = (s3["p2_rank"].fillna(999) - s3["p1_rank"].fillna(999)).to_numpy()
    _add("rank_diff > +50 (p1 favored)", rk_diff > 50)
    _add("rank_diff -50..+50 (close)",  (rk_diff >= -50) & (rk_diff <= 50))
    _add("rank_diff < -50 (p2 favored)", rk_diff < -50)
    # Age gap
    age_diff = (s3["p1_age"] - s3["p2_age"]).to_numpy()
    _add("age_diff > +3y (p1 older)", age_diff > 3)
    _add("age_diff -3..+3 (similar)", (age_diff >= -3) & (age_diff <= 3))
    _add("age_diff < -3y (p1 younger)", age_diff < -3)
    # H2H history
    h2h_n = s3["h2h_n_total"].fillna(0).to_numpy()
    _add("h2h_n_total=0 (no prior)", h2h_n == 0)
    _add("h2h_n_total>=3 (familiar)", h2h_n >= 3)
    # Market bands
    _add("p_pm < 0.3 (heavy underdog)", p_pm < 0.3)
    _add("p_pm 0.3-0.5",                (p_pm >= 0.3) & (p_pm < 0.5))
    _add("p_pm 0.5-0.7",                (p_pm >= 0.5) & (p_pm < 0.7))
    _add("p_pm 0.7-0.9",                (p_pm >= 0.7) & (p_pm < 0.9))
    _add("p_pm >= 0.9 (heavy favorite)",p_pm >= 0.9)
    # Injury flags (any side)
    inj_any = ((s3["decay_ret_p1"].fillna(0) > 0)
                 | (s3["decay_ret_p2"].fillna(0) > 0)
                 | (s3["decay_wo_p1"].fillna(0) > 0)
                 | (s3["decay_wo_p2"].fillna(0) > 0)).to_numpy()
    _add("any injury flag (decay>0)", inj_any)
    _add("no injury flag",            ~inj_any)
    # Recent form spread (large h2h gap)
    return pd.DataFrame(rows).sort_values("diff")


def disagreement_table(p_pm, p_blend, y) -> pd.DataFrame:
    """The core 'Tables 6/7' Benter check: when blend deviates from market,
    who's right?"""
    # Define "blend prefers p1" = p_blend > 0.5; "market prefers p1" = p_pm > 0.5
    blend_side = (p_blend > 0.5).astype(int)
    market_side = (p_pm > 0.5).astype(int)
    same_side = (blend_side == market_side)
    diff_side = ~same_side

    rows = []
    def _add(name, mask, side):
        n = int(mask.sum())
        if n < 5:
            return
        # "Hit rate" defined as: when the model picks side X, does X win?
        # side here is the side blend picks (1 = p1, 0 = p2)
        # → actual win on side X = (y if side==1) or (1-y if side==0)
        ym = y[mask]
        sx = side[mask]
        hit = np.where(sx == 1, ym, 1 - ym).mean()
        rows.append({"case": name, "n": n, "blend_hit_rate": hit})

    _add("agree (same side)", same_side, blend_side)
    _add("disagree", diff_side, blend_side)
    # By edge magnitude (only on disagreement)
    edge = p_blend - p_pm
    for lo, hi, name in [(0.06, 0.10, "disagree edge 0.06-0.10"),
                          (0.10, 0.20, "disagree edge 0.10-0.20"),
                          (0.20, 1.00, "disagree edge >0.20")]:
        m = diff_side & (np.abs(edge) >= lo) & (np.abs(edge) < hi)
        _add(name, m, blend_side)
    return pd.DataFrame(rows)


def feature_importance(et, names) -> pd.DataFrame:
    imp = et.feature_importances_
    stds = np.std([t.feature_importances_ for t in et.estimators_], axis=0)
    return (pd.DataFrame({"feature": names, "importance": imp, "std": stds})
              .sort_values("importance", ascending=False)
              .reset_index(drop=True))


def worst_errors(s3, p_blend, p_pm, y, n: int = 10) -> pd.DataFrame:
    df = s3[["match_id", "match_date", "tour", "tourney_name",
              "round", "surface", "best_of",
              "p1_name", "p2_name",
              "p1_rank", "p2_rank"]].copy()
    df["p_blend"] = p_blend
    df["p_market"] = p_pm
    df["y"] = y
    df["|res_blend|"] = np.abs(p_blend - y)
    df["|res_market|"] = np.abs(p_pm - y)
    df["blend_minus_market_brier"] = (p_blend - y) ** 2 - (p_pm - y) ** 2
    # Worst cases: blend is much worse than market
    return (df.sort_values("blend_minus_market_brier", ascending=False)
              .head(n))


def diagnose(tour: str) -> None:
    print(f"\n{'='*80}\n  TOUR: {tour.upper()}\n{'='*80}")
    s3, p_pm, p_cal, p_blend, y, a, g, et = fit_pipeline(tour)
    print(f"  n_test={len(y)}  α={a:+.3f}  γ={g:+.3f}")

    # 1. Calibration
    print("\n--- 1. CALIBRATION (blend) ---")
    cal = calibration_table(s3, p_blend, y, n_bins=10)
    print(cal.to_string(index=False))

    # 2. Residuals by segment
    print("\n--- 2. RESIDUAL BY SEGMENT (sorted by blend_brier - market_brier ascending: top = blend wins) ---")
    seg = residual_by_segment(s3, p_blend, p_pm, y)
    print(seg.to_string(index=False))

    # 3. Disagreement table
    print("\n--- 3. DISAGREEMENT (when blend picks a different side than market, who wins?) ---")
    dis = disagreement_table(p_pm, p_blend, y)
    print(dis.to_string(index=False))

    # 4. Feature importance
    print("\n--- 4. TOP 25 FEATURES BY IMPURITY-BASED IMPORTANCE ---")
    fi = feature_importance(et, FEATURES).head(25)
    print(fi.to_string(index=False))

    # 5. Worst errors
    print("\n--- 5. TOP 10 WORST-ERROR MATCHES (blend much worse than market) ---")
    we = worst_errors(s3, p_blend, p_pm, y, n=10)
    print(we.drop(columns=["match_id"]).to_string(index=False))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--tour", choices=("atp", "wta", "both"), default="both")
    args = ap.parse_args()
    tours = ("atp", "wta") if args.tour == "both" else (args.tour,)
    for t in tours:
        diagnose(t)
    return 0


if __name__ == "__main__":
    sys.exit(main())
