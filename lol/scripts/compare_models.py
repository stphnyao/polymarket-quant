#!/usr/bin/env python3
"""Compare all trained model types via the Benter framework.

For each artifact in data/historical/artifact_*.pkl:
  1. Compute p_solo on the full feature_matrix.
  2. Join PM market prices.
  3. Fit α/γ on the S2 cal slice (2025-09 → 2025-12).
  4. Evaluate on S3 (2026-01 → cutoff).
  5. Report: α, γ, Δρ²(blend - mkt), α gate, hit rate, per-league.

Run:
    python3 lol/scripts/compare_models.py
"""

from __future__ import annotations

import json
import math
import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data" / "historical"
sys.path.insert(0, str(Path(__file__).resolve().parent))
from benter_seasonal_eval import (
    load_pm, join_pm_to_series, logloss, rho2,
    CAL_START, CAL_END, TEST_START,
)


def predict_proba(art: dict, X: np.ndarray) -> np.ndarray:
    """Return p(class=1) for one of our artifact types."""
    t = art["type"]
    if t == "logreg":
        Xs = art["scaler"].transform(X)
        return art["model"].predict_proba(Xs)[:, 1]
    if t == "et_bag":
        ps = np.mean([m.predict_proba(X)[:, 1] for m in art["models"]], axis=0)
        return ps
    return art["model"].predict_proba(X)[:, 1]


def logit(p):
    p = np.clip(p, 1e-9, 1 - 1e-9)
    return np.log(p / (1 - p))


def expit(x): return 1.0 / (1.0 + np.exp(-x))


def blend(p_solo, p_mkt, a, g):
    return expit(a * logit(p_solo) + g * logit(p_mkt))


def fit_ag(p_solo, p_mkt, y):
    def loss(theta):
        return logloss(blend(p_solo, p_mkt, theta[0], theta[1]), y)
    res = minimize(loss, x0=[0.5, 0.5], method="Nelder-Mead",
                    options={"xatol": 1e-5, "fatol": 1e-7, "maxiter": 5000})
    return float(res.x[0]), float(res.x[1])


def bootstrap_alpha(p_solo, p_mkt, y, n_boot=500):
    rng = np.random.default_rng(42)
    n = len(y)
    out = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, n)
        try:
            a, _ = fit_ag(p_solo[idx], p_mkt[idx], y[idx])
            out.append(a)
        except Exception:
            pass
    out = np.asarray(out)
    return float(np.quantile(out, 0.025)), float(np.quantile(out, 0.975))


def bootstrap_delta(p_blend, p_mkt, y, n_boot=2000):
    rng = np.random.default_rng(7)
    n = len(y)
    deltas = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, n)
        d = rho2(p_blend[idx], y[idx]) - rho2(p_mkt[idx], y[idx])
        if math.isfinite(d):
            deltas.append(d)
    deltas = np.asarray(deltas)
    return float(np.quantile(deltas, 0.025)), float(np.quantile(deltas, 0.975))


def main() -> int:
    print(f"=== compare_models ===")
    fm = pd.read_parquet(DATA / "feature_matrix.parquet")
    fm["date"] = pd.to_datetime(fm["date"])
    cols = json.loads((DATA / "feature_cols.json").read_text())
    X = fm[cols].fillna(0.0).astype(float).values
    print(f"feature_matrix: {fm.shape}  cols={len(cols)}")

    # PM join (reuse benter_seasonal_eval's load_pm + join_pm_to_series)
    series_elo = pd.read_parquet(DATA / "series_elo.parquet")
    pm = load_pm()
    joined = join_pm_to_series(pm, series_elo)
    print(f"PM joined: {len(joined)}")

    # Append p_a_pm to the feature matrix where joined
    # Dedupe joined first (some series matched multiple PM events)
    joined_dedup = joined.drop_duplicates(subset=["series_id"], keep="first")
    fm = fm.merge(joined_dedup[["series_id", "p_a_pm"]],
                   on="series_id", how="left")
    assert len(fm) == X.shape[0], (
        f"merge changed row count: {len(fm)} vs {X.shape[0]}")

    cal_mask = ((fm["date"] >= CAL_START) & (fm["date"] < CAL_END)
                & fm["p_a_pm"].notna()).values
    test_mask = ((fm["date"] >= TEST_START) & fm["p_a_pm"].notna()).values
    print(f"cal n={cal_mask.sum()}  test n={test_mask.sum()}")

    results = []
    for path in sorted(DATA.glob("artifact_*.pkl")):
        name = path.stem.replace("artifact_", "")
        with path.open("rb") as f:
            art = pickle.load(f)
        # Predict on full matrix
        p_solo = predict_proba(art, X)
        fm["p_solo"] = p_solo
        cal = fm[cal_mask]
        test = fm[test_mask]

        p_solo_c = cal["p_solo"].values
        p_mkt_c = cal["p_a_pm"].values
        y_c = cal["won_by_team_a"].astype(int).values

        a, g = fit_ag(p_solo_c, p_mkt_c, y_c)
        a_lo, a_hi = bootstrap_alpha(p_solo_c, p_mkt_c, y_c)

        p_solo_t = test["p_solo"].values
        p_mkt_t = test["p_a_pm"].values
        y_t = test["won_by_team_a"].astype(int).values
        p_blend_t = blend(p_solo_t, p_mkt_t, a, g)

        r2_solo = rho2(p_solo_t, y_t)
        r2_mkt = rho2(p_mkt_t, y_t)
        r2_blend = rho2(p_blend_t, y_t)
        d_blend = r2_blend - r2_mkt
        d_lo, d_hi = bootstrap_delta(p_blend_t, p_mkt_t, y_t)

        hit_solo = float(np.mean((p_solo_t >= 0.5).astype(int) == y_t))
        hit_blend = float(np.mean((p_blend_t >= 0.5).astype(int) == y_t))
        hit_mkt = float(np.mean((p_mkt_t >= 0.5).astype(int) == y_t))

        # Per-league
        per_lg = {}
        for lg, sub in test.groupby("league"):
            if len(sub) < 5:
                continue
            y_l = sub["won_by_team_a"].astype(int).values
            p_s = sub["p_solo"].values
            p_m = sub["p_a_pm"].values
            p_b = blend(p_s, p_m, a, g)
            d_l = rho2(p_b, y_l) - rho2(p_m, y_l)
            per_lg[lg] = (len(sub), d_l, float(np.mean((p_b >= 0.5).astype(int) == y_l)))

        results.append({
            "name": name, "a": a, "g": g,
            "a_lo": a_lo, "a_hi": a_hi,
            "r2_solo": r2_solo, "r2_mkt": r2_mkt, "r2_blend": r2_blend,
            "d_solo_mkt": r2_solo - r2_mkt, "d_blend_mkt": d_blend,
            "d_lo": d_lo, "d_hi": d_hi,
            "hit_solo": hit_solo, "hit_blend": hit_blend, "hit_mkt": hit_mkt,
            "per_lg": per_lg,
        })

    # Print comparison table
    print(f"\nCal n={cal_mask.sum()}  Test n={test_mask.sum()}  Market_test ρ²={results[0]['r2_mkt']:+.4f}\n")
    hdr = f"{'model':<10s} {'α':>7s} {'γ':>7s} {'α 95% CI':>20s} {'gate':>4s} {'leak':>4s} "\
           f"{'ρ²(solo)':>9s} {'ρ²(blend)':>10s} {'Δρ²(blend-mkt)':>16s} {'CI':>20s} "\
           f"{'hit_solo':>8s} {'hit_bld':>8s}"
    print(hdr)
    print("-" * len(hdr))
    for r in sorted(results, key=lambda x: -x["d_blend_mkt"]):
        gate = "PASS" if (r["a_lo"] > 0 or r["a_hi"] < 0) else "FAIL"
        leak = "ALRM" if r["g"] < -0.05 else "OK"
        ci_a = f"[{r['a_lo']:+.2f},{r['a_hi']:+.2f}]"
        ci_d = f"[{r['d_lo']:+.4f},{r['d_hi']:+.4f}]"
        print(f"{r['name']:<10s} {r['a']:+.4f} {r['g']:+.4f} {ci_a:>20s} {gate:>4s} {leak:>4s} "
              f"{r['r2_solo']:+.4f} {r['r2_blend']:+.4f} {r['d_blend_mkt']:+.4f}      {ci_d:>20s} "
              f"{r['hit_solo']:.3f}    {r['hit_blend']:.3f}")

    # Per-league breakdown for top model
    print(f"\nPer-league for top model: {sorted(results, key=lambda x: -x['d_blend_mkt'])[0]['name']}")
    top = sorted(results, key=lambda x: -x["d_blend_mkt"])[0]
    print(f"{'league':<8s} {'n':>4s} {'Δρ²(blend-mkt)':>16s} {'hit_blend':>10s}")
    for lg, (n, d, hb) in sorted(top["per_lg"].items(), key=lambda x: -x[1][1]):
        print(f"{lg:<8s} {n:>4d} {d:>+16.4f} {hb:>10.3f}")

    # Per-league for all models — focus on LCK + LCP (our soft-market candidates)
    print(f"\nLCK + LCP across all models (the soft-market slices):")
    print(f"{'model':<10s} {'LCK_n':>5s} {'LCK_Δρ²':>10s} {'LCP_n':>5s} {'LCP_Δρ²':>10s}")
    for r in sorted(results, key=lambda x: -x["d_blend_mkt"]):
        lck = r["per_lg"].get("LCK", (0, 0.0, 0.0))
        lcp = r["per_lg"].get("LCP", (0, 0.0, 0.0))
        print(f"{r['name']:<10s} {lck[0]:>5d} {lck[1]:>+10.4f} {lcp[0]:>5d} {lcp[1]:>+10.4f}")

    return 0


if __name__ == "__main__":
    sys.exit(main())
