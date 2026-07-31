#!/usr/bin/env python3
"""Ablate v4 telemetry feature-by-feature.

For each of 14 telemetry feature groups (each = {tlm_X_a, tlm_X_b,
tlm_X_diff}), drop the group and re-train LightGBM. Cross-fit OOS
on the 8-month panel. Compare bulk + LCK + LPL Δρ²(blend - mkt) to
the full-feature v4 baseline.

Output: ranked table — features whose removal improves Δρ² (potential
drops), worsens (keep), or no-change (drop for parsimony).

Run:
    python3 lol/scripts/ablate_telemetry.py
"""

from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data" / "historical"
sys.path.insert(0, str(Path(__file__).resolve().parent))
from benter_seasonal_eval import load_pm, join_pm_to_series, logloss, rho2
from train_artifact import TELEMETRY_BASE

TRAIN_END_DATE = "2025-09-01"


def logit(p):
    p = np.clip(p, 1e-9, 1 - 1e-9)
    return np.log(p / (1 - p))


def expit(x): return 1.0 / (1.0 + np.exp(-x))


def blend(p_s, p_m, a, g):
    return expit(a * logit(p_s) + g * logit(p_m))


def fit_ag(p_s, p_m, y):
    def loss(t):
        return logloss(blend(p_s, p_m, t[0], t[1]), y)
    res = minimize(loss, x0=[0.5, 0.5], method="Nelder-Mead",
                    options={"xatol": 1e-5, "fatol": 1e-7, "maxiter": 5000})
    return float(res.x[0]), float(res.x[1])


def run_one_ablation(fm: pd.DataFrame, cols: list[str],
                      joined_mask: np.ndarray, fold_ids: np.ndarray,
                      label: str) -> dict:
    """Train LightGBM cross-fit on `cols`. Return bulk + per-league Δρ²."""
    import lightgbm as lgb

    X = fm[cols].fillna(0.0).astype(float).values
    y = fm["won_by_team_a"].astype(int).values
    s1_mask = (fm["date"] < TRAIN_END_DATE).values

    p_solo = np.full(len(fm), np.nan)
    months = sorted(np.unique(fold_ids[joined_mask]))
    for m in months:
        train_mask = s1_mask | (joined_mask & (fold_ids != m) & ~s1_mask)
        test_mask = joined_mask & (fold_ids == m)
        if test_mask.sum() == 0:
            continue
        clf = lgb.LGBMClassifier(
            n_estimators=500, max_depth=6, learning_rate=0.05,
            num_leaves=31, min_child_samples=30, reg_lambda=1.0,
            random_state=42, verbose=-1,
        )
        clf.fit(X[train_mask], y[train_mask])
        p_solo[test_mask] = clf.predict_proba(X[test_mask])[:, 1]

    mask = joined_mask & ~np.isnan(p_solo)
    p_s = p_solo[mask]
    p_m = fm.loc[mask, "p_a_pm"].values
    y_e = fm.loc[mask, "won_by_team_a"].astype(int).values
    lg_e = fm.loc[mask, "league"].values
    fold_e = fold_ids[mask]

    # Inner-CV α/γ blend (fully honest, per v3+)
    p_b = np.full(len(p_s), np.nan)
    for f in np.unique(fold_e):
        tr = fold_e != f; te = fold_e == f
        if tr.sum() < 20 or te.sum() == 0:
            continue
        a, g = fit_ag(p_s[tr], p_m[tr], y_e[tr])
        p_b[te] = blend(p_s[te], p_m[te], a, g)
    mb = ~np.isnan(p_b)
    p_b = p_b[mb]; p_m = p_m[mb]; y_e = y_e[mb]; lg_e = lg_e[mb]

    bulk = rho2(p_b, y_e) - rho2(p_m, y_e)
    per_lg = {}
    for league in np.unique(lg_e):
        sel = lg_e == league
        if sel.sum() < 5:
            continue
        per_lg[league] = (int(sel.sum()),
                           float(rho2(p_b[sel], y_e[sel])
                                  - rho2(p_m[sel], y_e[sel])))
    return {"label": label, "n": int(len(y_e)), "bulk": bulk, "per_lg": per_lg}


def main() -> int:
    print("=== ablate_telemetry ===")
    fm = pd.read_parquet(DATA / "feature_matrix.parquet")
    fm["date"] = pd.to_datetime(fm["date"])
    cols_all = json.loads((DATA / "feature_cols.json").read_text())
    print(f"baseline feature count: {len(cols_all)}")

    series_elo = pd.read_parquet(DATA / "series_elo.parquet")
    pm = load_pm()
    joined = join_pm_to_series(pm, series_elo).drop_duplicates(subset=["series_id"])
    fm = fm.merge(joined[["series_id", "p_a_pm"]], on="series_id", how="left")
    joined_mask = fm["p_a_pm"].notna().values
    fold_ids = pd.to_datetime(fm["date"]).dt.strftime("%Y-%m").values

    # Baseline: all telemetry features included
    print("\nRunning baseline (all 86 features)...")
    t0 = time.time()
    baseline = run_one_ablation(fm, cols_all, joined_mask, fold_ids, "baseline")
    print(f"  baseline bulk Δρ² = {baseline['bulk']:+.4f}  n={baseline['n']}  "
          f"dt={time.time()-t0:.1f}s")

    # Ablate each telemetry group
    results = [baseline]
    for base_feat in TELEMETRY_BASE:
        drop = [f"tlm_{base_feat}_a", f"tlm_{base_feat}_b", f"tlm_{base_feat}_diff"]
        cols_minus = [c for c in cols_all if c not in drop]
        t0 = time.time()
        res = run_one_ablation(fm, cols_minus, joined_mask, fold_ids,
                                f"drop_{base_feat}")
        delta = res["bulk"] - baseline["bulk"]
        print(f"  drop_{base_feat:<18s} bulk={res['bulk']:+.4f}  "
              f"Δ_vs_baseline={delta:+.4f}  dt={time.time()-t0:.1f}s")
        results.append(res)

    # Also try ablating WHOLE telemetry block (sanity check vs v3)
    cols_no_tlm = [c for c in cols_all if not c.startswith("tlm_")]
    t0 = time.time()
    res = run_one_ablation(fm, cols_no_tlm, joined_mask, fold_ids,
                            "drop_ALL_telemetry")
    delta = res["bulk"] - baseline["bulk"]
    print(f"  drop_ALL_telemetry         bulk={res['bulk']:+.4f}  "
          f"Δ_vs_baseline={delta:+.4f}  dt={time.time()-t0:.1f}s")
    results.append(res)

    # Print sorted table
    print("\n=== Ablation results (sorted by Δ vs baseline, BEST removals first) ===")
    print(f"{'feature_removed':<28s} {'bulk_Δρ²':>10s} {'Δ_vs_bsl':>10s} "
           f"{'LCK':>8s} {'LPL':>8s} {'LCP':>8s} {'WLDs':>8s} {'EWC':>8s}")
    print("-" * 90)
    for r in sorted(results, key=lambda x: -(x["bulk"] - baseline["bulk"])):
        delta = r["bulk"] - baseline["bulk"]
        lck = r["per_lg"].get("LCK", (0, 0))[1]
        lpl = r["per_lg"].get("LPL", (0, 0))[1]
        lcp = r["per_lg"].get("LCP", (0, 0))[1]
        wlds = r["per_lg"].get("WLDs", (0, 0))[1]
        ewc = r["per_lg"].get("EWC", (0, 0))[1]
        print(f"{r['label']:<28s} {r['bulk']:>+10.4f} {delta:>+10.4f} "
              f"{lck:>+8.4f} {lpl:>+8.4f} {lcp:>+8.4f} {wlds:>+8.4f} {ewc:>+8.4f}")

    # Build "ALL TELEMETRY DROP" minus best individual drops too?
    # First identify features whose removal improves bulk
    improving = [r["label"].replace("drop_", "")
                 for r in results if r["bulk"] > baseline["bulk"] + 0.0005
                 and r["label"].startswith("drop_") and r["label"] != "drop_ALL_telemetry"]
    if improving:
        print(f"\nFeatures whose removal improves bulk Δρ² by ≥+0.0005:")
        for f in improving:
            print(f"  - {f}")
        # Lean variant: drop all of them simultaneously
        drop_all = []
        for f in improving:
            drop_all.extend([f"tlm_{f}_a", f"tlm_{f}_b", f"tlm_{f}_diff"])
        cols_lean = [c for c in cols_all if c not in drop_all]
        t0 = time.time()
        res = run_one_ablation(fm, cols_lean, joined_mask, fold_ids,
                                "drop_all_helping")
        delta = res["bulk"] - baseline["bulk"]
        print(f"\n  drop_all_helping_simultaneously  bulk={res['bulk']:+.4f}  "
              f"Δ_vs_baseline={delta:+.4f}  dt={time.time()-t0:.1f}s")
        print(f"  → lean feature count = {len(cols_lean)} (vs baseline {len(cols_all)})")

    return 0


if __name__ == "__main__":
    sys.exit(main())
