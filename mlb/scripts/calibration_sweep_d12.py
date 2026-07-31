#!/usr/bin/env python3
"""D12 cap-sweep calibration validator.

The bug we're investigating: D12 live PnL is bleeding (-40%/$ on
n=18 settled real-money trades). Diagnostic showed:
  - rankings intact (AUC 0.600 ≈ holdout 0.586)
  - log-loss WORSE than market by 0.057
  - over-confidence at p ≥ 0.70 (model says 80%, hits 25%)

Hypothesis: iso cap=0.999 is too loose, letting through extreme
predictions that aren't supported by the data.

This script sweeps cap ∈ {0.70, 0.75, 0.80, 0.85, 0.90, 0.95, 0.999}
on the HOLDOUT panel (2,917 PM-covered games — large sample, not the
24 live samples). For each cap value:

  1. Refit iso on the D12 raw predictions clipped to [1-cap, cap]
  2. Refit α/γ on the clipped + iso-transformed predictions
  3. Run 5-fold time-series CV; collect stacked OOF p_blend
  4. Compute proper-scoring gates vs current cap=0.999

ONLY caps that pass ALL gates are eligible to promote. Promotion still
requires a 2-week live shadow-test before going to real money.

Usage:
    python3 mlb/scripts/calibration_sweep_d12.py
    python3 mlb/scripts/calibration_sweep_d12.py --quick  # 3 caps, fast

Pre-registered grid:  caps = [0.70, 0.75, 0.80, 0.85, 0.90, 0.95, 0.999]
"""
from __future__ import annotations
import argparse
import sys
from pathlib import Path

import catboost as cb
import numpy as np
import pandas as pd
from scipy.special import expit, logit
from scipy.optimize import minimize
from sklearn.isotonic import IsotonicRegression
from sklearn.metrics import log_loss

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, "/opt/shared")
sys.path.insert(0, str(ROOT.parent / "shared"))

import benter_seasonal_eval as ev
from train_artifact import _merge_career_splits
from calibration_gates import (
    compute_gates, pretty_print_gates, brier_decomp,
    reliability_curve, ece, tail_ece, EPS,
)

# Pre-registered candidate grid + base.
CAP_GRID = [0.999, 0.95, 0.90, 0.85, 0.80, 0.75, 0.70]
BASE_CAP = 0.999     # current production
N_FOLDS = 5

# D12 base config (D2 HPs since D12 = MLP ensemble on D2 features; here we
# use the D2 single-CatBoost as a proxy for the same feature surface — D12
# pickle requires the mlp_ensemble module which we don't import here).
HP = dict(iterations=50, depth=3, learning_rate=0.05, l2_leaf_reg=3,
              loss_function="Logloss", verbose=False, random_seed=42,
              nan_mode="Min")

D2_EXTRAS = [
    "lineup_career_ops_vs_oppSP", "lineup_career_k_pct_vs_oppSP",
    "lineup_career_bb_pct_vs_oppSP", "lineup_career_hr_rate_vs_oppSP",
    "lineup_career_n_pa_vs_oppSP",
]


def _fit_ag(p_blend_log, p_mkt_log, y):
    def nll(params):
        a, g = params
        z = a * p_blend_log + g * p_mkt_log
        p = expit(z)
        return log_loss(y, np.clip(p, EPS, 1 - EPS), labels=[0, 1])
    r = minimize(nll, x0=[1.0, 0.3], method="Nelder-Mead",
                       options={"xatol": 1e-4, "maxiter": 200})
    return float(r.x[0]), float(r.x[1])


def build_predictions_for_cap(g: pd.DataFrame, feats: list[str],
                                            cap: float) -> tuple:
    """Train D12-proxy + run 5-fold CV with given cap. Return (val_df with
    stacked p_blend, fold_id, half_id, y, p_market)."""
    train = g[g.season.isin(range(2019, 2025))].dropna(subset=["won"])
    val = g[(g.season >= 2025) & g["pm_p"].notna()
                  & g["won"].notna()].copy()
    val = val.sort_values("game_date").reset_index(drop=True)

    # Train once on 2019-2024
    Xtr = train[feats].astype("float32").to_numpy()
    ytr = train["won"].astype("int8").to_numpy()
    model = cb.CatBoostClassifier(**HP)
    model.fit(Xtr, ytr)
    val["p_raw"] = model.predict_proba(
        val[feats].astype("float32").to_numpy())[:, 1]

    # 5-fold time-series CV
    n = len(val)
    fold_size = n // N_FOLDS
    p_stacked = np.full(n, np.nan)
    fold_ids = np.full(n, -1, dtype=int)
    val["y"] = val["won"].astype(int)
    val["p_mk"] = val["pm_p"].clip(EPS, 1 - EPS)

    for i in range(N_FOLDS):
        lo, hi = i * fold_size, ((i + 1) * fold_size if i < N_FOLDS - 1 else n)
        test_idx = np.arange(lo, hi)
        cal_idx = np.concatenate([np.arange(0, lo), np.arange(hi, n)])
        fold_ids[test_idx] = i
        cal = val.iloc[cal_idx]; test = val.iloc[test_idx]
        # Refit iso on RAW preds, then clip to [1-cap, cap]
        iso = IsotonicRegression(out_of_bounds="clip").fit(
            cal["p_raw"], cal["y"])
        p_iso_cal = np.clip(iso.transform(cal["p_raw"]), 1 - cap, cap)
        p_iso_test = np.clip(iso.transform(test["p_raw"]), 1 - cap, cap)
        # Refit α/γ on cal-fold blend
        a, gm = _fit_ag(logit(np.clip(p_iso_cal, EPS, 1 - EPS)),
                                  logit(cal["p_mk"].to_numpy()),
                                  cal["y"].to_numpy())
        p_blend = expit(a * logit(np.clip(p_iso_test, EPS, 1 - EPS))
                                + gm * logit(test["p_mk"].to_numpy()))
        p_stacked[test_idx] = np.clip(p_blend, EPS, 1 - EPS)

    val["p_blend"] = p_stacked
    val["fold_id"] = fold_ids
    val["half_id"] = (np.arange(n) >= n // 2).astype(int)
    return val


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--quick", action="store_true",
                            help="3-cap subset for fast iteration")
    args = ap.parse_args()

    caps = [0.999, 0.85, 0.70] if args.quick else CAP_GRID

    # Build dataset once (D2 feature surface — proxy for D12; D12 itself
    # requires mlp_ensemble module the holdout env doesn't have)
    print("=" * 78, file=sys.stderr)
    print("D12 cap-sweep calibration validator", file=sys.stderr)
    print("=" * 78, file=sys.stderr)
    print(f"  pre-registered grid: {caps}", file=sys.stderr)
    print(f"  base cap (current):  {BASE_CAP}", file=sys.stderr)
    print(f"  N_FOLDS:             {N_FOLDS}", file=sys.stderr)
    print(f"  gate criteria: see compute_gates() in calibration_diagnostics",
          file=sys.stderr)
    print(file=sys.stderr)

    g = ev._prep_dataframe()
    g = _merge_career_splits(g, n_pa_threshold=1500)
    feats = ev.get_features(include_team_batter_prev=False,
                                          include_regime_flags=False) + D2_EXTRAS
    print(f"  {len(feats)} features", file=sys.stderr)

    # Predictions per cap
    results = {}
    print("\n[1/3] generating predictions for each cap ...", file=sys.stderr)
    for cap in caps:
        print(f"  cap={cap} ...", end="", flush=True, file=sys.stderr)
        results[cap] = build_predictions_for_cap(g, feats, cap)
        print(" done", file=sys.stderr)

    # Base predictions
    base = results[BASE_CAP]
    y = base["y"].values
    p_base = base["p_blend"].values
    fold_id = base["fold_id"].values
    half_id = base["half_id"].values

    # Sanity: AUC + LL of the base
    print(f"\n[2/3] BASE (cap={BASE_CAP}) metrics:", file=sys.stderr)
    bd_base = brier_decomp(y, p_base)
    print(f"  log-loss:    {log_loss(y, np.clip(p_base, EPS, 1-EPS), labels=[0,1]):.4f}")
    print(f"  Brier:       {bd_base['brier']:.4f}")
    print(f"    reliability: {bd_base['reliability']:.4f}")
    print(f"    resolution:  {bd_base['resolution']:.4f}")
    print(f"    uncertainty: {bd_base['uncertainty']:.4f}")
    print(f"  ECE:         {ece(y, p_base):.4f}")
    print(f"  tail-ECE (p≥0.70): {tail_ece(y, p_base, 0.70):.4f}")

    # Reliability curve for base
    rel_base = reliability_curve(y, p_base, n_bins=10)
    print("\n  base reliability curve:")
    print(f"    {'bin':<14} {'n':>5} {'pred':>7} {'actual':>8} {'gap':>7}")
    for _, r in rel_base.iterrows():
        if r["n"] == 0:
            print(f"    [{r['bin_lo']:.2f}, {r['bin_hi']:.2f})   "
                      f"{int(r['n']):>5d}  ----     ----     ----")
        else:
            print(f"    [{r['bin_lo']:.2f}, {r['bin_hi']:.2f})   "
                      f"{int(r['n']):>5d}  {r['pred_avg']*100:>5.1f}%  "
                      f"{r['actual']*100:>6.1f}%  {r['gap']*100:>+5.1f}pp")

    # Run gates per candidate cap
    print(f"\n[3/3] gate evaluation:", file=sys.stderr)
    print()
    print("=" * 78)
    summary = []
    for cap in caps:
        if cap == BASE_CAP:
            continue
        cand = results[cap]
        p_cand = cand["p_blend"].values
        print(f"\n--- cap = {cap} (vs base {BASE_CAP}) ---")
        gates = compute_gates(y, p_base, p_cand,
                                            fold_id=fold_id, half_id=half_id)
        pretty_print_gates(gates, label=f"cap={cap}")
        summary.append({
            "cap": cap,
            "passes": gates["_summary"]["passes"],
            "evaluated": gates["_summary"]["evaluated"],
            "overall_pass": gates["_summary"]["overall_pass"],
            "delta_ll_ci": (gates["G1_logloss_bootstrap"]["ci_lo"],
                                    gates["G1_logloss_bootstrap"]["ci_hi"]),
            "delta_brier": gates["G2_brier_and_reliability"]["brier_delta"],
            "delta_auc": gates["G3_auc_preserved"]["auc_delta"],
            "tail_drop": gates["G5_tail_ece"].get("drop_pct"),
        })

    # Final summary table
    print()
    print("=" * 78)
    print(f"  FINAL DECISION TABLE (D12)")
    print("=" * 78)
    print(f"  {'cap':<8} {'gates':<8} {'ΔLL CI':<28} {'ΔBrier':>9} "
              f"{'ΔAUC':>9} {'tail drop':>10}  verdict")
    print("  " + "-" * 95)
    for s in summary:
        ci = s["delta_ll_ci"]
        ci_str = f"[{ci[0]:+.4f}, {ci[1]:+.4f}]"
        td = s["tail_drop"]
        td_str = (f"{td*100:>+6.1f}%" if td is not None and not np.isnan(td)
                       else "    n/a")
        verdict = "✓ promote" if s["overall_pass"] else "✗ reject"
        print(f"  {s['cap']:<8} {s['passes']}/{s['evaluated']:<6} "
                  f"{ci_str:<28} {s['delta_brier']:>+8.4f} "
                  f"{s['delta_auc']:>+8.4f} {td_str:>10}  {verdict}")
    print()
    passers = [s for s in summary if s["overall_pass"]]
    if passers:
        # Tie-break by tightest negative ΔLL upper bound (most confidently negative)
        passers.sort(key=lambda s: s["delta_ll_ci"][1])
        winner = passers[0]
        print(f"  WINNER: cap={winner['cap']} passes all gates")
        print(f"  → recommend live-shadow test for 2 weeks before promotion")
    else:
        print(f"  NO CANDIDATE PASSES ALL GATES")
        print(f"  → current cap={BASE_CAP} stays. Consider:")
        print(f"     - waiting for more live data (n=24 → 50+)")
        print(f"     - alternative fix (threshold tighten, regime detector)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
