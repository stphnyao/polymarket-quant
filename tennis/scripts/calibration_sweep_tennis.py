#!/usr/bin/env python3
"""Tennis cap-sweep calibration validator (ATP + WTA separately).

Same gate framework as mlb/scripts/calibration_sweep_d12.py. Sweeps
cap ∈ {0.999, 0.95, 0.90, 0.85, 0.80, 0.75, 0.70} on the OOF panel
(now healthy at ~3,400 ATP / 1,950 WTA rows after the 2026-05-25
gamma-cache backfill).

The candidate cap that passes ALL 8 gates (or none) is the verdict.
ONLY commit a cap change if the gate framework agrees. PnL is
informational only.

Per-tour: identical pipeline mirroring train_artifact.train_one_tour():
  1. Build walk-forward OOF panel via assemble_features + iso refit
  2. For each cap value: re-clip p_cal, re-fit α/γ on the OOF panel,
     5-fold split, compute gates vs cap=0.999 base.

Usage:
    python3 tennis/scripts/calibration_sweep_tennis.py
    python3 tennis/scripts/calibration_sweep_tennis.py --tour atp
    python3 tennis/scripts/calibration_sweep_tennis.py --quick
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
from benter_seasonal_eval import assemble_features, _impute_and_drop, FEATURES
from train_artifact import CATBOOST_HPS_PER_TOUR, _train_model
from calibration_gates import (
    compute_gates, pretty_print_gates, brier_decomp,
    reliability_curve, ece, tail_ece, EPS,
)

CAP_GRID = [0.999, 0.95, 0.90, 0.85, 0.80, 0.75, 0.70]
BASE_CAP = 0.999
N_FOLDS = 5


def _fit_ag(p_blend_log, p_mkt_log, y):
    def nll(params):
        a, g = params
        z = a * p_blend_log + g * p_mkt_log
        p = expit(z)
        return log_loss(y, np.clip(p, EPS, 1 - EPS), labels=[0, 1])
    r = minimize(nll, x0=[1.0, 0.3], method="Nelder-Mead",
                       options={"xatol": 1e-4, "maxiter": 200})
    return float(r.x[0]), float(r.x[1])


def build_oof_panel(tour: str) -> pd.DataFrame:
    """Mirror train_artifact.walk_forward_oof_panel — month-by-month
    walk-forward OOF predictions for all PM-covered matches."""
    df = assemble_features(tour)
    df = _impute_and_drop(df, FEATURES + ["p_pm_p1"])
    pm = df[df["p_pm_p1"].notna()].copy()
    pm_months = sorted(pm["match_date"].dt.strftime("%Y-%m").unique())

    parts = []
    for ym in pm_months:
        fold_start = pd.Timestamp(ym + "-01")
        fold_end = (fold_start + pd.offsets.MonthBegin(1))
        train_mask = df["match_date"] < fold_start
        test_mask = ((df["match_date"] >= fold_start)
                            & (df["match_date"] < fold_end)
                            & df["p_pm_p1"].notna())
        if int(test_mask.sum()) == 0:
            continue
        Xtr = df.loc[train_mask, FEATURES].astype("float64").to_numpy()
        ytr = df.loc[train_mask, "won_by_p1"].to_numpy()
        m = _train_model(Xtr, ytr, tour=tour)
        Xte = df.loc[test_mask, FEATURES].astype("float64").to_numpy()
        p_oof = m.predict_proba(Xte)[:, 1]
        fold_df = df.loc[test_mask].copy()
        fold_df["p_fund_oof"] = p_oof
        fold_df["fold"] = ym
        parts.append(fold_df)
    if not parts:
        return pd.DataFrame()
    return pd.concat(parts, ignore_index=True)


def calibrate_for_cap(panel: pd.DataFrame, cap: float):
    """Refit iso (without cap) once on the FULL panel, then re-clip and
    refit α/γ per 5-fold CV. Return stacked p_blend, fold_id, half_id."""
    panel = panel.sort_values("match_date").reset_index(drop=True)
    n = len(panel)
    y = panel["won_by_p1"].astype(int).values
    p_raw = panel["p_fund_oof"].values
    p_mk = panel["p_pm_p1"].clip(EPS, 1 - EPS).values

    p_stacked = np.full(n, np.nan)
    fold_id = np.full(n, -1, dtype=int)
    fold_size = n // N_FOLDS
    for i in range(N_FOLDS):
        lo = i * fold_size
        hi = (i + 1) * fold_size if i < N_FOLDS - 1 else n
        test_idx = np.arange(lo, hi)
        cal_idx = np.concatenate([np.arange(0, lo), np.arange(hi, n)])
        fold_id[test_idx] = i
        # Iso fit on cal slice's raw preds
        iso = IsotonicRegression(out_of_bounds="clip").fit(
            p_raw[cal_idx], y[cal_idx])
        p_iso_cal = np.clip(iso.transform(p_raw[cal_idx]), 1 - cap, cap)
        p_iso_test = np.clip(iso.transform(p_raw[test_idx]), 1 - cap, cap)
        # α/γ on cal slice
        a, gm = _fit_ag(logit(np.clip(p_iso_cal, EPS, 1 - EPS)),
                                  logit(p_mk[cal_idx]),
                                  y[cal_idx])
        p_blend = expit(a * logit(np.clip(p_iso_test, EPS, 1 - EPS))
                                + gm * logit(p_mk[test_idx]))
        p_stacked[test_idx] = np.clip(p_blend, EPS, 1 - EPS)
    half_id = (np.arange(n) >= n // 2).astype(int)
    return y, p_stacked, fold_id, half_id


def sweep_tour(tour: str, caps: list[float]):
    print(f"\n{'#' * 78}")
    print(f"# {tour.upper()} calibration sweep")
    print(f"{'#' * 78}")
    print(f"  building walk-forward OOF panel ...")
    panel = build_oof_panel(tour)
    if not len(panel):
        print(f"  ✗ no panel data for {tour}")
        return None
    print(f"  panel size: {len(panel):,} rows  ({panel['match_date'].min().date()} → "
              f"{panel['match_date'].max().date()})")

    results = {}
    for cap in caps:
        print(f"  cap={cap} ...", end="", flush=True)
        results[cap] = calibrate_for_cap(panel, cap)
        print(" done")

    # Base metrics
    y, p_base, fold_id, half_id = results[BASE_CAP]
    bd = brier_decomp(y, p_base)
    print(f"\n  BASE (cap={BASE_CAP}) metrics:")
    print(f"    log-loss:    {log_loss(y, np.clip(p_base, EPS, 1-EPS), labels=[0,1]):.4f}")
    print(f"    Brier:       {bd['brier']:.4f}")
    print(f"      reliability: {bd['reliability']:.4f}")
    print(f"      resolution:  {bd['resolution']:.4f}")
    print(f"    ECE:         {ece(y, p_base):.4f}")
    print(f"    tail-ECE (p≥0.70): {tail_ece(y, p_base, 0.70):.4f}")
    rel_base = reliability_curve(y, p_base, n_bins=10)
    print(f"\n    base reliability curve:")
    print(f"    {'bin':<14} {'n':>5} {'pred':>7} {'actual':>8} {'gap':>7}")
    for _, r in rel_base.iterrows():
        if r["n"] == 0:
            print(f"    [{r['bin_lo']:.2f}, {r['bin_hi']:.2f})   "
                      f"{int(r['n']):>5d}   ----    ----     ----")
        else:
            print(f"    [{r['bin_lo']:.2f}, {r['bin_hi']:.2f})   "
                      f"{int(r['n']):>5d}  {r['pred_avg']*100:>5.1f}%  "
                      f"{r['actual']*100:>6.1f}%  {r['gap']*100:>+5.1f}pp")

    # Gates per candidate
    summary = []
    for cap in caps:
        if cap == BASE_CAP:
            continue
        _, p_cand, _, _ = results[cap]
        gates = compute_gates(y, p_base, p_cand,
                                            fold_id=fold_id, half_id=half_id)
        print(f"\n  --- cap = {cap} ---")
        pretty_print_gates(gates, label=f"{tour}/cap={cap}")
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

    print()
    print(f"  FINAL DECISION TABLE — {tour.upper()}")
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
    passers = [s for s in summary if s["overall_pass"]]
    if passers:
        passers.sort(key=lambda s: s["delta_ll_ci"][1])
        winner = passers[0]
        print(f"\n  WINNER ({tour}): cap={winner['cap']} passes all gates")
    else:
        print(f"\n  NO CANDIDATE PASSES ALL GATES for {tour}")
    return summary


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--tour", choices=("atp", "wta", "both"), default="both")
    ap.add_argument("--quick", action="store_true",
                            help="3-cap subset for fast iteration")
    args = ap.parse_args()
    caps = [0.999, 0.85, 0.70] if args.quick else CAP_GRID
    tours = ("atp", "wta") if args.tour == "both" else (args.tour,)
    for tour in tours:
        sweep_tour(tour, caps)
    return 0


if __name__ == "__main__":
    sys.exit(main())
