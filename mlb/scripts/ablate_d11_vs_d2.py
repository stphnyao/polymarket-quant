#!/usr/bin/env python3
"""Ablate D11 Monte Carlo predictions vs D2 production.

Loads predictions_mc_d11.parquet, computes D2 blend on the same val slice,
reports AUC + log-loss + PnL/$ + per-month + bootstrap CI.
"""
from __future__ import annotations
import json
import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import expit, logit
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data" / "historical"
sys.path.insert(0, str(ROOT / "scripts"))
import benter_seasonal_eval as ev
import train_artifact as ta

EPS = 1e-9
CAP = 0.90


def _pnl(thr, trap, p, pm, y):
    edge = p - pm
    bet = np.abs(edge) >= thr
    if trap:
        bet &= ~((np.abs(edge) >= trap[0]) & (np.abs(edge) < trap[1]))
    if bet.sum() == 0:
        return 0, 0.0, 0.0
    side_h = edge > 0
    fill = np.where(side_h[bet], pm[bet], 1 - pm[bet])
    won = np.where(side_h[bet], y[bet] == 1, y[bet] == 0)
    pnl = np.where(won, 1.0 / fill - 1, -1)
    return int(bet.sum()), float(won.mean()), float(pnl.sum() / bet.sum())


def main() -> int:
    # Load D11 predictions
    d11 = pd.read_parquet(DATA / "predictions_mc_d11.parquet")
    d11 = d11[d11["p_mc_blend"].notna()].copy()
    d11["game_date"] = pd.to_datetime(d11["game_date"])
    print(f"D11 predictions loaded: {len(d11)} games", file=sys.stderr)

    # Compute D2 blend on the same val slice
    g = ev._prep_dataframe()
    g = ta._merge_career_splits(g.copy(), n_pa_threshold=1500)
    val = g[g["pm_p"].notna()].dropna(subset=["rolling_rs", "rolling_ra"]).copy()
    val["y"] = (val["rs"] > val["ra"]).astype(int)
    val = val.sort_values(["game_date", "gamePk"]).reset_index(drop=True)

    art_d2 = pickle.load(open(DATA / "artifact_D2.pkl", "rb"))
    feats = art_d2["feature_set"]
    X = val[feats].fillna(0).astype(float).values
    p_raw_d2 = art_d2["model"].predict_proba(X)[:, 1]
    p_iso_d2 = np.clip(art_d2["iso"].predict(p_raw_d2),
                          1 - art_d2["cap"], art_d2["cap"])
    pm = val["pm_p"].clip(EPS, 1 - EPS).values
    p_d2_blend = expit(art_d2["alpha"] * logit(np.clip(p_iso_d2, EPS, 1 - EPS))
                          + art_d2["gamma"] * logit(pm))
    val["p_d2_blend"] = p_d2_blend

    # Join D11 onto val
    merged = val[["gamePk", "y", "pm_p", "p_d2_blend", "game_date"]].merge(
        d11[["gamePk", "p_mc_raw", "p_mc_blend", "home_runs_mean",
              "away_runs_mean"]], on="gamePk", how="inner")
    print(f"  merged: {len(merged)} games (lost {len(val)-len(merged)} "
          f"that D11 couldn't sim)", file=sys.stderr)

    y = merged["y"].values
    pm = merged["pm_p"].clip(EPS, 1 - EPS).values
    b_d2 = merged["p_d2_blend"].values
    b_mc = merged["p_mc_blend"].values

    print(f"\n=== D11 MC vs D2 PRODUCTION (val n={len(merged)}) ===")
    print(f"{'metric':<18s}  {'D2':>10s}  {'D11 MC':>10s}  {'Δ':>10s}")
    print("-" * 55)
    auc_d2 = roc_auc_score(y, b_d2)
    auc_mc = roc_auc_score(y, b_mc)
    print(f"{'AUC blend':<18s}  {auc_d2:>10.4f}  {auc_mc:>10.4f}  "
          f"{auc_mc - auc_d2:>+10.4f}")
    br_d2 = brier_score_loss(y, b_d2); br_mc = brier_score_loss(y, b_mc)
    print(f"{'Brier blend':<18s}  {br_d2:>10.4f}  {br_mc:>10.4f}  "
          f"{br_mc - br_d2:>+10.4f}")
    ll_d2 = log_loss(y, b_d2); ll_mc = log_loss(y, b_mc)
    print(f"{'logloss blend':<18s}  {ll_d2:>10.4f}  {ll_mc:>10.4f}  "
          f"{ll_mc - ll_d2:>+10.4f}")

    # Bootstrap CI on (D2 - MC) log-loss
    rng = np.random.default_rng(42)
    n = len(y)
    deltas = np.empty(2000)
    for i in range(2000):
        idx = rng.integers(0, n, n)
        deltas[i] = log_loss(y[idx], b_d2[idx]) - log_loss(y[idx], b_mc[idx])
    lo, hi = float(np.percentile(deltas, 2.5)), float(np.percentile(deltas, 97.5))
    p_mc_better = float((deltas > 0).mean())
    print(f"\nBootstrap Δ-logloss (D2-MC, +ve = MC better):")
    print(f"  95% CI: [{lo:+.5f}, {hi:+.5f}]   P(MC < D2): {p_mc_better:.3f}")

    print(f"\nPnL/$ sweep:")
    print(f"  {'thr':>5s}  {'D2 n':>5s} {'D2 hit':>7s} {'D2 PnL/$':>9s}   "
          f"{'MC n':>5s} {'MC hit':>7s} {'MC PnL/$':>9s}  {'Δ':>7s}")
    for thr in [0.02, 0.04, 0.06, 0.08, 0.10, 0.15]:
        n_d2, h_d2, p_d2_v = _pnl(thr, (0.06, 0.08), b_d2, pm, y)
        n_mc, h_mc, p_mc_v = _pnl(thr, (0.06, 0.08), b_mc, pm, y)
        delta = p_mc_v - p_d2_v if not (np.isnan(p_d2_v) or np.isnan(p_mc_v)) else 0
        print(f"  {thr:>5.2f}  {n_d2:>5d} {h_d2*100:>6.1f}% {p_d2_v:>+9.3f}   "
              f"{n_mc:>5d} {h_mc*100:>6.1f}% {p_mc_v:>+9.3f}  {delta:>+7.3f}")

    print(f"\n=== Per-month at thr=0.02 ===")
    merged["month"] = merged["game_date"].dt.to_period("M").astype(str)
    for month, sub in merged.groupby("month"):
        n_d2, h_d2, p_d2_v = _pnl(0.02, (0.06, 0.08),
                                       sub["p_d2_blend"].values,
                                       sub["pm_p"].values, sub["y"].values)
        n_mc, h_mc, p_mc_v = _pnl(0.02, (0.06, 0.08),
                                       sub["p_mc_blend"].values,
                                       sub["pm_p"].values, sub["y"].values)
        delta = p_mc_v - p_d2_v if not (np.isnan(p_d2_v) or np.isnan(p_mc_v)) else 0
        print(f"  {month}  D2 n={n_d2:>4d} PnL/$={p_d2_v:>+7.3f}   "
              f"MC n={n_mc:>4d} PnL/$={p_mc_v:>+7.3f}   Δ={delta:>+7.3f}")

    # Bonus: how well does MC predict totals?
    print(f"\n=== BONUS: how well does MC predict total runs? ===")
    actual_total = (merged["y"].values + 0)  # placeholder, need actual rs+ra
    # We can't get actual_total without joining back to val with rs/ra
    # Let me redo with that
    g_rs_ra = val[["gamePk", "rs", "ra"]].drop_duplicates("gamePk")
    merged2 = merged.merge(g_rs_ra, on="gamePk", how="inner")
    merged2["actual_total"] = merged2["rs"] + merged2["ra"]
    merged2["mc_total"] = merged2["home_runs_mean"] + merged2["away_runs_mean"]
    print(f"  MC predicted total: mean={merged2['mc_total'].mean():.2f}  "
          f"std={merged2['mc_total'].std():.2f}")
    print(f"  Actual total:       mean={merged2['actual_total'].mean():.2f}  "
          f"std={merged2['actual_total'].std():.2f}")
    mae = (merged2["mc_total"] - merged2["actual_total"]).abs().mean()
    rmse = ((merged2["mc_total"] - merged2["actual_total"])**2).mean()**0.5
    baseline_mae = (merged2["actual_total"] - merged2["actual_total"].mean()).abs().mean()
    baseline_rmse = ((merged2["actual_total"] - merged2["actual_total"].mean())**2).mean()**0.5
    print(f"  MC total MAE: {mae:.3f}  (baseline-const: {baseline_mae:.3f})")
    print(f"  MC total RMSE: {rmse:.3f}  (baseline-const: {baseline_rmse:.3f})")

    return 0


if __name__ == "__main__":
    sys.exit(main())
