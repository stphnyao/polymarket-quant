#!/usr/bin/env python3
"""Diagnose why PnL/\$ is non-monotonic in threshold.

If a model is well-calibrated, higher-disagreement bets should have
higher per-bet edge → higher PnL/\$. Our CatBoost shows:
  thresh   PnL/\$
  0.04     +1.41%
  0.05     +0.22%
  0.06     -0.40%
  0.08     +1.17%
  0.10     -9.69%

This means the high-disagreement tail is miscalibrated. Either:
(A) Specific game types (teams, months, markets) cluster in the bad bins,
    creating systematic loss
(B) Pure calibration failure: predicted p doesn't track actual win rate
    at high-disagreement levels

Diagnostics in this script:
  1. Reliability curve specifically for high-disagreement subsets — does
     p_blend match actual rate when |Δp|>=0.05?
  2. Per-team breakdown of high-disagreement bets — are specific teams
     responsible for the failure?
  3. Per-month breakdown — is the failure concentrated in certain months?
  4. Distribution of (p_blend, p_mkt, y) for losing high-confidence bets

Run:
    python3 mlb/scripts/diagnostic_threshold_failure.py
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit, logit
from sklearn.isotonic import IsotonicRegression
from sklearn.metrics import log_loss
import catboost as cb

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data" / "historical"
sys.path.insert(0, str(ROOT / "scripts"))
import benter_seasonal_eval as ev  # noqa: E402

CAP = 0.90
MIN_CAL = 600
TAKER_COST = 0.01


def main() -> int:
    print("preparing walk-forward predictions ...", file=sys.stderr)
    g = ev._prep_dataframe()
    train = g[g.season.isin(range(2019, 2025))].dropna(
        subset=["prev_pythag_winpct", "opp_prev_pythag_winpct"]).copy()
    pm = g[(g.season.isin([2025, 2026])) & g.pm_p.notna()].copy()
    pm = pm.sort_values(["game_date", "gamePk"]).reset_index(drop=True)
    pm["ym"] = pm.game_date.dt.to_period("M").astype(str)
    pm["y"] = pm["y"].astype(int)

    feats = ev.get_features()
    X_tr = train[feats].fillna(0).values
    y_tr = train["y"].values
    X_pm = pm[feats].fillna(0).values
    p_mk_full = np.clip(pm["pm_p"].values, 1e-3, 1-1e-3)

    # CatBoost predict
    m = cb.CatBoostClassifier(iterations=50, depth=3, learning_rate=0.05,
                                loss_function="Logloss", verbose=0)
    m.fit(X_tr, y_tr)
    p_pm_raw = m.predict_proba(X_pm)[:, 1]

    # Walk-forward iso + α/γ
    months = sorted(pm.ym.unique())
    cum_blend = np.full(len(pm), np.nan)
    cum_solo = np.full(len(pm), np.nan)
    for i, mo in enumerate(months):
        cal_mask = pm.ym.isin(months[:i])
        te_mask = pm.ym == mo
        if int(cal_mask.sum()) < MIN_CAL or int(te_mask.sum()) < 30:
            continue
        cal_idx = np.where(cal_mask)[0]
        te_idx = np.where(te_mask)[0]
        iso = IsotonicRegression(out_of_bounds="clip").fit(
            p_pm_raw[cal_idx], pm["y"].values[cal_idx])
        p_cal_cal = np.clip(iso.predict(p_pm_raw[cal_idx]), 1-CAP, CAP)
        a, g_, *_ = ev.fit_alpha_gamma(
            p_cal_cal, p_mk_full[cal_idx], pm["y"].values[cal_idx],
            n_bootstrap=50)
        p_te_solo = np.clip(iso.predict(p_pm_raw[te_idx]), 1-CAP, CAP)
        cum_solo[te_idx] = p_te_solo
        cum_blend[te_idx] = np.clip(
            expit(a*logit(p_te_solo) + g_*logit(p_mk_full[te_idx])),
            1e-3, 1-1e-3)

    keep = ~np.isnan(cum_blend)
    pm_te = pm[keep].copy()
    pm_te["p_blend"] = cum_blend[keep]
    pm_te["p_solo"] = cum_solo[keep]
    pm_te["p_mk"] = p_mk_full[keep]
    pm_te["edge_signed"] = pm_te["p_blend"] - pm_te["p_mk"]
    pm_te["edge_abs"] = np.abs(pm_te["edge_signed"])
    pm_te["bet_side"] = np.where(pm_te["edge_signed"] > 0, "home", "away")
    pm_te["bet_won"] = np.where(pm_te["edge_signed"] > 0,
                                 pm_te["y"], 1 - pm_te["y"])
    print(f"  test n: {len(pm_te)}", file=sys.stderr)

    # =====================================================================
    # 1. Reliability per disagreement bin (does p_blend = actual rate?)
    # =====================================================================
    print(f"\n{'='*80}\n1. RELIABILITY by |Δp| bin — does p_blend predict actual win rate?\n{'='*80}")
    edge_bins = [(0.00, 0.02), (0.02, 0.05), (0.05, 0.08),
                 (0.08, 0.12), (0.12, 0.20), (0.20, 1.00)]
    print(f"  {'edge bin':<14}  {'n':>5}  {'mean_p_blend':>13}  "
          f"{'mean_p_mkt':>11}  {'actual_y':>10}  {'bet_won_rate':>13}  "
          f"{'avg_fill':>9}")
    for lo, hi in edge_bins:
        sub = pm_te[(pm_te.edge_abs >= lo) & (pm_te.edge_abs < hi)]
        if len(sub) < 10:
            continue
        # Bet wins / fills
        fill = np.where(sub["bet_side"] == "home",
                          sub["p_mk"] + TAKER_COST,
                          (1 - sub["p_mk"]) + TAKER_COST)
        print(f"  [{lo:.2f},{hi:.2f})  {len(sub):>5}  "
              f"{sub['p_blend'].mean():>13.4f}  "
              f"{sub['p_mk'].mean():>11.4f}  "
              f"{sub['y'].mean():>10.4f}  "
              f"{sub['bet_won'].mean():>13.4f}  "
              f"{fill.mean():>9.4f}")

    # =====================================================================
    # 2. Per-team breakdown of high-disagreement bets
    # =====================================================================
    print(f"\n{'='*80}\n2. PER-TEAM at |Δp| ≥ 0.05 — which teams drive the failure?\n{'='*80}")
    high = pm_te[pm_te.edge_abs >= 0.05].copy()
    print(f"  high-disagreement bets: {len(high)}")
    # Bet-side win rate per team
    high["bet_team"] = np.where(high["bet_side"] == "home",
                                 high["team_abbr"], high["opp_abbr"])
    by_team = (high.groupby("bet_team").agg(
        n=("bet_won", "size"),
        won=("bet_won", "mean"),
        avg_edge=("edge_abs", "mean"),
        avg_p_blend=("p_blend", "mean"),
        avg_p_mk=("p_mk", "mean"),
    ).reset_index().sort_values("won"))
    print(f"  {'bet_team':<10} {'n':>4} {'won%':>6} {'avg_edge':>9} "
          f"{'avg_p_bl':>9} {'avg_p_mk':>9}")
    print(f"  --- WORST 5 ---")
    for _, r in by_team[by_team.n >= 10].head(5).iterrows():
        print(f"  {r.bet_team:<10} {int(r.n):>4} {r.won*100:>5.1f}%  "
              f"{r.avg_edge:>+8.3f} {r.avg_p_blend:>9.4f} {r.avg_p_mk:>9.4f}")
    print(f"  --- BEST 5 ---")
    for _, r in by_team[by_team.n >= 10].tail(5).iloc[::-1].iterrows():
        print(f"  {r.bet_team:<10} {int(r.n):>4} {r.won*100:>5.1f}%  "
              f"{r.avg_edge:>+8.3f} {r.avg_p_blend:>9.4f} {r.avg_p_mk:>9.4f}")

    # =====================================================================
    # 3. Per-month breakdown
    # =====================================================================
    print(f"\n{'='*80}\n3. PER-MONTH high-disagreement bets\n{'='*80}")
    by_month = (high.groupby("ym").agg(
        n=("bet_won", "size"),
        won=("bet_won", "mean"),
        avg_edge=("edge_abs", "mean"),
    ).reset_index())
    print(f"  {'month':<10} {'n':>4} {'won%':>6} {'avg_edge':>9}")
    for _, r in by_month.iterrows():
        print(f"  {r.ym:<10} {int(r.n):>4} {r.won*100:>5.1f}%  "
              f"{r.avg_edge:>+8.3f}")

    # =====================================================================
    # 4. Tail analysis — distribution of p_blend at extreme edges
    # =====================================================================
    print(f"\n{'='*80}\n4. TAIL ANALYSIS — extreme |Δp| ≥ 0.10 bets\n{'='*80}")
    tail = pm_te[pm_te.edge_abs >= 0.10].copy()
    print(f"  n_tail = {len(tail)}, hit_rate = {tail['bet_won'].mean():.4f}")
    print(f"  avg edge = {tail['edge_abs'].mean():+.3f}")
    print(f"  avg p_blend = {tail['p_blend'].mean():.4f}, "
          f"avg p_mk = {tail['p_mk'].mean():.4f}")
    # When the model says 70%+ it should win 70%+ but if it loses systematically...
    # Look at p_blend distribution
    high_conf = tail[(tail['p_blend'] >= 0.7) | (tail['p_blend'] <= 0.3)]
    print(f"  super-confident (p_blend ≤0.3 or ≥0.7): n={len(high_conf)}, "
          f"hit_rate={high_conf['bet_won'].mean():.4f}")

    return 0


if __name__ == "__main__":
    sys.exit(main())
