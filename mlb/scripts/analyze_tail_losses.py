#!/usr/bin/env python3
"""Analyze tail-disagreement games we lost on.

For high-disagreement (|Δp|≥0.10) bets that LOST, surface the game
details (teams, date, score, starter, ump, weather) so we can hunt for
qualitative patterns the model missed.

Run:
    python3 mlb/scripts/analyze_tail_losses.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import expit, logit
from sklearn.isotonic import IsotonicRegression
import catboost as cb

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data" / "historical"
sys.path.insert(0, str(ROOT / "scripts"))
import benter_seasonal_eval as ev  # noqa: E402

CAP = 0.90
MIN_CAL = 600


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
    m = cb.CatBoostClassifier(iterations=50, depth=3, learning_rate=0.05,
                                loss_function="Logloss", verbose=0)
    m.fit(train[feats].fillna(0).values, train["y"].values)
    p_pm_raw = m.predict_proba(pm[feats].fillna(0).values)[:, 1]
    p_mk_full = np.clip(pm["pm_p"].values, 1e-3, 1 - 1e-3)

    months = sorted(pm.ym.unique())
    cum_blend = np.full(len(pm), np.nan)
    for i, mo in enumerate(months):
        cal_mask = pm.ym.isin(months[:i]); te_mask = pm.ym == mo
        if int(cal_mask.sum()) < MIN_CAL or int(te_mask.sum()) < 30:
            continue
        ci = np.where(cal_mask)[0]; ti = np.where(te_mask)[0]
        iso = IsotonicRegression(out_of_bounds="clip").fit(
            p_pm_raw[ci], pm["y"].values[ci])
        p_cc = np.clip(iso.predict(p_pm_raw[ci]), 1 - CAP, CAP)
        a, g_, *_ = ev.fit_alpha_gamma(
            p_cc, p_mk_full[ci], pm["y"].values[ci], n_bootstrap=50)
        p_ts = np.clip(iso.predict(p_pm_raw[ti]), 1 - CAP, CAP)
        cum_blend[ti] = np.clip(
            expit(a * logit(p_ts) + g_ * logit(p_mk_full[ti])),
            1e-3, 1 - 1e-3)

    keep = ~np.isnan(cum_blend)
    pm_te = pm[keep].copy()
    pm_te["p_blend"] = cum_blend[keep]
    pm_te["p_mk"] = p_mk_full[keep]
    pm_te["edge_signed"] = pm_te["p_blend"] - pm_te["p_mk"]
    pm_te["edge_abs"] = np.abs(pm_te["edge_signed"])
    pm_te["bet_side"] = np.where(pm_te["edge_signed"] > 0, "home", "away")
    pm_te["bet_won"] = np.where(pm_te["edge_signed"] > 0,
                                 pm_te["y"], 1 - pm_te["y"])
    pm_te["bet_team"] = np.where(pm_te["bet_side"] == "home",
                                  pm_te["team_abbr"], pm_te["opp_abbr"])
    pm_te["fade_team"] = np.where(pm_te["bet_side"] == "home",
                                   pm_te["opp_abbr"], pm_te["team_abbr"])

    # =====================================================================
    # Look at high-disagreement LOSSES
    # =====================================================================
    high_lost = pm_te[(pm_te["edge_abs"] >= 0.10) & (pm_te["bet_won"] == 0)].copy()
    high_won = pm_te[(pm_te["edge_abs"] >= 0.10) & (pm_te["bet_won"] == 1)].copy()
    print(f"\nHigh-disagreement (|Δp|≥0.10) games: {len(high_lost)+len(high_won)}")
    print(f"  Won:  {len(high_won)}  ({len(high_won)/(len(high_lost)+len(high_won))*100:.1f}%)")
    print(f"  Lost: {len(high_lost)}  ({len(high_lost)/(len(high_lost)+len(high_won))*100:.1f}%)")

    # Pull game scores from schedules
    sched = json.loads((DATA / "schedules.json").read_text())
    gpk_to_score = {}
    for d, games in sched.items():
        for g in games or []:
            pk = g.get("gamePk")
            if pk:
                ls = g.get("linescore") or {}
                t = ls.get("teams") or {}
                h = (t.get("home") or {}).get("runs")
                a = (t.get("away") or {}).get("runs")
                gpk_to_score[int(pk)] = (h, a)

    # Sort losses by edge_abs descending — biggest model overconfidence
    print(f"\n{'='*120}")
    print("TOP 30 BIGGEST LOSSES (|Δp| descending)")
    print(f"{'='*120}")
    print(f"{'date':<12} {'matchup':<14} {'bet_side':<5} {'bet_team':<5} "
          f"{'p_blend':>8} {'p_mk':>7} {'edge':>6} {'score':<10} {'?':>1}")
    print("-" * 100)
    high_lost_sorted = high_lost.sort_values("edge_abs", ascending=False)
    for _, r in high_lost_sorted.head(30).iterrows():
        score = gpk_to_score.get(int(r["gamePk"]), (None, None))
        score_str = f"{r['team_abbr']} {score[0]}-{score[1]} {r['opp_abbr']}" if score[0] is not None else "?"
        # If bet was on home, p_blend means home prob; if bet on away, we wanted 1-p_blend > 1-p_mk
        if r["bet_side"] == "home":
            bl_str = f"{r['p_blend']:.3f}"
            mk_str = f"{r['p_mk']:.3f}"
        else:
            bl_str = f"{1-r['p_blend']:.3f}"
            mk_str = f"{1-r['p_mk']:.3f}"
        print(f"{r['game_date'].date()}  {r['team_abbr']}@{r['opp_abbr']:<5} "
              f"{r['bet_side']:<5} {r['bet_team']:<5} "
              f"{bl_str:>8} {mk_str:>7} {r['edge_abs']:>6.3f} "
              f"{score_str:<14} L")

    # Now also show top 30 WINS at high disagreement, for contrast
    print(f"\n{'='*120}")
    print("TOP 30 BIGGEST WINS (|Δp| descending)")
    print(f"{'='*120}")
    print(f"{'date':<12} {'matchup':<14} {'bet_side':<5} {'bet_team':<5} "
          f"{'p_blend':>8} {'p_mk':>7} {'edge':>6} {'score':<10} {'?':>1}")
    print("-" * 100)
    high_won_sorted = high_won.sort_values("edge_abs", ascending=False)
    for _, r in high_won_sorted.head(30).iterrows():
        score = gpk_to_score.get(int(r["gamePk"]), (None, None))
        score_str = f"{r['team_abbr']} {score[0]}-{score[1]} {r['opp_abbr']}" if score[0] is not None else "?"
        if r["bet_side"] == "home":
            bl_str = f"{r['p_blend']:.3f}"; mk_str = f"{r['p_mk']:.3f}"
        else:
            bl_str = f"{1-r['p_blend']:.3f}"; mk_str = f"{1-r['p_mk']:.3f}"
        print(f"{r['game_date'].date()}  {r['team_abbr']}@{r['opp_abbr']:<5} "
              f"{r['bet_side']:<5} {r['bet_team']:<5} "
              f"{bl_str:>8} {mk_str:>7} {r['edge_abs']:>6.3f} "
              f"{score_str:<14} W")

    # Aggregate patterns in losses
    print(f"\n{'='*120}\nLOSS-PATTERN AGGREGATES")
    print(f"{'='*120}")
    # By bet team
    by_bet = (high_lost.groupby("bet_team")
                  .size().reset_index(name="n_lost")
                  .sort_values("n_lost", ascending=False).head(10))
    print(f"\nTeams we BET on most often AND lost (top 10):")
    for _, r in by_bet.iterrows():
        won = (high_won["bet_team"] == r["bet_team"]).sum()
        print(f"  {r['bet_team']:<5}  lost={r['n_lost']:>3}  won={won:>3}  "
              f"win_rate={won/(r['n_lost']+won)*100:>4.1f}%")

    # By month
    high_lost["ym"] = high_lost["game_date"].dt.to_period("M").astype(str)
    by_month = high_lost.groupby("ym").size()
    print(f"\nLosses by month:")
    for mo, n in by_month.items():
        won = (high_won.assign(ym=high_won["game_date"].dt.to_period("M").astype(str))
               .groupby("ym").size().get(mo, 0))
        print(f"  {mo}: lost={n}, won={won}")

    return 0


if __name__ == "__main__":
    sys.exit(main())
