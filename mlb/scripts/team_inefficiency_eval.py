#!/usr/bin/env python3
"""Per-team market efficiency + model lift analysis.

Re-runs the walk-forward TabPFN+iso+α/γ pipeline (same as
walk_forward_eval.py) and slices the resulting test predictions by
team — both home (the team the row is from) and opponent. For each
team we report:

  n_games            — sample size in test slice
  base_rate          — actual home win rate when this team is home
  market_ll          — market log-loss on these rows
  blend_ll           — model log-loss on these rows
  drho2              — model lift over market on these rows
  bet_volume         — count of would-be bets at edge >= 0.05
  avg_edge           — mean of |p_blend - p_market| when betting

Highlights teams where the model meaningfully outperforms market and
teams where market is hard to beat. At per-team n~60-80 these are
NOISY; treat as hypothesis-generating, not significance tests.

Run:
    python3 mlb/scripts/team_inefficiency_eval.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import expit, logit
from sklearn.isotonic import IsotonicRegression
from sklearn.metrics import log_loss
from tabpfn import TabPFNClassifier

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data" / "historical"
sys.path.insert(0, str(ROOT / "scripts"))
import benter_seasonal_eval as ev  # noqa: E402

CAP = 0.90
SEEDS = (42, 7, 99)
SUBSAMPLE = 1500
MIN_CAL_GAMES = 600


def main() -> int:
    print("preparing dataframe ...", file=sys.stderr)
    g = ev._prep_dataframe()
    train = g[g.season.isin(range(2019, 2025))].dropna(
        subset=["prev_pythag_winpct", "opp_prev_pythag_winpct"]).copy()
    pm = g[(g.season.isin([2025, 2026])) & g.pm_p.notna()].copy()
    pm = pm.sort_values(["game_date", "gamePk"]).reset_index(drop=True)

    feats = ev.get_features()
    X_tr_full = train[feats].fillna(0).values
    y_tr_full = train["y"].values

    print(f"  train {len(train)}, pm {len(pm)}, features {len(feats)}",
          file=sys.stderr)
    print(f"\nTraining {len(SEEDS)} TabPFN models + predicting ...",
          file=sys.stderr)
    p_pm_per_seed = []
    for s in SEEDS:
        rng = np.random.default_rng(s)
        idx = rng.choice(len(train), SUBSAMPLE, replace=False)
        m = TabPFNClassifier(device="cpu", ignore_pretraining_limits=True)
        m.fit(X_tr_full[idx], y_tr_full[idx])
        p_pm_per_seed.append(m.predict_proba(pm[feats].fillna(0).values)[:, 1])
    p_pm_raw = np.mean(p_pm_per_seed, axis=0)

    pm["p_raw"] = p_pm_raw
    pm["ym"] = pm.game_date.dt.to_period("M").astype(str)
    pm["y"] = pm["y"].astype(int)
    p_mk = np.clip(pm["pm_p"].values, 1e-3, 1 - 1e-3)

    months = sorted(pm.ym.unique())
    cum_blend = np.full(len(pm), np.nan)
    print("\nWalk-forward by month ...", file=sys.stderr)
    for i, mo in enumerate(months):
        cal_mask = pm.ym.isin(months[:i])
        te_mask = pm.ym == mo
        n_cal, n_te = int(cal_mask.sum()), int(te_mask.sum())
        if n_cal < MIN_CAL_GAMES or n_te < 30:
            continue
        cal_idx = np.where(cal_mask)[0]
        te_idx = np.where(te_mask)[0]
        p_cal_raw = pm["p_raw"].values[cal_idx]
        y_cal = pm["y"].values[cal_idx]
        p_mk_cal = p_mk[cal_idx]
        iso = IsotonicRegression(out_of_bounds="clip").fit(p_cal_raw, y_cal)
        p_cal_cal = np.clip(iso.predict(p_cal_raw), 1 - CAP, CAP)
        a, gm, *_ = ev.fit_alpha_gamma(p_cal_cal, p_mk_cal, y_cal,
                                       n_bootstrap=50)
        p_te_cal = np.clip(iso.predict(pm["p_raw"].values[te_idx]),
                           1 - CAP, CAP)
        p_blend = np.clip(expit(a * logit(p_te_cal) + gm * logit(p_mk[te_idx])),
                          1e-3, 1 - 1e-3)
        cum_blend[te_idx] = p_blend

    keep = ~np.isnan(cum_blend)
    pm_te = pm[keep].copy()
    pm_te["p_blend"] = cum_blend[keep]
    pm_te["p_mk"] = p_mk[keep]

    print(f"\nTotal test games: {len(pm_te)}", file=sys.stderr)

    # --- per-team analysis ---
    # For each team T, compile games where T appears (as team_abbr OR opp_abbr).
    # Each row in pm_te is HOME-perspective: team_abbr = home team.
    # We orient the analysis from team T's HOME side (favors p_blend toward home win).
    teams = sorted(set(pm_te.team_abbr.unique()) | set(pm_te.opp_abbr.unique()))

    print("\n=== Per-team Δρ² (when team is HOME, model views row as 'this team will win') ===")
    print(f"{'team':<5} {'n_home':>6} {'home_w%':>8} {'mk_ll':>7} "
          f"{'bl_ll':>7} {'Δρ²':>9} {'mk_p_avg':>8}")
    print("-" * 60)
    home_results = []
    for t in teams:
        sub = pm_te[pm_te.team_abbr == t]
        if len(sub) < 20:
            continue
        ll_mk = log_loss(sub["y"], np.clip(sub["p_mk"], 1e-3, 1-1e-3))
        ll_bl = log_loss(sub["y"], np.clip(sub["p_blend"], 1e-3, 1-1e-3))
        _, _, drho2, _ = ev.compute_delta_rho2(
            sub["p_mk"].values, sub["p_blend"].values, sub["y"].values)
        home_results.append({
            "team": t, "n": len(sub),
            "home_w_pct": sub["y"].mean(),
            "mk_ll": ll_mk, "bl_ll": ll_bl,
            "drho2": drho2, "mk_p_avg": sub["p_mk"].mean(),
        })

    home_df = pd.DataFrame(home_results).sort_values("drho2", ascending=False)
    print(f"\n--- TOP 8 teams by Δρ² (model beats market most as home) ---")
    for _, r in home_df.head(8).iterrows():
        print(f"  {r['team']:<5} {r['n']:>6}  {r['home_w_pct']:>7.3f} "
              f"{r['mk_ll']:>7.4f} {r['bl_ll']:>7.4f} {r['drho2']:>+8.4f} "
              f"{r['mk_p_avg']:>8.3f}")
    print(f"\n--- BOTTOM 8 teams by Δρ² (model loses worst as home) ---")
    for _, r in home_df.tail(8).iloc[::-1].iterrows():
        print(f"  {r['team']:<5} {r['n']:>6}  {r['home_w_pct']:>7.3f} "
              f"{r['mk_ll']:>7.4f} {r['bl_ll']:>7.4f} {r['drho2']:>+8.4f} "
              f"{r['mk_p_avg']:>8.3f}")

    # Per-team but combining home + away (a TEAM-level signal, not a side-level one)
    # When team is HOME: y=1 if they win (home_y), p_blend=p(home wins)
    # When team is AWAY: y=1 if they win (1 - home_y), p_blend=1 - p(home wins)
    print("\n\n=== Per-team Δρ² combining HOME + AWAY (model on this team's win) ===")
    combined_results = []
    for t in teams:
        # home rows (team_abbr == t)
        h = pm_te[pm_te.team_abbr == t].copy()
        h["team_p_blend"] = h["p_blend"]
        h["team_p_mk"] = h["p_mk"]
        h["team_y"] = h["y"]
        # away rows (opp_abbr == t) — invert
        a = pm_te[pm_te.opp_abbr == t].copy()
        a["team_p_blend"] = 1 - a["p_blend"]
        a["team_p_mk"] = 1 - a["p_mk"]
        a["team_y"] = 1 - a["y"]
        if len(h) + len(a) < 40:
            continue
        df = pd.concat([h, a], ignore_index=True)
        p_blend = np.clip(df["team_p_blend"].values, 1e-3, 1-1e-3)
        p_mk = np.clip(df["team_p_mk"].values, 1e-3, 1-1e-3)
        y = df["team_y"].values
        _, _, drho2, _ = ev.compute_delta_rho2(p_mk, p_blend, y)
        ll_mk = log_loss(y, p_mk)
        ll_bl = log_loss(y, p_blend)
        combined_results.append({
            "team": t, "n": len(df),
            "win_pct": y.mean(),
            "mk_ll": ll_mk, "bl_ll": ll_bl, "drho2": drho2,
            "avg_mk_p": p_mk.mean(),
        })

    cdf = pd.DataFrame(combined_results).sort_values("drho2", ascending=False)
    print(f"\n--- TOP 10 teams (model beats market most overall) ---")
    print(f"{'team':<5} {'n':>5} {'win%':>7} {'mk_ll':>7} {'bl_ll':>7} {'Δρ²':>9} {'mk_p_avg':>8}")
    for _, r in cdf.head(10).iterrows():
        print(f"  {r['team']:<5} {r['n']:>5}  {r['win_pct']:>6.3f} "
              f"{r['mk_ll']:>7.4f} {r['bl_ll']:>7.4f} {r['drho2']:>+8.4f} "
              f"{r['avg_mk_p']:>8.3f}")
    print(f"\n--- BOTTOM 10 teams (model loses worst overall) ---")
    for _, r in cdf.tail(10).iloc[::-1].iterrows():
        print(f"  {r['team']:<5} {r['n']:>5}  {r['win_pct']:>6.3f} "
              f"{r['mk_ll']:>7.4f} {r['bl_ll']:>7.4f} {r['drho2']:>+8.4f} "
              f"{r['avg_mk_p']:>8.3f}")

    # Save full CSV
    out_csv = DATA / "team_inefficiency.csv"
    cdf.to_csv(out_csv, index=False)
    print(f"\nfull results: {out_csv}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
