#!/usr/bin/env python3
"""Show before/after predictions on specific games to verify motivation
features are doing what we expected.

Pulls the actual motivation feature VALUES for known tail-loss games and
shows how the model's p_blend changes with vs. without these features.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit, logit
from sklearn.isotonic import IsotonicRegression
import catboost as cb

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data" / "historical"
sys.path.insert(0, str(ROOT / "scripts"))
import benter_seasonal_eval as ev  # noqa: E402

CAP = 0.90
MIN_CAL = 600

# Specific tail-loss games we want to inspect (date, away_abbr, home_abbr,
# expected story).
INSPECT = [
    # (date, away, home, why)
    ("2025-09-28", "CWS", "WSH",  "Game 162, both eliminated; CWS 8-0 WSH"),
    ("2025-08-04", "TOR", "COL",  "COL on worst-modern-MLB pace; TOR 15-1 COL"),
    ("2025-08-05", "TOR", "COL",  "Same series; TOR 10-4 COL"),
    ("2025-08-06", "TOR", "COL",  "Same series; TOR 20-1 COL"),
    ("2025-06-15", "COL", "ATL",  "ATL home heavy fav; ATL 1-10 COL"),
    ("2026-04-04", "LAA", "SEA",  "Soriano early-season breakout; LAA 1-0"),
    ("2026-04-12", "MIL", "WSH",  "MIL on losing streak; WSH 8-6 MIL"),
    # Also a control where model probably stays the same
    ("2025-07-12", "BOS", "TB",   "Mid-season normal game; BOS 1-0 TB"),
]


def run_pipeline(feats, train, pm, p_mk_full, label):
    """Train CatBoost on `feats`; walk-forward iso+α/γ; return p_blend per game."""
    m = cb.CatBoostClassifier(iterations=50, depth=3, learning_rate=0.05,
                                loss_function="Logloss", verbose=0)
    m.fit(train[feats].fillna(0).values, train["y"].values)
    p_pm_raw = m.predict_proba(pm[feats].fillna(0).values)[:, 1]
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
    return cum_blend


def main() -> int:
    print("preparing ...", file=sys.stderr)
    g = ev._prep_dataframe()
    train = g[g.season.isin(range(2019, 2025))].dropna(
        subset=["prev_pythag_winpct", "opp_prev_pythag_winpct"]).copy()
    pm = g[(g.season.isin([2025, 2026])) & g.pm_p.notna()].copy()
    pm = pm.sort_values(["game_date", "gamePk"]).reset_index(drop=True)
    pm["ym"] = pm.game_date.dt.to_period("M").astype(str)
    pm["y"] = pm["y"].astype(int)
    p_mk_full = np.clip(pm["pm_p"].values, 1e-3, 1 - 1e-3)

    feats_off = ev.get_features(include_motivation=False)
    feats_on = ev.get_features(include_motivation=True)
    print(f"  features without motivation: {len(feats_off)}", file=sys.stderr)
    print(f"  features with motivation:    {len(feats_on)}", file=sys.stderr)

    # Train both pipelines
    print("\ntraining model WITHOUT motivation ...", file=sys.stderr)
    p_blend_off = run_pipeline(feats_off, train, pm, p_mk_full, "off")
    print("training model WITH motivation ...", file=sys.stderr)
    p_blend_on = run_pipeline(feats_on, train, pm, p_mk_full, "on")

    pm["p_blend_off"] = p_blend_off
    pm["p_blend_on"] = p_blend_on
    pm["p_mk"] = p_mk_full
    pm["edge_off"] = pm["p_blend_off"] - pm["p_mk"]
    pm["edge_on"] = pm["p_blend_on"] - pm["p_mk"]

    # Pull the motivation feature columns (raw values) for display
    motiv_cols = ["team_is_eliminated", "team_winpct_ytd", "team_run_diff_ytd",
                  "opp_team_is_eliminated", "opp_team_winpct_ytd",
                  "opp_team_run_diff_ytd"]

    # =========================================================================
    print(f"\n{'='*100}")
    print("BEFORE / AFTER PREDICTIONS ON SPECIFIC TAIL-LOSS GAMES")
    print(f"{'='*100}")

    for date, away, home, why in INSPECT:
        # Each row in pm is home perspective: team_abbr=home, opp_abbr=away
        hit = pm[(pm["game_date"].dt.strftime("%Y-%m-%d") == date) &
                 (pm["team_abbr"] == home) & (pm["opp_abbr"] == away)]
        if len(hit) == 0:
            print(f"\n  {date} {away}@{home}: NOT FOUND in PM-covered slice")
            continue
        r = hit.iloc[0]
        print(f"\n  ─── {date}  {away} @ {home}  (home {home}) ───")
        print(f"  Story: {why}")
        # Outcome
        rs, ra = r.get("rs"), r.get("ra")
        if rs is not None and ra is not None and not pd.isna(rs):
            winner = home if rs > ra else away
            print(f"  Final score:    home {home} {int(rs)}, away {away} {int(ra)}  →  {winner} won")
        # Motivation features (this row's HOME team perspective)
        print(f"  Motivation features:")
        print(f"    home {home}:  is_eliminated={int(r['team_is_eliminated'])}  "
              f"winpct_ytd={r['team_winpct_ytd']:.3f}  "
              f"run_diff_ytd={int(r['team_run_diff_ytd'])}")
        print(f"    away {away}:  is_eliminated={int(r['opp_team_is_eliminated'])}  "
              f"winpct_ytd={r['opp_team_winpct_ytd']:.3f}  "
              f"run_diff_ytd={int(r['opp_team_run_diff_ytd'])}")
        # Predictions
        print(f"  Probabilities (HOME wins):")
        print(f"    market p_pm:        {r['p_mk']:.3f}")
        print(f"    blend WITHOUT motiv: {r['p_blend_off']:.3f}  (edge: {r['edge_off']:+.3f})")
        print(f"    blend WITH motiv:    {r['p_blend_on']:.3f}  (edge: {r['edge_on']:+.3f})")
        # Did the bet decision change?
        thr = 0.08
        def decision(edge):
            if abs(edge) < thr: return "PASS (no edge)"
            return f"BET {'home' if edge > 0 else 'away'}"
        d_off = decision(r["edge_off"])
        d_on = decision(r["edge_on"])
        change = " ← DECISION CHANGED" if d_off != d_on else ""
        print(f"  Decision @ thr 0.08:  WITHOUT='{d_off}'  WITH='{d_on}'{change}")
        # Did either decision win?
        if rs is not None and not pd.isna(rs):
            home_won = int(rs > ra)
            for label, edge in [("WITHOUT", r["edge_off"]), ("WITH   ", r["edge_on"])]:
                if abs(edge) < thr:
                    out_str = "(no bet)"
                elif edge > 0:
                    out_str = "WON" if home_won == 1 else "LOST"
                else:
                    out_str = "WON" if home_won == 0 else "LOST"
                print(f"    {label} bet outcome: {out_str}")

    # =========================================================================
    print(f"\n{'='*100}")
    print("AGGREGATE: how often does the decision change at threshold 0.08?")
    print(f"{'='*100}")
    pm_test = pm[(pm["edge_off"].notna()) & (pm["edge_on"].notna())].copy()
    thr = 0.08
    pm_test["bet_off"] = np.where(np.abs(pm_test["edge_off"]) >= thr,
                                    np.sign(pm_test["edge_off"]).astype(int), 0)
    pm_test["bet_on"] = np.where(np.abs(pm_test["edge_on"]) >= thr,
                                   np.sign(pm_test["edge_on"]).astype(int), 0)
    same = (pm_test["bet_off"] == pm_test["bet_on"]).sum()
    new_bets = ((pm_test["bet_off"] == 0) & (pm_test["bet_on"] != 0)).sum()
    dropped_bets = ((pm_test["bet_off"] != 0) & (pm_test["bet_on"] == 0)).sum()
    flipped = ((pm_test["bet_off"] != 0) & (pm_test["bet_on"] != 0) &
                 (pm_test["bet_off"] != pm_test["bet_on"])).sum()
    print(f"  total games in test slice: {len(pm_test)}")
    print(f"  same decision:             {same}")
    print(f"  new bets (added):          {new_bets}")
    print(f"  dropped bets:              {dropped_bets}")
    print(f"  flipped (home → away or vice versa): {flipped}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
