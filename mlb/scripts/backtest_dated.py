#!/usr/bin/env python3
"""Retroactively run variant D on a specific historical date with strict
calibration cutoff (e.g., predict May 11 using only PM data through May 10).

Methodology:
  1. Train CatBoost (50/3/0.05) on 2019-2024 home rows (fixed; matches D)
  2. Fit iso + α/γ on PM rows with game_date <= cal_thru (strict cutoff)
  3. Score the games on target_date (must be in features.parquet, i.e.
     completed games whose boxscores have been ingested)
  4. Print per-game prediction details + simulated Kelly stake

Usage:
    python3 mlb/scripts/backtest_dated.py --date 2026-05-11 --cal-thru 2026-05-10
    python3 mlb/scripts/backtest_dated.py --date 2026-05-11 --cal-thru 2026-05-10 --thr 0.04
"""

from __future__ import annotations

import argparse
import sys
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit, logit
from sklearn.isotonic import IsotonicRegression
from sklearn.metrics import log_loss

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
import benter_seasonal_eval as ev  # noqa: E402

EPS = 1e-9
CAP = 0.90
KELLY_FRAC = 0.10
TAKER_FEE = 0.01
MIN_STAKE = 0.50


def fit_alpha_gamma(p_fund, p_mk, y, n_bootstrap=300, seed=42):
    """Logit-pool α/γ fit + 95% CI on α via bootstrap (same shape as
    benter_seasonal_eval.fit_alpha_gamma)."""
    lf_full = logit(np.clip(p_fund, EPS, 1-EPS))
    lm_full = logit(np.clip(p_mk, EPS, 1-EPS))
    y_full = np.asarray(y)

    def make_negll(lf, lm, yy):
        def f(params):
            a, g = params
            p = np.clip(expit(a*lf + g*lm), EPS, 1-EPS)
            return float(-np.mean(yy*np.log(p) + (1-yy)*np.log(1-p)))
        return f

    res = minimize(make_negll(lf_full, lm_full, y_full), [0.0, 1.0],
                    method='Nelder-Mead', options={"maxiter": 200, "xatol": 1e-3})
    a, gm = float(res.x[0]), float(res.x[1])

    rng = np.random.default_rng(seed)
    boots = []
    for _ in range(n_bootstrap):
        idx = rng.integers(0, len(y_full), len(y_full))
        rb = minimize(make_negll(lf_full[idx], lm_full[idx], y_full[idx]),
                       [0.0, 1.0], method='Nelder-Mead',
                       options={"maxiter": 150, "xatol": 1e-3})
        boots.append(rb.x[0])
    return a, gm, float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--date", required=True, help="ISO date to score (e.g. 2026-05-11)")
    ap.add_argument("--cal-thru", required=True,
                     help="Inclusive cutoff for calibration data (e.g. 2026-05-10)")
    ap.add_argument("--thr", type=float, default=0.02,
                     help="Edge threshold (default 0.02 = variant D production)")
    ap.add_argument("--bankroll", type=float, default=100.0)
    args = ap.parse_args()

    target = date.fromisoformat(args.date)
    cal_thru = date.fromisoformat(args.cal_thru)
    assert cal_thru < target, "cal_thru must be strictly before target date"

    print(f"\n=== variant D backtest — predict {target}, cal thru {cal_thru} ===\n",
            file=sys.stderr)

    g = ev._prep_dataframe()
    feats = ev.get_features()
    g["game_date"] = pd.to_datetime(g["game_date"])

    # Train CatBoost on 2019-2024 home rows (matches variant D fundamental)
    train = g[g["season"].isin(range(2019, 2025))].dropna(
        subset=["prev_pythag_winpct", "opp_prev_pythag_winpct"]).copy()
    print(f"  train rows (2019-2024): {len(train):,}", file=sys.stderr)
    print(f"  training CatBoost (50/3/0.05) ...", file=sys.stderr)
    X_tr = train[feats].fillna(0).values
    y_tr = train["y"].values
    model = ev.fit_catboost(X_tr, y_tr)

    # Cal panel: all PM rows with game_date <= cal_thru and a settled outcome
    cal_mask = (g["pm_p"].notna() & g["y"].notna()
                & (g["game_date"].dt.date <= cal_thru))
    cal = g[cal_mask].copy().sort_values("game_date").reset_index(drop=True)
    print(f"  cal rows (PM ≤ {cal_thru}): {len(cal):,}", file=sys.stderr)
    print(f"  cal date range: {cal.game_date.min().date()} → "
            f"{cal.game_date.max().date()}", file=sys.stderr)

    p_raw_cal = model.predict_proba(cal[feats].fillna(0).values)[:, 1]
    iso = IsotonicRegression(out_of_bounds="clip").fit(p_raw_cal, cal["y"].values)
    p_cal_cal = np.clip(iso.predict(p_raw_cal), 1-CAP, CAP)
    p_mk_cal = np.clip(cal["pm_p"].values, EPS, 1-EPS)
    a, gm, a_lo, a_hi = fit_alpha_gamma(p_cal_cal, p_mk_cal, cal["y"].values)
    excl = "✓" if (a_lo > 0 or a_hi < 0) else "✗"
    print(f"  α = {a:+.3f}  [95% CI {a_lo:+.3f}, {a_hi:+.3f}]  {excl}",
            file=sys.stderr)
    print(f"  γ = {gm:+.3f}", file=sys.stderr)
    p_blend_cal = np.clip(expit(a * logit(p_cal_cal) + gm * logit(p_mk_cal)),
                            EPS, 1-EPS)
    print(f"  cal log-loss:  market={log_loss(cal['y'].values, p_mk_cal):.4f}"
            f"  blend={log_loss(cal['y'].values, p_blend_cal):.4f}",
            file=sys.stderr)

    # Score target date
    tgt = g[(g["game_date"].dt.date == target) & g["pm_p"].notna()].copy()
    tgt = tgt.sort_values("gamePk").reset_index(drop=True)
    print(f"\n  target rows ({target}, PM-covered): {len(tgt)}", file=sys.stderr)
    if len(tgt) == 0:
        print(f"  No PM-covered rows for {target}. Refresh data?", file=sys.stderr)
        return 1

    X_tgt = tgt[feats].fillna(0).values
    p_raw_t = model.predict_proba(X_tgt)[:, 1]
    p_cal_t = np.clip(iso.predict(p_raw_t), 1-CAP, CAP)
    p_pm_t = np.clip(tgt["pm_p"].values, EPS, 1-EPS)
    p_blend_t = np.clip(expit(a * logit(p_cal_t) + gm * logit(p_pm_t)),
                            EPS, 1-EPS)
    edge_t = p_blend_t - p_pm_t

    # Print per-game results
    print(f"\n=== predictions for {target}  (thr={args.thr}, kelly={KELLY_FRAC}) ===")
    print(f"{'matchup':<14} {'p_raw':>7} {'p_cal':>7} {'p_pm':>7} {'p_blend':>8} "
            f"{'edge':>7} {'side':>5} {'stake':>7} {'outcome':>8} {'pnl':>7}")
    print("-" * 100)
    bk = args.bankroll
    total_stake = 0.0
    total_pnl = 0.0
    n_bet = 0
    n_win = 0
    for _, r in tgt.iterrows():
        i = r.name
        edge = float(edge_t[i])
        p_blend = float(p_blend_t[i])
        p_pm = float(p_pm_t[i])
        p_fund = float(p_cal_t[i])
        p_raw = float(p_raw_t[i])
        y_obs = int(r["y"]) if pd.notna(r["y"]) else None
        # is_home==1 ⇒ team_abbr is the home team, opp_abbr is away
        home = r.get("team_abbr", "?")
        away = r.get("opp_abbr", "?")
        matchup = f"{away}@{home}"
        side = "-"
        stake = 0.0
        pnl = 0.0
        outcome = "?"
        if abs(edge) >= args.thr:
            if edge > 0:
                fill = min(p_pm + TAKER_FEE, 0.99)
                p_my = p_blend
                side = "HOME"
                bet_home = True
            else:
                fill = min((1 - p_pm) + TAKER_FEE, 0.99)
                p_my = 1 - p_blend
                side = "AWAY"
                bet_home = False
            if fill < 0.99:
                kelly_pct = max(0.0, (p_my - fill) / (1 - fill))
                stake_c = bk * KELLY_FRAC * kelly_pct
                if stake_c >= MIN_STAKE:
                    stake = stake_c
                    n_bet += 1
                    total_stake += stake
                    if y_obs is not None:
                        won = y_obs if bet_home else (1 - y_obs)
                        if won:
                            pnl = stake * (1.0/fill - 1.0)
                            outcome = "W"
                            n_win += 1
                        else:
                            pnl = -stake
                            outcome = "L"
                        total_pnl += pnl
                    else:
                        outcome = "PEND"
                else:
                    # Edge met threshold but stake < $0.50 minimum
                    side = "skip"
                    if y_obs is not None:
                        outcome = "W" if y_obs == 1 else "L"
        else:
            side = "PASS"
            if y_obs is not None:
                outcome = "W" if y_obs == 1 else "L"
        print(f"{matchup:<14} {p_raw:>7.3f} {p_fund:>7.3f} {p_pm:>7.3f} "
                f"{p_blend:>8.3f} {edge:>+7.3f} {side:>5} "
                f"${stake:>6.2f} {outcome:>8} ${pnl:>+6.2f}")

    print()
    print(f"  bets: {n_bet}  wins: {n_win}  hit: "
            f"{(n_win/n_bet*100) if n_bet else 0:.1f}%")
    print(f"  total stake: ${total_stake:.2f}  total PnL: ${total_pnl:+.2f}  "
            f"PnL/$: {(total_pnl/total_stake*100) if total_stake else 0:+.1f}%")
    return 0


if __name__ == "__main__":
    sys.exit(main())
