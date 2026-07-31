#!/usr/bin/env python3
"""Online walk-forward simulation for MLB — refit iso + α/γ before every bet.

Setup:
  1. Train fundamental CatBoost ONCE on 2019-2024 home rows (pre-PM era)
  2. Order all PM-covered home rows chronologically (2025 + 2026)
  3. Initial calibration: first INIT_CAL_N rows (default 500)
  4. For each subsequent row i:
       a. Refit iso + α/γ on rows 1..i-1
       b. Predict row i using fitted iso + α/γ
       c. Simulate Kelly bet decision at threshold + kelly_frac
       d. Record outcome and PnL
       e. Add row i (with true outcome) to calibration data

Most rigorous OOS — every bet is honest at decision time, no peeking.
Sweeps thresholds at end.

Production policy defaults: threshold=0.06, kelly_frac=0.10, cap=0.90,
taker_fee=0.01, bankroll=$100.

Usage:
    python3 mlb/scripts/online_walk_forward.py
    python3 mlb/scripts/online_walk_forward.py --init-cal 500 --threshold 0.06
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit, logit
from sklearn.isotonic import IsotonicRegression
from sklearn.metrics import log_loss

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
from benter_seasonal_eval import (  # noqa: E402
    _prep_dataframe, get_features, fit_catboost,
)

CAP = 0.90
EPS = 1e-9
INIT_CAL_N = 500
THRESHOLD = 0.06
KELLY_FRAC = 0.10
TAKER_FEE = 0.01
START_BK = 100.0
MIN_STAKE = 0.50
GAMES_PER_YEAR = 162


def fit_ag_point(p_fund, p_mk, y):
    """Single Nelder-Mead α/γ fit — no bootstrap per step (we compute final CI separately)."""
    lf = logit(np.clip(p_fund, EPS, 1-EPS))
    lm = logit(np.clip(p_mk, EPS, 1-EPS))
    def neg_ll(params):
        a, g = params
        p = expit(a*lf + g*lm)
        p = np.clip(p, EPS, 1-EPS)
        return float(-np.mean(y*np.log(p) + (1-y)*np.log(1-p)))
    res = minimize(neg_ll, [0.0, 1.0], method="Nelder-Mead",
                   options={"maxiter": 200, "xatol": 1e-3})
    return float(res.x[0]), float(res.x[1])


def run_online(init_cal_n: int = INIT_CAL_N,
                threshold: float = THRESHOLD,
                refit_every: int = 1) -> dict:
    print(f"\n=== MLB ONLINE WALK-FORWARD ===", file=sys.stderr)
    print(f"  preparing dataframe…", file=sys.stderr)
    g = _prep_dataframe()
    features = get_features()
    print(f"  total home rows: {len(g)}  features: {len(features)}", file=sys.stderr)

    # Train pool = 2019-2024 (no PM coverage)
    train_seasons = [2019, 2020, 2021, 2022, 2023, 2024]
    train = g[g["season"].isin(train_seasons)].copy()
    train = train.dropna(subset=["prev_pythag_winpct",
                                    "opp_prev_pythag_winpct"]).copy()
    print(f"  training CatBoost on {len(train)} rows (2019-2024)…",
            file=sys.stderr)
    X_tr = train[features].fillna(0).values
    y_tr = train["y"].values
    model = fit_catboost(X_tr, y_tr)

    # All PM-covered rows in chronological order
    pm = g[g["pm_p"].notna()].copy()
    pm = pm.sort_values(["game_date", "gamePk"]).reset_index(drop=True)
    print(f"  PM-covered rows: {len(pm)}  init_cal={init_cal_n}",
            file=sys.stderr)
    print(f"  PM date range: {pm['game_date'].min().date()} → "
            f"{pm['game_date'].max().date()}", file=sys.stderr)

    # Pre-compute fundamental predictions for ALL PM rows (fixed)
    p_fund = model.predict_proba(pm[features].fillna(0).values)[:, 1]
    pm["p_fund"] = p_fund

    if init_cal_n >= len(pm):
        return {"error": "init_cal_n >= n_pm"}

    bk = START_BK
    curve = [bk]
    bets = []
    alpha_path = []
    gamma_path = []

    iso = None
    alpha = None
    gamma = None

    for i in range(init_cal_n, len(pm)):
        if (i - init_cal_n) % refit_every == 0:
            cal = pm.iloc[:i]
            iso = IsotonicRegression(out_of_bounds="clip").fit(
                cal["p_fund"].to_numpy(), cal["y"].to_numpy())
            p_cal_cal = np.clip(iso.predict(cal["p_fund"].to_numpy()),
                                  1-CAP, CAP)
            alpha, gamma = fit_ag_point(
                p_cal_cal,
                np.clip(cal["pm_p"].to_numpy(), EPS, 1-EPS),
                cal["y"].to_numpy())
        alpha_path.append(alpha)
        gamma_path.append(gamma)

        target = pm.iloc[i]
        p_cal_t = float(np.clip(iso.predict([target["p_fund"]])[0], 1-CAP, CAP))
        p_pm_t = float(np.clip(target["pm_p"], EPS, 1-EPS))
        p_blend = float(expit(alpha*logit(p_cal_t) + gamma*logit(p_pm_t)))
        edge = p_blend - p_pm_t

        bet_made = False
        won = None
        pnl = 0.0
        stake = 0.0
        side = None
        if abs(edge) >= threshold:
            if edge > 0:
                fill = min(p_pm_t + TAKER_FEE, 0.99)
                p_my = p_blend
                side = "home"
            else:
                fill = min((1 - p_pm_t) + TAKER_FEE, 0.99)
                p_my = 1 - p_blend
                side = "away"
            if fill < 0.99:
                kelly_pct = max(0.0, (p_my - fill) / (1 - fill))
                stake_candidate = bk * KELLY_FRAC * kelly_pct
                if stake_candidate >= MIN_STAKE:
                    stake = stake_candidate
                    won = int(target["y"]) if side == "home" \
                            else int(1 - target["y"])
                    pnl = stake * (1.0/fill - 1.0) if won else -stake
                    bk += pnl
                    curve.append(bk)
                    bet_made = True

        bets.append({
            "game_date": target["game_date"],
            "i": i,
            "p_fund": target["p_fund"],
            "p_cal": p_cal_t,
            "p_pm": p_pm_t,
            "p_blend": p_blend,
            "edge": edge,
            "alpha": alpha, "gamma": gamma,
            "bet": bet_made,
            "side": side,
            "stake": stake,
            "won": won,
            "pnl": pnl,
            "bk_after": bk,
            "y": int(target["y"]),
        })

    bets_df = pd.DataFrame(bets)
    actual = bets_df[bets_df["bet"]]
    n_total = len(bets_df)
    n_bets = len(actual)
    n_wins = int((actual["won"] == 1).sum()) if n_bets else 0
    hit_rate = (n_wins / n_bets) if n_bets else float("nan")
    pnl_total = float(actual["pnl"].sum()) if n_bets else 0.0
    staked_total = float(actual["stake"].sum()) if n_bets else 0.0
    pnl_per_dollar = (pnl_total / staked_total) if staked_total > 0 else float("nan")

    curve_arr = np.array(curve)
    if len(curve_arr) > 1:
        returns = np.diff(curve_arr) / curve_arr[:-1]
        sharpe = (returns.mean() / returns.std() * np.sqrt(GAMES_PER_YEAR)
                    if returns.std() > 0 else float("nan"))
    else:
        sharpe = float("nan")
    running_max = np.maximum.accumulate(curve_arr)
    max_dd = float(((curve_arr - running_max) / running_max).min()) if len(curve_arr) > 1 else 0

    return {
        "n_pm": len(pm), "n_init_cal": init_cal_n,
        "n_predicted": n_total, "n_bet": n_bets, "n_wins": n_wins,
        "hit_rate": hit_rate,
        "pnl_total": pnl_total, "staked_total": staked_total,
        "pnl_per_dollar": pnl_per_dollar,
        "final_bk": float(bk),
        "growth_pct": (bk - START_BK) / START_BK,
        "sharpe": sharpe, "max_dd": max_dd,
        "alpha_first": alpha_path[0] if alpha_path else None,
        "alpha_last": alpha_path[-1] if alpha_path else None,
        "gamma_first": gamma_path[0] if gamma_path else None,
        "gamma_last": gamma_path[-1] if gamma_path else None,
        "bets_df": bets_df,
    }


def resimulate(bets_df: pd.DataFrame, threshold: float) -> dict:
    """Replay Kelly betting at a different threshold using cached p_blend predictions."""
    bk = START_BK
    curve = [bk]
    log = []
    for r in bets_df.itertuples(index=False):
        edge = r.p_blend - r.p_pm
        if abs(edge) < threshold:
            continue
        if edge > 0:
            fill = min(r.p_pm + TAKER_FEE, 0.99)
            p_my = r.p_blend
            side_home = True
        else:
            fill = min((1 - r.p_pm) + TAKER_FEE, 0.99)
            p_my = 1 - r.p_blend
            side_home = False
        if fill >= 0.99:
            continue
        kelly_pct = max(0.0, (p_my - fill) / (1 - fill))
        stake = bk * KELLY_FRAC * kelly_pct
        if stake < MIN_STAKE:
            continue
        won = r.y if side_home else (1 - r.y)
        pnl = stake * (1.0/fill - 1.0) if won else -stake
        bk += pnl
        curve.append(bk)
        log.append({"stake": stake, "won": won, "pnl": pnl, "fill": fill,
                       "side": "home" if side_home else "away"})
    if not log:
        return {"n": 0, "final_bk": bk}
    df = pd.DataFrame(log)
    curve = np.array(curve)
    returns = np.diff(curve) / curve[:-1]
    sharpe = (returns.mean() / returns.std() * np.sqrt(GAMES_PER_YEAR)
                if len(returns) > 1 and returns.std() > 0 else float("nan"))
    running_max = np.maximum.accumulate(curve)
    max_dd = float(((curve - running_max) / running_max).min())
    return {
        "n": len(df), "hit_rate": float(df.won.mean()),
        "avg_fill": float(df.fill.mean()),
        "edge_BE": float(df.won.mean() - df.fill.mean()),
        "pnl_per_dollar": float(df.pnl.sum() / df.stake.sum()),
        "final_bk": float(bk),
        "growth": (bk - START_BK) / START_BK,
        "sharpe": sharpe, "max_dd": max_dd,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--init-cal", type=int, default=500)
    ap.add_argument("--threshold", type=float, default=0.0,
                    help="Initial threshold for run (we sweep many later)")
    ap.add_argument("--refit-every", type=int, default=1)
    args = ap.parse_args()

    r = run_online(init_cal_n=args.init_cal, threshold=args.threshold,
                     refit_every=args.refit_every)
    if "error" in r:
        print(f"  error: {r['error']}")
        return 1

    print("="*100)
    print(f"  MLB ONLINE WALK-FORWARD — refit_every={args.refit_every}  "
            f"init_cal={args.init_cal}")
    print("="*100)
    print(f"\n  PM-covered rows: {r['n_pm']}  init_cal: {r['n_init_cal']}  "
            f"predicted: {r['n_predicted']}")
    print(f"  α drift: {r['alpha_first']:+.3f} → {r['alpha_last']:+.3f}")
    print(f"  γ drift: {r['gamma_first']:+.3f} → {r['gamma_last']:+.3f}")
    print(f"\n  full run (threshold={args.threshold}):")
    print(f"    bets={r['n_bet']}  hit={r['hit_rate']*100:.1f}%  "
            f"PnL/$={r['pnl_per_dollar']*100:+.1f}%  "
            f"final=${r['final_bk']:.2f} ({r['growth_pct']*100:+.1f}%)  "
            f"Sharpe={r['sharpe']:+.2f}  MaxDD={r['max_dd']*100:+.1f}%")

    # Threshold sweep using cached predictions
    print(f"\n  threshold sweep (using cached online-walkforward predictions):")
    print(f"  {'thr':>5} {'bets':>5} {'hit%':>5} {'BE%':>5} {'edge_BE':>8} "
            f"{'PnL/$':>7} {'final$':>8} {'gr%':>7} {'Sh':>6} {'maxDD%':>7}")
    print("  " + "-"*86)
    for thr in [0.00, 0.02, 0.04, 0.06, 0.08, 0.10, 0.12, 0.15]:
        rs = resimulate(r["bets_df"], thr)
        if rs["n"] == 0:
            print(f"  {thr:>5.2f}     0  (no bets)")
            continue
        print(f"  {thr:>5.2f} {rs['n']:>5} "
                f"{rs['hit_rate']*100:>4.1f}% {rs['avg_fill']*100:>4.1f}% "
                f"{rs['edge_BE']*100:>+7.1f}% {rs['pnl_per_dollar']*100:>+6.1f}% "
                f"${rs['final_bk']:>7.2f} {rs['growth']*100:>+6.1f}% "
                f"{rs['sharpe']:>+6.2f} {rs['max_dd']*100:>+6.1f}%")

    # Save bets log for inspection
    out_path = ROOT / "data" / "online_walkforward_mlb.csv"
    r["bets_df"].to_csv(out_path, index=False)
    print(f"\n  → wrote bets log to {out_path.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
