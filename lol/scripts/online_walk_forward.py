#!/usr/bin/env python3
"""Online walk-forward for LoL — refit iso + α/γ before every bet.

Mirrors mlb/scripts/online_walk_forward.py but with LoL-specific
parameters: init_cal=150 (vs MLB 500), LightGBM v4 fundamental (vs
MLB CatBoost), Polymarket per-series prices.

Setup:
  1. Train fundamental LightGBM ONCE on S1 (2018-01 → 2025-08, no PM).
     (This is already done by train_artifact.py.)
  2. Load v4 artifact, predict p_fund on all PM-joined rows (one pass).
  3. Order all PM-covered rows chronologically.
  4. Initial calibration: first INIT_CAL_N rows (default 150).
  5. For each subsequent row i:
       a. Refit IsotonicRegression on (p_fund, y) for rows 1..i-1.
       b. Apply iso to get p_cal on calibration rows.
       c. Refit α, γ on (p_cal, p_mkt, y) for rows 1..i-1.
       d. Predict row i: iso(p_fund_i) → p_cal_i, blend with pm_i.
       e. Simulate Kelly bet decision at threshold + kelly_frac.
       f. Record outcome and PnL.

Most rigorous OOS — every bet honest at decision time, no peeking.
Sweeps thresholds at end.

Run:
    python3 lol/scripts/online_walk_forward.py
    python3 lol/scripts/online_walk_forward.py --init-cal 150
    python3 lol/scripts/online_walk_forward.py --threshold 0.06 --kelly 0.10
"""

from __future__ import annotations

import argparse
import json
import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit, logit
from sklearn.isotonic import IsotonicRegression

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data" / "historical"
sys.path.insert(0, str(ROOT / "scripts"))
from benter_seasonal_eval import load_pm, join_pm_to_series

# Production policy defaults — match MLB / tennis conventions
CAP = 0.90
EPS = 1e-9
INIT_CAL_N = 150  # LoL-specific (vs MLB 500)
THRESHOLD = 0.06
KELLY_FRAC = 0.10
TAKER_FEE = 0.01
START_BK = 100.0
MIN_STAKE = 0.50
# Sharpe annualization — LoL has rougly 30-40 bets/month in 2026 split;
# call it 400 events/year for an active-betting season.
EVENTS_PER_YEAR = 400


def fit_ag_point(p_fund: np.ndarray, p_mk: np.ndarray,
                  y: np.ndarray) -> tuple[float, float]:
    """Single Nelder-Mead α/γ fit (no bootstrap per step)."""
    lf = logit(np.clip(p_fund, EPS, 1 - EPS))
    lm = logit(np.clip(p_mk, EPS, 1 - EPS))
    def neg_ll(params):
        a, g = params
        p = expit(a * lf + g * lm)
        p = np.clip(p, EPS, 1 - EPS)
        return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))
    res = minimize(neg_ll, [0.0, 1.0], method="Nelder-Mead",
                    options={"maxiter": 200, "xatol": 1e-3})
    return float(res.x[0]), float(res.x[1])


def predict_proba_artifact(art: dict, X: np.ndarray) -> np.ndarray:
    # production_artifact.pkl omits "type"; default to the plain model path
    t = art.get("type", "lightgbm")
    if t == "logreg":
        return art["model"].predict_proba(art["scaler"].transform(X))[:, 1]
    if t == "et_bag":
        return np.mean([m.predict_proba(X)[:, 1] for m in art["models"]], axis=0)
    return art["model"].predict_proba(X)[:, 1]


def run_online(model_name: str = "lightgbm",
                init_cal_n: int = INIT_CAL_N,
                threshold: float = THRESHOLD,
                kelly_frac: float = KELLY_FRAC,
                refit_every: int = 1) -> dict:
    print(f"\n=== LoL ONLINE WALK-FORWARD ({model_name}) ===", file=sys.stderr)

    # Load feature matrix + artifact + PM
    fm = pd.read_parquet(DATA / "feature_matrix.parquet")
    fm["date"] = pd.to_datetime(fm["date"])
    cols = json.loads((DATA / "feature_cols.json").read_text())
    art_path = DATA / f"artifact_{model_name}.pkl"
    with art_path.open("rb") as f:
        art = pickle.load(f)
    print(f"  loaded artifact: {model_name}", file=sys.stderr)

    pm = load_pm()
    joined = join_pm_to_series(pm, pd.read_parquet(DATA / "series_elo.parquet"))
    joined_dedup = joined.drop_duplicates(subset=["series_id"])
    fm = fm.merge(joined_dedup[["series_id", "p_a_pm"]],
                   on="series_id", how="left")
    X_all = fm[cols].fillna(0.0).astype(float).values

    # Predict p_fund on ALL rows (artifact was trained only on S1 pre-PM)
    p_fund_all = predict_proba_artifact(art, X_all)
    fm["p_fund"] = p_fund_all
    fm["y"] = fm["won_by_team_a"].astype(int)

    # PM-covered rows in chronological order
    pmask = fm["p_a_pm"].notna()
    pm_df = fm[pmask].sort_values(["date", "series_id"]).reset_index(drop=True)
    print(f"  PM-covered rows: {len(pm_df)}  init_cal={init_cal_n}",
          file=sys.stderr)
    print(f"  PM date range: {pm_df['date'].min().date()} → "
          f"{pm_df['date'].max().date()}", file=sys.stderr)

    if init_cal_n >= len(pm_df):
        return {"error": f"init_cal_n={init_cal_n} >= n_pm={len(pm_df)}"}

    bk = START_BK
    curve = [bk]
    bets = []
    iso = None
    alpha = None
    gamma = None

    for i in range(init_cal_n, len(pm_df)):
        if (i - init_cal_n) % refit_every == 0:
            cal = pm_df.iloc[:i]
            iso = IsotonicRegression(out_of_bounds="clip").fit(
                cal["p_fund"].to_numpy(), cal["y"].to_numpy())
            p_cal_cal = np.clip(iso.predict(cal["p_fund"].to_numpy()),
                                  1 - CAP, CAP)
            alpha, gamma = fit_ag_point(
                p_cal_cal,
                np.clip(cal["p_a_pm"].to_numpy(), EPS, 1 - EPS),
                cal["y"].to_numpy())

        target = pm_df.iloc[i]
        p_cal_t = float(np.clip(
            iso.predict([target["p_fund"]])[0], 1 - CAP, CAP))
        p_pm_t = float(np.clip(target["p_a_pm"], EPS, 1 - EPS))
        p_blend = float(expit(
            alpha * logit(p_cal_t) + gamma * logit(p_pm_t)))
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
                side = "team_a"
            else:
                fill = min((1 - p_pm_t) + TAKER_FEE, 0.99)
                p_my = 1 - p_blend
                side = "team_b"
            if fill < 0.99:
                kelly_pct = max(0.0, (p_my - fill) / (1 - fill))
                stake_candidate = bk * kelly_frac * kelly_pct
                if stake_candidate >= MIN_STAKE:
                    stake = stake_candidate
                    won = int(target["y"]) if side == "team_a" \
                            else int(1 - target["y"])
                    pnl = stake * (1.0 / fill - 1.0) if won else -stake
                    bk += pnl
                    curve.append(bk)
                    bet_made = True

        bets.append({
            "date": target["date"],
            "series_id": target["series_id"],
            "league": target["league"],
            "team_a_name": target.get("team_a_name", ""),
            "team_b_name": target.get("team_b_name", ""),
            "i": i,
            "p_fund": float(target["p_fund"]),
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
        sharpe = (returns.mean() / returns.std() * np.sqrt(EVENTS_PER_YEAR)
                    if returns.std() > 0 else float("nan"))
    else:
        sharpe = float("nan")
    running_max = np.maximum.accumulate(curve_arr) if len(curve_arr) > 1 else curve_arr
    max_dd = float(((curve_arr - running_max) / running_max).min()) if len(curve_arr) > 1 else 0

    return {
        "n_pm": len(pm_df), "n_init_cal": init_cal_n,
        "n_predicted": n_total, "n_bet": n_bets, "n_wins": n_wins,
        "hit_rate": hit_rate,
        "pnl_total": pnl_total, "staked_total": staked_total,
        "pnl_per_dollar": pnl_per_dollar,
        "final_bk": float(bk),
        "growth_pct": (bk - START_BK) / START_BK,
        "sharpe": sharpe, "max_dd": max_dd,
        "bets_df": bets_df,
    }


def resimulate(bets_df: pd.DataFrame, threshold: float,
                kelly_frac: float = KELLY_FRAC) -> dict:
    """Replay at a different threshold using cached p_blend predictions."""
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
            side_a = True
        else:
            fill = min((1 - r.p_pm) + TAKER_FEE, 0.99)
            p_my = 1 - r.p_blend
            side_a = False
        if fill >= 0.99:
            continue
        kelly_pct = max(0.0, (p_my - fill) / (1 - fill))
        stake = bk * kelly_frac * kelly_pct
        if stake < MIN_STAKE:
            continue
        won = r.y if side_a else (1 - r.y)
        pnl = stake * (1.0 / fill - 1.0) if won else -stake
        bk += pnl
        curve.append(bk)
        log.append({"stake": stake, "won": won, "pnl": pnl, "fill": fill,
                       "side": "a" if side_a else "b", "league": r.league})
    if not log:
        return {"n": 0, "final_bk": bk}
    df = pd.DataFrame(log)
    curve = np.array(curve)
    returns = np.diff(curve) / curve[:-1]
    sharpe = (returns.mean() / returns.std() * np.sqrt(EVENTS_PER_YEAR)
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
    ap.add_argument("--model", default="lightgbm",
                    choices=("lightgbm", "catboost", "xgboost", "et", "logreg"))
    ap.add_argument("--init-cal", type=int, default=INIT_CAL_N)
    ap.add_argument("--threshold", type=float, default=THRESHOLD)
    ap.add_argument("--kelly", type=float, default=KELLY_FRAC)
    ap.add_argument("--refit-every", type=int, default=1)
    args = ap.parse_args()

    r = run_online(model_name=args.model,
                     init_cal_n=args.init_cal,
                     threshold=args.threshold,
                     kelly_frac=args.kelly,
                     refit_every=args.refit_every)
    if "error" in r:
        print(f"  error: {r['error']}")
        return 1

    print("=" * 100)
    print(f"  LoL ONLINE WALK-FORWARD — model={args.model}  "
          f"refit_every={args.refit_every}  init_cal={args.init_cal}")
    print("=" * 100)
    print(f"\n  PM-covered rows: {r['n_pm']}  init_cal: {r['n_init_cal']}  "
          f"predicted: {r['n_predicted']}")
    print(f"\n  full run (threshold={args.threshold}, kelly={args.kelly}):")
    print(f"    bets={r['n_bet']}  hit={r['hit_rate']*100:.1f}%  "
          f"PnL/$={r['pnl_per_dollar']*100:+.1f}%  "
          f"final=${r['final_bk']:.2f} ({r['growth_pct']*100:+.1f}%)  "
          f"Sharpe={r['sharpe']:+.2f}  MaxDD={r['max_dd']*100:+.1f}%")

    # α / γ trajectory
    bets_df = r["bets_df"]
    print(f"\n  α / γ trajectory (sampled):")
    print(f"  {'date':<12s} {'i':>4s} {'α':>7s} {'γ':>7s}")
    sample_idx = np.linspace(0, len(bets_df) - 1, min(10, len(bets_df))).astype(int)
    for idx in sample_idx:
        row = bets_df.iloc[idx]
        print(f"  {row['date'].date()} {row['i']:>4d} {row['alpha']:>+7.3f} {row['gamma']:>+7.3f}")

    # Threshold sweep
    print(f"\n  threshold sweep (using cached online-walkforward predictions):")
    print(f"  {'thr':>5} {'bets':>5} {'hit%':>5} {'BE%':>5} {'edge_BE':>8} "
          f"{'PnL/$':>7} {'final$':>8} {'gr%':>7} {'Sh':>6} {'maxDD%':>7}")
    print("  " + "-" * 86)
    for thr in [0.00, 0.02, 0.04, 0.06, 0.08, 0.10, 0.12, 0.15]:
        rs = resimulate(bets_df, thr, kelly_frac=args.kelly)
        if rs["n"] == 0:
            print(f"  {thr:>5.2f}     0  (no bets)")
            continue
        print(f"  {thr:>5.2f} {rs['n']:>5} "
              f"{rs['hit_rate']*100:>4.1f}% {rs['avg_fill']*100:>4.1f}% "
              f"{rs['edge_BE']*100:>+7.1f}% {rs['pnl_per_dollar']*100:>+6.1f}% "
              f"${rs['final_bk']:>7.2f} {rs['growth']*100:>+6.1f}% "
              f"{rs['sharpe']:>+6.2f} {rs['max_dd']*100:>+6.1f}%")

    # Per-league breakdown at production threshold
    print(f"\n  per-league at threshold={args.threshold}:")
    actual = bets_df[bets_df["bet"]]
    for lg in sorted(actual["league"].unique()):
        sub = actual[actual["league"] == lg]
        if len(sub) == 0:
            continue
        hr = (sub["won"] == 1).mean()
        pnl = sub["pnl"].sum()
        st = sub["stake"].sum()
        print(f"    {lg:<8s} bets={len(sub):>4d}  hit={hr*100:.1f}%  "
              f"PnL=${pnl:+.2f}  staked=${st:.2f}  "
              f"PnL/$={(pnl/st)*100 if st>0 else 0:+.1f}%")

    out_path = DATA / "online_walkforward_lol.csv"
    bets_df.to_csv(out_path, index=False)
    print(f"\n  → wrote bets log to {out_path.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
