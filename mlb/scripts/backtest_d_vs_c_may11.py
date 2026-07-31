#!/usr/bin/env python3
"""Compare variant D vs variant C for May 11 games using the EXACT same
PM prices that production C saw at pretip on May 11.

D's calibration uses iso + α/γ fit on PM data ≤ 2026-05-10 (strict cutoff).
PM prices come from VPS paper_trades.csv (production C's May 11 pretip row).

Output: side-by-side per-game comparison of C (current production) vs
D (online-walkforward analog), using identical PM prices.
"""
from __future__ import annotations

import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit, logit
from sklearn.isotonic import IsotonicRegression

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
import benter_seasonal_eval as ev  # noqa: E402

DATA = ROOT / "data" / "historical"
CAP = 0.90
EPS = 1e-9
KELLY = 0.10
TAKER = 0.01
MIN_STAKE = 0.50


def fit_ag(p_fund, p_mk, y):
    lf = logit(np.clip(p_fund, EPS, 1-EPS))
    lm = logit(np.clip(p_mk, EPS, 1-EPS))
    def nll(params):
        a, g = params
        p = np.clip(expit(a*lf + g*lm), EPS, 1-EPS)
        return float(-np.mean(y*np.log(p) + (1-y)*np.log(1-p)))
    res = minimize(nll, [0.0, 1.0], method='Nelder-Mead',
                    options={"maxiter": 200, "xatol": 1e-3})
    return float(res.x[0]), float(res.x[1])


def main() -> int:
    print("=== May 11 backtest: D (cal thru May 10) vs C (production) ===\n",
            file=sys.stderr)
    g = ev._prep_dataframe()
    feats = ev.get_features()
    g["game_date"] = pd.to_datetime(g["game_date"])

    # Train CatBoost (variant D fundamental, fixed on 2019-2024)
    train = g[g.season.isin(range(2019, 2025))].dropna(
        subset=["prev_pythag_winpct","opp_prev_pythag_winpct"]).copy()
    print(f"  training D on {len(train)} rows ...", file=sys.stderr)
    model_D = ev.fit_catboost(train[feats].fillna(0).values,
                                  train["y"].values)

    # Fit iso + α/γ on PM data ≤ 2026-05-10
    cal = g[(g.pm_p.notna() & g.y.notna()
              & (g.game_date.dt.date <= pd.Timestamp("2026-05-10").date()))]
    cal = cal.sort_values("game_date").reset_index(drop=True)
    print(f"  D cal panel: {len(cal)} rows  ({cal.game_date.min().date()} → "
            f"{cal.game_date.max().date()})", file=sys.stderr)
    p_raw_cal = model_D.predict_proba(cal[feats].fillna(0).values)[:, 1]
    iso_D = IsotonicRegression(out_of_bounds="clip").fit(
        p_raw_cal, cal.y.values)
    p_cal_cal = np.clip(iso_D.predict(p_raw_cal), 1-CAP, CAP)
    p_mk_cal = np.clip(cal.pm_p.values, EPS, 1-EPS)
    a_D, g_D = fit_ag(p_cal_cal, p_mk_cal, cal.y.values)
    print(f"  D: α={a_D:+.3f}  γ={g_D:+.3f}\n", file=sys.stderr)

    # Variant C artifact (current production, snapshot from before any May 11
    # retrain that would have leaked May 11). Use its α/γ as-is.
    art_C = pickle.load(open(DATA / "artifact_C.pkl", "rb"))
    a_C = art_C["alpha"]; g_C = art_C["gamma"]; thr_C = art_C["edge_threshold"]
    feats_C = art_C["feature_set"]; models_C = art_C["models"]
    print(f"  C: α={a_C:+.3f}  γ={g_C:+.3f}  thr={thr_C}",
            file=sys.stderr)

    # Score May 11 home rows
    may11 = g[g.game_date == pd.Timestamp("2026-05-11")].copy()
    may11 = may11.sort_values("gamePk").reset_index(drop=True)
    print(f"\n  May 11 home rows in features: {len(may11)}", file=sys.stderr)

    # Get PM prices from VPS paper_trades.csv (production C pretip rows)
    # Use the latest snapshot per game for the closest pre-tip PM price.
    pt = pd.read_csv(ROOT / "data" / "paper_trades.csv") \
            if (ROOT / "data" / "paper_trades.csv").exists() else None
    # Fall back: copy directly from VPS via ssh
    if pt is None or len(pt[(pt.game_date == "2026-05-11") & (pt.variant == "C")]) == 0:
        print("  fetching paper_trades.csv from VPS ...", file=sys.stderr)
        import subprocess
        subprocess.run(["scp", "-q",
            "root@45.82.95.149:/opt/paper-mlb/data/paper_trades.csv",
            "/tmp/paper_trades_vps.csv"], check=True)
        pt = pd.read_csv("/tmp/paper_trades_vps.csv")

    pt = pt[(pt.game_date == "2026-05-11") & (pt.variant == "C")].copy()
    # Take the latest snapshot per gamePk
    snap_order = ["overnight", "morning", "manual", "pretip", "game_t15", "final"]
    pt["_rank"] = pt["snapshot"].map(
        lambda s: snap_order.index(s) if s in snap_order else -1)
    pt = pt.sort_values("_rank").drop_duplicates("gamePk", keep="last")
    pm_by_pk = dict(zip(pt.gamePk.values, pt.p_pm_home.values))

    # Predict each May 11 game with both variants
    X_D = may11[feats].fillna(0).values
    X_C = may11[feats_C].fillna(0).values
    p_raw_D = model_D.predict_proba(X_D)[:, 1]
    p_cal_D = np.clip(iso_D.predict(p_raw_D), 1-CAP, CAP)
    # ET ensemble predict
    p_ens_C = np.mean(
        [m.predict_proba(X_C)[:, 1] for m in models_C], axis=0)
    # C uses no iso (variant C is use_iso=False)
    p_cal_C = np.clip(p_ens_C, 1e-2, 1-1e-2)

    print(f"\n=== May 11 D-vs-C predictions  (D thr=0.02, C thr={thr_C}) ===")
    print(f"{'matchup':<13} {'p_pm':>5} | "
            f"{'D_cal':>5} {'D_blend':>7} {'D_edge':>6} {'D_side':>5} "
            f"{'D_stake':>7} | "
            f"{'C_cal':>5} {'C_blend':>7} {'C_edge':>6} {'C_side':>5} "
            f"{'C_stake':>7} | {'won':>3}")
    print("-" * 130)

    bk_D = 100.0; bk_C = 100.0
    total = {"D": {"bets": 0, "wins": 0, "stake": 0, "pnl": 0},
                "C": {"bets": 0, "wins": 0, "stake": 0, "pnl": 0}}
    for i, r in may11.iterrows():
        pk = r.gamePk
        p_pm_raw = pm_by_pk.get(pk)
        if p_pm_raw is None or pd.isna(p_pm_raw):
            print(f"  {r.opp_abbr}@{r.team_abbr:<7} no PM market")
            continue
        p_pm = float(np.clip(p_pm_raw, EPS, 1-EPS))
        y_obs = int(r.y) if pd.notna(r.y) else None
        # D blend
        p_blend_D = float(expit(a_D * logit(p_cal_D[i]) + g_D * logit(p_pm)))
        edge_D = p_blend_D - p_pm
        # C blend
        p_blend_C = float(expit(a_C * logit(p_cal_C[i]) + g_C * logit(p_pm)))
        edge_C = p_blend_C - p_pm

        def decide(edge, p_blend, p_pm, bk, thr):
            if abs(edge) < thr:
                return "PASS", 0.0, 0.0
            if edge > 0:
                fill = min(p_pm + TAKER, 0.99)
                p_my = p_blend; bet_home = True
            else:
                fill = min((1 - p_pm) + TAKER, 0.99)
                p_my = 1 - p_blend; bet_home = False
            if fill >= 0.99:
                return "PASS", 0.0, 0.0
            kelly_pct = max(0.0, (p_my - fill) / (1 - fill))
            stake = bk * KELLY * kelly_pct
            if stake < MIN_STAKE:
                return "skip", 0.0, 0.0
            won = y_obs if bet_home else (1 - y_obs if y_obs is not None else None)
            if won is None:
                pnl = 0.0
            elif won:
                pnl = stake * (1.0/fill - 1.0)
            else:
                pnl = -stake
            side = "HOME" if bet_home else "AWAY"
            return side, stake, pnl

        side_D, stake_D, pnl_D = decide(edge_D, p_blend_D, p_pm, bk_D, 0.02)
        side_C, stake_C, pnl_C = decide(edge_C, p_blend_C, p_pm, bk_C, thr_C)
        for label, side, stake, pnl in [("D", side_D, stake_D, pnl_D),
                                              ("C", side_C, stake_C, pnl_C)]:
            if side in {"HOME", "AWAY"}:
                total[label]["bets"] += 1
                total[label]["stake"] += stake
                total[label]["pnl"] += pnl
                if y_obs is not None and ((side == "HOME" and y_obs == 1)
                                            or (side == "AWAY" and y_obs == 0)):
                    total[label]["wins"] += 1

        won_str = ("W" if y_obs == 1 else "L") if y_obs is not None else "?"
        print(f"  {r.opp_abbr}@{r.team_abbr:<8} {p_pm:>5.3f} | "
                f"{p_cal_D[i]:>5.3f} {p_blend_D:>7.3f} {edge_D:>+6.3f} "
                f"{side_D:>5} ${stake_D:>6.2f} | "
                f"{p_cal_C[i]:>5.3f} {p_blend_C:>7.3f} {edge_C:>+6.3f} "
                f"{side_C:>5} ${stake_C:>6.2f} | {won_str:>3}")

    print()
    for label in ["D", "C"]:
        t = total[label]
        n = t["bets"]
        ppd = (t["pnl"]/t["stake"]*100) if t["stake"] else 0
        print(f"  {label}:  bets={n}  wins={t['wins']}  "
                f"hit={(t['wins']/n*100) if n else 0:.0f}%  "
                f"stake=${t['stake']:.2f}  PnL=${t['pnl']:+.2f}  "
                f"PnL/$={ppd:+.1f}%")
    return 0


if __name__ == "__main__":
    sys.exit(main())
