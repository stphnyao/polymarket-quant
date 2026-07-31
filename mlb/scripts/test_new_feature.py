#!/usr/bin/env python3
"""A/B test a candidate feature (or feature group) on online walk-forward.

For each candidate:
  1. Build the augmented dataframe (base features + new feature)
  2. Run online walk-forward sim (CatBoost fundamental + iso + α/γ per row)
  3. Report Δρ² and PnL/Sharpe on FULL, last 30, last 14
  4. Compare to baseline (no new features)

Usage:
    python3 mlb/scripts/test_new_feature.py --candidate park_dev
    python3 mlb/scripts/test_new_feature.py --candidate all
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
import benter_seasonal_eval as ev  # noqa: E402

EPS, CAP, TAKER, KELLY, MIN_STAKE, INIT_CAL = 1e-9, 0.90, 0.01, 0.10, 0.50, 1000


def add_candidate(g: pd.DataFrame, name: str) -> tuple[pd.DataFrame, list[str]]:
    """Mutate g to include candidate-derived columns; return (g, new_cols)."""
    g = g.copy()
    if name == "park_dev":
        g["park_factor_dev_from_1"] = (g["park_factor_runs_3y"] - 1.0).abs()
        return g, ["park_factor_dev_from_1"]
    elif name == "is_extreme_park":
        g["is_extreme_park"] = ((g["park_factor_runs_3y"] - 1.0).abs() > 0.05).astype(int)
        return g, ["is_extreme_park"]
    elif name == "games_l7d":
        # Compute team_games_l7d + opp_team_games_l7d from FULL features.parquet
        # (which has both home + away rows per game), then merge into g.
        full = pd.read_parquet(ROOT / "data" / "historical" / "features.parquet")
        full["game_date"] = pd.to_datetime(full["game_date"])
        full = full.sort_values(["team_id", "game_date"]).reset_index(drop=True)
        def count_l7(group):
            dates = group["game_date"].values
            out = np.zeros(len(dates), dtype=int)
            for i in range(len(dates)):
                window = pd.Timestamp(dates[i]) - pd.Timedelta(days=7)
                out[i] = int(((dates[:i] >= np.datetime64(window))
                                & (dates[:i] < dates[i])).sum())
            return out
        full["team_games_l7d"] = (
            full.groupby(["team_id", "season"]).apply(
                lambda gp: pd.Series(count_l7(gp), index=gp.index))
            .reset_index(level=[0, 1], drop=True))
        # Merge home perspective
        team_map = dict(zip(zip(full.gamePk, full.team_id), full.team_games_l7d))
        g["team_games_l7d"] = [team_map.get((gp, tid), 0)
                                   for gp, tid in zip(g.gamePk, g.team_id)]
        g["opp_team_games_l7d"] = [team_map.get((gp, oid), 0)
                                          for gp, oid in zip(g.gamePk, g.opp_id)]
        return g, ["team_games_l7d", "opp_team_games_l7d"]
    elif name == "opp_ra_high_flag":
        # Binary: opp_rolling_ra above the high-bias bucket cutoff (~Q4 of OOS panel)
        cutoff = 5.0  # ≈ Q4 cutoff seen in residual analysis
        g["opp_ra_high_flag"] = (g["opp_rolling_ra"] > cutoff).astype(int)
        return g, ["opp_ra_high_flag"]
    elif name == "trap_game_flag":
        # Trap game: home team has already won ≥1 in this series and it's not game 1
        g["trap_game_flag"] = ((g["series_game_num"] >= 2)
                                  & (g["team_series_wins_so_far"] >= 1)).astype(int)
        return g, ["trap_game_flag"]
    elif name == "form_gap":
        # team_winpct_l14d - prev_pythag_winpct (a "hot/cold vs baseline" signal)
        g = g.sort_values(["team_id", "game_date"]).reset_index(drop=True)
        def winpct_l14(group):
            dates = group["game_date"].values
            ys = group["y"].values  # NOTE: y is per-(team-in-game), but in
                                       # the home-perspective df this is team's win
            out = np.full(len(dates), np.nan)
            for i in range(len(dates)):
                window = pd.Timestamp(dates[i]) - pd.Timedelta(days=14)
                mask = ((dates[:i] >= np.datetime64(window))
                          & (dates[:i] < dates[i]))
                if mask.sum() >= 3:
                    out[i] = float(ys[:i][mask].mean())
            return out
        g["team_winpct_l14d"] = (
            g.groupby(["team_id", "season"]).apply(
                lambda gp: pd.Series(winpct_l14(gp), index=gp.index))
            .reset_index(level=[0, 1], drop=True))
        g["form_gap"] = g["team_winpct_l14d"] - g["prev_pythag_winpct"]
        g["form_gap"] = g["form_gap"].fillna(0.0)
        return g, ["form_gap"]
    else:
        raise ValueError(f"unknown candidate {name!r}")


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


def run_online(g_df: pd.DataFrame, feats: list[str]) -> pd.DataFrame:
    """Online walk-forward over PM-covered rows. Returns bets log."""
    train_seasons = list(range(2019, 2025))
    train = g_df[g_df.season.isin(train_seasons)].dropna(
        subset=["prev_pythag_winpct","opp_prev_pythag_winpct"]).copy()
    print(f"  train rows: {len(train)}  features: {len(feats)}", file=sys.stderr)
    model = ev.fit_catboost(train[feats].fillna(0).values, train.y.values)

    pm = g_df[g_df.pm_p.notna()].copy().sort_values(
        ["game_date","gamePk"]).reset_index(drop=True)
    print(f"  PM rows: {len(pm)}  init_cal: {INIT_CAL}", file=sys.stderr)
    p_fund = model.predict_proba(pm[feats].fillna(0).values)[:, 1]
    pm["p_fund"] = p_fund

    bets = []
    iso, a, gm = None, None, None
    for i in range(INIT_CAL, len(pm)):
        cal = pm.iloc[:i]
        iso = IsotonicRegression(out_of_bounds="clip").fit(
            cal.p_fund.to_numpy(), cal.y.to_numpy())
        p_cal_cal = np.clip(iso.predict(cal.p_fund.to_numpy()), 1-CAP, CAP)
        a, gm = fit_ag(p_cal_cal,
                          np.clip(cal.pm_p.to_numpy(), EPS, 1-EPS),
                          cal.y.to_numpy())
        target = pm.iloc[i]
        p_cal_t = float(np.clip(iso.predict([target.p_fund])[0], 1-CAP, CAP))
        p_pm_t = float(np.clip(target.pm_p, EPS, 1-EPS))
        p_blend = float(expit(a*logit(p_cal_t) + gm*logit(p_pm_t)))
        bets.append({"game_date": target.game_date, "y": int(target.y),
                       "p_fund": float(target.p_fund), "p_cal": p_cal_t,
                       "p_pm": p_pm_t, "p_blend": p_blend,
                       "alpha": a, "gamma": gm})
    return pd.DataFrame(bets)


def summarize(label: str, bets_df: pd.DataFrame):
    """Compute Δρ² + PnL/Sharpe at thr=0.02/0.04/0.06 for a slice."""
    y = bets_df["y"].values
    base = y.mean()
    def rho2(p):
        p = np.clip(p, EPS, 1-EPS)
        return 1 - log_loss(y, p) / log_loss(y, np.full(len(y), base))
    r_pm = rho2(bets_df.p_pm.values)
    r_blend = rho2(bets_df.p_blend.values)
    drho = r_blend - r_pm

    def kelly_sim(thr):
        bk = 100.0; curve = [bk]; bets = []
        for _, r in bets_df.iterrows():
            edge = r.p_blend - r.p_pm
            if abs(edge) < thr: continue
            if edge > 0:
                fill = min(r.p_pm + TAKER, 0.99); p_my = r.p_blend; bh = True
            else:
                fill = min((1-r.p_pm) + TAKER, 0.99); p_my = 1-r.p_blend; bh = False
            if fill >= 0.99: continue
            kpct = max(0, (p_my-fill)/(1-fill))
            stake = bk * KELLY * kpct
            if stake < MIN_STAKE: continue
            won = r.y if bh else (1-r.y)
            pnl = stake*(1/fill - 1) if won else -stake
            bk += pnl; curve.append(bk)
            bets.append({"won": won, "stake": stake, "pnl": pnl})
        if not bets:
            return {"n":0, "ppd":0, "sharpe":float("nan"), "maxdd":0, "final":bk}
        b = pd.DataFrame(bets); curve = np.array(curve)
        rets = np.diff(curve)/curve[:-1]
        sh = (rets.mean()/rets.std()*np.sqrt(162)) if rets.std() > 0 else float("nan")
        rmax = np.maximum.accumulate(curve)
        return {"n": len(b), "ppd": b.pnl.sum()/b.stake.sum() if b.stake.sum() else 0,
                "sharpe": sh, "maxdd": float(((curve-rmax)/rmax).min()),
                "final": bk}

    rows = []
    for thr in [0.02, 0.04, 0.06]:
        s = kelly_sim(thr); rows.append((thr, s))
    print(f"\n  [{label}  n={len(bets_df)}]  ρ²_pm={r_pm:+.4f}  "
            f"ρ²_blend={r_blend:+.4f}  Δρ²={drho:+.4f}")
    for thr, s in rows:
        print(f"    thr={thr:.2f}  bets={s['n']:>4}  PnL/$={s['ppd']*100:>+5.1f}%  "
                f"Sh={s['sharpe']:>+5.2f}  DD={s['maxdd']*100:>+5.1f}%  "
                f"final=${s['final']:.2f}")
    return {"drho": drho, "rows": rows}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--candidate", required=True,
                     help="park_dev | is_extreme_park | games_l7d | form_gap | "
                          "all | baseline")
    args = ap.parse_args()

    print(f"\n=== preparing baseline dataframe ===", file=sys.stderr)
    g_base = ev._prep_dataframe()
    # ALWAYS apply the same canonical sort so row-order differences don't
    # confound the A/B test (CatBoost is row-order sensitive for tiebreakers).
    g_base = g_base.sort_values(["team_id", "game_date"]).reset_index(drop=True)
    base_feats = ev.get_features()

    if args.candidate == "baseline":
        candidates = []
    elif args.candidate == "all":
        candidates = ["park_dev", "is_extreme_park", "games_l7d", "form_gap"]
    else:
        candidates = [args.candidate]

    today = pd.Timestamp("2026-05-12")

    # Baseline run
    print(f"\n### BASELINE ({len(base_feats)} features) ###", file=sys.stderr)
    bets_base = run_online(g_base, base_feats)
    bets_base["game_date"] = pd.to_datetime(bets_base["game_date"])
    print("\n=== BASELINE results ===")
    summarize("FULL", bets_base)
    summarize("LAST 30", bets_base[bets_base.game_date >= today-pd.Timedelta(days=30)])
    summarize("LAST 14", bets_base[bets_base.game_date >= today-pd.Timedelta(days=14)])

    for cand in candidates:
        print(f"\n### CANDIDATE: {cand} ###", file=sys.stderr)
        g_aug, new_cols = add_candidate(g_base, cand)
        feats_aug = base_feats + new_cols
        bets_aug = run_online(g_aug, feats_aug)
        bets_aug["game_date"] = pd.to_datetime(bets_aug["game_date"])
        print(f"\n=== CANDIDATE [{cand}] results  (added: {new_cols}) ===")
        summarize("FULL", bets_aug)
        summarize("LAST 30", bets_aug[bets_aug.game_date >= today-pd.Timedelta(days=30)])
        summarize("LAST 14", bets_aug[bets_aug.game_date >= today-pd.Timedelta(days=14)])
    return 0


if __name__ == "__main__":
    sys.exit(main())
