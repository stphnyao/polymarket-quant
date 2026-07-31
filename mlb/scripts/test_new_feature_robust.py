#!/usr/bin/env python3
"""Robust A/B test for candidate features.

For each candidate, runs (n_seeds × n_sorts) trials of the online
walk-forward. Reports the distribution of Δρ² and PnL/$ at thr=0.06
across trials. A feature "wins" only if:
  - median improvement > 0
  - at least floor((n_seeds*n_sorts)/2)+1 trials show improvement
  - sign-rank p-value < 0.20 (light threshold given small n)

Usage:
    python3 mlb/scripts/test_new_feature_robust.py --candidate park_dev
    python3 mlb/scripts/test_new_feature_robust.py --candidate all --seeds 3
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit, logit
from scipy.stats import wilcoxon
from sklearn.isotonic import IsotonicRegression
from sklearn.metrics import log_loss

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
import benter_seasonal_eval as ev  # noqa: E402
import test_new_feature as tnf  # noqa: E402 - reuse add_candidate

EPS, CAP, TAKER, KELLY, MIN_STAKE, INIT_CAL = 1e-9, 0.90, 0.01, 0.10, 0.50, 1000
SORTS = [
    ("game_date", ["game_date", "gamePk"]),
    ("team_date", ["team_id", "game_date", "gamePk"]),
]


def fit_catboost_seeded(X, y, seed: int, depth: int = 3, iterations: int = 50):
    import catboost as cb
    clf = cb.CatBoostClassifier(iterations=iterations, depth=depth,
                                  learning_rate=0.05,
                                  loss_function="Logloss", verbose=0,
                                  random_seed=seed, thread_count=4)
    clf.fit(X, y)
    return clf


def fit_ag(p_fund, p_mk, y):
    lf = logit(np.clip(p_fund, EPS, 1-EPS))
    lm = logit(np.clip(p_mk, EPS, 1-EPS))
    def nll(params):
        a, gg = params
        p = np.clip(expit(a*lf + gg*lm), EPS, 1-EPS)
        return float(-np.mean(y*np.log(p) + (1-y)*np.log(1-p)))
    res = minimize(nll, [0.0, 1.0], method='Nelder-Mead',
                    options={"maxiter": 150, "xatol": 1e-3})
    return float(res.x[0]), float(res.x[1])


def run_trial(g_df: pd.DataFrame, feats: list[str], seed: int, sort_cols,
                depth: int = 3, iterations: int = 50) -> pd.DataFrame:
    g_df = g_df.sort_values(sort_cols).reset_index(drop=True)
    train = g_df[g_df.season.isin(range(2019, 2025))].dropna(
        subset=["prev_pythag_winpct","opp_prev_pythag_winpct"]).copy()
    model = fit_catboost_seeded(train[feats].fillna(0).values,
                                    train.y.values, seed, depth, iterations)

    pm = g_df[g_df.pm_p.notna()].copy().sort_values(
        ["game_date","gamePk"]).reset_index(drop=True)
    p_fund = model.predict_proba(pm[feats].fillna(0).values)[:, 1]
    pm["p_fund"] = p_fund

    bets = []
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
                       "p_cal": p_cal_t, "p_pm": p_pm_t, "p_blend": p_blend})
    return pd.DataFrame(bets)


def metrics(bets_df: pd.DataFrame, thr: float = 0.06) -> dict:
    bets_df = bets_df.copy()
    bets_df["game_date"] = pd.to_datetime(bets_df["game_date"])
    today = pd.Timestamp("2026-05-12")

    def slice_metrics(sub):
        y = sub["y"].values
        if len(y) == 0:
            return {"drho": 0, "ppd": 0, "sharpe": 0, "maxdd": 0, "n_bets": 0}
        base = y.mean()
        ll_pm = log_loss(y, np.clip(sub.p_pm.values, EPS, 1-EPS))
        ll_bl = log_loss(y, np.clip(sub.p_blend.values, EPS, 1-EPS))
        ll_null = log_loss(y, np.full(len(y), base))
        drho = (1 - ll_bl/ll_null) - (1 - ll_pm/ll_null)
        # Kelly sim @ thr
        bk = 100.0; curve = [bk]; bs = []
        for _, r in sub.iterrows():
            e = r.p_blend - r.p_pm
            if abs(e) < thr: continue
            if e > 0: fill = min(r.p_pm + TAKER, 0.99); p_my = r.p_blend; bh = True
            else: fill = min((1-r.p_pm) + TAKER, 0.99); p_my = 1-r.p_blend; bh = False
            if fill >= 0.99: continue
            kpct = max(0, (p_my-fill)/(1-fill))
            stake = bk * KELLY * kpct
            if stake < MIN_STAKE: continue
            won = r.y if bh else (1-r.y)
            pnl = stake*(1/fill - 1) if won else -stake
            bk += pnl; curve.append(bk)
            bs.append({"won": won, "stake": stake, "pnl": pnl})
        if not bs: return {"drho": drho, "ppd": 0, "sharpe": 0, "maxdd": 0, "n_bets": 0}
        b = pd.DataFrame(bs); curve = np.array(curve)
        rets = np.diff(curve)/curve[:-1]
        sh = (rets.mean()/rets.std()*np.sqrt(162)) if rets.std() > 0 else 0
        rmax = np.maximum.accumulate(curve)
        return {"drho": drho,
                "ppd": b.pnl.sum()/b.stake.sum() if b.stake.sum() else 0,
                "sharpe": sh, "maxdd": float(((curve-rmax)/rmax).min()),
                "n_bets": len(b)}

    out = {}
    out["full"] = slice_metrics(bets_df)
    out["last30"] = slice_metrics(
        bets_df[bets_df.game_date >= today - pd.Timedelta(days=30)])
    out["last14"] = slice_metrics(
        bets_df[bets_df.game_date >= today - pd.Timedelta(days=14)])
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--candidate", required=True,
                     help="park_dev | is_extreme_park | games_l7d | form_gap | all")
    ap.add_argument("--seeds", type=int, default=3)
    args = ap.parse_args()

    seeds = list(range(args.seeds))
    sorts = SORTS
    print(f"\n=== ROBUST A/B  ({len(seeds)} seeds × {len(sorts)} sorts = "
            f"{len(seeds)*len(sorts)} trials/candidate) ===\n", file=sys.stderr)

    g_base = ev._prep_dataframe()
    base_feats = ev.get_features()
    if args.candidate == "all":
        candidates = ["park_dev", "is_extreme_park", "games_l7d", "form_gap"]
    elif args.candidate == "phase2":
        # Phase 2 candidates based on residual analysis
        candidates = ["opp_ra_high_flag", "trap_game_flag", "depth4"]
    else:
        candidates = [args.candidate]

    # Baseline trials
    print(f"### BASELINE ({len(base_feats)} features) ###", file=sys.stderr)
    base_results = []
    for seed in seeds:
        for sort_name, sort_cols in sorts:
            print(f"  seed={seed}  sort={sort_name}", file=sys.stderr, flush=True)
            bets = run_trial(g_base, base_feats, seed, sort_cols)
            base_results.append(metrics(bets))

    # Candidate trials
    all_cand = {}
    for cand in candidates:
        print(f"\n### CANDIDATE: {cand} ###", file=sys.stderr)
        if cand == "depth4":
            # Model-swap candidate: same features, depth=4 CatBoost
            g_aug = g_base
            feats_aug = base_feats
            new_cols = ["(depth=4)"]
            trial_kwargs = {"depth": 4, "iterations": 50}
        else:
            g_aug, new_cols = tnf.add_candidate(g_base, cand)
            feats_aug = base_feats + new_cols
            trial_kwargs = {}
        cand_results = []
        for seed in seeds:
            for sort_name, sort_cols in sorts:
                print(f"  seed={seed}  sort={sort_name}", file=sys.stderr,
                        flush=True)
                bets = run_trial(g_aug, feats_aug, seed, sort_cols, **trial_kwargs)
                cand_results.append(metrics(bets))
        all_cand[cand] = (cand_results, new_cols)

    # Report
    def stat(vals):
        a = np.array(vals)
        return float(np.median(a)), float(np.percentile(a, 25)), float(np.percentile(a, 75))

    def fmt(med, lo, hi, suffix=""):
        return f"{med:+.4f}{suffix} [{lo:+.4f}, {hi:+.4f}]"

    def report(label, key, scale=1.0, suffix=""):
        print(f"\n  {label}")
        print(f"    {'setup':<25} {'FULL':>32} {'LAST 30':>32} {'LAST 14':>32}")
        for sname, results in [("BASELINE", base_results)] + \
                [(c, all_cand[c][0]) for c in candidates]:
            f = [r["full"][key] * scale for r in results]
            l30 = [r["last30"][key] * scale for r in results]
            l14 = [r["last14"][key] * scale for r in results]
            print(f"    {sname:<25} {fmt(*stat(f), suffix):>32} "
                    f"{fmt(*stat(l30), suffix):>32} {fmt(*stat(l14), suffix):>32}")

    print("\n" + "="*120)
    print("RESULTS:  median [Q1, Q3]  across "
            f"{len(seeds)*len(sorts)} (seed×sort) trials")
    print("="*120)
    report("Δρ² (blend vs market)", "drho", 1.0)
    report("PnL/$ at thr=0.06 (%)", "ppd", 100.0, "%")
    report("Sharpe at thr=0.06", "sharpe", 1.0)
    report("MaxDD at thr=0.06 (%)", "maxdd", 100.0, "%")
    report("N bets at thr=0.06", "n_bets", 1.0)

    # Paired comparison: candidate − baseline per trial
    print("\n" + "="*120)
    print("PAIRED DELTA  (candidate − baseline) by trial, sign-rank test")
    print("="*120)
    for cand in candidates:
        cand_res, new_cols = all_cand[cand]
        print(f"\n  {cand}  (adds: {new_cols})")
        print(f"    {'metric':<25} {'window':<10} "
                f"{'n_better':>10} {'n_total':>8} "
                f"{'median_Δ':>10} {'p_signrank':>11}")
        for key, label, scale, suffix in [
                ("drho", "Δρ² gain", 1.0, ""),
                ("ppd", "PnL/$ Δ (%)", 100.0, "%"),
                ("sharpe", "Sharpe Δ", 1.0, ""),
                ("n_bets", "bets Δ", 1.0, "")]:
            for window in ["full", "last30", "last14"]:
                deltas = [c[window][key]*scale - b[window][key]*scale
                            for c, b in zip(cand_res, base_results)]
                d_arr = np.array(deltas)
                n_better = int((d_arr > 0).sum())
                med = float(np.median(d_arr))
                try:
                    p = float(wilcoxon(d_arr, alternative='greater').pvalue) \
                          if len(d_arr) > 0 and d_arr.std() > 0 else float("nan")
                except Exception:
                    p = float("nan")
                print(f"    {label:<25} {window:<10} {n_better:>6}/{len(d_arr)} "
                        f"     {med:>+8.4f}{suffix:<3} {p:>11.3f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
