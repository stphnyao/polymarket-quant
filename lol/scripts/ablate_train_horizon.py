#!/usr/bin/env python3
"""Compare training-set selections via online walk-forward.

Variants:
  - baseline       : full S1 (2018→2025-08), 8,563 series
  - recent_1y      : trailing 12 months (2024-09→2025-08), ~1,111 series
  - fearless_only  : Fearless era (2025-01→2025-08), ~1,048 series
  - patch_balanced : keep ALL S1 but weight each row by 1/n_games_in_its_patch
                     so each patch contributes ~equally
  - patch_recent_balanced : like patch_balanced but DROP patches with
                     < 5 occurrences in the last 12 months (downweights
                     truly-stale patches)

For each variant: train LightGBM, run online walk-forward (init=150),
report bulk + per-league + April/May breakdown.

Run:
    python3 lol/scripts/ablate_train_horizon.py
"""

from __future__ import annotations

import json
import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import lightgbm as lgb
from scipy.optimize import minimize
from scipy.special import expit, logit
from sklearn.isotonic import IsotonicRegression

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data" / "historical"
sys.path.insert(0, str(ROOT / "scripts"))
from benter_seasonal_eval import load_pm, join_pm_to_series

TRAIN_END_DATE = "2025-09-01"
INIT_CAL_N = 150
THRESHOLD = 0.06
KELLY_FRAC = 0.10
TAKER_FEE = 0.01
START_BK = 100.0
MIN_STAKE = 0.50
CAP = 0.90
EPS = 1e-9


def fit_ag_point(p_fund, p_mk, y):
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


def train_lgbm(X, y, weights=None):
    clf = lgb.LGBMClassifier(
        n_estimators=500, max_depth=6, learning_rate=0.05,
        num_leaves=31, min_child_samples=30, reg_lambda=1.0,
        random_state=42, verbose=-1,
    )
    clf.fit(X, y, sample_weight=weights)
    return clf


def run_walkforward(p_fund_all, fm, label):
    """Standard online walk-forward (iso + α/γ refit each row) for an
    arbitrary p_fund_all (already computed across all rows)."""
    fm = fm.copy()
    fm["p_fund"] = p_fund_all
    fm["y"] = fm["won_by_team_a"].astype(int)
    pm = fm[fm["p_a_pm"].notna()].sort_values(
        ["date", "series_id"]).reset_index(drop=True)

    bk = START_BK
    bets = []
    iso = None
    alpha = None
    gamma = None
    for i in range(INIT_CAL_N, len(pm)):
        cal = pm.iloc[:i]
        iso = IsotonicRegression(out_of_bounds="clip").fit(
            cal["p_fund"].to_numpy(), cal["y"].to_numpy())
        p_cal_cal = np.clip(iso.predict(cal["p_fund"].to_numpy()),
                             1 - CAP, CAP)
        alpha, gamma = fit_ag_point(
            p_cal_cal,
            np.clip(cal["p_a_pm"].to_numpy(), EPS, 1 - EPS),
            cal["y"].to_numpy())

        target = pm.iloc[i]
        p_cal_t = float(np.clip(iso.predict([target["p_fund"]])[0],
                                  1 - CAP, CAP))
        p_pm_t = float(np.clip(target["p_a_pm"], EPS, 1 - EPS))
        p_blend = float(expit(
            alpha * logit(p_cal_t) + gamma * logit(p_pm_t)))
        edge = p_blend - p_pm_t
        bet_made = False
        won = None; pnl = 0.0; stake = 0.0; side = None
        if abs(edge) >= THRESHOLD:
            if edge > 0:
                fill = min(p_pm_t + TAKER_FEE, 0.99)
                p_my = p_blend; side = "a"
            else:
                fill = min((1 - p_pm_t) + TAKER_FEE, 0.99)
                p_my = 1 - p_blend; side = "b"
            if fill < 0.99:
                kelly_pct = max(0.0, (p_my - fill) / (1 - fill))
                stake_c = bk * KELLY_FRAC * kelly_pct
                if stake_c >= MIN_STAKE:
                    stake = stake_c
                    won = int(target["y"]) if side == "a" \
                            else int(1 - target["y"])
                    pnl = stake * (1.0 / fill - 1.0) if won else -stake
                    bk += pnl
                    bet_made = True
        bets.append({
            "date": target["date"], "league": target["league"],
            "p_fund": target["p_fund"], "p_pm": p_pm_t,
            "p_blend": p_blend, "edge": edge, "alpha": alpha, "gamma": gamma,
            "bet": bet_made, "side": side, "stake": stake, "won": won,
            "pnl": pnl, "y": int(target["y"]),
        })
    bets_df = pd.DataFrame(bets)
    actual = bets_df[bets_df["bet"]]
    n_bets = len(actual)
    pnl = float(actual["pnl"].sum()) if n_bets else 0.0
    st = float(actual["stake"].sum()) if n_bets else 0.0
    hit = float((actual["won"] == 1).mean()) if n_bets else float("nan")

    # April + May breakdown
    by_month = {}
    for mo in ["2026-04", "2026-05"]:
        sub = actual[actual["date"].astype(str).str.startswith(mo)]
        if len(sub) == 0:
            by_month[mo] = (0, 0, 0)
        else:
            by_month[mo] = (
                len(sub),
                float((sub["won"] == 1).mean()),
                float(sub["pnl"].sum() / sub["stake"].sum())
                if sub["stake"].sum() > 0 else 0.0,
            )
    by_league = {}
    for lg, sub in actual.groupby("league"):
        if len(sub) < 3:
            continue
        st_lg = sub["stake"].sum()
        by_league[lg] = (
            len(sub),
            float((sub["won"] == 1).mean()),
            float(sub["pnl"].sum() / st_lg) if st_lg > 0 else 0.0,
        )

    return {
        "label": label, "n_pm": len(pm), "n_bet": n_bets,
        "hit": hit, "pnl_total": pnl, "staked": st,
        "pnl_per_dollar": (pnl / st) if st > 0 else float("nan"),
        "final_bk": float(bk),
        "by_month": by_month, "by_league": by_league,
    }


def main() -> int:
    print("=== ablate_train_horizon ===")
    fm = pd.read_parquet(DATA / "feature_matrix.parquet")
    fm["date"] = pd.to_datetime(fm["date"])
    cols = json.loads((DATA / "feature_cols.json").read_text())
    series_elo = pd.read_parquet(DATA / "series_elo.parquet")
    pm = load_pm()
    joined = join_pm_to_series(pm, series_elo).drop_duplicates(subset=["series_id"])
    fm = fm.merge(joined[["series_id", "p_a_pm"]], on="series_id", how="left")

    X_all = fm[cols].fillna(0.0).astype(float).values
    y_all = fm["won_by_team_a"].astype(int).values
    s1_mask = (fm["date"] < TRAIN_END_DATE).values

    variants = {}

    # baseline: full S1
    variants["baseline_full_S1"] = (s1_mask, None)

    # recent_1y
    recent_1y = s1_mask & (fm["date"] >= "2024-09-01").values
    variants["recent_1y"] = (recent_1y, None)

    # fearless_only
    fearless = s1_mask & (fm["date"] >= "2025-01-01").values
    variants["fearless_only"] = (fearless, None)

    # patch_balanced: weight each row by 1 / count_in_its_patch
    patch_counts = fm.loc[s1_mask, "patch"].value_counts()
    pw_full = fm.loc[s1_mask, "patch"].map(lambda p: 1.0 / patch_counts.get(p, 1)).values
    pw_full = pw_full / pw_full.mean()  # normalize so mean weight = 1
    weights_full = np.zeros(len(fm))
    weights_full[s1_mask] = pw_full
    variants["patch_balanced"] = (s1_mask, weights_full)

    # patch_recent_balanced: drop patches with <5 occurrences in last 12 months
    recent_patches = fm.loc[recent_1y, "patch"].value_counts()
    valid_patches = set(recent_patches[recent_patches >= 5].index)
    recent_patch_mask = s1_mask & fm["patch"].isin(valid_patches).values
    pw_recent = fm.loc[recent_patch_mask, "patch"].map(
        lambda p: 1.0 / patch_counts.get(p, 1)).values
    if len(pw_recent) > 0:
        pw_recent = pw_recent / pw_recent.mean()
    weights_recent = np.zeros(len(fm))
    weights_recent[recent_patch_mask] = pw_recent
    variants["patch_recent_balanced"] = (recent_patch_mask, weights_recent)

    results = []
    for label, (mask, weights) in variants.items():
        n_train = int(mask.sum())
        print(f"\n[{label}] training on n={n_train}", flush=True)
        X_tr = X_all[mask]; y_tr = y_all[mask]
        sw = weights[mask] if weights is not None else None
        clf = train_lgbm(X_tr, y_tr, weights=sw)
        # Predict on ALL rows
        p_fund_all = clf.predict_proba(X_all)[:, 1]
        res = run_walkforward(p_fund_all, fm, label)
        results.append(res)
        print(f"  bets={res['n_bet']}  hit={res['hit']:.3f}  "
              f"PnL/$={res['pnl_per_dollar']*100:+.1f}%  "
              f"final=${res['final_bk']:.2f}  "
              f"Apr={res['by_month']['2026-04']}  "
              f"May={res['by_month']['2026-05']}")

    # Headline summary table
    print(f"\n=== Headline @ thr=0.06 ===")
    print(f"  {'variant':<24s} {'n_train':>8s} {'bets':>5s} {'hit%':>6s} "
          f"{'PnL/$':>8s} {'final$':>8s} {'Apr_bets':>9s} {'Apr_PnL/$':>11s} "
          f"{'May_bets':>9s} {'May_PnL/$':>11s}")
    print("  " + "-" * 116)
    for r in sorted(results, key=lambda x: -x["pnl_per_dollar"] if not np.isnan(x["pnl_per_dollar"]) else 0):
        n_train = int(variants[r["label"]][0].sum())
        apr_n, apr_hit, apr_pps = r["by_month"]["2026-04"]
        may_n, may_hit, may_pps = r["by_month"]["2026-05"]
        print(f"  {r['label']:<24s} {n_train:>8d} {r['n_bet']:>5d} "
              f"{r['hit']*100:>5.1f}% {r['pnl_per_dollar']*100:>+7.1f}% "
              f"${r['final_bk']:>7.2f} {apr_n:>9d} {apr_pps*100:>+10.1f}% "
              f"{may_n:>9d} {may_pps*100:>+10.1f}%")

    # Per-league for top variant
    print(f"\nPer-league (top variant by PnL/$):")
    top = sorted(results, key=lambda x: -x["pnl_per_dollar"] if not np.isnan(x["pnl_per_dollar"]) else 0)[0]
    print(f"  {top['label']}:")
    for lg, (n, hit, pps) in sorted(top["by_league"].items(), key=lambda x: -x[1][2]):
        print(f"    {lg:<8s} n={n:>3d}  hit={hit*100:.1f}%  PnL/$={pps*100:+.1f}%")

    return 0


if __name__ == "__main__":
    sys.exit(main())
