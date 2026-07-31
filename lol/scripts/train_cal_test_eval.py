#!/usr/bin/env python3
"""Frozen train/cal/test evaluation with v8 patch-recent training spec.

Setup:
  - Train: LightGBM on trailing-12mo + 1/patch_count weights
    (the v8 winner — see project_lol_v8_patch_recency).
  - Cal:   PM events before BOUNDARY → fit iso + α/γ → FREEZE.
  - Test:  PM events ≥ BOUNDARY → apply frozen iso + α/γ → Kelly.

Compares "frozen" vs "walk-forward" on the test slice. The frozen
variant is what we'd actually deploy if we shipped once and didn't
refit; the walk-forward is the active-maintenance ceiling.

Also runs the baseline (full-S1 training) for comparison so we can
verify v8 wins on a real held-out test.

Run:
    python3 lol/scripts/train_cal_test_eval.py
    python3 lol/scripts/train_cal_test_eval.py --boundary 2026-03-01
"""

from __future__ import annotations

import argparse
import json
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

CAP = 0.90
EPS = 1e-9
THRESHOLD = 0.06
KELLY_FRAC = 0.10
TAKER_FEE = 0.01
START_BK = 100.0
MIN_STAKE = 0.50


def fit_ag(p_s, p_m, y):
    lf = logit(np.clip(p_s, EPS, 1 - EPS))
    lm = logit(np.clip(p_m, EPS, 1 - EPS))
    def neg_ll(t):
        a, g = t
        p = expit(a * lf + g * lm)
        p = np.clip(p, EPS, 1 - EPS)
        return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))
    res = minimize(neg_ll, [0.0, 1.0], method="Nelder-Mead",
                    options={"maxiter": 200, "xatol": 1e-3})
    return float(res.x[0]), float(res.x[1])


def train_v8_lgbm(X_all, y_all, fm):
    """Patch-recent-balanced training (v8 winner)."""
    s1 = (fm["date"] < "2025-09-01").values
    recent = s1 & (fm["date"] >= "2024-09-01").values
    # Keep patches with ≥5 occurrences in the recent window
    patch_counts_recent = fm.loc[recent, "patch"].value_counts()
    valid_patches = set(patch_counts_recent[patch_counts_recent >= 5].index)
    mask = recent & fm["patch"].isin(valid_patches).values
    # Weight by 1/count_in_full_S1, normalize
    full_counts = fm.loc[s1, "patch"].value_counts()
    w = fm.loc[mask, "patch"].map(lambda p: 1.0 / full_counts.get(p, 1)).values
    w = w / w.mean()
    clf = lgb.LGBMClassifier(
        n_estimators=500, max_depth=6, learning_rate=0.05,
        num_leaves=31, min_child_samples=30, reg_lambda=1.0,
        random_state=42, verbose=-1,
    )
    clf.fit(X_all[mask], y_all[mask], sample_weight=w)
    return clf, int(mask.sum())


def train_baseline_lgbm(X_all, y_all, fm):
    """Baseline (full S1) training."""
    mask = (fm["date"] < "2025-09-01").values
    clf = lgb.LGBMClassifier(
        n_estimators=500, max_depth=6, learning_rate=0.05,
        num_leaves=31, min_child_samples=30, reg_lambda=1.0,
        random_state=42, verbose=-1,
    )
    clf.fit(X_all[mask], y_all[mask])
    return clf, int(mask.sum())


def kelly_bet(p_blend, p_pm, y, bk, threshold=THRESHOLD,
               kelly_frac=KELLY_FRAC):
    edge = p_blend - p_pm
    if abs(edge) < threshold:
        return None
    if edge > 0:
        fill = min(p_pm + TAKER_FEE, 0.99)
        p_my = p_blend; side = "a"
    else:
        fill = min((1 - p_pm) + TAKER_FEE, 0.99)
        p_my = 1 - p_blend; side = "b"
    if fill >= 0.99:
        return None
    kelly_pct = max(0.0, (p_my - fill) / (1 - fill))
    stake = bk * kelly_frac * kelly_pct
    if stake < MIN_STAKE:
        return None
    won = y if side == "a" else (1 - y)
    pnl = stake * (1.0 / fill - 1.0) if won else -stake
    return {"side": side, "stake": stake, "fill": fill,
             "won": int(won), "pnl": pnl, "edge": edge}


def run_frozen(p_fund_cal, p_pm_cal, y_cal,
                p_fund_test, p_pm_test, y_test, leagues_test):
    """Frozen: iso + α/γ fit on cal, applied to test as-is."""
    iso = IsotonicRegression(out_of_bounds="clip").fit(p_fund_cal, y_cal)
    p_cal_fit = np.clip(iso.predict(p_fund_cal), 1 - CAP, CAP)
    alpha, gamma = fit_ag(p_cal_fit, np.clip(p_pm_cal, EPS, 1 - EPS), y_cal)

    p_cal_test = np.clip(iso.predict(p_fund_test), 1 - CAP, CAP)
    p_pm_test_c = np.clip(p_pm_test, EPS, 1 - EPS)
    p_blend = expit(alpha * logit(p_cal_test) + gamma * logit(p_pm_test_c))

    bk = START_BK
    bets = []
    for i in range(len(p_blend)):
        b = kelly_bet(p_blend[i], p_pm_test_c[i], y_test[i], bk)
        if b is not None:
            bk += b["pnl"]
            b["league"] = leagues_test[i]
            b["p_blend"] = float(p_blend[i])
            b["p_pm"] = float(p_pm_test_c[i])
            bets.append(b)
    return alpha, gamma, bets, bk


def run_walkforward(p_fund_cal, p_pm_cal, y_cal,
                     p_fund_test, p_pm_test, y_test, leagues_test):
    """Walk-forward: refit iso + α/γ before each test row on
    cumulative(cal + earlier test rows)."""
    p_fund_acc = list(p_fund_cal)
    p_pm_acc = list(p_pm_cal)
    y_acc = list(y_cal)

    bk = START_BK
    bets = []
    for i in range(len(p_pm_test)):
        iso = IsotonicRegression(out_of_bounds="clip").fit(
            np.asarray(p_fund_acc), np.asarray(y_acc))
        p_cal_fit = np.clip(iso.predict(np.asarray(p_fund_acc)),
                              1 - CAP, CAP)
        alpha, gamma = fit_ag(
            p_cal_fit, np.clip(np.asarray(p_pm_acc), EPS, 1 - EPS),
            np.asarray(y_acc))

        pf_t = p_fund_test[i]
        pm_t = float(np.clip(p_pm_test[i], EPS, 1 - EPS))
        p_cal_t = float(np.clip(iso.predict([pf_t])[0], 1 - CAP, CAP))
        p_blend_t = float(expit(alpha * logit(p_cal_t) + gamma * logit(pm_t)))

        b = kelly_bet(p_blend_t, pm_t, y_test[i], bk)
        if b is not None:
            bk += b["pnl"]
            b["league"] = leagues_test[i]
            b["p_blend"] = p_blend_t
            b["p_pm"] = pm_t
            bets.append(b)

        # Update accumulator (we observe the outcome after the bet)
        p_fund_acc.append(pf_t)
        p_pm_acc.append(pm_t)
        y_acc.append(int(y_test[i]))

    return bets, bk


def summarize(bets, label, n_test):
    if not bets:
        print(f"  [{label}] no bets fired (n_test={n_test})")
        return
    n = len(bets); pnl = sum(b["pnl"] for b in bets)
    st = sum(b["stake"] for b in bets)
    hit = sum(b["won"] for b in bets) / n
    pps = (pnl / st) if st > 0 else 0
    print(f"  [{label}] bets={n}/{n_test}  hit={hit*100:.1f}%  "
          f"PnL=${pnl:+.2f}  staked=${st:.2f}  PnL/$={pps*100:+.1f}%  "
          f"final=${START_BK + pnl:.2f}")
    # Per-league
    from collections import defaultdict
    by_lg = defaultdict(list)
    for b in bets:
        by_lg[b["league"]].append(b)
    for lg in sorted(by_lg.keys()):
        sub = by_lg[lg]
        if len(sub) < 2:
            continue
        sub_n = len(sub); sub_h = sum(b["won"] for b in sub) / sub_n
        sub_p = sum(b["pnl"] for b in sub); sub_s = sum(b["stake"] for b in sub)
        sub_pp = sub_p / sub_s if sub_s > 0 else 0
        print(f"      {lg:<8s} n={sub_n:>3d}  hit={sub_h*100:.1f}%  "
              f"PnL/$={sub_pp*100:+.1f}%")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--boundary", default="2026-03-01",
                    help="Cal/test boundary (date)")
    ap.add_argument("--threshold", type=float, default=THRESHOLD)
    args = ap.parse_args()

    print(f"=== train_cal_test_eval boundary={args.boundary} thr={args.threshold} ===")
    fm = pd.read_parquet(DATA / "feature_matrix.parquet")
    fm["date"] = pd.to_datetime(fm["date"])
    cols = json.loads((DATA / "feature_cols.json").read_text())
    series_elo = pd.read_parquet(DATA / "series_elo.parquet")
    pm = load_pm()
    joined = join_pm_to_series(pm, series_elo).drop_duplicates(subset=["series_id"])
    fm = fm.merge(joined[["series_id", "p_a_pm"]], on="series_id", how="left")
    X_all = fm[cols].fillna(0.0).astype(float).values
    y_all = fm["won_by_team_a"].astype(int).values

    # PM-joined chronological
    pm_mask = fm["p_a_pm"].notna()
    pm_df = fm[pm_mask].sort_values(["date", "series_id"]).reset_index(drop=True)
    # Re-index X_all to pm_df order
    cal_mask_pm = (pm_df["date"] < args.boundary).values
    test_mask_pm = (pm_df["date"] >= args.boundary).values
    print(f"  PM-joined: n={len(pm_df)}  cal_n={cal_mask_pm.sum()}  "
          f"test_n={test_mask_pm.sum()}")
    print(f"  cal range: {pm_df.loc[cal_mask_pm, 'date'].min().date()} → "
          f"{pm_df.loc[cal_mask_pm, 'date'].max().date()}")
    print(f"  test range: {pm_df.loc[test_mask_pm, 'date'].min().date()} → "
          f"{pm_df.loc[test_mask_pm, 'date'].max().date()}")

    for variant_name, train_fn in [("baseline_full_S1", train_baseline_lgbm),
                                       ("v8_patch_recent_balanced", train_v8_lgbm)]:
        print(f"\n--- {variant_name} ---")
        clf, n_train = train_fn(X_all, y_all, fm)
        print(f"  trained LightGBM on n={n_train}")

        # Predict p_fund on all PM rows
        X_pm = pm_df[cols].fillna(0.0).astype(float).values
        p_fund = clf.predict_proba(X_pm)[:, 1]
        p_pm = pm_df["p_a_pm"].values
        y_pm = pm_df["won_by_team_a"].astype(int).values
        leagues_pm = pm_df["league"].values

        # FROZEN
        alpha, gamma, bets_frozen, bk_frozen = run_frozen(
            p_fund[cal_mask_pm], p_pm[cal_mask_pm], y_pm[cal_mask_pm],
            p_fund[test_mask_pm], p_pm[test_mask_pm], y_pm[test_mask_pm],
            leagues_pm[test_mask_pm],
        )
        print(f"  cal-fitted: α={alpha:+.3f}  γ={gamma:+.3f}  "
              f"(frozen for test)")
        summarize(bets_frozen, "frozen", int(test_mask_pm.sum()))

        # WALK-FORWARD on test
        bets_wf, bk_wf = run_walkforward(
            p_fund[cal_mask_pm], p_pm[cal_mask_pm], y_pm[cal_mask_pm],
            p_fund[test_mask_pm], p_pm[test_mask_pm], y_pm[test_mask_pm],
            leagues_pm[test_mask_pm],
        )
        summarize(bets_wf, "walk_fwd", int(test_mask_pm.sum()))

    return 0


if __name__ == "__main__":
    sys.exit(main())
