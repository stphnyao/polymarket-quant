#!/usr/bin/env python3
"""Sweep iso/α/γ refit cadence × LightGBM retrain cadence.

Two production-relevant questions:
  1. How often should we refit the iso + α/γ layer?
     Options: frozen / weekly / daily / per-row
  2. How often should we retrain the LightGBM fundamental model?
     Options: never (frozen at S1 cutoff) / per-patch (~14 days) /
              monthly / weekly

Each combination is run with v8 training spec (trailing-12mo +
patch-recent-balanced sample weights). Cal/test boundary fixed at
2026-03-01 (n_cal=196, n_test=196). Threshold 0.06, Kelly 0.10.

Run:
    python3 lol/scripts/cadence_sweep.py
    python3 lol/scripts/cadence_sweep.py --boundary 2026-04-01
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


def train_v8_at(fm, X_all, y_all, as_of_date):
    """Train v8 (trailing-12mo + patch-recent-balanced) using data
    strictly before `as_of_date`."""
    as_of_date = pd.Timestamp(as_of_date)
    s1 = (fm["date"] < as_of_date).values
    recent = s1 & (fm["date"] >= (as_of_date - pd.Timedelta(days=365))).values
    if recent.sum() < 200:
        # Fallback: just use everything before as_of_date
        recent = s1
    patch_counts_recent = fm.loc[recent, "patch"].value_counts()
    valid_patches = set(patch_counts_recent[patch_counts_recent >= 5].index)
    mask = recent & fm["patch"].isin(valid_patches).values
    if mask.sum() < 100:
        mask = recent
    full_counts = fm.loc[s1, "patch"].value_counts()
    w = fm.loc[mask, "patch"].map(
        lambda p: 1.0 / full_counts.get(p, 1)).values
    w = w / w.mean()
    clf = lgb.LGBMClassifier(
        n_estimators=500, max_depth=6, learning_rate=0.05,
        num_leaves=31, min_child_samples=30, reg_lambda=1.0,
        random_state=42, verbose=-1,
    )
    clf.fit(X_all[mask], y_all[mask], sample_weight=w)
    return clf, int(mask.sum())


def kelly_bet(p_blend, p_pm, y, bk):
    edge = p_blend - p_pm
    if abs(edge) < THRESHOLD:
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
    stake = bk * KELLY_FRAC * kelly_pct
    if stake < MIN_STAKE:
        return None
    won = y if side == "a" else (1 - y)
    pnl = stake * (1.0 / fill - 1.0) if won else -stake
    return {"side": side, "stake": stake, "won": int(won), "pnl": pnl,
             "edge": edge}


def needs_iso_refit(prev_date, cur_date, cadence):
    if cadence == "frozen":
        return prev_date is None
    if cadence == "per_row":
        return True
    if cadence == "daily":
        return prev_date is None or cur_date.date() != prev_date.date()
    if cadence == "weekly":
        if prev_date is None:
            return True
        # Refit on first event of each Monday-bounded week
        return (cur_date - prev_date).days >= 7
    if cadence == "monthly":
        if prev_date is None:
            return True
        return (cur_date - prev_date).days >= 30
    raise ValueError(f"unknown cadence: {cadence}")


def needs_model_retrain(prev_date, cur_date, cadence, fm, X_all):
    """Decide if LightGBM should be retrained at this point."""
    if cadence == "never":
        return False
    if cadence == "weekly":
        if prev_date is None: return True
        return (cur_date - prev_date).days >= 7
    if cadence == "monthly":
        if prev_date is None: return True
        return (cur_date - prev_date).days >= 30
    if cadence == "per_patch":
        if prev_date is None: return True
        # New patch detected: new unique patch string seen between prev and cur
        prev_str = pd.to_datetime(prev_date)
        new_patches = fm[(fm["date"] >= prev_str) & (fm["date"] < cur_date)]["patch"]
        if new_patches.empty:
            return False
        old_patches = set(fm[fm["date"] < prev_str]["patch"].unique())
        return any(p and p not in old_patches for p in new_patches.unique())
    return False


def run_combo(fm, X_all, y_all, cols, pm_df, cal_end_date,
               iso_cadence: str, model_cadence: str,
               original_train_cutoff: str = "2025-09-01") -> dict:
    """Run online sim with given cadences. Cal = events < cal_end_date.
    Test = events ≥ cal_end_date. INITIAL model trained ONLY on data
    before `original_train_cutoff` so cal-slice OOS is honest.
    Mid-test retrains use ALL data before the retrain point, then
    re-predict cal-slice p_fund with the new model so iso re-fit
    stays consistent."""
    cal_mask = (pm_df["date"] < cal_end_date).values
    test_mask = ~cal_mask

    # Initial model trained ONLY on pre-cal data (honest OOS on cal)
    clf, _ = train_v8_at(fm, X_all, y_all, original_train_cutoff)
    X_pm = pm_df[cols].fillna(0.0).astype(float).values
    p_fund = clf.predict_proba(X_pm)[:, 1]

    # Initial cal fit
    p_fund_acc = list(p_fund[cal_mask])
    p_pm_acc = list(pm_df.loc[cal_mask, "p_a_pm"].values)
    y_acc = list(pm_df.loc[cal_mask, "won_by_team_a"].astype(int).values)
    iso = IsotonicRegression(out_of_bounds="clip").fit(
        np.asarray(p_fund_acc), np.asarray(y_acc))
    p_cal_acc = np.clip(iso.predict(np.asarray(p_fund_acc)), 1 - CAP, CAP)
    alpha, gamma = fit_ag(
        p_cal_acc,
        np.clip(np.asarray(p_pm_acc), EPS, 1 - EPS),
        np.asarray(y_acc))

    bk = START_BK
    bets = []
    last_iso_date = pd.to_datetime(cal_end_date)
    last_model_date = pd.to_datetime(cal_end_date)
    test_rows = pm_df[test_mask].reset_index(drop=True)
    p_fund_test = p_fund[test_mask].copy()

    cal_X = pm_df.loc[cal_mask, cols].fillna(0.0).astype(float).values
    for i in range(len(test_rows)):
        row = test_rows.iloc[i]
        d = row["date"]
        # Possibly retrain model
        if needs_model_retrain(last_model_date, d, model_cadence, fm, X_all):
            clf, _ = train_v8_at(fm, X_all, y_all, d)
            # Re-predict remaining test rows AND cal-slice p_fund values
            # (so iso re-fit on next refit uses new-model-on-cal preds)
            remaining_X = test_rows[cols].iloc[i:].fillna(0.0).astype(float).values
            p_fund_test[i:] = clf.predict_proba(remaining_X)[:, 1]
            # Re-predict cal p_fund with new model
            new_cal_pf = clf.predict_proba(cal_X)[:, 1]
            # Replace the cal portion of the accumulator (keep observed
            # test rows that were already appended)
            n_cal = int(cal_mask.sum())
            p_fund_acc[:n_cal] = list(new_cal_pf)
            # Also re-predict observed test rows so far
            if i > 0:
                obs_X = test_rows[cols].iloc[:i].fillna(0.0).astype(float).values
                obs_pf_new = clf.predict_proba(obs_X)[:, 1]
                p_fund_acc[n_cal:n_cal + i] = list(obs_pf_new)
            last_model_date = d
        # Possibly refit iso + α/γ
        if needs_iso_refit(last_iso_date, d, iso_cadence):
            iso = IsotonicRegression(out_of_bounds="clip").fit(
                np.asarray(p_fund_acc), np.asarray(y_acc))
            p_cal_acc = np.clip(iso.predict(np.asarray(p_fund_acc)),
                                  1 - CAP, CAP)
            alpha, gamma = fit_ag(
                p_cal_acc,
                np.clip(np.asarray(p_pm_acc), EPS, 1 - EPS),
                np.asarray(y_acc))
            last_iso_date = d

        # Predict + bet
        pf_t = p_fund_test[i]
        pm_t = float(np.clip(row["p_a_pm"], EPS, 1 - EPS))
        p_cal_t = float(np.clip(iso.predict([pf_t])[0], 1 - CAP, CAP))
        p_blend = float(expit(alpha * logit(p_cal_t) + gamma * logit(pm_t)))
        b = kelly_bet(p_blend, pm_t, int(row["won_by_team_a"]), bk)
        if b is not None:
            bk += b["pnl"]
            b["league"] = row["league"]
            bets.append(b)

        # Append observation to calibration accumulator
        p_fund_acc.append(pf_t)
        p_pm_acc.append(pm_t)
        y_acc.append(int(row["won_by_team_a"]))

    if not bets:
        return {"n_bet": 0, "hit": float("nan"), "pnl_per_dollar": 0.0,
                 "final_bk": bk, "alpha": alpha, "gamma": gamma}
    n = len(bets); pnl = sum(b["pnl"] for b in bets)
    st = sum(b["stake"] for b in bets)
    hit = sum(b["won"] for b in bets) / n
    return {
        "n_bet": n, "hit": hit, "pnl_per_dollar": (pnl / st) if st > 0 else 0,
        "final_bk": float(bk),
        "alpha": alpha, "gamma": gamma,
        "bets": bets,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--boundary", default="2026-03-01")
    args = ap.parse_args()

    print(f"=== cadence_sweep boundary={args.boundary} ===")
    fm = pd.read_parquet(DATA / "feature_matrix.parquet")
    fm["date"] = pd.to_datetime(fm["date"])
    cols = json.loads((DATA / "feature_cols.json").read_text())
    series_elo = pd.read_parquet(DATA / "series_elo.parquet")
    pm = load_pm()
    joined = join_pm_to_series(pm, series_elo).drop_duplicates(subset=["series_id"])
    fm = fm.merge(joined[["series_id", "p_a_pm"]], on="series_id", how="left")
    X_all = fm[cols].fillna(0.0).astype(float).values
    y_all = fm["won_by_team_a"].astype(int).values

    pm_mask = fm["p_a_pm"].notna()
    pm_df = fm[pm_mask].sort_values(["date", "series_id"]).reset_index(drop=True)
    n_cal = int((pm_df["date"] < args.boundary).sum())
    n_test = int((pm_df["date"] >= args.boundary).sum())
    print(f"  PM-joined n={len(pm_df)}  cal_n={n_cal}  test_n={n_test}")

    iso_cadences = ["frozen", "weekly", "daily", "per_row"]
    model_cadences = ["never", "monthly", "per_patch", "weekly"]

    print(f"\nResults table (rows=iso refit, cols=model retrain):")
    print(f"  {'iso \\ model':<10s} " +
          " ".join(f"{c:>14s}" for c in model_cadences))
    grid = {}
    for ic in iso_cadences:
        row_vals = []
        for mc in model_cadences:
            r = run_combo(fm, X_all, y_all, cols, pm_df,
                            args.boundary, ic, mc)
            grid[(ic, mc)] = r
            row_vals.append(
                f"{r['pnl_per_dollar']*100:>+5.1f}% (n={r['n_bet']:>3d})")
        print(f"  {ic:<10s} " + " ".join(f"{v:>14s}" for v in row_vals))

    # Headline: top 5 cells by PnL/$
    print(f"\nTop 5 (iso, model) combos by PnL/$:")
    sorted_combos = sorted(grid.items(), key=lambda kv: -kv[1]["pnl_per_dollar"])
    for (ic, mc), r in sorted_combos[:5]:
        print(f"  iso={ic:<8s}  model={mc:<10s}  bets={r['n_bet']:>4d}  "
              f"hit={r['hit']*100:.1f}%  PnL/$={r['pnl_per_dollar']*100:+.1f}%  "
              f"final=${r['final_bk']:.2f}")

    print(f"\nBottom 3 (iso, model) combos by PnL/$:")
    for (ic, mc), r in sorted_combos[-3:]:
        print(f"  iso={ic:<8s}  model={mc:<10s}  bets={r['n_bet']:>4d}  "
              f"hit={r['hit']*100:.1f}%  PnL/$={r['pnl_per_dollar']*100:+.1f}%  "
              f"final=${r['final_bk']:.2f}")

    return 0


if __name__ == "__main__":
    sys.exit(main())
