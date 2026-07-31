#!/usr/bin/env python3
"""Head-to-head: TabPFN vs CatBoost on the expanded NBA dataset.

Both models share the same:
  • Training pool — all home rows from 2023-24 + 2024-25 with prev-season
    anchors (PM coverage NOT required), plus prior-PM-covered slice.
  • Calibration / blend slice — last `cal_frac` of PM-covered home rows.
  • Test slice — runs N walk-forward windows over the PM-covered rows.

Differences:
  • CatBoost: 400 iterations, depth=4, l2=5.
  • TabPFN: in-context prior-fitted transformer, no hyperparam tuning.

Reports per-model log-loss, blend α/γ, PnL/$, Sharpe.
"""

from __future__ import annotations

import sys
import time
import warnings
from pathlib import Path

import catboost as cb
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit, logit
from sklearn.isotonic import IsotonicRegression
from sklearn.metrics import log_loss

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))

from compare_models import build_dataframe  # noqa: E402
from walk_forward import (  # noqa: E402
    add_pm_prices,
    add_rapm_lineup_features,
    get_features,
    kelly,
    neg_ll,
    CAP,
)

warnings.filterwarnings("ignore")


def fit_catboost(X_tr, y_tr):
    return cb.CatBoostClassifier(
        iterations=400, learning_rate=0.03, depth=4,
        l2_leaf_reg=5, verbose=False,
    ).fit(X_tr, y_tr)


def fit_tabpfn(X_tr, y_tr):
    from tabpfn import TabPFNClassifier
    # ignore_pretraining_limits: TabPFN's default cap is 10K rows / 500 features;
    # we're well within both, but the flag silences a warning if we expand later.
    clf = TabPFNClassifier(device="cpu", ignore_pretraining_limits=True)
    clf.fit(X_tr, y_tr)
    return clf


def calibrate_and_blend(model, X_cal, y_cal, p_mk_cal, X_te):
    p_cal_raw = model.predict_proba(X_cal)[:, 1]
    iso = IsotonicRegression(out_of_bounds="clip").fit(p_cal_raw, y_cal)
    p_cal = np.clip(iso.predict(p_cal_raw), 1 - CAP, CAP)
    p_te_raw = model.predict_proba(X_te)[:, 1]
    p_te = np.clip(iso.predict(p_te_raw), 1 - CAP, CAP)
    res = minimize(
        neg_ll, [0.0, 1.0],
        args=(logit(p_cal), logit(p_mk_cal), y_cal),
        method="Nelder-Mead",
    )
    a, g = float(res.x[0]), float(res.x[1])
    return p_te, a, g, p_cal


def kelly_pnl(p_blend, p_mk, y, edge_thresh=0.06, kelly_frac=0.15):
    bankroll = 100.0
    trades = []
    for j in range(len(y)):
        mm_h = float(p_mk[j])
        if not (0 < mm_h < 1):
            continue
        bl_h = float(p_blend[j])
        edge_h = bl_h - mm_h
        edge_a = -edge_h
        if edge_h >= edge_thresh:
            side, edge = "home", edge_h
            fill = mm_h + 0.01
            won = int(y[j])
            bl_for_kelly = bl_h
        elif edge_a >= edge_thresh:
            side, edge = "away", edge_a
            fill = (1 - mm_h) + 0.01
            won = 1 - int(y[j])
            bl_for_kelly = 1 - bl_h
        else:
            continue
        if fill >= 0.99:
            continue
        f = kelly_frac * kelly(bl_for_kelly, fill)
        stake = bankroll * f
        if stake < 0.5:
            continue
        pnl = (stake / fill - stake) if won else -stake
        bankroll += pnl
        trades.append({"won": won, "pnl": pnl, "stake": stake,
                       "edge": edge, "side": side})
    return trades, (bankroll / 100 - 1) * 100


def run_eval(label, fit_fn, df, features,
             pm_train_n, cal_n, test_idx_lo, test_idx_hi):
    """Train on rows [:pm_train_n+cal_lo], cal on [cal_lo:cal_hi], test on
    [test_lo:test_hi]. Returns dict of metrics + trades.

    Note: pm_train_n is the count of PM-covered rows ending at cal_lo; this
    function takes already-prepared X arrays so caller controls slicing.
    """
    pass  # use eval_one() below instead


def eval_one(label, fit_fn, X_train, y_train, X_cal, y_cal, p_mk_cal,
             X_te, y_te, p_mk_te):
    t0 = time.time()
    model = fit_fn(X_train, y_train)
    fit_s = time.time() - t0
    p_te, a, g, p_cal = calibrate_and_blend(
        model, X_cal, y_cal, p_mk_cal, X_te)
    p_blend = np.clip(expit(a * logit(p_te) + g * logit(p_mk_te)),
                      1e-3, 1 - 1e-3)
    trades, ret_pct = kelly_pnl(p_blend, p_mk_te, y_te)
    return {
        "label": label, "alpha": a, "gamma": g,
        "ll_market": log_loss(y_te, p_mk_te),
        "ll_blend":  log_loss(y_te, p_blend),
        "ll_solo":   log_loss(y_te, p_te),
        "n_trades": len(trades),
        "return": ret_pct,
        "win_rate": np.mean([t["won"] for t in trades]) if trades else 0.0,
        "trades": trades,
        "fit_seconds": fit_s,
    }


def main() -> int:
    print("building features...", file=sys.stderr)
    df, _ = build_dataframe()
    df = add_rapm_lineup_features(df)
    df = add_pm_prices(df)
    df["game_id"] = df["game_id"].astype(str)
    df["date_dt"] = pd.to_datetime(df["game_date"])
    df = df[df["is_home"] == 1].copy()
    # Drop pre-2023-24 (anchors unavailable).
    df = df[df["date_dt"] >= pd.Timestamp("2023-10-01")].copy()
    df = df.dropna(subset=["won"]).copy()
    df["y"] = df["won"].astype(int)
    df = df.sort_values("date_dt").reset_index(drop=True)

    features = [f for f in get_features(df, "rapm") if f != "is_home"]
    df_pm = df[df["pm_p"].notna()].sort_values("date_dt").reset_index(drop=True)

    n_all = len(df)
    n_pm = len(df_pm)
    print(f"  total home rows (2023-24+):  {n_all}", file=sys.stderr)
    print(f"  PM-covered home rows:        {n_pm}", file=sys.stderr)
    print(f"  full date range:             "
          f"{df['game_date'].min()} → {df['game_date'].max()}",
          file=sys.stderr)
    print(f"  PM date range:               "
          f"{df_pm['game_date'].min()} → {df_pm['game_date'].max()}",
          file=sys.stderr)

    # 4 walk-forward windows over the PM-covered slice. For each window:
    #   • training pool = ALL home rows with date < cal_start_date
    #     (PM-coverage NOT required → expanded by 2022-23 + early-2024-25
    #     rows that aren't in df_pm).
    #   • cal slice    = df_pm[t1:t2]  (PM rows immediately before test)
    #   • test slice   = df_pm[t2:t3]
    windows = [
        (int(n_pm * 0.55), int(n_pm * 0.65), int(n_pm * 0.75)),
        (int(n_pm * 0.65), int(n_pm * 0.75), int(n_pm * 0.85)),
        (int(n_pm * 0.75), int(n_pm * 0.85), int(n_pm * 0.95)),
        (int(n_pm * 0.85), int(n_pm * 0.95), n_pm),
    ]
    print(f"  windows (over df_pm idx):    {windows}", file=sys.stderr)

    print(f'\n{"W":<3} {"model":<8} {"alpha":>7} {"gamma":>5} '
          f'{"mk_ll":>7} {"so_ll":>7} {"bl_ll":>7} '
          f'{"n_tr":>5} {"ret":>8} {"win%":>5} {"fit_s":>6}')
    print("-" * 95)

    pooled = {"catboost": [], "tabpfn": []}
    summary_rows = {"catboost": [], "tabpfn": []}

    for i, (t1, t2, t3) in enumerate(windows):
        cal_slice = df_pm.iloc[t1:t2]
        te_slice = df_pm.iloc[t2:t3]
        cal_start_date = cal_slice["date_dt"].iloc[0]
        # Training pool: every home row before cal_start_date (PM-free).
        train_mask = df["date_dt"] < cal_start_date
        df_train = df[train_mask].reset_index(drop=True)

        X_train = df_train[features].fillna(0).values
        y_train = df_train["y"].values
        X_cal = cal_slice[features].fillna(0).values
        y_cal = cal_slice["y"].values
        p_mk_cal = np.clip(cal_slice["pm_p"].values, 1e-3, 1 - 1e-3)
        X_te = te_slice[features].fillna(0).values
        y_te = te_slice["y"].values
        p_mk_te = np.clip(te_slice["pm_p"].values, 1e-3, 1 - 1e-3)

        for label, fit_fn in [("catboost", fit_catboost),
                              ("tabpfn",   fit_tabpfn)]:
            r = eval_one(label, fit_fn,
                         X_train, y_train, X_cal, y_cal, p_mk_cal,
                         X_te, y_te, p_mk_te)
            pooled[label].extend(r["trades"])
            summary_rows[label].append(r)
            print(f'{i+1:<3} {label:<8} {r["alpha"]:>+7.3f} '
                  f'{r["gamma"]:>5.2f} {r["ll_market"]:>7.4f} '
                  f'{r["ll_solo"]:>7.4f} {r["ll_blend"]:>7.4f} '
                  f'{r["n_trades"]:>5} {r["return"]:>+7.1f}% '
                  f'{r["win_rate"]:>5.1%} {r["fit_seconds"]:>6.1f}')

        # Per-window train-size note (only print once for context)
        if i == 0:
            print(f'   (W{i+1}: train n={len(df_train)}, '
                  f'cal n={len(cal_slice)}, test n={len(te_slice)})')

    print(f'\n=== Per-model aggregates ===')
    for label in ["catboost", "tabpfn"]:
        rows = summary_rows[label]
        trades = pooled[label]
        mean_a = np.mean([r["alpha"] for r in rows])
        mean_d = np.mean([r["ll_blend"] - r["ll_market"] for r in rows])
        mean_solo_d = np.mean([r["ll_solo"] - r["ll_market"] for r in rows])
        mean_ret = np.mean([r["return"] for r in rows])
        std_ret = np.std([r["return"] for r in rows])
        if trades:
            rets = [t["pnl"] / t["stake"] for t in trades]
            sharpe = (np.mean(rets) / np.std(rets) * np.sqrt(82)
                      if np.std(rets) > 0 else 0.0)
            total_pnl = sum(t["pnl"] for t in trades)
            total_stake = sum(t["stake"] for t in trades)
            wr = np.mean([t["won"] for t in trades])
            pnl_per_dollar = total_pnl / total_stake
        else:
            sharpe = pnl_per_dollar = wr = 0.0
        print(f"\n  {label}:")
        print(f"    mean α:               {mean_a:+.3f}")
        print(f"    mean Δ blend-market:  {mean_d:+.4f}")
        print(f"    mean Δ solo-market:   {mean_solo_d:+.4f}")
        print(f"    mean return/window:   {mean_ret:+.1f}% (σ={std_ret:.1f}%)")
        print(f"    pooled trades:        {len(trades)}")
        print(f"    pooled pnl/$ staked:  {pnl_per_dollar:+.4f}")
        print(f"    pooled Sharpe (×√82): {sharpe:.2f}")
        print(f"    pooled win rate:      {wr:.1%}")

    return 0


if __name__ == "__main__":
    sys.exit(main())
