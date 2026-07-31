#!/usr/bin/env python3
"""Forward simulator across multiple model classes.

The TabPFN simulator (forward_simulator.py) showed catastrophic failure
on the high-confidence tail (|Δp|≥0.10 → -16% PnL/$). Hypothesis:
TabPFN is overconfident on tails. This script re-runs the same
walk-forward + threshold-sweep methodology with:

  1. TabPFN (current canonical) — 1500-row random subsample, 3-seed ensemble
  2. CatBoost xs (50 iter, depth 3) — fits all 10k train rows
  3. Random Forest (200 trees, max_depth 8)

Same fundamental features (Phase B + park + sched + weather + ump + team_id),
same walk-forward partition, same Polymarket fill assumptions, same
fractional-Kelly sizing. Only the model class differs.

Output: 3 threshold sweep tables side-by-side. Pick the model class with
the cleanest forward-PnL profile.

Run:
    python3 mlb/scripts/forward_simulator_models.py
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit, logit
from sklearn.ensemble import RandomForestClassifier
from sklearn.isotonic import IsotonicRegression
from sklearn.metrics import log_loss

import catboost as cb

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data" / "historical"
sys.path.insert(0, str(ROOT / "scripts"))
import benter_seasonal_eval as ev  # noqa: E402

CAP = 0.90
TABPFN_SEEDS = (42, 7, 99)
TABPFN_SUBSAMPLE = 1500
MIN_CAL = 600
TAKER_COST = 0.01
KELLY_FRAC = 0.10
THRESHOLDS = [0.02, 0.03, 0.04, 0.05, 0.06, 0.08, 0.10]


def kelly(p, q):
    if q >= 0.99 or q <= 0.01:
        return 0.0
    f = (p - q) / (1 - q)
    return max(0.0, min(1.0, f))


def simulate(p_blend, p_mk, y, threshold, kelly_frac=KELLY_FRAC):
    bets = []
    bankroll = 100.0
    for i in range(len(y)):
        bl_h = float(p_blend[i]); mm_h = float(p_mk[i])
        edge_h = bl_h - mm_h; edge_a = -edge_h
        if edge_h >= threshold:
            edge = edge_h; fill = mm_h + TAKER_COST
            won = int(y[i]); bl_for_kelly = bl_h
        elif edge_a >= threshold:
            edge = edge_a; fill = (1 - mm_h) + TAKER_COST
            won = 1 - int(y[i]); bl_for_kelly = 1 - bl_h
        else:
            continue
        if fill >= 0.99 or fill <= 0.05:
            continue
        f = kelly_frac * kelly(bl_for_kelly, fill)
        stake = bankroll * f
        if stake < 0.50:
            continue
        pnl = (stake / fill - stake) if won else -stake
        bankroll += pnl
        bets.append({"won": won, "pnl": pnl, "stake": stake, "edge": edge,
                     "fill": fill})
    if not bets:
        return None
    total_pnl = sum(b["pnl"] for b in bets)
    total_stake = sum(b["stake"] for b in bets)
    hit_rate = sum(b["won"] for b in bets) / len(bets)
    pnl_per_dollar = total_pnl / total_stake if total_stake else 0
    rets = np.array([b["pnl"] / b["stake"] for b in bets])
    if len(rets) >= 2 and rets.std(ddof=1) > 0:
        annual_n = len(bets) * 162 / 184
        sharpe = (rets.mean() / rets.std(ddof=1)) * math.sqrt(annual_n)
    else:
        sharpe = 0.0
    return {
        "n_bets": len(bets), "hit_rate": hit_rate,
        "pnl_per_dollar": pnl_per_dollar,
        "avg_edge": np.mean([b["edge"] for b in bets]),
        "avg_stake": np.mean([b["stake"] for b in bets]),
        "sharpe_ann": sharpe,
        "final_bankroll": bankroll,
    }


def fit_a_g(p_solo, p_mk, y):
    x_s = logit(np.clip(p_solo, 1e-6, 1-1e-6))
    x_m = logit(np.clip(p_mk, 1e-6, 1-1e-6))
    def nll(params):
        a, g = params
        z = a*x_s + g*x_m
        p = np.clip(expit(z), 1e-9, 1-1e-9)
        return float(-np.mean(y*np.log(p) + (1-y)*np.log(1-p)))
    res = minimize(nll, [1.0, 1.0], method="Nelder-Mead")
    return float(res.x[0]), float(res.x[1])


def predict_tabpfn(X_tr, y_tr, X_pm):
    from tabpfn import TabPFNClassifier
    preds = []
    for s in TABPFN_SEEDS:
        rng = np.random.default_rng(s)
        idx = rng.choice(len(X_tr), TABPFN_SUBSAMPLE, replace=False)
        m = TabPFNClassifier(device="cpu", ignore_pretraining_limits=True)
        m.fit(X_tr[idx], y_tr[idx])
        preds.append(m.predict_proba(X_pm)[:, 1])
    return np.mean(preds, axis=0)


def predict_catboost(X_tr, y_tr, X_pm):
    m = cb.CatBoostClassifier(iterations=50, depth=3, learning_rate=0.05,
                                loss_function="Logloss", verbose=0)
    m.fit(X_tr, y_tr)
    return m.predict_proba(X_pm)[:, 1]


def predict_rf(X_tr, y_tr, X_pm):
    m = RandomForestClassifier(n_estimators=200, max_depth=8,
                                min_samples_leaf=20, random_state=42, n_jobs=-1)
    m.fit(X_tr, y_tr)
    return m.predict_proba(X_pm)[:, 1]


def walk_forward_blend(p_pm_raw, pm, p_mk_full):
    """Apply monthly walk-forward iso + α/γ; return (p_solo_cal, p_blend)."""
    months = sorted(pm.ym.unique())
    cum_blend = np.full(len(pm), np.nan)
    cum_solo = np.full(len(pm), np.nan)
    for i, mo in enumerate(months):
        cal_mask = pm.ym.isin(months[:i])
        te_mask = pm.ym == mo
        if int(cal_mask.sum()) < MIN_CAL or int(te_mask.sum()) < 30:
            continue
        cal_idx = np.where(cal_mask)[0]
        te_idx = np.where(te_mask)[0]
        iso = IsotonicRegression(out_of_bounds="clip").fit(
            p_pm_raw[cal_idx], pm["y"].values[cal_idx])
        p_cal_cal = np.clip(iso.predict(p_pm_raw[cal_idx]), 1-CAP, CAP)
        a, g_, *_ = ev.fit_alpha_gamma(
            p_cal_cal, p_mk_full[cal_idx], pm["y"].values[cal_idx],
            n_bootstrap=50)
        p_te_solo = np.clip(iso.predict(p_pm_raw[te_idx]), 1-CAP, CAP)
        cum_solo[te_idx] = p_te_solo
        cum_blend[te_idx] = np.clip(
            expit(a*logit(p_te_solo) + g_*logit(p_mk_full[te_idx])),
            1e-3, 1-1e-3)
    return cum_solo, cum_blend


def run_model(label, predict_fn, X_tr, y_tr, X_pm, pm, p_mk_full):
    print(f"\n{'='*100}\n{label}\n{'='*100}")
    p_pm_raw = predict_fn(X_tr, y_tr, X_pm)
    p_solo, p_blend = walk_forward_blend(p_pm_raw, pm, p_mk_full)
    keep = ~np.isnan(p_blend)
    p_solo, p_blend = p_solo[keep], p_blend[keep]
    p_mk = p_mk_full[keep]; y = pm["y"].values[keep]

    # Aggregate
    a, g_ = fit_a_g(p_solo, p_mk, y)
    p_bl_check = np.clip(expit(a*logit(p_solo) + g_*logit(p_mk)), 1e-3, 1-1e-3)
    _, _, drho2_full, _ = ev.compute_delta_rho2(p_mk, p_bl_check, y)
    ll_mk = log_loss(y, np.clip(p_mk, 1e-3, 1-1e-3))
    ll_bl = log_loss(y, p_blend)
    ll_solo = log_loss(y, p_solo)
    print(f"AGGREGATE n={len(y)}  α={a:+.3f}  γ={g_:+.3f}  Δρ²={drho2_full:+.4f}")
    print(f"  log-loss: market={ll_mk:.4f}  solo={ll_solo:.4f}  blend={ll_bl:.4f}")

    # Threshold sweep
    print(f"\n{'thresh':>7}  {'n_bets':>7}  {'hit%':>6}  {'pnl/$':>8}  "
          f"{'avg_edge':>9}  {'Sharpe':>9}  {'bankroll':>10}")
    print("-" * 75)
    for thr in THRESHOLDS:
        r = simulate(p_blend, p_mk, y, thr)
        if r is None:
            print(f"  {thr:>5.2f}  (no bets)")
            continue
        print(f"  {thr:>5.2f}  {r['n_bets']:>7d}  {r['hit_rate']*100:>5.1f}%  "
              f"{r['pnl_per_dollar']*100:>+7.2f}%  {r['avg_edge']:>+9.3f}  "
              f"{r['sharpe_ann']:>+8.2f}  ${r['final_bankroll']:>8.2f}")


def main() -> int:
    print("preparing data ...", file=sys.stderr)
    g = ev._prep_dataframe()
    train = g[g.season.isin(range(2019, 2025))].dropna(
        subset=["prev_pythag_winpct", "opp_prev_pythag_winpct"]).copy()
    pm = g[(g.season.isin([2025, 2026])) & g.pm_p.notna()].copy()
    pm = pm.sort_values(["game_date", "gamePk"]).reset_index(drop=True)
    pm["ym"] = pm.game_date.dt.to_period("M").astype(str)
    pm["y"] = pm["y"].astype(int)

    feats = ev.get_features()
    X_tr = train[feats].fillna(0).values
    y_tr = train["y"].values
    X_pm = pm[feats].fillna(0).values
    p_mk_full = np.clip(pm["pm_p"].values, 1e-3, 1-1e-3)

    print(f"  train {len(train)}, PM {len(pm)}, features {len(feats)}",
          file=sys.stderr)

    # Run all 3 model classes
    run_model("TABPFN (3-seed ensemble, 1500-row subsample)",
              predict_tabpfn, X_tr, y_tr, X_pm, pm, p_mk_full)
    run_model("CATBOOST (50 iter, depth 3)",
              predict_catboost, X_tr, y_tr, X_pm, pm, p_mk_full)
    run_model("RANDOM FOREST (200 trees, depth 8, min_leaf 20)",
              predict_rf, X_tr, y_tr, X_pm, pm, p_mk_full)
    return 0


if __name__ == "__main__":
    sys.exit(main())
