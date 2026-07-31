#!/usr/bin/env python3
"""Stress-test the deployment-config simulator across:

  (1) CatBoost random seeds — model variance
  (2) Alternative walk-forward calibration partition (different MIN_CAL)
  (3) Bootstrap on the test set — sample variance
  (4) Holdout months — drop one month and re-run

Goal: verify that the +5.08% PnL/\$ at threshold 0.08 isn't sample luck.

Run:
    python3 mlb/scripts/stress_test_simulator.py
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit, logit
from sklearn.isotonic import IsotonicRegression
from sklearn.metrics import log_loss
import catboost as cb

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data" / "historical"
sys.path.insert(0, str(ROOT / "scripts"))
import benter_seasonal_eval as ev  # noqa: E402

CAP = 0.90
TAKER_COST = 0.01
KELLY_FRAC = 0.10


def kelly(p, q):
    if q >= 0.99 or q <= 0.01:
        return 0.0
    return max(0.0, min(1.0, (p - q) / (1 - q)))


def simulate(p_blend, p_mk, y, threshold):
    bets = []; bk = 100.0
    for i in range(len(y)):
        bl = float(p_blend[i]); mm = float(p_mk[i])
        eh = bl - mm; ea = -eh
        if eh >= threshold:
            edge = eh; fill = mm + TAKER_COST; won = int(y[i]); pk = bl
        elif ea >= threshold:
            edge = ea; fill = (1 - mm) + TAKER_COST; won = 1 - int(y[i]); pk = 1 - bl
        else:
            continue
        if fill >= 0.99 or fill <= 0.05:
            continue
        stake = bk * KELLY_FRAC * kelly(pk, fill)
        if stake < 0.50:
            continue
        pnl = (stake / fill - stake) if won else -stake
        bk += pnl
        bets.append({"won": won, "pnl": pnl, "stake": stake})
    if not bets:
        return None
    rets = np.array([b["pnl"] / b["stake"] for b in bets])
    sh = ((rets.mean() / rets.std(ddof=1)) * math.sqrt(162)
          if len(rets) >= 2 and rets.std(ddof=1) > 0 else 0)
    return {
        "n": len(bets),
        "hit": sum(b["won"] for b in bets) / len(bets),
        "pnl_per_$": sum(b["pnl"] for b in bets) /
                      sum(b["stake"] for b in bets),
        "sharpe": sh,
        "br": bk,
    }


def run_pipeline(catboost_seed=42, min_cal=600,
                  exclude_month=None, return_arrays=False):
    """Returns blend predictions on walk-forward test set."""
    g = ev._prep_dataframe()
    train = g[g.season.isin(range(2019, 2025))].dropna(
        subset=["prev_pythag_winpct", "opp_prev_pythag_winpct"]).copy()
    pm = g[(g.season.isin([2025, 2026])) & g.pm_p.notna()].copy()
    pm = pm.sort_values(["game_date", "gamePk"]).reset_index(drop=True)
    pm["ym"] = pm.game_date.dt.to_period("M").astype(str)
    pm["y"] = pm["y"].astype(int)

    feats = ev.get_features()
    m = cb.CatBoostClassifier(iterations=50, depth=3, learning_rate=0.05,
                                loss_function="Logloss", verbose=0,
                                random_seed=catboost_seed)
    m.fit(train[feats].fillna(0).values, train["y"].values)
    p_pm_raw = m.predict_proba(pm[feats].fillna(0).values)[:, 1]
    p_mk_full = np.clip(pm["pm_p"].values, 1e-3, 1 - 1e-3)

    months = sorted(pm.ym.unique())
    cum_blend = np.full(len(pm), np.nan)
    for i, mo in enumerate(months):
        if mo == exclude_month:
            continue
        cal_mask = pm.ym.isin(months[:i])
        if exclude_month:
            cal_mask = cal_mask & (pm.ym != exclude_month)
        te_mask = pm.ym == mo
        if int(cal_mask.sum()) < min_cal or int(te_mask.sum()) < 30:
            continue
        ci = np.where(cal_mask)[0]; ti = np.where(te_mask)[0]
        iso = IsotonicRegression(out_of_bounds="clip").fit(
            p_pm_raw[ci], pm["y"].values[ci])
        p_cc = np.clip(iso.predict(p_pm_raw[ci]), 1 - CAP, CAP)
        a, g_, *_ = ev.fit_alpha_gamma(
            p_cc, p_mk_full[ci], pm["y"].values[ci], n_bootstrap=50)
        p_ts = np.clip(iso.predict(p_pm_raw[ti]), 1 - CAP, CAP)
        cum_blend[ti] = np.clip(
            expit(a * logit(p_ts) + g_ * logit(p_mk_full[ti])),
            1e-3, 1 - 1e-3)

    keep = ~np.isnan(cum_blend)
    if return_arrays:
        return cum_blend[keep], p_mk_full[keep], pm["y"].values[keep], pm.ym.values[keep]
    return cum_blend[keep], p_mk_full[keep], pm["y"].values[keep]


def main() -> int:
    # =====================================================================
    # 1. CatBoost seed sweep
    # =====================================================================
    print(f"\n{'='*80}\n1. CATBOOST RANDOM-SEED SWEEP\n{'='*80}")
    print(f"  {'seed':<6} {'n':>4} {'hit%':>6} {'pnl/$':>8} {'Sharpe':>8} {'br':>7}")
    print("  " + "-" * 50)
    seeds = [42, 7, 99, 1, 137, 2024, 31415]
    seed_pnls = {0.04: [], 0.06: [], 0.08: [], 0.10: []}
    for s in seeds:
        p_b, p_m, y = run_pipeline(catboost_seed=s)
        for thr in [0.04, 0.06, 0.08, 0.10]:
            r = simulate(p_b, p_m, y, thr)
            if r is None:
                continue
            seed_pnls[thr].append(r["pnl_per_$"])
        # print 0.08 only for brevity
        r = simulate(p_b, p_m, y, 0.08)
        if r:
            print(f"  {s:<6} {r['n']:>4} {r['hit']*100:>5.1f}%  "
                  f"{r['pnl_per_$']*100:>+6.2f}%  {r['sharpe']:>+7.2f}  ${r['br']:>5.2f}")
    print()
    print(f"  Threshold 0.08 PnL/$ across {len(seeds)} seeds: "
          f"mean={np.mean(seed_pnls[0.08])*100:+.2f}%  "
          f"std={np.std(seed_pnls[0.08])*100:.2f}%  "
          f"range=[{np.min(seed_pnls[0.08])*100:+.2f}%, "
          f"{np.max(seed_pnls[0.08])*100:+.2f}%]")

    # Multi-threshold mean across seeds
    print(f"\n  Mean PnL/$ across seeds:")
    for thr in [0.04, 0.06, 0.08, 0.10]:
        vals = seed_pnls[thr]
        print(f"    thr {thr}: mean={np.mean(vals)*100:+.2f}%  "
              f"std={np.std(vals)*100:.2f}%  "
              f"min={np.min(vals)*100:+.2f}%  max={np.max(vals)*100:+.2f}%")

    # =====================================================================
    # 2. Alternative MIN_CAL
    # =====================================================================
    print(f"\n{'='*80}\n2. CALIBRATION-WINDOW SWEEP (vary MIN_CAL)\n{'='*80}")
    print(f"  {'min_cal':<10} {'n':>4} {'hit%':>6} {'pnl/$':>8} {'Sharpe':>8}")
    print("  " + "-" * 45)
    for mc in [400, 600, 800, 1000, 1200]:
        p_b, p_m, y = run_pipeline(catboost_seed=42, min_cal=mc)
        if len(y) < 100:
            print(f"  {mc:<10} (insufficient data)")
            continue
        r = simulate(p_b, p_m, y, 0.08)
        if r:
            print(f"  {mc:<10} {r['n']:>4} {r['hit']*100:>5.1f}%  "
                  f"{r['pnl_per_$']*100:>+6.2f}%  {r['sharpe']:>+7.2f}")

    # =====================================================================
    # 3. Bootstrap test set
    # =====================================================================
    print(f"\n{'='*80}\n3. BOOTSTRAP TEST-SET (1000 resamples) at threshold 0.08\n{'='*80}")
    p_b, p_m, y = run_pipeline(catboost_seed=42)
    rng = np.random.default_rng(42)
    boot_pnls = []
    for _ in range(1000):
        idx = rng.integers(0, len(y), len(y))
        r = simulate(p_b[idx], p_m[idx], y[idx], 0.08)
        if r is not None:
            boot_pnls.append(r["pnl_per_$"])
    print(f"  Point estimate (full test): "
          f"PnL/$ = {simulate(p_b, p_m, y, 0.08)['pnl_per_$']*100:+.2f}%")
    print(f"  Bootstrap mean: {np.mean(boot_pnls)*100:+.2f}%")
    print(f"  Bootstrap median: {np.median(boot_pnls)*100:+.2f}%")
    print(f"  Bootstrap 95% CI: [{np.percentile(boot_pnls, 2.5)*100:+.2f}%, "
          f"{np.percentile(boot_pnls, 97.5)*100:+.2f}%]")
    print(f"  P(PnL > 0): {(np.array(boot_pnls) > 0).mean():.3f}")

    # =====================================================================
    # 4. Holdout-month sweep
    # =====================================================================
    print(f"\n{'='*80}\n4. HOLDOUT-MONTH SWEEP (drop one month, re-run)\n{'='*80}")
    print(f"  {'dropped':<12} {'n':>4} {'hit%':>6} {'pnl/$':>8} {'Sharpe':>8}")
    print("  " + "-" * 50)
    p_b, p_m, y, m_arr = run_pipeline(catboost_seed=42, return_arrays=True)
    months = sorted(set(m_arr))
    for excl in months + [None]:
        if excl is not None:
            mask = m_arr != excl
        else:
            mask = np.ones(len(y), dtype=bool)
        if mask.sum() < 100:
            continue
        r = simulate(p_b[mask], p_m[mask], y[mask], 0.08)
        label = excl if excl else "(none, full)"
        if r:
            print(f"  {label:<12} {r['n']:>4} {r['hit']*100:>5.1f}%  "
                  f"{r['pnl_per_$']*100:>+6.2f}%  {r['sharpe']:>+7.2f}")

    return 0


if __name__ == "__main__":
    sys.exit(main())
