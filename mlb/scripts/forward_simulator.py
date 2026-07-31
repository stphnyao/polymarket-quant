#!/usr/bin/env python3
"""Forward simulator + edge-threshold sweep.

Replays walk-forward TabPFN+iso+α/γ blend predictions as actual bets
under realistic Polymarket fill assumptions, sweeping the edge threshold
(|p_blend - p_market|) used to gate bets.

Bet semantics (mirrors NBA predict_today.py):
  - Side: HOME if p_blend > p_market + threshold, AWAY if reverse.
  - Fill: market price + 1¢ taker cost (so we pay slightly worse than mid).
  - Stake: ¼-Kelly × 0.10 = 0.10 × full-Kelly fraction (MLB more conservative
    than NBA's 0.15 for thinner liquidity).
  - Bankroll: starts at $100; bets compound.

Outputs per threshold:
  - n_bets, hit_rate, total_pnl, pnl_per_dollar, avg_edge, avg_stake
  - Sharpe ×√162 (annualized for MLB 162-game season)
  - Δρ² subset on the BET rows only (validates that filtered slice has lift)

Run:
    python3 mlb/scripts/forward_simulator.py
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
from tabpfn import TabPFNClassifier

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data" / "historical"
sys.path.insert(0, str(ROOT / "scripts"))
import benter_seasonal_eval as ev  # noqa: E402

CAP = 0.90
SEEDS = (42, 7, 99)
SUBSAMPLE = 1500
MIN_CAL = 600
TAKER_COST = 0.01
KELLY_FRAC = 0.10  # MLB conservative (NBA uses 0.15)


def kelly(p, q):
    """Standard Kelly: f = (p − q) / (1 − q) where q = fill price.
    Returns clipped to [0, 1]."""
    if q >= 0.99 or q <= 0.01:
        return 0.0
    f = (p - q) / (1 - q)
    return max(0.0, min(1.0, f))


def simulate(p_blend, p_mk, y, threshold, kelly_frac=KELLY_FRAC):
    """Return list of bet dicts under given threshold."""
    bets = []
    bankroll = 100.0
    for i in range(len(y)):
        bl_h = float(p_blend[i])
        mm_h = float(p_mk[i])
        edge_h = bl_h - mm_h
        edge_a = -edge_h
        if edge_h >= threshold:
            side, edge = "home", edge_h
            fill = mm_h + TAKER_COST
            won = int(y[i])
            bl_for_kelly = bl_h
        elif edge_a >= threshold:
            side, edge = "away", edge_a
            fill = (1 - mm_h) + TAKER_COST
            won = 1 - int(y[i])
            bl_for_kelly = 1 - bl_h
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
        bets.append({
            "side": side, "edge": edge, "fill": fill, "won": won,
            "stake": stake, "pnl": pnl, "bankroll": bankroll,
        })
    total_pnl = sum(b["pnl"] for b in bets)
    total_stake = sum(b["stake"] for b in bets)
    hit_rate = sum(b["won"] for b in bets) / len(bets) if bets else 0
    pnl_per_dollar = total_pnl / total_stake if total_stake else 0
    if len(bets) >= 2:
        rets = np.array([b["pnl"] / b["stake"] for b in bets])
        mu = rets.mean()
        sd = rets.std(ddof=1)
        # MLB season ≈ 162 games × ~30% bet rate = ~50 bets/year per ¼-Kelly
        # Annualize per-trade Sharpe by ×√(annual_n_bets)
        annual_n_bets = len(bets) * 162 / 184  # 184 days in test window approx
        sharpe = (mu / sd) * math.sqrt(annual_n_bets) if sd > 0 else 0
    else:
        sharpe = 0
    # Frequency-focused metrics (Benter Tables 6/7 style):
    #   actual_freq = hit_rate (rate at which bet side actually wins)
    #   break_even_freq = average fill (we pay this to bet; need actual ≥ this)
    #   edge_vs_be = actual_freq - break_even_freq
    #   z_be = how many SE above break-even (significance vs noise)
    avg_fill = np.mean([b["fill"] for b in bets]) if bets else 0.5
    edge_vs_be = hit_rate - avg_fill
    if bets and 0 < avg_fill < 1:
        se_be = math.sqrt(avg_fill * (1 - avg_fill) / len(bets))
        z_be = edge_vs_be / se_be if se_be > 0 else 0
    else:
        z_be = 0
    avg_p_bl = (np.mean([b["fill"] - 0.01 + b["edge"] for b in bets])
                if bets else 0)
    return {
        "threshold": threshold,
        "n_bets": len(bets),
        "hit_rate": hit_rate,
        "total_pnl": total_pnl,
        "total_stake": total_stake,
        "pnl_per_dollar": pnl_per_dollar,
        "avg_edge": np.mean([b["edge"] for b in bets]) if bets else 0,
        "avg_stake": np.mean([b["stake"] for b in bets]) if bets else 0,
        "sharpe_ann": sharpe,
        "final_bankroll": bankroll,
        # Benter-style frequency metrics
        "avg_p_bl": avg_p_bl,         # mean model prediction for bet side
        "break_even": avg_fill,        # mean fill = break-even win rate
        "edge_vs_be": edge_vs_be,      # actual hit rate − break_even
        "z_be": z_be,                   # statistical significance
    }


def fit_a_g(p_solo, p_mk, y):
    x_s = logit(np.clip(p_solo, 1e-6, 1 - 1e-6))
    x_m = logit(np.clip(p_mk, 1e-6, 1 - 1e-6))
    def nll(params):
        a, g = params
        z = a * x_s + g * x_m
        p = np.clip(expit(z), 1e-9, 1 - 1e-9)
        return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))
    res = minimize(nll, [1.0, 1.0], method="Nelder-Mead")
    return float(res.x[0]), float(res.x[1])


def main() -> int:
    print("preparing walk-forward predictions ...", file=sys.stderr)
    g = ev._prep_dataframe()
    train = g[g.season.isin(range(2019, 2025))].dropna(
        subset=["prev_pythag_winpct", "opp_prev_pythag_winpct"]).copy()
    pm = g[(g.season.isin([2025, 2026])) & g.pm_p.notna()].copy()
    pm = pm.sort_values(["game_date", "gamePk"]).reset_index(drop=True)

    feats = ev.get_features()
    X_tr_full = train[feats].fillna(0).values
    y_tr_full = train["y"].values

    # Locked 2026-05-09: CatBoost xs (matches benter_seasonal_eval default).
    # Was TabPFN-ensemble; switched after multi-model audit showed CatBoost
    # wins on actual betting (PnL/$ +1.4% vs TabPFN's +0.7% at thr 0.04).
    import catboost as cb
    cbm = cb.CatBoostClassifier(iterations=50, depth=3, learning_rate=0.05,
                                  loss_function="Logloss", verbose=0,
                                  random_seed=42)
    cbm.fit(X_tr_full, y_tr_full)
    p_pm_raw = cbm.predict_proba(pm[feats].fillna(0).values)[:, 1]
    pm["p_raw"] = p_pm_raw
    pm["ym"] = pm.game_date.dt.to_period("M").astype(str)
    pm["y"] = pm["y"].astype(int)
    p_mk_full = np.clip(pm["pm_p"].values, 1e-3, 1 - 1e-3)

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
            pm["p_raw"].values[cal_idx], pm["y"].values[cal_idx])
        p_cal_cal = np.clip(iso.predict(pm["p_raw"].values[cal_idx]),
                             1 - CAP, CAP)
        a, g_, *_ = ev.fit_alpha_gamma(
            p_cal_cal, p_mk_full[cal_idx], pm["y"].values[cal_idx],
            n_bootstrap=50)
        p_te_solo = np.clip(iso.predict(pm["p_raw"].values[te_idx]),
                             1 - CAP, CAP)
        cum_solo[te_idx] = p_te_solo
        cum_blend[te_idx] = np.clip(
            expit(a * logit(p_te_solo) + g_ * logit(p_mk_full[te_idx])),
            1e-3, 1 - 1e-3)

    keep = ~np.isnan(cum_blend)
    p_solo = cum_solo[keep]
    p_blend = cum_blend[keep]
    p_mk = p_mk_full[keep]
    y = pm["y"].values[keep]
    print(f"  test n: {len(y)}", file=sys.stderr)

    # ============================================================
    # Threshold sweep — TWO views (frequency-first, PnL-second)
    # ============================================================
    print(f"\n{'='*100}")
    print("FREQUENCY VIEW (Benter Tables 6/7 style — what fundamentally matters)")
    print(f"{'='*100}")
    print(f"{'thresh':>7}  {'n':>5}  {'model_p':>9}  {'actual':>8}  "
          f"{'breakeven':>10}  {'edge_vs_BE':>11}  {'Z':>6}")
    print("-" * 80)
    for thr in [0.02, 0.03, 0.04, 0.05, 0.06, 0.08, 0.10]:
        r = simulate(p_blend, p_mk, y, thr)
        if r["n_bets"] == 0:
            continue
        sig = " *" if abs(r["z_be"]) >= 1.96 else ("  ." if abs(r["z_be"]) >= 1.0 else "")
        print(f"{thr:>7.2f}  {r['n_bets']:>5d}  "
              f"{r['avg_p_bl']:>9.4f}  {r['hit_rate']:>8.4f}  "
              f"{r['break_even']:>10.4f}  {r['edge_vs_be']:>+10.4f}  "
              f"{r['z_be']:>+5.2f}{sig}")
    print()
    print("  Reading: model_p = avg of model's pred for the bet side")
    print("           actual = realized win rate of bet side")
    print("           breakeven = avg fill (we need actual ≥ this to be +EV)")
    print("           edge_vs_BE = actual - breakeven  (THE bottom-line edge)")
    print("           Z = significance vs zero edge (* if |Z| ≥ 1.96)")

    print(f"\n{'='*100}")
    print("PnL VIEW (Kelly-sized betting; depends on edge × magnitude)")
    print(f"{'='*100}")
    print(f"{'thresh':>7}  {'n_bets':>7}  {'hit%':>6}  {'pnl/$':>7}  "
          f"{'avg_edge':>9}  {'avg_stake':>10}  {'Sharpe×√n':>11}  "
          f"{'bankroll':>10}  {'sub_Δρ²':>9}")
    print("-" * 100)
    for thr in [0.02, 0.03, 0.04, 0.05, 0.06, 0.08, 0.10]:
        r = simulate(p_blend, p_mk, y, thr)
        if r["n_bets"] == 0:
            print(f"{thr:>7.2f}  (no bets)")
            continue
        # Sub-set Δρ² (just the games we'd bet on)
        edge_abs = np.abs(p_blend - p_mk)
        bet_mask = edge_abs >= thr
        if bet_mask.sum() >= 30:
            _, _, sub_drho2, _ = ev.compute_delta_rho2(
                p_mk[bet_mask], p_blend[bet_mask], y[bet_mask])
        else:
            sub_drho2 = float("nan")
        print(f"{thr:>7.2f}  {r['n_bets']:>7d}  "
              f"{r['hit_rate']*100:>5.1f}%  "
              f"{r['pnl_per_dollar']*100:>+6.2f}%  "
              f"{r['avg_edge']:>+9.3f}  "
              f"${r['avg_stake']:>8.2f}  "
              f"{r['sharpe_ann']:>+10.2f}  "
              f"${r['final_bankroll']:>8.2f}  "
              f"{sub_drho2:>+8.4f}")

    # Also report aggregate full-test stats (no threshold)
    print(f"\nAGGREGATE (no threshold): n={len(y)}")
    a, g_ = fit_a_g(p_solo, p_mk, y)
    p_bl_check = np.clip(expit(a*logit(p_solo) + g_*logit(p_mk)), 1e-3, 1-1e-3)
    _, _, drho2_full, _ = ev.compute_delta_rho2(p_mk, p_bl_check, y)
    print(f"  α={a:+.3f} γ={g_:+.3f} Δρ²={drho2_full:+.4f}")
    print(f"  test market log-loss = {log_loss(y, np.clip(p_mk,1e-3,1-1e-3)):.4f}")
    print(f"  test blend  log-loss = {log_loss(y, p_blend):.4f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
