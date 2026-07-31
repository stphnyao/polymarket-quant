#!/usr/bin/env python3
"""Fit α/γ Benter blend, eval on held-out test slice.

  p_blend = expit( α · logit(p_elo) + γ · logit(p_market) )

Fits α, γ by minimizing log-loss on the calibration slice
(2025-09 → 2025-12). Reports:
  - α with 95% bootstrap CI (gate: must exclude zero)
  - γ value (leak detector: γ < 0 means market is anti-informative,
    which usually indicates feature leakage)
  - Δρ²(blend - market) on test slice with 95% bootstrap CI
  - Per-league breakdown

Run:
    python3 lol/scripts/benter_fit_blend.py
    python3 lol/scripts/benter_fit_blend.py --bo-aware
"""

from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data" / "historical"
sys.path.insert(0, str(Path(__file__).resolve().parent))
from benter_seasonal_eval import (
    load_pm, join_pm_to_series,
    series_prob_from_game_prob, logloss, rho2,
    CAL_START, CAL_END, TEST_START, ELO_SCALE,
)


def logit(p: np.ndarray) -> np.ndarray:
    p = np.clip(p, 1e-9, 1 - 1e-9)
    return np.log(p / (1 - p))


def expit(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-x))


def blend(p_elo: np.ndarray, p_mkt: np.ndarray,
          alpha: float, gamma: float) -> np.ndarray:
    return expit(alpha * logit(p_elo) + gamma * logit(p_mkt))


def fit_alpha_gamma(p_elo: np.ndarray, p_mkt: np.ndarray,
                     y: np.ndarray) -> tuple[float, float, float]:
    """Minimize log-loss on the (α, γ) grid."""
    def loss(theta):
        a, g = theta
        return logloss(blend(p_elo, p_mkt, a, g), y)
    # Init at α=0.5, γ=0.5 (Benter-typical) with broad bounds.
    res = minimize(loss, x0=[0.5, 0.5], method="Nelder-Mead",
                    options={"xatol": 1e-5, "fatol": 1e-7,
                             "maxiter": 10000})
    a, g = float(res.x[0]), float(res.x[1])
    return a, g, float(res.fun)


def bootstrap_alpha_gamma_ci(p_elo: np.ndarray, p_mkt: np.ndarray,
                               y: np.ndarray, n_boot: int = 1000,
                               alpha_q: float = 0.05) -> dict:
    """Bootstrap CI for α, γ, and the test-slice Δρ²."""
    rng = np.random.default_rng(42)
    n = len(y)
    alphas, gammas = [], []
    for _ in range(n_boot):
        idx = rng.integers(0, n, n)
        try:
            a, g, _ = fit_alpha_gamma(p_elo[idx], p_mkt[idx], y[idx])
            alphas.append(a)
            gammas.append(g)
        except Exception:
            continue
    alphas = np.asarray(alphas)
    gammas = np.asarray(gammas)
    return {
        "alpha_lo": float(np.quantile(alphas, alpha_q / 2)),
        "alpha_hi": float(np.quantile(alphas, 1 - alpha_q / 2)),
        "gamma_lo": float(np.quantile(gammas, alpha_q / 2)),
        "gamma_hi": float(np.quantile(gammas, 1 - alpha_q / 2)),
        "alpha_med": float(np.median(alphas)),
        "gamma_med": float(np.median(gammas)),
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--bo-aware", action="store_true",
                    help="Convert game-level Elo prob to series prob via BO formula")
    args = ap.parse_args()

    print(f"=== benter_fit_blend bo_aware={args.bo_aware} ===")

    series = pd.read_parquet(DATA / "series_elo.parquet")
    series["date"] = pd.to_datetime(series["date"])
    pm = load_pm()
    joined = join_pm_to_series(pm, series)

    df = series.merge(joined, on="series_id", how="inner")
    df = df.dropna(subset=["team_elo_diff", "p_a_pm", "won_by_team_a"])

    df["p_a_elo_game"] = 1.0 / (1.0 + 10 ** (-df["team_elo_diff"] / ELO_SCALE))
    if args.bo_aware:
        df["p_a_elo"] = df.apply(
            lambda r: series_prob_from_game_prob(
                r["p_a_elo_game"], int(r["bo_games"])), axis=1)
    else:
        df["p_a_elo"] = df["p_a_elo_game"]

    cal = df[(df["date"] >= CAL_START) & (df["date"] < CAL_END)].copy()
    test = df[df["date"] >= TEST_START].copy()
    print(f"cal n={len(cal)}  test n={len(test)}")

    if len(cal) < 20 or len(test) < 20:
        print("Insufficient rows in cal or test slice. Aborting.")
        return 1

    p_elo_c = cal["p_a_elo"].values
    p_mkt_c = cal["p_a_pm"].values
    y_c = cal["won_by_team_a"].astype(int).values

    a_hat, g_hat, ll_cal = fit_alpha_gamma(p_elo_c, p_mkt_c, y_c)
    print(f"\nFit on cal: α = {a_hat:+.4f}  γ = {g_hat:+.4f}  ll = {ll_cal:.4f}")

    boot = bootstrap_alpha_gamma_ci(p_elo_c, p_mkt_c, y_c, n_boot=1000)
    print(f"  α 95% CI: [{boot['alpha_lo']:+.4f}, {boot['alpha_hi']:+.4f}]  "
          f"median={boot['alpha_med']:+.4f}")
    print(f"  γ 95% CI: [{boot['gamma_lo']:+.4f}, {boot['gamma_hi']:+.4f}]  "
          f"median={boot['gamma_med']:+.4f}")

    # Gate
    alpha_excludes_zero = (boot["alpha_lo"] > 0) or (boot["alpha_hi"] < 0)
    gamma_leak_alarm = g_hat < -0.05
    print(f"  α gate: {'PASS' if alpha_excludes_zero else 'FAIL'} "
          f"(CI {'excludes' if alpha_excludes_zero else 'includes'} zero)")
    print(f"  γ leak: {'ALARM' if gamma_leak_alarm else 'OK'} "
          f"(γ {'<' if gamma_leak_alarm else '≥'} -0.05)")

    # Apply blend to test slice
    p_elo_t = test["p_a_elo"].values
    p_mkt_t = test["p_a_pm"].values
    y_t = test["won_by_team_a"].astype(int).values
    p_blend_t = blend(p_elo_t, p_mkt_t, a_hat, g_hat)

    r2_elo = rho2(p_elo_t, y_t)
    r2_mkt = rho2(p_mkt_t, y_t)
    r2_blend = rho2(p_blend_t, y_t)
    d_blend_mkt = r2_blend - r2_mkt
    d_elo_mkt = r2_elo - r2_mkt

    # Bootstrap CI on Δρ²(blend - market) on TEST
    rng = np.random.default_rng(7)
    deltas = []
    for _ in range(2000):
        idx = rng.integers(0, len(y_t), len(y_t))
        d = rho2(p_blend_t[idx], y_t[idx]) - rho2(p_mkt_t[idx], y_t[idx])
        if math.isfinite(d):
            deltas.append(d)
    deltas = np.asarray(deltas)
    d_lo, d_hi = (float(np.quantile(deltas, 0.025)),
                  float(np.quantile(deltas, 0.975)))

    print(f"\nOOS test (held-out 2026-01+):")
    print(f"  n              : {len(test)}")
    print(f"  ρ²(elo)        : {r2_elo:+.4f}")
    print(f"  ρ²(market)     : {r2_mkt:+.4f}")
    print(f"  ρ²(blend)      : {r2_blend:+.4f}")
    print(f"  Δρ²(elo-mkt)   : {d_elo_mkt:+.4f}")
    print(f"  Δρ²(blend-mkt) : {d_blend_mkt:+.4f}  "
          f"[95% CI: {d_lo:+.4f}, {d_hi:+.4f}]")

    # Hit rate
    hit_blend = float(np.mean((p_blend_t >= 0.5).astype(int) == y_t))
    hit_mkt = float(np.mean((p_mkt_t >= 0.5).astype(int) == y_t))
    print(f"  hit_rate(blend): {hit_blend:.3f}")
    print(f"  hit_rate(mkt)  : {hit_mkt:.3f}")

    # Per-league
    print(f"\n  per-league:")
    for lg, sub in test.groupby("league"):
        if len(sub) < 5:
            continue
        y_l = sub["won_by_team_a"].astype(int).values
        p_e = sub["p_a_elo"].values
        p_m = sub["p_a_pm"].values
        p_b = blend(p_e, p_m, a_hat, g_hat)
        d_l = rho2(p_b, y_l) - rho2(p_m, y_l)
        hit_b = float(np.mean((p_b >= 0.5).astype(int) == y_l))
        print(f"    {lg:8s} n={len(sub):>4d}  hit_blend={hit_b:.3f}  "
              f"Δρ²(blend-mkt)={d_l:+.4f}")

    return 0


if __name__ == "__main__":
    sys.exit(main())
