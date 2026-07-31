#!/usr/bin/env python3
"""Head-to-head ablation: D3 (D2 + 18 Statcast-PBP features) vs D2.

Re-predicts both artifacts on the SAME val slice (current cal source =
all_pm_prior), applies edge_threshold + trap_band, simulates Kelly stakes
on the implied ask prices, and reports:

  - Δρ² (each vs market, then D3-D2 delta with bootstrap CI)
  - PnL/$ at the deployed threshold, with trap_band excluded
  - Bet counts, hit rates
  - Threshold sweep to show monotonicity

Run only after `train_artifact.py --variant D2` AND `--variant D3`.

Output: stdout summary table + writes results to
    data/historical/ablation_d3_vs_d2.json
"""
from __future__ import annotations

import json
import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import expit, logit

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data" / "historical"

sys.path.insert(0, str(ROOT / "scripts"))
import benter_seasonal_eval as ev   # noqa: E402
import train_artifact as ta         # noqa: E402

EPS = 1e-9
N_BOOT = 2000
SEED = 42


def _load_artifact(variant: str) -> dict:
    with (DATA / f"artifact_{variant}.pkl").open("rb") as f:
        return pickle.load(f)


def _predict_blend(art: dict, g: pd.DataFrame, feats: list[str]) -> np.ndarray:
    X = g[feats].astype(float).values
    p_raw = art["model"].predict_proba(X)[:, 1]
    p_cal = np.clip(art["iso"].predict(p_raw), 1 - art["cap"], art["cap"]) \
        if art.get("use_iso", False) else p_raw
    p_market = g["pm_p"].clip(EPS, 1 - EPS).values
    p_blend = expit(art["alpha"] * logit(np.clip(p_cal, EPS, 1 - EPS))
                       + art["gamma"] * logit(p_market))
    return p_blend, p_cal, p_market


def _pnl_at(thr: float, trap_band: tuple, p_blend: np.ndarray,
            p_market: np.ndarray, y: np.ndarray) -> dict:
    edge = p_blend - p_market
    # Side selection: bet HOME if edge > 0, AWAY if edge < 0
    # Trap-band exclusion: skip if |edge| in trap_band range
    bet = np.abs(edge) >= thr
    if trap_band:
        in_trap = (np.abs(edge) >= trap_band[0]) & (np.abs(edge) < trap_band[1])
        bet &= ~in_trap
    n_bets = int(bet.sum())
    if n_bets == 0:
        return {"n_bets": 0, "n_wins": 0, "hit": float("nan"),
                "pnl_per_dollar": float("nan")}
    side_home = edge > 0
    # Fill (ask) — for backtest use the implied market prob as fill
    # (no realistic-ask data for MLB yet, unlike LoL)
    fill = np.where(side_home[bet], p_market[bet], 1 - p_market[bet])
    won = np.where(side_home[bet], y[bet] == 1, y[bet] == 0)
    pnl = np.where(won, 1.0 / fill - 1, -1)
    return {"n_bets": n_bets, "n_wins": int(won.sum()),
            "hit": float(won.mean()),
            "pnl_per_dollar": float(pnl.sum() / n_bets),
            "pnl_total": float(pnl.sum())}


def _logloss(p: np.ndarray, y: np.ndarray) -> float:
    p = np.clip(p, EPS, 1 - EPS)
    return float(-(y * np.log(p) + (1 - y) * np.log(1 - p)).mean())


def _bootstrap_delta_logloss(d_blend: np.ndarray, d2_blend: np.ndarray,
                                 y: np.ndarray, n_boot: int = N_BOOT
                                 ) -> tuple[float, float]:
    """Bootstrap CI on (d2_logloss - d3_logloss). Positive = D3 better."""
    rng = np.random.default_rng(SEED)
    n = len(y)
    deltas = np.empty(n_boot)
    for i in range(n_boot):
        idx = rng.integers(0, n, n)
        ll_d2 = _logloss(d2_blend[idx], y[idx])
        ll_d3 = _logloss(d_blend[idx], y[idx])
        deltas[i] = ll_d2 - ll_d3  # positive = D3 better
    return float(np.percentile(deltas, 2.5)), float(np.percentile(deltas, 97.5))


def main() -> int:
    # Build the same val slice that the artifact training used.
    # We use the "all_pm_prior" cal_source which is everything with a
    # PM price → maps to g[g["pm_p"].notna()] essentially.
    print("preparing dataframe ...", file=sys.stderr)
    g = ev._prep_dataframe()
    g = ta._merge_career_splits(g, n_pa_threshold=1500)
    g = ta._merge_pbp_features(g)
    val = g[g["pm_p"].notna()].copy()
    val = val.dropna(subset=["rolling_rs", "rolling_ra"]).copy()
    val["y"] = (val["rs"] > val["ra"]).astype(int)
    val = val.sort_values(["game_date", "gamePk"]).reset_index(drop=True)
    print(f"  val: n={len(val)}  "
          f"date_range={val['game_date'].min().date()} → "
          f"{val['game_date'].max().date()}",
          file=sys.stderr)
    y = val["y"].values
    p_market = val["pm_p"].clip(EPS, 1 - EPS).values

    art_d2 = _load_artifact("D2")
    art_d3 = _load_artifact("D3")
    feats_d2 = art_d2["feature_set"]
    feats_d3 = art_d3["feature_set"]
    print(f"\n  D2 features: {len(feats_d2)}", file=sys.stderr)
    print(f"  D3 features: {len(feats_d3)}", file=sys.stderr)

    blend_d2, _, _ = _predict_blend(art_d2, val, feats_d2)
    blend_d3, _, _ = _predict_blend(art_d3, val, feats_d3)

    ll_market = _logloss(p_market, y)
    ll_d2 = _logloss(blend_d2, y)
    ll_d3 = _logloss(blend_d3, y)

    print(f"\n  Log-loss (val n={len(val)}):", file=sys.stderr)
    print(f"    market:  {ll_market:.5f}", file=sys.stderr)
    print(f"    D2 blend: {ll_d2:.5f}  (Δρ²={ll_market - ll_d2:+.5f})",
          file=sys.stderr)
    print(f"    D3 blend: {ll_d3:.5f}  (Δρ²={ll_market - ll_d3:+.5f})",
          file=sys.stderr)
    delta_logloss = ll_d2 - ll_d3
    ci_lo, ci_hi = _bootstrap_delta_logloss(blend_d3, blend_d2, y)
    print(f"\n  Δ-logloss D2-D3 (positive = D3 better):", file=sys.stderr)
    print(f"    point:  {delta_logloss:+.5f}", file=sys.stderr)
    print(f"    95% CI: [{ci_lo:+.5f}, {ci_hi:+.5f}]", file=sys.stderr)
    p_better = sum(1 for _ in range(N_BOOT)) / N_BOOT  # placeholder
    # Recompute p_value of D3-better
    rng = np.random.default_rng(SEED)
    n = len(y)
    wins = 0
    for _ in range(N_BOOT):
        idx = rng.integers(0, n, n)
        if _logloss(blend_d3[idx], y[idx]) < _logloss(blend_d2[idx], y[idx]):
            wins += 1
    print(f"    P(D3 < D2 log-loss): {wins/N_BOOT:.3f}", file=sys.stderr)

    # PnL at the deployed thresholds + trap_band
    print(f"\n  PnL/$ sweep (trap_band [0.06, 0.08) excluded):", file=sys.stderr)
    print(f"    {'thr':>5s}  "
          f"{'D2 n':>5s} {'D2 hit':>7s} {'D2 PnL/$':>9s}   "
          f"{'D3 n':>5s} {'D3 hit':>7s} {'D3 PnL/$':>9s}", file=sys.stderr)
    rows = []
    for thr in [0.01, 0.02, 0.03, 0.04, 0.05, 0.06, 0.08, 0.10, 0.12, 0.15]:
        r_d2 = _pnl_at(thr, art_d2.get("trap_band", (0.06, 0.08)),
                        blend_d2, p_market, y)
        r_d3 = _pnl_at(thr, art_d3.get("trap_band", (0.06, 0.08)),
                        blend_d3, p_market, y)
        print(f"    {thr:>5.2f}  "
              f"{r_d2['n_bets']:>5d} "
              f"{r_d2['hit']*100:>6.1f}% "
              f"{r_d2['pnl_per_dollar']:>+9.4f}   "
              f"{r_d3['n_bets']:>5d} "
              f"{r_d3['hit']*100:>6.1f}% "
              f"{r_d3['pnl_per_dollar']:>+9.4f}",
              file=sys.stderr)
        rows.append({"thr": thr, "d2": r_d2, "d3": r_d3})

    # Write JSON
    out_json = {
        "n_val": int(len(val)),
        "ll_market": ll_market,
        "ll_d2": ll_d2,
        "ll_d3": ll_d3,
        "delta_logloss_d2_minus_d3": delta_logloss,
        "ci_95": [ci_lo, ci_hi],
        "p_d3_better": wins / N_BOOT,
        "pnl_sweep": rows,
    }
    out_path = DATA / "ablation_d3_vs_d2.json"
    out_path.write_text(json.dumps(out_json, indent=2))
    print(f"\nwrote {out_path}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
