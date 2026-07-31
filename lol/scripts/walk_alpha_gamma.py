#!/usr/bin/env python3
"""Day-by-day cumulative α/γ stabilization walk.

Generates LightGBM cross-fit p_solo (same as cross_fit.py), then for
each day from the first PM-joined event onwards:

  1. Take all events with date ≤ current_day.
  2. Fit α/γ on this cumulative set.
  3. Record (n, α, γ, log-loss) plus bootstrap CI on α every K days.

Output:
  - data/historical/alpha_gamma_walk.parquet — full trajectory
  - Console: ASCII trajectory plot showing convergence

Purpose: identify the minimum sample size where α/γ stops wandering —
i.e. when do we have enough cal data to lock the fit.

Run:
    python3 lol/scripts/walk_alpha_gamma.py
    python3 lol/scripts/walk_alpha_gamma.py --boot-every 10
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data" / "historical"
sys.path.insert(0, str(Path(__file__).resolve().parent))
from benter_seasonal_eval import load_pm, join_pm_to_series, logloss, rho2

TRAIN_END_DATE = "2025-09-01"


def logit(p):
    p = np.clip(p, 1e-9, 1 - 1e-9)
    return np.log(p / (1 - p))


def expit(x): return 1.0 / (1.0 + np.exp(-x))


def blend(p_s, p_m, a, g):
    return expit(a * logit(p_s) + g * logit(p_m))


def fit_ag(p_s, p_m, y):
    def loss(t):
        return logloss(blend(p_s, p_m, t[0], t[1]), y)
    res = minimize(loss, x0=[0.5, 0.5], method="Nelder-Mead",
                    options={"xatol": 1e-5, "fatol": 1e-7, "maxiter": 5000})
    return float(res.x[0]), float(res.x[1])


def bootstrap_alpha_ci(p_s, p_m, y, n_boot=500):
    if len(y) < 10:
        return float("nan"), float("nan")
    rng = np.random.default_rng(42)
    out = []
    for _ in range(n_boot):
        idx = rng.integers(0, len(y), len(y))
        try:
            a, _ = fit_ag(p_s[idx], p_m[idx], y[idx])
            out.append(a)
        except Exception:
            pass
    if not out:
        return float("nan"), float("nan")
    return float(np.quantile(out, 0.025)), float(np.quantile(out, 0.975))


def generate_cross_fit_solo(fm: pd.DataFrame, cols: list[str],
                              joined_mask: np.ndarray,
                              fold_ids: np.ndarray) -> np.ndarray:
    """Cross-fit LightGBM p_solo (one prediction per PM-joined event,
    from a model trained without that event's fold)."""
    import lightgbm as lgb
    X = fm[cols].fillna(0.0).astype(float).values
    y = fm["won_by_team_a"].astype(int).values
    s1_mask = (fm["date"] < TRAIN_END_DATE).values
    p_solo = np.full(len(fm), np.nan)
    months = sorted(np.unique(fold_ids[joined_mask]))
    for m in months:
        train_mask = s1_mask | (joined_mask & (fold_ids != m) & ~s1_mask)
        test_mask = joined_mask & (fold_ids == m)
        if test_mask.sum() == 0:
            continue
        clf = lgb.LGBMClassifier(
            n_estimators=500, max_depth=6, learning_rate=0.05,
            num_leaves=31, min_child_samples=30, reg_lambda=1.0,
            random_state=42, verbose=-1,
        )
        clf.fit(X[train_mask], y[train_mask])
        p_solo[test_mask] = clf.predict_proba(X[test_mask])[:, 1]
    return p_solo


def ascii_plot(xs, ys, ylabel, lo_ys=None, hi_ys=None, height=15, width=100):
    """Tiny ASCII trajectory plot."""
    xs = np.asarray(xs); ys = np.asarray(ys)
    if lo_ys is not None and hi_ys is not None:
        all_ys = np.concatenate([ys, lo_ys, hi_ys])
        all_ys = all_ys[np.isfinite(all_ys)]
    else:
        all_ys = ys[np.isfinite(ys)]
    if len(all_ys) == 0:
        return
    ymin, ymax = float(np.min(all_ys)), float(np.max(all_ys))
    if ymin == ymax:
        ymin -= 1; ymax += 1
    canvas = [[" "] * width for _ in range(height)]
    def yrow(v):
        r = int(round((ymax - v) / (ymax - ymin) * (height - 1)))
        return max(0, min(height - 1, r))
    def xcol(x):
        if xs[-1] == xs[0]:
            return 0
        c = int(round((x - xs[0]) / (xs[-1] - xs[0]) * (width - 1)))
        return max(0, min(width - 1, c))
    # Plot baseline at y=0 if in range
    if ymin <= 0 <= ymax:
        r0 = yrow(0)
        for c in range(width):
            canvas[r0][c] = "·"
    # CI band
    if lo_ys is not None and hi_ys is not None:
        for x, lo, hi in zip(xs, lo_ys, hi_ys):
            if not (np.isfinite(lo) and np.isfinite(hi)): continue
            c = xcol(x)
            r_lo = yrow(hi); r_hi = yrow(lo)
            for r in range(min(r_lo, r_hi), max(r_lo, r_hi) + 1):
                if canvas[r][c] == " ": canvas[r][c] = "│"
                elif canvas[r][c] == "·": canvas[r][c] = "│"
    # Point trace
    for x, y in zip(xs, ys):
        if not np.isfinite(y): continue
        canvas[yrow(y)][xcol(x)] = "●"
    # Render
    print(f"  {ylabel} trajectory  [{ymin:+.3f}, {ymax:+.3f}]")
    for row in canvas:
        print("  " + "".join(row))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--boot-every", type=int, default=20,
                    help="Bootstrap CI every N steps (default 20)")
    args = ap.parse_args()

    print("=== walk_alpha_gamma ===")
    fm = pd.read_parquet(DATA / "feature_matrix.parquet")
    fm["date"] = pd.to_datetime(fm["date"])
    cols = json.loads((DATA / "feature_cols.json").read_text())
    series_elo = pd.read_parquet(DATA / "series_elo.parquet")
    pm = load_pm()
    joined = join_pm_to_series(pm, series_elo).drop_duplicates(subset=["series_id"])
    fm = fm.merge(joined[["series_id", "p_a_pm"]], on="series_id", how="left")

    joined_mask = fm["p_a_pm"].notna().values
    fold_ids = pd.to_datetime(fm["date"]).dt.strftime("%Y-%m").values
    print(f"PM-joined events: {joined_mask.sum()}")
    print("Generating cross-fit LightGBM p_solo...")
    p_solo = generate_cross_fit_solo(fm, cols, joined_mask, fold_ids)
    mask = joined_mask & ~np.isnan(p_solo)
    print(f"cross-fit complete: {mask.sum()} events")

    # Build panel, sort by date
    panel = pd.DataFrame({
        "date": fm.loc[mask, "date"].values,
        "league": fm.loc[mask, "league"].values,
        "p_solo": p_solo[mask],
        "p_mkt": fm.loc[mask, "p_a_pm"].values,
        "y": fm.loc[mask, "won_by_team_a"].astype(int).values,
    }).sort_values("date").reset_index(drop=True)

    # Walk day-by-day: take all events with date <= each unique date
    unique_dates = panel["date"].dt.normalize().unique()
    unique_dates = sorted(unique_dates)
    print(f"days with at least one PM event: {len(unique_dates)}")

    trajectory = []
    n_steps = len(unique_dates)
    for i, day in enumerate(unique_dates):
        sub = panel[panel["date"] <= day]
        n = len(sub)
        if n < 5:
            trajectory.append({"day": pd.Timestamp(day), "n": n,
                                 "alpha": np.nan, "gamma": np.nan,
                                 "alpha_lo": np.nan, "alpha_hi": np.nan,
                                 "ll_blend": np.nan, "ll_mkt": np.nan,
                                 "r2_blend": np.nan, "r2_mkt": np.nan,
                                 "delta_r2": np.nan})
            continue
        p_s = sub["p_solo"].values
        p_m = sub["p_mkt"].values
        y = sub["y"].values
        try:
            a, g = fit_ag(p_s, p_m, y)
        except Exception:
            a, g = np.nan, np.nan
        a_lo, a_hi = (np.nan, np.nan)
        do_boot = (i % args.boot_every == 0) or (i == n_steps - 1)
        if do_boot and not math.isnan(a):
            a_lo, a_hi = bootstrap_alpha_ci(p_s, p_m, y, n_boot=300)
        p_b = blend(p_s, p_m, a, g)
        ll_blend = logloss(p_b, y)
        ll_mkt = logloss(p_m, y)
        r2_blend = rho2(p_b, y)
        r2_mkt = rho2(p_m, y)
        trajectory.append({
            "day": pd.Timestamp(day), "n": n, "alpha": a, "gamma": g,
            "alpha_lo": a_lo, "alpha_hi": a_hi,
            "ll_blend": ll_blend, "ll_mkt": ll_mkt,
            "r2_blend": r2_blend, "r2_mkt": r2_mkt,
            "delta_r2": r2_blend - r2_mkt,
        })

    tj = pd.DataFrame(trajectory)
    tj.to_parquet(DATA / "alpha_gamma_walk.parquet", index=False)
    print(f"wrote alpha_gamma_walk.parquet ({len(tj)} days)")

    # Print summary table (every Nth row + last)
    print(f"\n  {'date':<12s} {'n':>4s}  {'α':>8s}  {'γ':>8s}  "
           f"{'α 95% CI':>20s} {'gate':>5s}  {'Δρ²':>8s}")
    print(f"  {'-'*12:<12s} {'-'*4:>4s}  {'-'*8:>8s}  {'-'*8:>8s}  "
           f"{'-'*20:>20s} {'-'*5:>5s}  {'-'*8:>8s}")
    last_n = 0
    rows_to_show = set()
    # Show every row where bootstrap CI was computed + final
    for i, r in tj.iterrows():
        if not math.isnan(r.get("alpha_lo", float("nan"))):
            rows_to_show.add(i)
    rows_to_show.add(len(tj) - 1)
    for i in sorted(rows_to_show):
        r = tj.iloc[i]
        gate = "—"
        if not math.isnan(r["alpha_lo"]):
            gate = "PASS" if (r["alpha_lo"] > 0 or r["alpha_hi"] < 0) else "FAIL"
            ci = f"[{r['alpha_lo']:+.3f},{r['alpha_hi']:+.3f}]"
        else:
            ci = ""
        a_str = f"{r['alpha']:+.4f}" if not math.isnan(r["alpha"]) else "—"
        g_str = f"{r['gamma']:+.4f}" if not math.isnan(r["gamma"]) else "—"
        d_str = f"{r['delta_r2']:+.4f}" if not math.isnan(r["delta_r2"]) else "—"
        print(f"  {r['day'].date()} {r['n']:>4d}  {a_str:>8s}  {g_str:>8s}  "
              f"{ci:>20s} {gate:>5s}  {d_str:>8s}")

    # Convergence diagnostics
    print(f"\nStabilization analysis:")
    # Rolling std of α and γ over last 30 days
    tj = tj.copy()
    tj["a_rolling_std"] = tj["alpha"].rolling(30, min_periods=10).std()
    tj["g_rolling_std"] = tj["gamma"].rolling(30, min_periods=10).std()
    print(f"  α rolling-30 std over time:")
    for n_thresh in [10, 30, 50, 100, 200, 300]:
        row = tj[tj["n"] >= n_thresh].head(1)
        if len(row) > 0:
            r = row.iloc[0]
            print(f"    at n={n_thresh:>3d}: α_rolling_std={r['a_rolling_std']:.3f}  "
                  f"γ_rolling_std={r['g_rolling_std']:.3f}  α={r['alpha']:+.3f}  γ={r['gamma']:+.3f}")

    # Stabilization threshold: where α rolling-30 std drops below 0.1
    stable_idx = tj[(tj["a_rolling_std"] < 0.1) & (tj["n"] >= 30)].head(1)
    if len(stable_idx) > 0:
        s = stable_idx.iloc[0]
        print(f"  α stabilizes (rolling std < 0.10) at n={int(s['n'])} ({s['day'].date()})")
    else:
        print(f"  α never stabilizes (rolling std < 0.10) in this window")

    # ASCII plots
    xs = tj["n"].values
    ascii_plot(xs, tj["alpha"].values, "α",
                lo_ys=tj["alpha_lo"].values, hi_ys=tj["alpha_hi"].values)
    ascii_plot(xs, tj["gamma"].values, "γ")
    ascii_plot(xs, tj["delta_r2"].values, "Δρ²(blend-mkt)")

    return 0


if __name__ == "__main__":
    sys.exit(main())
