#!/usr/bin/env python3
"""Run 3 partition strategies × all 5 trained models. Side-by-side report.

Partitions:
  A. Shifted forward: cal = 2025-09 → 2026-02, test = 2026-03 → present.
  B. Regular-season-only: cal = 2026-01 → 2026-03, test = 2026-04 → present.
  C. Walk-forward panel: per-month fit α/γ on all prior joined months,
     predict the next month. Aggregate predictions on stacked OOS panel.

Run:
    python3 lol/scripts/compare_partitions.py
"""

from __future__ import annotations

import json
import math
import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data" / "historical"
sys.path.insert(0, str(Path(__file__).resolve().parent))
from benter_seasonal_eval import load_pm, join_pm_to_series, logloss, rho2
from compare_models import predict_proba


def logit(p):
    p = np.clip(p, 1e-9, 1 - 1e-9)
    return np.log(p / (1 - p))


def expit(x): return 1.0 / (1.0 + np.exp(-x))


def blend(p_solo, p_mkt, a, g):
    return expit(a * logit(p_solo) + g * logit(p_mkt))


def fit_ag(p_solo, p_mkt, y):
    def loss(t):
        return logloss(blend(p_solo, p_mkt, t[0], t[1]), y)
    res = minimize(loss, x0=[0.5, 0.5], method="Nelder-Mead",
                    options={"xatol": 1e-5, "fatol": 1e-7, "maxiter": 5000})
    return float(res.x[0]), float(res.x[1])


def bootstrap_alpha(p_solo, p_mkt, y, n_boot=500):
    rng = np.random.default_rng(42)
    n = len(y)
    out = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, n)
        try:
            a, _ = fit_ag(p_solo[idx], p_mkt[idx], y[idx])
            out.append(a)
        except Exception:
            pass
    out = np.asarray(out)
    if len(out) == 0:
        return float("nan"), float("nan")
    return float(np.quantile(out, 0.025)), float(np.quantile(out, 0.975))


def bootstrap_delta(p_a, p_mkt, y, n_boot=2000):
    rng = np.random.default_rng(7)
    n = len(y)
    deltas = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, n)
        d = rho2(p_a[idx], y[idx]) - rho2(p_mkt[idx], y[idx])
        if math.isfinite(d):
            deltas.append(d)
    return (float(np.quantile(deltas, 0.025)),
            float(np.quantile(deltas, 0.975)))


def run_partition_AB(fm: pd.DataFrame, X: np.ndarray, cal_start: str,
                      cal_end: str, test_start: str, label: str) -> list[dict]:
    """Standard cal-fit then test-eval partition."""
    cal_mask = ((fm["date"] >= cal_start) & (fm["date"] < cal_end)
                & fm["p_a_pm"].notna()).values
    test_mask = ((fm["date"] >= test_start) & fm["p_a_pm"].notna()).values

    results = []
    for path in sorted(DATA.glob("artifact_*.pkl")):
        name = path.stem.replace("artifact_", "")
        with path.open("rb") as f:
            art = pickle.load(f)
        p_solo = predict_proba(art, X)

        cal = fm[cal_mask].copy()
        cal["p_solo"] = p_solo[cal_mask]
        test = fm[test_mask].copy()
        test["p_solo"] = p_solo[test_mask]

        p_solo_c = cal["p_solo"].values
        p_mkt_c = cal["p_a_pm"].values
        y_c = cal["won_by_team_a"].astype(int).values
        a, g = fit_ag(p_solo_c, p_mkt_c, y_c)
        a_lo, a_hi = bootstrap_alpha(p_solo_c, p_mkt_c, y_c)

        p_solo_t = test["p_solo"].values
        p_mkt_t = test["p_a_pm"].values
        y_t = test["won_by_team_a"].astype(int).values
        p_blend_t = blend(p_solo_t, p_mkt_t, a, g)

        r2_mkt = rho2(p_mkt_t, y_t)
        r2_solo = rho2(p_solo_t, y_t)
        r2_blend = rho2(p_blend_t, y_t)
        d_blend = r2_blend - r2_mkt
        d_lo, d_hi = bootstrap_delta(p_blend_t, p_mkt_t, y_t)

        per_lg = {}
        for lg, sub in test.groupby("league"):
            if len(sub) < 5:
                continue
            y_l = sub["won_by_team_a"].astype(int).values
            p_s = sub["p_solo"].values
            p_m = sub["p_a_pm"].values
            p_b = blend(p_s, p_m, a, g)
            d_l = rho2(p_b, y_l) - rho2(p_m, y_l)
            per_lg[lg] = (len(sub), float(d_l))

        results.append({
            "partition": label, "model": name,
            "n_cal": int(cal_mask.sum()), "n_test": int(test_mask.sum()),
            "a": a, "g": g, "a_lo": a_lo, "a_hi": a_hi,
            "r2_solo": r2_solo, "r2_mkt": r2_mkt, "r2_blend": r2_blend,
            "d_solo_mkt": r2_solo - r2_mkt, "d_blend_mkt": d_blend,
            "d_lo": d_lo, "d_hi": d_hi,
            "per_lg": per_lg,
        })
    return results


def run_partition_C(fm: pd.DataFrame, X: np.ndarray,
                     wf_start: str, wf_end_inclusive: str) -> list[dict]:
    """Walk-forward panel: per-month, fit α/γ on prior joined months,
    predict that month. Aggregate predictions across all months.

    For each model:
      - Iterate months 2025-09 → 2026-(latest)
      - For month m, train α/γ on all prior joined months
      - Predict the month-m subset with blend(α, γ)
      - Stack predictions across all months
      - Final report: ρ²(blend) vs ρ²(mkt) on the stacked panel
    """
    fm = fm.copy()
    fm["month"] = pd.to_datetime(fm["date"]).dt.strftime("%Y-%m")
    mask = (fm["date"] >= wf_start) & (fm["date"] <= wf_end_inclusive) & fm["p_a_pm"].notna()
    j = fm[mask].copy()
    months_sorted = sorted(j["month"].unique())
    if len(months_sorted) < 3:
        print(f"[C] Not enough months in window: {months_sorted}")
        return []

    results = []
    for path in sorted(DATA.glob("artifact_*.pkl")):
        name = path.stem.replace("artifact_", "")
        with path.open("rb") as f:
            art = pickle.load(f)
        p_solo_all = predict_proba(art, X)

        panel_blend = []
        panel_mkt = []
        panel_y = []
        panel_lg = []
        panel_p_solo = []
        a_history = []
        g_history = []

        # Initial fit: use first 2 months as warm-up cal, predict from month 3 onwards.
        # For month i (i ≥ 2), fit α/γ on months[0..i-1] joined data, then predict month i.
        for i in range(2, len(months_sorted)):
            m = months_sorted[i]
            train_months = months_sorted[:i]
            train_mask = (fm["month"].isin(train_months)) & fm["p_a_pm"].notna() & mask
            test_mask = (fm["month"] == m) & fm["p_a_pm"].notna() & mask

            if train_mask.sum() < 20 or test_mask.sum() < 1:
                continue

            # p_solo from the same artifact applied to all rows
            p_solo_train = p_solo_all[train_mask.values]
            p_mkt_train = fm.loc[train_mask, "p_a_pm"].values
            y_train = fm.loc[train_mask, "won_by_team_a"].astype(int).values
            a, g = fit_ag(p_solo_train, p_mkt_train, y_train)
            a_history.append(a); g_history.append(g)

            p_solo_te = p_solo_all[test_mask.values]
            p_mkt_te = fm.loc[test_mask, "p_a_pm"].values
            y_te = fm.loc[test_mask, "won_by_team_a"].astype(int).values
            lg_te = fm.loc[test_mask, "league"].values
            p_blend_te = blend(p_solo_te, p_mkt_te, a, g)

            panel_blend.extend(p_blend_te.tolist())
            panel_mkt.extend(p_mkt_te.tolist())
            panel_y.extend(y_te.tolist())
            panel_lg.extend(lg_te.tolist())
            panel_p_solo.extend(p_solo_te.tolist())

        if len(panel_y) == 0:
            continue

        pb = np.asarray(panel_blend)
        pm_arr = np.asarray(panel_mkt)
        y_arr = np.asarray(panel_y)
        ps_arr = np.asarray(panel_p_solo)
        r2_solo = rho2(ps_arr, y_arr)
        r2_mkt = rho2(pm_arr, y_arr)
        r2_blend = rho2(pb, y_arr)
        d_blend = r2_blend - r2_mkt
        d_lo, d_hi = bootstrap_delta(pb, pm_arr, y_arr)

        # Per-league on panel
        lg_arr = np.asarray(panel_lg)
        per_lg = {}
        for lg in np.unique(lg_arr):
            sel = lg_arr == lg
            if sel.sum() < 5:
                continue
            d_l = rho2(pb[sel], y_arr[sel]) - rho2(pm_arr[sel], y_arr[sel])
            per_lg[lg] = (int(sel.sum()), float(d_l))

        results.append({
            "partition": "C", "model": name,
            "n_cal": int(sum(1 for h in a_history if not math.isnan(h))),
            "n_test": int(len(panel_y)),
            "a": float(np.mean(a_history)),
            "g": float(np.mean(g_history)),
            "a_lo": float(np.quantile(a_history, 0.025)),
            "a_hi": float(np.quantile(a_history, 0.975)),
            "r2_solo": r2_solo, "r2_mkt": r2_mkt, "r2_blend": r2_blend,
            "d_solo_mkt": r2_solo - r2_mkt, "d_blend_mkt": d_blend,
            "d_lo": d_lo, "d_hi": d_hi,
            "per_lg": per_lg,
        })
    return results


def print_table(results: list[dict], title: str) -> None:
    print(f"\n=== {title} ===")
    if not results:
        print("(no results)")
        return
    n_cal = results[0]["n_cal"]; n_test = results[0]["n_test"]
    print(f"  n_cal={n_cal}  n_test={n_test}  ρ²(mkt) on test={results[0]['r2_mkt']:+.4f}")
    print()
    hdr = f"  {'model':<10s} {'α':>7s} {'γ':>7s} {'α 95%':>16s} {'gate':>5s} "\
           f"{'ρ²(solo)':>9s} {'Δρ²(blend-mkt)':>16s} {'CI':>20s}"
    print(hdr)
    print("  " + "-" * len(hdr))
    for r in sorted(results, key=lambda x: -x["d_blend_mkt"]):
        gate = "PASS" if (r["a_lo"] > 0 or r["a_hi"] < 0) else "FAIL"
        ci_a = f"[{r['a_lo']:+.2f},{r['a_hi']:+.2f}]"
        ci_d = f"[{r['d_lo']:+.4f},{r['d_hi']:+.4f}]"
        print(f"  {r['model']:<10s} {r['a']:+.3f} {r['g']:+.3f} {ci_a:>16s} {gate:>5s} "
              f"{r['r2_solo']:+.4f} {r['d_blend_mkt']:+.4f}      {ci_d:>20s}")

    # Per-league for top model
    top = sorted(results, key=lambda x: -x["d_blend_mkt"])[0]
    print(f"\n  per-league for top model ({top['model']}):")
    print(f"    {'league':<8s} {'n':>4s} {'Δρ²':>10s}")
    for lg, (n, d) in sorted(top["per_lg"].items(), key=lambda x: -x[1][1]):
        print(f"    {lg:<8s} {n:>4d} {d:>+10.4f}")


def main() -> int:
    print("=== compare_partitions ===")
    fm = pd.read_parquet(DATA / "feature_matrix.parquet")
    fm["date"] = pd.to_datetime(fm["date"])
    cols = json.loads((DATA / "feature_cols.json").read_text())
    X = fm[cols].fillna(0.0).astype(float).values

    series_elo = pd.read_parquet(DATA / "series_elo.parquet")
    pm = load_pm()
    joined = join_pm_to_series(pm, series_elo)
    joined_dedup = joined.drop_duplicates(subset=["series_id"])
    fm = fm.merge(joined_dedup[["series_id", "p_a_pm"]],
                   on="series_id", how="left")
    X = fm[cols].fillna(0.0).astype(float).values  # rebuild X aligned to new fm
    print(f"feature_matrix: {fm.shape}  cols={len(cols)}")

    a_res = run_partition_AB(fm, X, "2025-09-01", "2026-03-01", "2026-03-01", "A")
    b_res = run_partition_AB(fm, X, "2026-01-01", "2026-04-01", "2026-04-01", "B")
    c_res = run_partition_C(fm, X, "2025-09-01", "2026-12-31")

    print_table(a_res, "PARTITION A — Shifted forward (cal 2025-09→2026-02, test 2026-03+)")
    print_table(b_res, "PARTITION B — Regular-season-only (cal 2026-01→03, test 2026-04+)")
    print_table(c_res, "PARTITION C — Walk-forward monthly panel (Sep 2025 → May 2026)")

    return 0


if __name__ == "__main__":
    sys.exit(main())
