#!/usr/bin/env python3
"""Test whether the cap is doing orthogonal work or just substituting for
a higher edge threshold.

Two configs across the same threshold sweep:
  NO-CAP   (cap_iso = 0.999)
  CAP=0.85 (cap_iso = 0.85, current production)

Sweep threshold ∈ {0.04, 0.06, 0.08, 0.10, 0.12, 0.15} at Kelly=0.10.

Hypothesis (user's): if no-cap at threshold X matches cap=0.85 at threshold Y < X
on PnL/$, then the cap is overfitting — the threshold alone can manage the
heavy-favorite risk.

Metrics shown side-by-side per (cap, threshold) for:
  - all S3 (bulk)
  - WTA Clay segment (our deployable slice)
  - heavy-favorite segment (p_pm ≥ 0.8)
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import expit, logit
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.isotonic import IsotonicRegression

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
from benter_seasonal_eval import (  # noqa: E402
    assemble_features, partition, _impute_and_drop,
    FEATURES, fit_alpha_gamma, EPS,
)

START_BK = 100.0
KELLY_FRAC = 0.10
TAKER_FEE = 0.01
MIN_STAKE = 0.50
MATCHES_PER_YEAR = 50

THRESHOLDS = [0.04, 0.06, 0.08, 0.10, 0.12, 0.15, 0.20]


def fit_pipeline(tour: str, cap_iso: float):
    df = assemble_features(tour)
    s1, s2, s3 = partition(df)
    s1 = _impute_and_drop(s1, FEATURES)
    s2 = _impute_and_drop(s2, FEATURES + ["p_pm_p1"]).dropna(subset=["p_pm_p1"])
    s3 = _impute_and_drop(s3, FEATURES + ["p_pm_p1"]).dropna(subset=["p_pm_p1"])
    X1, y1 = s1[FEATURES].to_numpy(), s1["won_by_p1"].to_numpy()
    X2, y2 = s2[FEATURES].to_numpy(), s2["won_by_p1"].to_numpy()
    X3, y3 = s3[FEATURES].to_numpy(), s3["won_by_p1"].to_numpy()
    p_pm_2 = s2["p_pm_p1"].to_numpy().clip(EPS, 1-EPS)
    p_pm_3 = s3["p_pm_p1"].to_numpy().clip(EPS, 1-EPS)

    et = ExtraTreesClassifier(n_estimators=500, max_depth=6, min_samples_leaf=30,
                                max_features="sqrt", random_state=42, n_jobs=-1)
    et.fit(X1, y1)
    p2_raw = et.predict_proba(X2)[:, 1]
    p3_raw = et.predict_proba(X3)[:, 1]
    iso = IsotonicRegression(out_of_bounds="clip").fit(p2_raw, y2)
    p2_cal = np.clip(iso.predict(p2_raw), 1-cap_iso, cap_iso)
    p3_cal = np.clip(iso.predict(p3_raw), 1-cap_iso, cap_iso)
    a, g, _, _ = fit_alpha_gamma(p2_cal, p_pm_2, y2, n_bootstrap=100)
    p3_blend = expit(a*logit(p3_cal) + g*logit(p_pm_3))
    s3 = s3.copy().reset_index(drop=True)
    s3["p_blend"] = p3_blend
    s3["p_pm"] = p_pm_3
    return s3


def simulate(s3, threshold):
    s3 = s3.sort_values(["match_date", "tourney_id", "match_num"]).reset_index(drop=True)
    bk = START_BK
    curve = [bk]
    bets = []
    for r in s3.itertuples(index=False):
        edge = r.p_blend - r.p_pm
        if abs(edge) < threshold:
            continue
        if edge > 0:
            fill = min(r.p_pm + TAKER_FEE, 0.99)
            p_my = r.p_blend
            side_is_p1 = True
        else:
            fill = min((1 - r.p_pm) + TAKER_FEE, 0.99)
            p_my = 1 - r.p_blend
            side_is_p1 = False
        if fill >= 0.99:
            continue
        kelly_pct = max(0.0, (p_my - fill) / (1 - fill))
        stake = bk * KELLY_FRAC * kelly_pct
        if stake < MIN_STAKE:
            continue
        won = int(r.won_by_p1) if side_is_p1 else int(1 - r.won_by_p1)
        pnl = stake * (1.0/fill - 1.0) if won else -stake
        bk += pnl
        curve.append(bk)
        bets.append({"won": won, "stake": stake, "pnl": pnl, "fill": fill})
    df_b = pd.DataFrame(bets)
    if df_b.empty:
        return None
    curve = np.array(curve)
    returns = np.diff(curve) / curve[:-1]
    sharpe = (returns.mean() / returns.std() * np.sqrt(MATCHES_PER_YEAR)
                if len(returns) > 1 and returns.std() > 0 else float("nan"))
    running_max = np.maximum.accumulate(curve)
    max_dd = float(((curve - running_max) / running_max).min())
    return {
        "n_bets": len(df_b),
        "hit_rate": float(df_b["won"].mean()),
        "edge_BE": float(df_b["won"].mean() - df_b["fill"].mean()),
        "pnl_per_dollar": float(df_b["pnl"].sum() / df_b["stake"].sum()),
        "final_bk": float(bk),
        "sharpe": float(sharpe),
        "max_dd": max_dd,
    }


def slice_seg(s3, mask):
    sub = s3[mask].reset_index(drop=True).copy()
    return sub if len(sub) >= 20 else None


def run(tour: str, segment_label: str, mask_fn) -> None:
    print(f"\n{'='*100}\n  {tour.upper()} — {segment_label}\n{'='*100}")
    s3_nocap = fit_pipeline(tour, 0.999)
    s3_cap85 = fit_pipeline(tour, 0.85)

    seg_no = slice_seg(s3_nocap, mask_fn(s3_nocap)) if mask_fn else s3_nocap
    seg_cap = slice_seg(s3_cap85, mask_fn(s3_cap85)) if mask_fn else s3_cap85
    if seg_no is None or seg_cap is None:
        print(f"  (skip; segment too small)")
        return

    print(f"\n{'config':<22} {'thresh':>6} {'bets':>5} {'hit%':>5} {'edge_BE':>7} "
            f"{'PnL/$':>7} {'final$':>8} {'sharpe':>7} {'maxDD%':>7}")
    print("-"*100)
    rows = []
    for thr in THRESHOLDS:
        for label, s3 in (("NO-CAP", seg_no), ("cap=0.85", seg_cap)):
            r = simulate(s3, thr)
            if r is None:
                print(f"{label:<22} {thr:>6.2f} (no bets)")
                continue
            mark = ""
            print(f"{label:<22} {thr:>6.2f} {r['n_bets']:>5} "
                    f"{r['hit_rate']*100:>4.1f}% {r['edge_BE']*100:>+6.1f}% "
                    f"{r['pnl_per_dollar']*100:>+6.1f}% ${r['final_bk']:>7.2f} "
                    f"{r['sharpe']:>+7.2f} {r['max_dd']*100:>+6.1f}%{mark}")
            rows.append({"cap": label, "thr": thr, **r})
        print()

    # Compute the key question: at what threshold does NO-CAP match cap=0.85+thr=0.06?
    target = next((r for r in rows if r["cap"] == "cap=0.85" and abs(r["thr"]-0.06) < 1e-6), None)
    if target:
        target_pnl = target["pnl_per_dollar"]
        target_sharpe = target["sharpe"]
        print(f"  → CURRENT PRODUCTION (cap=0.85 + threshold=0.06): "
                f"PnL/$ {target_pnl*100:+.1f}%, Sharpe {target_sharpe:+.2f}")
        candidates = sorted(
            [r for r in rows if r["cap"] == "NO-CAP" and r["pnl_per_dollar"] >= target_pnl - 0.005],
            key=lambda x: x["thr"])
        if candidates:
            best = candidates[0]
            print(f"  → NO-CAP matches/exceeds at threshold={best['thr']:.2f}: "
                    f"PnL/$ {best['pnl_per_dollar']*100:+.1f}%, "
                    f"Sharpe {best['sharpe']:+.2f}, n_bets={best['n_bets']}")
            verdict = ("OVERFIT-RISK: threshold alone matches the cap"
                          if best["pnl_per_dollar"] >= target_pnl - 0.01
                          else "CAP IS REAL: no threshold recovers cap's PnL")
            print(f"  → VERDICT: {verdict}")
        else:
            print(f"  → NO-CAP cannot match cap=0.85's PnL/$ at any tested threshold")
            print(f"  → VERDICT: CAP IS DOING ORTHOGONAL WORK (not just threshold-substitutable)")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--tour", choices=("wta", "atp"), default="wta")
    args = ap.parse_args()

    # WTA Clay (our deployment target)
    run(args.tour, "WTA Clay slice" if args.tour == "wta" else "ATP all",
        (lambda s3: (s3.surface == "Clay").to_numpy()) if args.tour == "wta" else None)
    # All-tour bulk
    run(args.tour, "all S3 (bulk)", None)
    # Heavy-favorite class
    run(args.tour, "heavy-favorite class (p_pm ≥ 0.8)",
        lambda s3: (s3.p_pm >= 0.8).to_numpy())
    return 0


if __name__ == "__main__":
    sys.exit(main())
