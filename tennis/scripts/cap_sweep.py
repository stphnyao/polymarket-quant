#!/usr/bin/env python3
"""Compare four cap configurations on the same OOS Sample 3:

  A — NO CAP (cap≈0.999): pure iso output, blend free-roams
  B — cap=0.90 on p_cal only  (legacy ATP default, also tested earlier)
  C — cap=0.85 on p_cal only  (CURRENT WTA production)
  D — cap=0.85 on BOTH p_cal and p_blend (proposed safer variant)

For each: forward-simulate Kelly betting on Sample 3 with the standard
production policy (threshold=0.06, kelly_frac=0.10). Report:
  - bet count, hit rate, edge_vs_BE, PnL/$, final bankroll, Sharpe, MaxDD
  - segment-level on WTA Clay and the heavy-favorite slice (p_pm ≥ 0.8)
  - exemplar high-stake heavy-favorite bets to show how clipping changes them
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
THRESHOLD = 0.06
KELLY_FRAC = 0.10
TAKER_FEE = 0.01
MIN_STAKE = 0.50
MATCHES_PER_YEAR = 50


def fit_pipeline(tour: str, cap_iso: float, cap_blend: float | None):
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
    if cap_blend is not None:
        p3_blend = np.clip(p3_blend, 1-cap_blend, cap_blend)
    s3 = s3.copy().reset_index(drop=True)
    s3["p_blend"] = p3_blend
    s3["p_pm"] = p_pm_3
    s3["p_cal"] = p3_cal
    return s3, a, g


def simulate(s3: pd.DataFrame, *, label: str) -> dict:
    """Chronological Kelly paper-trade on S3."""
    s3 = s3.sort_values(["match_date", "tourney_id", "match_num"]).reset_index(drop=True)
    bk = START_BK
    curve = [bk]
    bets = []
    for r in s3.itertuples(index=False):
        edge = r.p_blend - r.p_pm
        if abs(edge) < THRESHOLD:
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
        bets.append({
            "match_date": r.match_date,
            "tourney_name": r.tourney_name,
            "surface": r.surface,
            "p1": r.p1_name, "p2": r.p2_name,
            "side": "p1" if side_is_p1 else "p2",
            "p_blend": r.p_blend, "p_cal": r.p_cal, "p_pm": r.p_pm,
            "fill": fill, "edge": edge, "stake": stake,
            "won": won, "pnl": pnl,
        })

    df_bets = pd.DataFrame(bets)
    if df_bets.empty:
        return {"label": label, "n_bets": 0, "final_bk": bk}
    curve = np.array(curve)
    returns = np.diff(curve) / curve[:-1]
    sharpe = (returns.mean() / returns.std() * np.sqrt(MATCHES_PER_YEAR)
                if len(returns) > 1 and returns.std() > 0 else float("nan"))
    running_max = np.maximum.accumulate(curve)
    max_dd = float(((curve - running_max) / running_max).min())

    return {
        "label": label,
        "n_bets": len(df_bets),
        "hit_rate": float(df_bets["won"].mean()),
        "avg_fill": float(df_bets["fill"].mean()),
        "edge_vs_BE": float(df_bets["won"].mean() - df_bets["fill"].mean()),
        "pnl_per_dollar": float(df_bets["pnl"].sum() / df_bets["stake"].sum()),
        "final_bk": float(bk),
        "growth_pct": float((bk - START_BK) / START_BK),
        "sharpe": sharpe,
        "max_dd": max_dd,
        "bets_df": df_bets,
    }


def slice_segment(s3, mask, label):
    sub = s3[mask].reset_index(drop=True).copy()
    if len(sub) < 20:
        return None
    return simulate(sub, label=label)


def compare(tour: str) -> None:
    print(f"\n{'='*100}\n  CAP SWEEP — {tour.upper()} OOS Sample 3\n{'='*100}")
    configs = [
        ("A: NO CAP",                  0.999, None),
        ("B: cap p_cal=0.90",          0.90,  None),
        ("C: cap p_cal=0.85 (current)", 0.85,  None),
        ("D: cap p_cal=0.85 + p_blend=0.85", 0.85,  0.85),
    ]
    results = {}
    s3_by_cfg = {}
    for label, ci, cb in configs:
        s3, a, g = fit_pipeline(tour, ci, cb)
        s3_by_cfg[label] = s3
        results[label] = {
            "all": simulate(s3, label=label),
            "clay": slice_segment(s3, s3.surface == "Clay", f"{label} (Clay)"),
            "bigfav": slice_segment(s3, s3["p_pm"] >= 0.8, f"{label} (p_pm≥0.8)"),
            "α": a, "γ": g,
        }

    # Headline table
    print(f"\n{'config':<38} {'bets':>5} {'hit%':>5} {'BE%':>5} "
            f"{'edge_BE':>7} {'PnL/$':>7} {'final$':>8} {'sharpe':>7} {'maxDD%':>7}")
    print("-"*100)
    for label, _, _ in configs:
        for seg in ("all", "clay", "bigfav"):
            r = results[label][seg]
            if r is None:
                continue
            print(f"{label + ' ' + seg:<38} {r['n_bets']:>5} "
                    f"{r['hit_rate']*100:>4.1f}% {r['avg_fill']*100:>4.1f}% "
                    f"{r['edge_vs_BE']*100:>+6.1f}% {r['pnl_per_dollar']*100:>+6.1f}% "
                    f"${r['final_bk']:>7.2f} {r['sharpe']:>+7.2f} {r['max_dd']*100:>+6.1f}%")
        print()

    # The heavy-favorite class is the key story — show how cap changes specific bets
    # focusing on WTA Clay
    if tour == "wta":
        print(f"\n--- Heavy-favorite (p_pm ≥ 0.7) Clay bets — same matches, 4 configs ---")
        print(f"  Shows how each config's blend probability changes the bet decision\n")
        # Get the high-favorite S3 Clay matches that any config bets on
        s3_a = s3_by_cfg["A: NO CAP"]
        clay_bigfav = s3_a[(s3_a.surface == "Clay") & (s3_a["p_pm"] >= 0.7)].copy()
        rows = []
        for r in clay_bigfav.itertuples(index=False):
            row = {
                "match": f"{r.p1_name[:18]} vs {r.p2_name[:18]}",
                "tourney": str(r.tourney_name)[:18],
                "p_pm": r.p_pm,
                "won_by_p1": int(r.won_by_p1),
            }
            for label, _, _ in configs:
                sub = s3_by_cfg[label]
                m = sub[(sub.p1_name == r.p1_name) & (sub.p2_name == r.p2_name)
                          & (sub.match_date == r.match_date)]
                if not m.empty:
                    row[f"p_blend_{label[0]}"] = float(m["p_blend"].iloc[0])
            rows.append(row)
        df = pd.DataFrame(rows)
        df["delta_C_vs_A"] = df.get("p_blend_C", 0) - df.get("p_blend_A", 0)
        df["delta_D_vs_C"] = df.get("p_blend_D", 0) - df.get("p_blend_C", 0)
        df = df.sort_values("p_pm", ascending=False).head(15)
        print(df[["match", "tourney", "p_pm", "won_by_p1",
                    "p_blend_A", "p_blend_B", "p_blend_C", "p_blend_D",
                    "delta_C_vs_A", "delta_D_vs_C"]].to_string(index=False,
                    float_format=lambda v: f"{v:+.3f}"))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--tour", choices=("atp", "wta", "both"), default="wta")
    args = ap.parse_args()
    if args.tour in ("wta", "both"):
        compare("wta")
    if args.tour in ("atp", "both"):
        compare("atp")
    return 0


if __name__ == "__main__":
    sys.exit(main())
