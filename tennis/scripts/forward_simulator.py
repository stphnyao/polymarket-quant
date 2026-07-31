#!/usr/bin/env python3
"""Forward wagering simulator on Sample 3 (out-of-sample 2026-01 → 2026-04).

This is the production-relevant performance eval: instead of statistical
metrics (Δρ², log-loss), it answers "what would the bankroll have done
if we'd paper-traded this model on S3?"

For each match in S3:
  edge      = p_blend - p_pm
  fill      = p_pm + taker_fee on the side we're betting
  side      = sign(edge)
  kelly_pct = max(0, (p_blend - fill) / (1 - fill))   for positive-edge side
  stake     = bankroll × kelly_fraction × kelly_pct
  outcome   = +stake × (1/fill - 1)  if win
            = -stake                  if lose

Track:
  - bet rate, hit rate, win rate vs break-even
  - PnL/$ staked (return on investment per matched bet)
  - terminal bankroll % growth
  - max drawdown
  - Sharpe-style: mean(daily return) / std(daily return) × √(n_per_year)
  - per-tournament PnL
  - equity curve

Sweep across:
  - edge_threshold ∈ {0.04, 0.06, 0.08, 0.10}
  - kelly_fraction ∈ {0.05, 0.10, 0.15, 0.20}
  - cap ∈ {0.85, 0.90}  (compare clip levels)

Per:
  - tour (atp, wta)
  - WTA Clay slice only (our deployable segment)

Defaults match production policy: threshold=0.06, kelly_frac=0.10, cap=0.90,
taker_fee=0.01, starting_bankroll=$100.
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

# Defaults match production policy
TAKER_FEE = 0.01
START_BANKROLL = 100.0
DEFAULT_THRESHOLD = 0.06
DEFAULT_KELLY_FRAC = 0.10
DEFAULT_CAP = 0.90
MATCHES_PER_YEAR_TOUR = 50  # rough — used for Sharpe annualization

pd.set_option("display.width", 160)
pd.set_option("display.max_columns", 30)
pd.set_option("display.float_format", lambda v: f"{v:>+8.4f}")


def fit_pipeline(tour: str, cap: float):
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

    et = ExtraTreesClassifier(
        n_estimators=500, max_depth=6, min_samples_leaf=30,
        max_features="sqrt", random_state=42, n_jobs=-1)
    et.fit(X1, y1)
    p2_raw = et.predict_proba(X2)[:, 1]
    p3_raw = et.predict_proba(X3)[:, 1]
    iso = IsotonicRegression(out_of_bounds="clip").fit(p2_raw, y2)
    p2_cal = np.clip(iso.predict(p2_raw), 1-cap, cap)
    p3_cal = np.clip(iso.predict(p3_raw), 1-cap, cap)
    a, g, _, _ = fit_alpha_gamma(p2_cal, p_pm_2, y2, n_bootstrap=100)
    p3_blend = expit(a*logit(p3_cal) + g*logit(p_pm_3))

    s3 = s3.copy().reset_index(drop=True)
    s3["p_blend"] = p3_blend
    s3["p_pm"] = p_pm_3
    return s3, a, g


def simulate(s3: pd.DataFrame, *,
             threshold: float = DEFAULT_THRESHOLD,
             kelly_frac: float = DEFAULT_KELLY_FRAC,
             taker_fee: float = TAKER_FEE,
             bankroll: float = START_BANKROLL,
             min_stake: float = 0.50) -> dict:
    """Paper-trade S3 in chronological order with Kelly sizing."""
    s3 = s3.sort_values(["match_date", "tourney_id", "match_num"]).reset_index(drop=True)
    bk = bankroll
    bk_curve = [bk]
    dates = []
    bets = []  # per-bet records

    for r in s3.itertuples(index=False):
        p_blend = r.p_blend
        p_pm = r.p_pm
        edge_p1 = p_blend - p_pm
        if abs(edge_p1) < threshold:
            continue
        # Determine side
        if edge_p1 > 0:
            # Bet p1; effective "buy" price = p_pm + fee
            fill = min(p_pm + taker_fee, 0.99)
            p_my = p_blend
            won = int(r.won_by_p1)
        else:
            # Bet p2; we're buying p2's token at (1 - p_pm) + fee
            fill = min((1 - p_pm) + taker_fee, 0.99)
            p_my = 1 - p_blend
            won = int(1 - r.won_by_p1)
        if fill >= 0.99:
            continue  # avoid divide-by-zero at near-certainty
        kelly_pct = max(0.0, (p_my - fill) / (1 - fill))
        stake = bk * kelly_frac * kelly_pct
        if stake < min_stake:
            continue
        # Settle
        if won:
            pnl = stake * (1.0 / fill - 1.0)
        else:
            pnl = -stake
        bk += pnl
        bets.append({
            "match_date": r.match_date,
            "tourney_name": r.tourney_name,
            "round": getattr(r, "round"),
            "surface": r.surface,
            "p1": r.p1_name, "p2": r.p2_name,
            "side": "p1" if edge_p1 > 0 else "p2",
            "p_blend": p_blend, "p_pm": p_pm,
            "fill": fill, "p_my": p_my, "edge": abs(edge_p1),
            "kelly_pct": kelly_pct, "stake": stake,
            "won": won, "pnl": pnl,
            "bk_after": bk,
        })
        bk_curve.append(bk)
        dates.append(r.match_date)

    bets_df = pd.DataFrame(bets)
    n_bets = len(bets_df)
    if n_bets == 0:
        return {"n_bets": 0, "n_matches": len(s3),
                "final_bk": bk, "bk_curve": bk_curve, "bets_df": bets_df}

    n_matches = len(s3)
    bet_rate = n_bets / n_matches
    hit_rate = bets_df["won"].mean()
    avg_fill = bets_df["fill"].mean()
    be_rate = avg_fill  # break-even hit rate ≈ average implied prob of bet side
    pnl_per_dollar_staked = bets_df["pnl"].sum() / bets_df["stake"].sum()
    final_growth_pct = (bk - START_BANKROLL) / START_BANKROLL
    # Equity curve diffs for Sharpe-style
    curve = np.array(bk_curve)
    returns = np.diff(curve) / curve[:-1]
    if len(returns) > 1 and returns.std() > 0:
        sharpe = returns.mean() / returns.std() * np.sqrt(MATCHES_PER_YEAR_TOUR)
    else:
        sharpe = float("nan")
    # Max drawdown
    running_max = np.maximum.accumulate(curve)
    drawdown = (curve - running_max) / running_max
    max_dd = float(drawdown.min())

    return {
        "n_matches": n_matches,
        "n_bets": n_bets,
        "bet_rate": bet_rate,
        "hit_rate": hit_rate,
        "break_even": be_rate,
        "edge_vs_BE": hit_rate - be_rate,
        "pnl_per_dollar": pnl_per_dollar_staked,
        "final_bk": bk,
        "final_growth_pct": final_growth_pct,
        "sharpe": sharpe,
        "max_drawdown": max_dd,
        "bk_curve": bk_curve,
        "bets_df": bets_df,
    }


def run_grid(s3: pd.DataFrame, label: str) -> None:
    """Threshold × Kelly_fraction grid on the given S3 slice."""
    print(f"\n=== {label} (n={len(s3)} matches) ===")
    print(f"{'threshold':>9} {'kelly':>6} {'bets':>5} {'bet%':>5} "
            f"{'hit%':>5} {'BE%':>5} {'edge_BE':>7} {'PnL/$':>7} "
            f"{'final$':>8} {'growth%':>8} {'sharpe':>7} {'maxDD%':>7}")
    print("-" * 95)
    for threshold in (0.04, 0.06, 0.08, 0.10):
        for kelly_frac in (0.05, 0.10, 0.15, 0.20):
            r = simulate(s3, threshold=threshold, kelly_frac=kelly_frac)
            if r["n_bets"] == 0:
                print(f"{threshold:>9.2f} {kelly_frac:>6.2f} {r['n_bets']:>5}  (no bets)")
                continue
            print(f"{threshold:>9.2f} {kelly_frac:>6.2f} {r['n_bets']:>5} "
                  f"{r['bet_rate']*100:>4.1f}% "
                  f"{r['hit_rate']*100:>4.1f}% "
                  f"{r['break_even']*100:>4.1f}% "
                  f"{r['edge_vs_BE']*100:>+6.1f}% "
                  f"{r['pnl_per_dollar']*100:>+6.1f}% "
                  f"${r['final_bk']:>7.2f} "
                  f"{r['final_growth_pct']*100:>+7.1f}% "
                  f"{r['sharpe']:>+7.2f} "
                  f"{r['max_drawdown']*100:>+6.1f}%")


def detail_default(s3: pd.DataFrame, label: str) -> None:
    """Run the default policy and dump the bet log."""
    r = simulate(s3, threshold=DEFAULT_THRESHOLD, kelly_frac=DEFAULT_KELLY_FRAC)
    if r["n_bets"] == 0:
        print(f"\n{label} DEFAULT policy: no bets placed")
        return
    print(f"\n=== {label} — DEFAULT policy ({DEFAULT_THRESHOLD} threshold, "
            f"{DEFAULT_KELLY_FRAC} Kelly, {TAKER_FEE} taker fee) ===")
    print(f"  n_matches={r['n_matches']}  n_bets={r['n_bets']}  "
            f"bet_rate={r['bet_rate']*100:.1f}%")
    print(f"  hit_rate={r['hit_rate']*100:.1f}%  break_even={r['break_even']*100:.1f}%  "
            f"edge_vs_BE={r['edge_vs_BE']*100:+.1f}%")
    print(f"  PnL/$={r['pnl_per_dollar']*100:+.1f}%  "
            f"final=${r['final_bk']:.2f} (growth {r['final_growth_pct']*100:+.1f}%)")
    print(f"  sharpe ≈ {r['sharpe']:+.2f}  max_drawdown {r['max_drawdown']*100:+.1f}%")
    # Top 10 winning + losing bets
    bets = r["bets_df"]
    print("\n  TOP 10 WINNING BETS (PnL descending):")
    print(bets.nlargest(10, "pnl")[
        ["match_date", "tourney_name", "round", "side",
          "p_blend", "p_pm", "fill", "stake", "won", "pnl"]
    ].to_string(index=False))
    print("\n  TOP 10 LOSING BETS:")
    print(bets.nsmallest(10, "pnl")[
        ["match_date", "tourney_name", "round", "side",
          "p_blend", "p_pm", "fill", "stake", "won", "pnl"]
    ].to_string(index=False))


def main() -> int:
    print("="*100)
    print("  TENNIS FORWARD SIMULATOR — paper-trade S3 (2026-01 → 2026-04 OOS)")
    print("="*100)

    # Cap=0.90 (current production-ish setup)
    for tour in ("atp", "wta"):
        s3, a, g = fit_pipeline(tour, cap=DEFAULT_CAP)
        print(f"\n--- TOUR {tour.upper()} cap={DEFAULT_CAP} α={a:+.2f} γ={g:+.2f} ---")
        run_grid(s3, f"{tour.upper()} cap=0.90 (all S3)")
        # WTA Clay slice
        if tour == "wta":
            clay_s3 = s3[s3.surface == "Clay"].reset_index(drop=True)
            run_grid(clay_s3, f"WTA Clay only cap=0.90 (n={len(clay_s3)})")
        detail_default(s3, f"{tour.upper()} cap=0.90")

    # Compare cap=0.85 (the diagnostic-implied fix)
    print("\n" + "="*100)
    print("  CAP=0.85 COMPARISON (heavy-favorite cap fix)")
    print("="*100)
    for tour in ("atp", "wta"):
        s3, a, g = fit_pipeline(tour, cap=0.85)
        print(f"\n--- TOUR {tour.upper()} cap=0.85 α={a:+.2f} γ={g:+.2f} ---")
        run_grid(s3, f"{tour.upper()} cap=0.85 (all S3)")
        if tour == "wta":
            clay_s3 = s3[s3.surface == "Clay"].reset_index(drop=True)
            run_grid(clay_s3, f"WTA Clay only cap=0.85 (n={len(clay_s3)})")

    return 0


if __name__ == "__main__":
    sys.exit(main())
