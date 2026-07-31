#!/usr/bin/env python3
"""Full Benter-paper validation suite for the deployed v18 model.

Adds three diagnostics that the simpler benter_seasonal_eval doesn't compute:

1. Overall calibration tables (Benter's Tables 1, 2, 5 — paper p.186-188).
   Bins predictions in deciles, reports n, mean(p), mean(y), and Z-statistic
   per bin. Z = (act - exp) × sqrt(n / (exp × (1-exp))). |Z|>2 = significant
   miscalibration in that bin.

2. Spread / informativeness check (paper p.188 commentary on Table 5).
   Benter: "Table 5 shows that there is more spread in the combined model's
   probabilities than in either the public's or the fundamental model's
   alone. This indicates that the combined model is more informative."
   Reports std(p_blend) / std(p_market) — should be > 1.0.

3. Kelly fraction sweep (paper p.191). Benter recommends fractional Kelly
   1/2 or 1/3. Our deployed setting is 0.15. This sweeps 0.10-0.50 and
   reports final bankroll, max drawdown per fraction.
"""

from __future__ import annotations

import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import expit, logit
from sklearn.isotonic import IsotonicRegression
from sklearn.metrics import log_loss

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))

from compare_models import build_dataframe  # noqa: E402
from walk_forward import (  # noqa: E402
    add_pm_prices, add_rapm_lineup_features, get_features, kelly, neg_ll, CAP,
)
from build_darko_features import add_darko_lineup_features  # noqa: E402
from build_kf_features import add_kf_features  # noqa: E402
from benter_seasonal_eval import (  # noqa: E402
    fit_alpha_gamma, kelly_pnl, compute_delta_rho2, _rho2,
)

warnings.filterwarnings("ignore")


def calibration_table(p_pred: np.ndarray, y: np.ndarray, label: str) -> None:
    """Benter's Tables 1/2/5: overall expected vs actual win frequency per
    probability bin. Z-statistic detects significant miscalibration per bin."""
    bins = [(0.0, 0.10), (0.10, 0.20), (0.20, 0.30), (0.30, 0.40),
            (0.40, 0.50), (0.50, 0.60), (0.60, 0.70), (0.70, 0.80),
            (0.80, 0.90), (0.90, 1.001)]
    print(f"\n  {label}")
    print(f"    {'range':<12} {'n':>5} {'exp':>7} {'act':>7} {'Z':>6}  flag")
    sig_count = 0
    for lo, hi in bins:
        m = (p_pred >= lo) & (p_pred < hi)
        n = int(m.sum())
        if n < 5:
            continue
        exp = float(p_pred[m].mean())
        act = float(y[m].mean())
        if 0 < exp < 1:
            z = (act - exp) * np.sqrt(n / (exp * (1 - exp)))
        else:
            z = 0.0
        flag = "*" if abs(z) > 2.0 else ""
        if abs(z) > 2.0:
            sig_count += 1
        print(f"    {f'{lo:.2f}-{hi:.2f}':<12} {n:>5} {exp:>7.3f} "
              f"{act:>7.3f} {z:>+6.2f}  {flag}")
    if sig_count:
        print(f"    ⚠ {sig_count} bin(s) with |Z| > 2 (significant miscalibration)")
    else:
        print(f"    ✓ all bins within |Z| ≤ 2 (well-calibrated)")


def spread_metric(p_market: np.ndarray, p_solo: np.ndarray,
                  p_blend: np.ndarray) -> None:
    """Benter p.188: combined model should have more spread (more rows in
    extreme probability ranges) than either component alone — that's the
    sign that it's adding info via stronger directional calls."""
    s_mk = float(np.std(p_market))
    s_solo = float(np.std(p_solo))
    s_blend = float(np.std(p_blend))
    print(f"  std(p_market) = {s_mk:.4f}")
    print(f"  std(p_solo)   = {s_solo:.4f}")
    print(f"  std(p_blend)  = {s_blend:.4f}")
    ratio_mk = s_blend / s_mk if s_mk > 0 else 0.0
    ratio_solo = s_blend / s_solo if s_solo > 0 else 0.0
    print(f"  spread ratio  blend/market = {ratio_mk:.3f}  "
          f"blend/solo = {ratio_solo:.3f}")
    if ratio_mk > 1.05:
        print(f"  ✓ blend has more spread than market (more informative)")
    elif ratio_mk < 0.95:
        print(f"  ⚠ blend has LESS spread than market (likely just dampening)")
    else:
        print(f"  ~ blend ≈ market spread (within ±5%)")
    # Also count rows in extreme buckets
    extreme_mk = float(((p_market < 0.20) | (p_market > 0.80)).mean())
    extreme_solo = float(((p_solo < 0.20) | (p_solo > 0.80)).mean())
    extreme_blend = float(((p_blend < 0.20) | (p_blend > 0.80)).mean())
    print(f"  rows with p < 0.20 or p > 0.80:  market={extreme_mk:.1%}  "
          f"solo={extreme_solo:.1%}  blend={extreme_blend:.1%}")


def kelly_sweep(p_blend: np.ndarray, p_mk: np.ndarray, y: np.ndarray,
                fracs: tuple[float, ...] = (0.10, 0.15, 0.25, 0.33, 0.50)
                ) -> None:
    """Sweep Kelly fraction. Benter recommends 1/2 or 1/3. Reports final
    bankroll + max drawdown per fraction. Sharpe is invariant — only
    compounding behavior changes."""
    print(f"\n  {'kelly_frac':<11} {'trades':>7} {'win%':>6} "
          f"{'pnl/$':>8} {'final $':>10} {'max DD':>8}")
    for f in fracs:
        trades, _ = kelly_pnl(p_blend, p_mk, y, kelly_frac=f)
        if not trades:
            print(f"  {f:<11.2f}  no trades")
            continue
        bankroll = trades[-1]["bankroll"]
        # Max drawdown from peak
        peak = 100.0
        max_dd = 0.0
        for t in trades:
            peak = max(peak, t["bankroll"])
            dd = (peak - t["bankroll"]) / peak if peak > 0 else 0.0
            max_dd = max(max_dd, dd)
        wr = float(np.mean([t["won"] for t in trades]))
        total_stake = sum(t["stake"] for t in trades)
        total_pnl = sum(t["pnl"] for t in trades)
        ppd = total_pnl / total_stake if total_stake > 0 else 0.0
        flag = "  ← Benter's 1/3" if abs(f - 0.33) < 0.01 else \
               "  ← Benter's 1/2" if abs(f - 0.50) < 0.01 else \
               "  ← deployed" if abs(f - 0.15) < 0.01 else ""
        print(f"  {f:<11.2f} {len(trades):>7} {wr:>5.1%} {ppd:>+8.4f} "
              f"{bankroll:>10.2f} {max_dd*100:>+7.1f}%{flag}")


def _season_year(t: pd.Timestamp) -> int:
    return t.year if t.month >= 10 else t.year - 1


def main() -> int:
    print("building features...", file=sys.stderr)
    df, _ = build_dataframe()
    df = add_rapm_lineup_features(df)
    df = add_darko_lineup_features(df)
    df = add_kf_features(df)
    df = add_pm_prices(df)
    df["game_id"] = df["game_id"].astype(str)
    df["date_dt"] = pd.to_datetime(df["game_date"])
    df = df[df["is_home"] == 1].copy()
    df = df.dropna(subset=["won", "prev_net_rating",
                           "opp_prev_net_rating"]).copy()
    df["y"] = df["won"].astype(int)
    df = df.sort_values("date_dt").reset_index(drop=True)
    df["season"] = df["date_dt"].apply(_season_year)

    features = [f for f in get_features(df, "rapm") if f != "is_home"]
    train_seasons = [2019, 2020, 2021, 2022, 2023]
    df_train = df[df["season"].isin(train_seasons)].reset_index(drop=True)
    df_val = df[(df["season"] == 2024) & df["pm_p"].notna()] \
                .sort_values("date_dt").reset_index(drop=True)
    df_test = df[(df["season"] == 2025) & df["pm_p"].notna()] \
                 .sort_values("date_dt").reset_index(drop=True)

    print(f"  train: {len(df_train)}  val: {len(df_val)}  test: {len(df_test)}",
          file=sys.stderr)

    X_train = df_train[features].fillna(0).values
    y_train = df_train["y"].values
    X_val = df_val[features].fillna(0).values
    y_val = df_val["y"].values
    p_mk_val = np.clip(df_val["pm_p"].values, 1e-3, 1 - 1e-3)
    X_te = df_test[features].fillna(0).values
    y_te = df_test["y"].values
    p_mk_te = np.clip(df_test["pm_p"].values, 1e-3, 1 - 1e-3)

    # Fit on val (TabPFN, primary deployed model)
    print("\nfitting TabPFN on Sample 1...", file=sys.stderr)
    from tabpfn import TabPFNClassifier
    model = TabPFNClassifier(device="cpu",
                              ignore_pretraining_limits=True).fit(X_train, y_train)
    p_val_raw = model.predict_proba(X_val)[:, 1]
    iso = IsotonicRegression(out_of_bounds="clip").fit(p_val_raw, y_val)
    p_val_cal = np.clip(iso.predict(p_val_raw), 1 - CAP, CAP)
    a, g, a_lo, a_hi = fit_alpha_gamma(p_val_cal, p_mk_val, y_val)
    p_te_raw = model.predict_proba(X_te)[:, 1]
    p_te_cal = np.clip(iso.predict(p_te_raw), 1 - CAP, CAP)
    p_blend = np.clip(
        expit(a * logit(p_te_cal) + g * logit(p_mk_te)),
        1e-3, 1 - 1e-3,
    )

    rho2_market, rho2_blend, drho2, _ = compute_delta_rho2(
        p_mk_te, p_blend, y_te)
    rho2_solo = _rho2(p_te_cal, y_te,
                       -(y_te.mean() * np.log(np.clip(y_te.mean(), 1e-9, 1-1e-9))
                         + (1-y_te.mean()) * np.log(np.clip(1-y_te.mean(),
                                                            1e-9, 1-1e-9))))

    print(f"\n{'='*78}", file=sys.stderr)
    print(f"v18 TabPFN summary on test (n={len(y_te)}):", file=sys.stderr)
    print(f"  α = {a:+.3f} [CI {a_lo:+.3f}, {a_hi:+.3f}]   γ = {g:+.3f}",
          file=sys.stderr)
    print(f"  ρ² market={rho2_market:.4f}  solo={rho2_solo:.4f}  "
          f"blend={rho2_blend:.4f}", file=sys.stderr)
    print(f"  Δρ² = {drho2:+.4f}", file=sys.stderr)

    # === DIAGNOSTIC 1: Overall calibration tables (Benter Tables 1, 2, 5) ===
    print(f"\n{'='*78}", file=sys.stderr)
    print("DIAGNOSTIC 1 — Overall calibration (Benter Tables 1, 2, 5):",
          file=sys.stderr)
    print('=' * 78, file=sys.stderr)
    calibration_table(p_mk_te, y_te, "Table 1: PM market alone")
    calibration_table(p_te_cal, y_te, "Table 2: model solo (calibrated)")
    calibration_table(p_blend, y_te, "Table 5: combined blend")

    # === DIAGNOSTIC 2: Spread / informativeness ===
    print(f"\n{'='*78}", file=sys.stderr)
    print("DIAGNOSTIC 2 — Spread / informativeness (Benter p.188):",
          file=sys.stderr)
    print('=' * 78, file=sys.stderr)
    spread_metric(p_mk_te, p_te_cal, p_blend)

    # === DIAGNOSTIC 3: Kelly fraction sweep ===
    print(f"\n{'='*78}", file=sys.stderr)
    print("DIAGNOSTIC 3 — Kelly fraction sweep (Benter recommends 1/2 or 1/3):",
          file=sys.stderr)
    print('=' * 78, file=sys.stderr)
    kelly_sweep(p_blend, p_mk_te, y_te)
    return 0


if __name__ == "__main__":
    sys.exit(main())
