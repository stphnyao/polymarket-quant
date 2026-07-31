#!/usr/bin/env python3
"""Cross-market eval: fit iso + α/γ on DraftKings closing odds (where we
have many years of data), then evaluate Δρ² on Polymarket (the test market
we actually trade).

Why: PM coverage starts mid-2024-25 → only ~685 PM-covered home rows total.
Splitting that for val + test gave noisy α/γ. DK has clean coverage 2018-2022
(~1700 home rows) which lets us fit α/γ on a much larger sample, then walk
forward on PM.

Hypothesis:
- α should transfer (model carries info beyond either market)
- γ may differ (DK has bigger vig; institutional vs PM order-book) — risk
  factor we'll observe

Partition:
- Sample 1 (train fundamental): 2019-20, 2020-21, 2021-22 home rows (~1014)
- Sample 2 (val on DK): 2022-23 home rows with vegas_p (~392)
- Sample 3 (test on PM): 2024-25 + 2025-26 PM-covered home rows (~685)

Skips 2023-24 entirely (no DK, no PM coverage).

Reports Δρ² (Benter's primary metric) on PM with bootstrap CI, alongside
α gate, γ value, and the usual log-loss / brier / Sharpe diagnostics.
"""

from __future__ import annotations

import sys
import time
import warnings
from pathlib import Path

import catboost as cb
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit, logit
from sklearn.isotonic import IsotonicRegression
from sklearn.metrics import log_loss

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))

from compare_models import build_dataframe  # noqa: E402
from walk_forward import (  # noqa: E402
    add_pm_prices, add_rapm_lineup_features, get_features,
    kelly, neg_ll, CAP,
)
from build_darko_features import add_darko_lineup_features  # noqa: E402
from build_kf_features import add_kf_features  # noqa: E402
from benter_seasonal_eval import (  # noqa: E402
    fit_alpha_gamma, kelly_pnl,
    compute_delta_rho2, bootstrap_delta_rho2, _rho2,
)

warnings.filterwarnings("ignore")


def fit_tabpfn(X, y):
    from tabpfn import TabPFNClassifier
    return TabPFNClassifier(device="cpu",
                            ignore_pretraining_limits=True).fit(X, y)


def fit_catboost(X, y):
    return cb.CatBoostClassifier(
        iterations=400, learning_rate=0.03, depth=4,
        l2_leaf_reg=5, verbose=False).fit(X, y)


def _season_year(t: pd.Timestamp) -> int:
    return t.year if t.month >= 10 else t.year - 1


def main() -> int:
    print("building features ...", file=sys.stderr)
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

    df_train = df[df["season"].isin([2019, 2020, 2021])].reset_index(drop=True)
    df_val = df[(df["season"] == 2022) & df["vegas_p"].notna()] \
                .sort_values("date_dt").reset_index(drop=True)
    df_test = df[df["season"].isin([2024, 2025]) & df["pm_p"].notna()] \
                 .sort_values("date_dt").reset_index(drop=True)

    print(f"  train (2019-2021):       {len(df_train):>4} rows",
          file=sys.stderr)
    print(f"  val   (2022-23, DK):     {len(df_val):>4} rows",
          file=sys.stderr)
    print(f"  test  (2024-25+2025-26, PM): {len(df_test):>4} rows",
          file=sys.stderr)

    X_train = df_train[features].fillna(0).values
    y_train = df_train["y"].values
    X_val = df_val[features].fillna(0).values
    y_val = df_val["y"].values
    p_dk_val = np.clip(df_val["vegas_p"].values, 1e-3, 1 - 1e-3)
    X_te = df_test[features].fillna(0).values
    y_te = df_test["y"].values
    p_mk_te = np.clip(df_test["pm_p"].values, 1e-3, 1 - 1e-3)

    results = {}
    for label, fit_fn in [("catboost", fit_catboost), ("tabpfn", fit_tabpfn)]:
        print(f"\n{'='*66}\n{label.upper()} (fit on DK, test on PM)\n"
              f"{'='*66}", file=sys.stderr)
        t0 = time.time()
        model = fit_fn(X_train, y_train)
        fit_s = time.time() - t0
        # Iso on val (using DK as market context — model knows nothing of
        # market here, just calibrating its own raw probs to outcomes)
        p_val_raw = model.predict_proba(X_val)[:, 1]
        iso = IsotonicRegression(out_of_bounds="clip").fit(p_val_raw, y_val)
        p_val_cal = np.clip(iso.predict(p_val_raw), 1 - CAP, CAP)
        # α/γ fit on val with DK as market
        a, g, a_lo, a_hi = fit_alpha_gamma(p_val_cal, p_dk_val, y_val)
        # Predict on test
        p_te_raw = model.predict_proba(X_te)[:, 1]
        p_te_cal = np.clip(iso.predict(p_te_raw), 1 - CAP, CAP)
        # Blend with PM (using α/γ fit from DK)
        p_blend = np.clip(
            expit(a * logit(p_te_cal) + g * logit(p_mk_te)),
            1e-3, 1 - 1e-3,
        )
        ll_market = log_loss(y_te, p_mk_te)
        ll_solo = log_loss(y_te, p_te_cal)
        ll_blend = log_loss(y_te, p_blend)
        rho2_market, rho2_blend, drho2, _ = compute_delta_rho2(
            p_mk_te, p_blend, y_te)
        rho2_solo = _rho2(p_te_cal, y_te,
                          -(y_te.mean() * np.log(np.clip(y_te.mean(), 1e-9, 1-1e-9))
                            + (1-y_te.mean()) * np.log(np.clip(1-y_te.mean(), 1e-9, 1-1e-9))))
        drho2_lo, drho2_hi = bootstrap_delta_rho2(p_mk_te, p_blend, y_te)
        trades, ret_pct = kelly_pnl(p_blend, p_mk_te, y_te)

        results[label] = {
            "alpha": a, "alpha_lo": a_lo, "alpha_hi": a_hi, "gamma": g,
            "gate": "PASS" if (a_lo > 0 or a_hi < 0) else "FAIL",
            "ll_market": ll_market, "ll_solo": ll_solo, "ll_blend": ll_blend,
            "rho2_market": rho2_market, "rho2_solo": rho2_solo,
            "rho2_blend": rho2_blend, "delta_rho2": drho2,
            "delta_rho2_lo": drho2_lo, "delta_rho2_hi": drho2_hi,
            "trades": trades, "ret_pct": ret_pct, "fit_seconds": fit_s,
        }
        print(f"  α = {a:+.3f} (CI [{a_lo:+.3f}, {a_hi:+.3f}])  gate "
              f"{results[label]['gate']}", file=sys.stderr)
        print(f"  γ = {g:+.3f}", file=sys.stderr)
        print(f"  Δρ² = {drho2:+.4f}  (95% CI [{drho2_lo:+.4f}, "
              f"{drho2_hi:+.4f}])", file=sys.stderr)
        print(f"  ρ² market={rho2_market:.4f}  solo={rho2_solo:.4f}  "
              f"blend={rho2_blend:.4f}", file=sys.stderr)
        rets = [t["pnl"] / t["stake"] for t in trades]
        sharpe = (np.mean(rets) / np.std(rets) * np.sqrt(82)
                  if rets and np.std(rets) > 0 else 0.0)
        wr = np.mean([t["won"] for t in trades]) if trades else 0.0
        pnl_per_d = sum(t["pnl"] for t in trades) / sum(t["stake"] for t in trades) \
                        if trades else 0.0
        print(f"  PM trades: {len(trades)}  win {wr:.1%}  pnl/$ "
              f"{pnl_per_d:+.4f}  Sharpe×√82 {sharpe:+.3f}  ret {ret_pct:+.1f}%",
              file=sys.stderr)

    # Comparison block
    print(f"\n{'='*66}\nDK-val → PM-test  (n_test = {len(df_test)})\n"
          f"{'='*66}", file=sys.stderr)
    print(f'{"":15} {"catboost":>11} {"tabpfn":>11}', file=sys.stderr)
    for k, fmt in [
        ("alpha", "{:+.3f}"), ("alpha_lo", "{:+.3f}"), ("alpha_hi", "{:+.3f}"),
        ("gamma", "{:+.3f}"), ("gate", "{}"),
        ("delta_rho2", "{:+.4f}"), ("delta_rho2_lo", "{:+.4f}"),
        ("delta_rho2_hi", "{:+.4f}"),
        ("rho2_market", "{:.4f}"), ("rho2_blend", "{:.4f}"),
        ("ret_pct", "{:+.1f}%"),
    ]:
        cb_v = fmt.format(results["catboost"][k])
        tp_v = fmt.format(results["tabpfn"][k])
        print(f"  {k:<14} {cb_v:>11} {tp_v:>11}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
