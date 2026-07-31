#!/usr/bin/env python3
"""Calibration-method shootout for the v18 blend output.

Problem: v18's full-validation diagnostic showed a residual miscalibration
in the [0.30-0.40] probability bin (Z=+2.24 — actuals are ~50% when blend
says ~34%). The Benter blend (α/γ logit-pool) is doing most of the work
but leaving a non-trivial bin off.

Shootout: re-calibrate the blend output via 4 different methods and pick
the one that best improves Δρ² + calibration without overfitting.

Methods:
    v18  baseline           : no post-blend calibration (deployed)
    v19a iso(blend)         : second-pass isotonic regression on val
    v19b Platt              : logistic regression with logit(p_blend)
                              as single feature
    v19c temperature        : minimize NLL over a single T parameter,
                              output expit(logit(p_blend) / T)
    v19d beta calibration   : 3-parameter Kull et al. beta calibration

For each: report Δρ², |Z| max bin, mean |Z|, n_miscalib_bins.

Note on leak: all post-blend calibrations are fit on FULL val (337 rows)
which has already been used to fit iso(solo) and α/γ. This is technically
triple-dipping val. For honest forward estimate, the post-blend method
should be tested on a held-out slice — out of scope here. Treat results
as upper-bound on improvement.
"""

from __future__ import annotations

import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize, minimize_scalar
from scipy.special import expit, logit
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))

from compare_models import build_dataframe  # noqa: E402
from walk_forward import (  # noqa: E402
    add_pm_prices, add_rapm_lineup_features, get_features, neg_ll, CAP,
)
from build_darko_features import add_darko_lineup_features  # noqa: E402
from build_kf_features import add_kf_features  # noqa: E402
from benter_seasonal_eval import (  # noqa: E402
    fit_alpha_gamma, kelly_pnl, compute_delta_rho2, _rho2,
)

warnings.filterwarnings("ignore")


def calibrate_iso(p_val: np.ndarray, y_val: np.ndarray, p_te: np.ndarray
                   ) -> np.ndarray:
    """v19a: second-pass isotonic regression on val blend, applied to test."""
    iso = IsotonicRegression(out_of_bounds="clip").fit(p_val, y_val)
    return np.clip(iso.predict(p_te), 1 - CAP, CAP)


def calibrate_platt(p_val: np.ndarray, y_val: np.ndarray, p_te: np.ndarray
                     ) -> np.ndarray:
    """v19b: Platt scaling. Fit logistic regression with logit(p_blend) as
    single feature, output sigmoid. Equivalent to fitting a single-variable
    second-stage logit on the blend."""
    X = logit(np.clip(p_val, 1e-9, 1 - 1e-9)).reshape(-1, 1)
    lr = LogisticRegression(C=1e9).fit(X, y_val)
    Xt = logit(np.clip(p_te, 1e-9, 1 - 1e-9)).reshape(-1, 1)
    return np.clip(lr.predict_proba(Xt)[:, 1], 1 - CAP, CAP)


def calibrate_temperature(p_val: np.ndarray, y_val: np.ndarray,
                           p_te: np.ndarray) -> np.ndarray:
    """v19c: Temperature scaling. Fit single T to minimize NLL on val,
    output expit(logit(p) / T). Smoother than iso, avoids overfitting on
    bin boundaries."""
    lp_val = logit(np.clip(p_val, 1e-9, 1 - 1e-9))

    def nll(t):
        if t <= 0:
            return 1e9
        p = expit(lp_val / t)
        return -np.mean(y_val * np.log(np.clip(p, 1e-9, 1-1e-9))
                          + (1-y_val) * np.log(np.clip(1-p, 1e-9, 1-1e-9)))

    res = minimize_scalar(nll, bounds=(0.1, 10.0), method="bounded")
    T = float(res.x)
    print(f"    [temperature] fit T = {T:.4f}", file=sys.stderr)
    lp_te = logit(np.clip(p_te, 1e-9, 1 - 1e-9))
    return np.clip(expit(lp_te / T), 1 - CAP, CAP)


def calibrate_beta(p_val: np.ndarray, y_val: np.ndarray, p_te: np.ndarray
                    ) -> np.ndarray:
    """v19d: Beta calibration (Kull et al. 2017). Three parameters a, b, c
    fit by:
        z = a*log(p) - b*log(1-p) + c
        p_calibrated = expit(z)
    More flexible than Platt, less greedy than iso.
    """
    p_val_c = np.clip(p_val, 1e-9, 1 - 1e-9)
    log_p = np.log(p_val_c)
    log_1mp = np.log(1 - p_val_c)
    X = np.column_stack([log_p, -log_1mp])
    lr = LogisticRegression(C=1e9, fit_intercept=True).fit(X, y_val)
    p_te_c = np.clip(p_te, 1e-9, 1 - 1e-9)
    Xt = np.column_stack([np.log(p_te_c), -np.log(1 - p_te_c)])
    return np.clip(lr.predict_proba(Xt)[:, 1], 1 - CAP, CAP)


def calibration_stats(p: np.ndarray, y: np.ndarray) -> tuple[float, float, int]:
    """Returns (max |Z|, mean |Z|, count of |Z|>2 bins) over decile bins."""
    bins = [(0.0, 0.10), (0.10, 0.20), (0.20, 0.30), (0.30, 0.40),
            (0.40, 0.50), (0.50, 0.60), (0.60, 0.70), (0.70, 0.80),
            (0.80, 0.90), (0.90, 1.001)]
    zs = []
    n_sig = 0
    for lo, hi in bins:
        m = (p >= lo) & (p < hi)
        n = int(m.sum())
        if n < 5:
            continue
        exp = float(p[m].mean())
        act = float(y[m].mean())
        if 0 < exp < 1:
            z = (act - exp) * np.sqrt(n / (exp * (1 - exp)))
            zs.append(abs(z))
            if abs(z) > 2.0:
                n_sig += 1
    return (max(zs) if zs else 0.0,
            float(np.mean(zs)) if zs else 0.0,
            n_sig)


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
    df_train = df[df["season"].isin([2019, 2020, 2021, 2022, 2023])].reset_index(drop=True)
    df_val = df[(df["season"] == 2024) & df["pm_p"].notna()].sort_values("date_dt").reset_index(drop=True)
    df_test = df[(df["season"] == 2025) & df["pm_p"].notna()].sort_values("date_dt").reset_index(drop=True)

    X_train = df_train[features].fillna(0).values
    y_train = df_train["y"].values
    X_val = df_val[features].fillna(0).values
    y_val = df_val["y"].values
    p_mk_val = np.clip(df_val["pm_p"].values, 1e-3, 1 - 1e-3)
    X_te = df_test[features].fillna(0).values
    y_te = df_test["y"].values
    p_mk_te = np.clip(df_test["pm_p"].values, 1e-3, 1 - 1e-3)

    print(f"  train {len(df_train)}  val {len(df_val)}  test {len(df_test)}",
          file=sys.stderr)

    # === Standard v18 pipeline up to blend ===
    print("\nfitting TabPFN ...", file=sys.stderr)
    from tabpfn import TabPFNClassifier
    model = TabPFNClassifier(device="cpu",
                              ignore_pretraining_limits=True).fit(X_train, y_train)
    p_val_raw = model.predict_proba(X_val)[:, 1]
    iso_solo = IsotonicRegression(out_of_bounds="clip").fit(p_val_raw, y_val)
    p_val_cal = np.clip(iso_solo.predict(p_val_raw), 1 - CAP, CAP)
    a, g, a_lo, a_hi = fit_alpha_gamma(p_val_cal, p_mk_val, y_val)
    p_te_raw = model.predict_proba(X_te)[:, 1]
    p_te_cal = np.clip(iso_solo.predict(p_te_raw), 1 - CAP, CAP)
    p_blend_te = np.clip(
        expit(a * logit(p_te_cal) + g * logit(p_mk_te)), 1e-3, 1 - 1e-3)
    p_blend_val = np.clip(
        expit(a * logit(p_val_cal) + g * logit(p_mk_val)), 1e-3, 1 - 1e-3)

    print(f"\nα = {a:+.3f} (CI [{a_lo:+.3f}, {a_hi:+.3f}])  γ = {g:+.3f}",
          file=sys.stderr)

    # === Compare 5 methods ===
    methods = {
        "v18 baseline (no post)": p_blend_te,  # untouched
        "v19a iso(blend)": calibrate_iso(p_blend_val, y_val, p_blend_te),
        "v19b Platt": calibrate_platt(p_blend_val, y_val, p_blend_te),
        "v19c temperature": calibrate_temperature(p_blend_val, y_val, p_blend_te),
        "v19d beta": calibrate_beta(p_blend_val, y_val, p_blend_te),
    }

    print(f"\n{'='*88}", file=sys.stderr)
    print(f"{'method':<30} {'Δρ²':>9} {'ρ²_blend':>9} "
          f"{'log-loss':>9} {'maxZ':>6} {'meanZ':>6} {'#sig':>5}",
          file=sys.stderr)
    print('=' * 88, file=sys.stderr)
    for label, p_final in methods.items():
        rho2_mk, rho2_bl, drho2, _ = compute_delta_rho2(
            p_mk_te, p_final, y_te)
        ll = log_loss(y_te, p_final)
        max_z, mean_z, n_sig = calibration_stats(p_final, y_te)
        print(f"{label:<30} {drho2:>+9.4f} {rho2_bl:>9.4f} "
              f"{ll:>9.4f} {max_z:>6.2f} {mean_z:>6.2f} {n_sig:>5}",
              file=sys.stderr)

    # === Best method's calibration table ===
    print(f"\n{'='*88}", file=sys.stderr)
    print("Calibration tables for each method (only printing bins with n>=5):",
          file=sys.stderr)
    print('=' * 88, file=sys.stderr)
    bins = [(0.0, 0.10), (0.10, 0.20), (0.20, 0.30), (0.30, 0.40),
            (0.40, 0.50), (0.50, 0.60), (0.60, 0.70), (0.70, 0.80),
            (0.80, 0.90), (0.90, 1.001)]
    for label, p_final in methods.items():
        print(f"\n  {label}", file=sys.stderr)
        print(f"    {'range':<12} {'n':>5} {'exp':>7} {'act':>7} {'Z':>6}  flag",
              file=sys.stderr)
        for lo, hi in bins:
            m = (p_final >= lo) & (p_final < hi)
            n = int(m.sum())
            if n < 5:
                continue
            exp = float(p_final[m].mean())
            act = float(y_te[m].mean())
            if 0 < exp < 1:
                z = (act - exp) * np.sqrt(n / (exp * (1 - exp)))
            else:
                z = 0.0
            flag = "*" if abs(z) > 2.0 else ""
            print(f"    {f'{lo:.2f}-{hi:.2f}':<12} {n:>5} {exp:>7.3f} "
                  f"{act:>7.3f} {z:>+6.2f}  {flag}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
