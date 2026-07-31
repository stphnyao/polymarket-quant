#!/usr/bin/env python3
"""Walk-forward eval over 2025+2026 PM-covered slice with multi-seed
TabPFN ensemble.

The per-season Sample 1/2/3 partition gave us n_test=1,102 (2025 H2),
which puts the Δρ² detection floor at ±0.009 — wider than the realistic
+0.001..+0.005 ceiling for closing-line MLB markets. Walk-forward
expands test n to ~2,000 by:

  1. Train fundamental TabPFN on 2019-2024 (one fit per seed).
  2. Sort all 2025+2026 PM-covered home rows chronologically.
  3. For each calendar month (forward window):
       cal = ALL prior PM-covered games before this month
       refit iso + α/γ on cal
       blend(test) = expit(α·logit(p_te_cal) + γ·logit(p_pm))
  4. Concatenate all monthly blends + compute aggregate Δρ²
     with bootstrap CI on the full ~2,000-row test.

Per-month metrics also reported for stability check.

Run:
    python3 mlb/scripts/walk_forward_eval.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import expit, logit
from sklearn.isotonic import IsotonicRegression
from sklearn.metrics import log_loss
from tabpfn import TabPFNClassifier

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data" / "historical"
sys.path.insert(0, str(ROOT / "scripts"))
import benter_seasonal_eval as ev  # noqa: E402

CAP = 0.90
SEEDS = (42, 7, 99)
SUBSAMPLE = 1500
MIN_CAL_GAMES = 600  # need this many prior games before first eval window


def main() -> int:
    print("preparing dataframe ...", file=sys.stderr)
    g = ev._prep_dataframe()

    train_full = g[g.season.isin(range(2019, 2025))].dropna(
        subset=["prev_pythag_winpct", "opp_prev_pythag_winpct"]).copy()
    pm = g[(g.season.isin([2025, 2026])) & g.pm_p.notna()].copy()
    pm = pm.sort_values(["game_date", "gamePk"]).reset_index(drop=True)

    print(f"  train: {len(train_full)}  walk-forward slice: {len(pm)}",
          file=sys.stderr)
    print(f"  date range: {pm.game_date.min().date()} → "
          f"{pm.game_date.max().date()}", file=sys.stderr)

    feats = ev.get_features()
    print(f"  features: {len(feats)}", file=sys.stderr)

    X_tr_full = train_full[feats].fillna(0).values
    y_tr_full = train_full["y"].values

    # Pre-train one TabPFN per seed (fundamental, predicts the same X)
    print(f"\nTraining {len(SEEDS)} TabPFN models ...", file=sys.stderr)
    models = []
    for s in SEEDS:
        rng = np.random.default_rng(s)
        idx = rng.choice(len(train_full), SUBSAMPLE, replace=False)
        m = TabPFNClassifier(device="cpu", ignore_pretraining_limits=True)
        m.fit(X_tr_full[idx], y_tr_full[idx])
        models.append(m)
        print(f"  seed={s}: fit on {SUBSAMPLE} rows", file=sys.stderr)

    # Predict ALL PM-covered rows once per seed; we'll average for ensemble
    print(f"\nPredicting {len(pm)} PM rows × {len(SEEDS)} seeds ...",
          file=sys.stderr)
    X_pm = pm[feats].fillna(0).values
    p_pm_per_seed = np.array([m.predict_proba(X_pm)[:, 1] for m in models])
    p_pm_raw = p_pm_per_seed.mean(axis=0)
    print(f"  done: ensemble p shape {p_pm_raw.shape}", file=sys.stderr)

    # Walk-forward by month
    pm["ym"] = pm.game_date.dt.to_period("M").astype(str)
    pm["p_raw"] = p_pm_raw
    pm["y"] = pm["y"].astype(int)
    p_mk = np.clip(pm["pm_p"].values, 1e-3, 1 - 1e-3)

    months = sorted(pm.ym.unique())
    print(f"\nMonths: {months}", file=sys.stderr)

    cum_blend = np.full(len(pm), np.nan)
    cum_solo_cal = np.full(len(pm), np.nan)
    monthly = []

    print(f"\n{'month':<8} {'n_cal':>6} {'n_te':>5} {'α':>8} {'γ':>7} "
          f"{'ll_mk':>7} {'ll_bl':>7} {'Δρ²':>8}",
          file=sys.stderr)
    print("-" * 70, file=sys.stderr)

    for i, mo in enumerate(months):
        cal_mask = pm.ym.isin(months[:i])
        te_mask = pm.ym == mo
        n_cal = int(cal_mask.sum())
        n_te = int(te_mask.sum())
        if n_cal < MIN_CAL_GAMES or n_te < 30:
            print(f"  {mo:<8} {n_cal:>6} {n_te:>5}  (skipped: insufficient)",
                  file=sys.stderr)
            continue

        cal_idx = np.where(cal_mask)[0]
        te_idx = np.where(te_mask)[0]
        p_cal_raw = pm["p_raw"].values[cal_idx]
        y_cal = pm["y"].values[cal_idx]
        p_mk_cal = p_mk[cal_idx]
        p_te_raw = pm["p_raw"].values[te_idx]
        y_te = pm["y"].values[te_idx]
        p_mk_te = p_mk[te_idx]

        iso = IsotonicRegression(out_of_bounds="clip").fit(p_cal_raw, y_cal)
        p_cal_cal = np.clip(iso.predict(p_cal_raw), 1 - CAP, CAP)
        a, gm, *_ = ev.fit_alpha_gamma(p_cal_cal, p_mk_cal, y_cal,
                                       n_bootstrap=50)
        p_te_cal = np.clip(iso.predict(p_te_raw), 1 - CAP, CAP)
        p_blend = np.clip(expit(a * logit(p_te_cal) + gm * logit(p_mk_te)),
                          1e-3, 1 - 1e-3)

        cum_blend[te_idx] = p_blend
        cum_solo_cal[te_idx] = p_te_cal

        ll_mk = log_loss(y_te, p_mk_te)
        ll_bl = log_loss(y_te, p_blend)
        _, _, drho2, _ = ev.compute_delta_rho2(p_mk_te, p_blend, y_te)
        monthly.append({"ym": mo, "n_cal": n_cal, "n_te": n_te,
                        "alpha": a, "gamma": gm,
                        "ll_mk": ll_mk, "ll_bl": ll_bl, "drho2": drho2})
        print(f"  {mo:<8} {n_cal:>6} {n_te:>5} {a:>+7.3f} {gm:>+6.3f} "
              f"{ll_mk:>7.4f} {ll_bl:>7.4f} {drho2:>+8.4f}",
              file=sys.stderr)

    # Aggregate
    keep = ~np.isnan(cum_blend)
    p_blend_agg = cum_blend[keep]
    p_solo_agg = cum_solo_cal[keep]
    y_agg = pm["y"].values[keep]
    p_mk_agg = p_mk[keep]

    print(f"\n{'='*70}\nAGGREGATE WALK-FORWARD ({len(p_blend_agg)} test games)\n"
          f"{'='*70}")
    ll_mk = log_loss(y_agg, p_mk_agg)
    ll_solo = log_loss(y_agg, p_solo_agg)
    ll_bl = log_loss(y_agg, p_blend_agg)
    rho2_mk, rho2_bl, drho2, _ = ev.compute_delta_rho2(p_mk_agg, p_blend_agg, y_agg)
    drho2_lo, drho2_hi = ev.bootstrap_delta_rho2(
        p_mk_agg, p_blend_agg, y_agg, n_boot=1000)
    print(f"  log-loss:  market={ll_mk:.4f}  solo={ll_solo:.4f}  blend={ll_bl:.4f}")
    print(f"  Δρ² = {drho2:+.4f}  [95% CI {drho2_lo:+.4f}, {drho2_hi:+.4f}]")
    print(f"  ρ²(mk)={rho2_mk:.4f}  ρ²(bl)={rho2_bl:.4f}")

    # Per-month aggregate
    df_m = pd.DataFrame(monthly)
    print(f"\nMonthly Δρ² stability (mean={df_m.drho2.mean():+.4f}, "
          f"std={df_m.drho2.std():.4f}, range=[{df_m.drho2.min():+.4f}, "
          f"{df_m.drho2.max():+.4f}])")
    return 0


if __name__ == "__main__":
    sys.exit(main())
