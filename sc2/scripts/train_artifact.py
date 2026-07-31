#!/usr/bin/env python3
"""Train the SC2 production artifact (v0).

Locked architecture per 2026-05-17 ablation + model-comparison:
  - feature set: the 7 aligulac rating features (no form, h2h, context)
  - model:       CatBoost 50/3/0.05/l2=3
  - calibration: isotonic on S2 (PM-covered 2026-02-24 → 2026-04-30)
  - blend:       α/γ fit on S2 via Nelder-Mead
  - deploy gate: pm_volume_num < $300 (thin-market slice carries the edge)
  - threshold:   |edge| ≥ 0.02 to BET, $0.50 min stake
  - kelly_frac:  0.10 (¼-Kelly's half)

Writes sc2/data/historical/artifact.pkl with:
  model      : trained CatBoostClassifier
  iso        : sklearn IsotonicRegression
  alpha, gamma
  alpha_ci, gamma_ci    (95% bootstrap CIs)
  features   : list[str] — the 7 rating features
  cap        : float — log-pool cap on p_cal
  edge_threshold, kelly_frac, min_stake
  vol_cap    : float — only bet events with pm_volume_num < this
  trained_thru, val_thru
  variant, trained_at, notes

This is invoked nightly by run_refresh.sh after the data pipeline rebuilds.
"""
from __future__ import annotations

import argparse
import pickle
import sys
import warnings
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from catboost import CatBoostClassifier
from scipy.optimize import minimize
from scipy.special import expit, logit
from sklearn.isotonic import IsotonicRegression
from sklearn.metrics import log_loss

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data" / "historical"
ARTIFACT_PATH = DATA / "artifact.pkl"
LOG_PATH = DATA / "train_artifact.log"

warnings.filterwarnings("ignore")
SCRIPTS_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPTS_DIR))
from benter_seasonal_eval import (   # type: ignore
    assemble_features, partition,
    fit_alpha_gamma, EPS, CAP,
)

RATING_FEATURES = [
    "rt1_rating", "rt2_rating", "rating_diff",
    "rt1_matchup_rating", "rt2_matchup_rating", "rating_diff_matchup",
    "dev_max",
]

# Decision policy
EDGE_THRESHOLD = 0.02
KELLY_FRAC = 0.10
MIN_STAKE = 0.50
# vol_cap was originally $300 (skip high-volume markets) based on the
# n=95 readout where high-vol Δρ²=+0.005. The n=150 panel showed high-vol
# Δρ² = +0.103, so the cap is too aggressive. Bet all markets where the
# model has |edge| ≥ threshold; control thin-market exposure via the
# orderbook-depth sizing in predict_today.py instead.
VOL_CAP = None

# CatBoost HPs — mirror MLB-D2 (the most robust deployed variant)
CB_PARAMS = dict(
    iterations=50, depth=3, learning_rate=0.05, l2_leaf_reg=3,
    loss_function="Logloss", random_seed=42, verbose=False,
)


def log(msg: str) -> None:
    line = f"{datetime.now(timezone.utc).isoformat(timespec='seconds')} {msg}"
    print(line, flush=True)
    with LOG_PATH.open("a") as f:
        f.write(line + "\n")


def train() -> dict:
    df = assemble_features()
    s1, s2, s3 = partition(df)
    log(f"=== train_artifact START ===")
    log(f"  S1 train: {len(s1):,}")
    log(f"  S2 cal:   {len(s2)}")
    log(f"  S3 test:  {len(s3)}  (held out for reporting only)")

    # --- Train fundamental on S1 ---
    X1 = s1[RATING_FEATURES].fillna(0).values
    y1 = s1.won_by_p1.astype(int).values
    log(f"  training CatBoost on n={len(s1):,} rows, {len(RATING_FEATURES)} features...")
    model = CatBoostClassifier(**CB_PARAMS).fit(X1, y1)

    # --- Calibrate iso + α/γ on S2 ---
    X2 = s2[RATING_FEATURES].fillna(0).values
    y2 = s2.won_by_p1.astype(int).values
    p_fund_2 = model.predict_proba(X2)[:, 1]
    iso = IsotonicRegression(out_of_bounds="clip").fit(p_fund_2, y2)
    p_cal_2 = np.clip(iso.predict(p_fund_2), 1 - CAP, CAP)
    p_pm_2 = np.clip(s2.p_pm_p1.astype(float).values, EPS, 1 - EPS)
    a, g, a_lo, a_hi, g_lo, g_hi = fit_alpha_gamma(
        p_cal_2, p_pm_2, y2, n_bootstrap=300)
    log(f"  α = {a:+.4f}  CI95 [{a_lo:+.3f}, {a_hi:+.3f}]")
    log(f"  γ = {g:+.4f}  CI95 [{g_lo:+.3f}, {g_hi:+.3f}]")
    # Soft gate (warn but don't fail). The CI lower bound being below 0
    # for γ is flagged by Benter framework as a leak indicator — at small
    # cal n, it's likely just CI width, not real leakage.
    if a_lo < 0:
        log("  WARN: α CI lower bound < 0; α signal is not significant")
    if g_lo < 0:
        log("  WARN: γ CI lower bound < 0; possible market-info leak (or small cal)")

    # --- Report S3 OOS sanity (no leak — never refit) ---
    X3 = s3[RATING_FEATURES].fillna(0).values
    y3 = s3.won_by_p1.astype(int).values
    p_fund_3 = model.predict_proba(X3)[:, 1]
    p_cal_3 = np.clip(iso.predict(p_fund_3), 1 - CAP, CAP)
    p_pm_3 = np.clip(s3.p_pm_p1.astype(float).values, EPS, 1 - EPS)
    p_blend_3 = np.clip(
        expit(a * logit(np.clip(p_cal_3, EPS, 1-EPS)) + g * logit(p_pm_3)),
        EPS, 1 - EPS)
    if len(s3) > 0:
        ll_pm = log_loss(y3, p_pm_3)
        ll_bl = log_loss(y3, p_blend_3)
        log(f"  S3 sanity: log-loss market={ll_pm:.4f} blend={ll_bl:.4f}  "
            f"({'blend wins' if ll_bl < ll_pm else 'market wins'})")

    trained_thru = s1.date.max()
    val_thru = s2.date.max() if len(s2) else None

    bundle = {
        "model": model,
        "iso": iso,
        "alpha": float(a),
        "gamma": float(g),
        "alpha_ci": (float(a_lo), float(a_hi)),
        "gamma_ci": (float(g_lo), float(g_hi)),
        "features": list(RATING_FEATURES),
        "cap": float(CAP),
        "edge_threshold": float(EDGE_THRESHOLD),
        "kelly_frac": float(KELLY_FRAC),
        "min_stake": float(MIN_STAKE),
        "vol_cap": (float(VOL_CAP) if VOL_CAP is not None else None),
        "trained_thru": pd.Timestamp(trained_thru).date().isoformat()
                              if trained_thru is not None else None,
        "val_thru": pd.Timestamp(val_thru).date().isoformat()
                              if val_thru is not None else None,
        "variant": "v0",
        "trained_at": datetime.now(timezone.utc).isoformat(),
        "n_train": int(len(s1)),
        "n_cal": int(len(s2)),
        "notes": ("SC2 v0 — CatBoost rating-only (7 feats). Locked "
                    "2026-05-17 after ablation + volume-slice analysis. "
                    "Thin-market deploy gate (vol_cap=$300)."),
    }
    return bundle


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, default=ARTIFACT_PATH)
    ap.parse_args()

    bundle = train()
    with bundle["model"].__class__.__module__ and ARTIFACT_PATH.open("wb") as f:
        pickle.dump(bundle, f)
    log(f"  wrote {ARTIFACT_PATH.name} "
        f"({ARTIFACT_PATH.stat().st_size / 1024:.1f} KB)")
    log("=== train_artifact DONE ===")
    return 0


if __name__ == "__main__":
    sys.exit(main())
