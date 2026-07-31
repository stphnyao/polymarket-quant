#!/usr/bin/env python3
"""Train v8 LightGBM + fit iso + α/γ on cal, save production bundle.

This is the "train once, calibrate once, deploy" pipeline. The
locked policy from project_lol_v9_cadence_sweep:

  - Training spec: patch-recent-balanced (trailing 12mo + 1/patch_count)
  - Initial train cutoff: 2025-09-01
  - Cal slice: 2025-09-01 → 2026-03-01 (~196 PM events)
  - Frozen iso + α/γ deployed without daily refit

Outputs:
  data/historical/production_artifact.pkl  — bundle with all components
  data/historical/production_metadata.json — human-readable metadata

The bundle includes everything predict_today.py needs:
  - LightGBM model
  - IsotonicRegression
  - alpha, gamma scalars
  - Feature column list
  - Training metadata (dates, n, etc.)

Run:
    python3 lol/scripts/build_production_artifact.py
    python3 lol/scripts/build_production_artifact.py --cal-end 2026-04-01
"""

from __future__ import annotations

import argparse
import json
import pickle
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import lightgbm as lgb
from scipy.optimize import minimize
from scipy.special import expit, logit
from sklearn.isotonic import IsotonicRegression

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data" / "historical"
LOG_PATH = DATA / "build_production_artifact.log"
sys.path.insert(0, str(ROOT / "scripts"))
from benter_seasonal_eval import load_pm, join_pm_to_series

# Locked production constants (per project_lol_v8_frozen_test + v9_cadence_sweep)
TRAIN_CUTOFF = "2025-09-01"      # data strictly before this trains the model
TRAIN_WINDOW_DAYS = 365           # trailing 12mo
PATCH_MIN_RECENT = 5              # drop patches with <5 trailing-window games
DEFAULT_CAL_END = "2026-03-01"
ISO_CAP = 0.90                    # cap iso output to [1-cap, cap]
EPS = 1e-9


def log(msg: str) -> None:
    line = f"{datetime.now(timezone.utc).isoformat(timespec='seconds')} {msg}"
    print(line, flush=True)
    with LOG_PATH.open("a") as f:
        f.write(line + "\n")


def fit_ag(p_solo: np.ndarray, p_mkt: np.ndarray,
            y: np.ndarray) -> tuple[float, float]:
    """Fit α/γ via Nelder-Mead minimization of log-loss."""
    lf = logit(np.clip(p_solo, EPS, 1 - EPS))
    lm = logit(np.clip(p_mkt, EPS, 1 - EPS))
    def neg_ll(params):
        a, g = params
        p = expit(a * lf + g * lm)
        p = np.clip(p, EPS, 1 - EPS)
        return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))
    res = minimize(neg_ll, [0.0, 1.0], method="Nelder-Mead",
                    options={"maxiter": 500, "xatol": 1e-5})
    return float(res.x[0]), float(res.x[1])


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--train-cutoff", default=TRAIN_CUTOFF)
    ap.add_argument("--cal-end", default=DEFAULT_CAL_END)
    args = ap.parse_args()

    log("=== build_production_artifact START ===")
    log(f"  train_cutoff = {args.train_cutoff}  cal_end = {args.cal_end}")

    fm = pd.read_parquet(DATA / "feature_matrix.parquet")
    fm["date"] = pd.to_datetime(fm["date"])
    cols = json.loads((DATA / "feature_cols.json").read_text())
    series_elo = pd.read_parquet(DATA / "series_elo.parquet")
    pm = load_pm()
    joined = join_pm_to_series(pm, series_elo).drop_duplicates(
        subset=["series_id"])
    fm = fm.merge(joined[["series_id", "p_a_pm"]],
                   on="series_id", how="left")
    X_all = fm[cols].fillna(0.0).astype(float).values
    y_all = fm["won_by_team_a"].astype(int).values

    # ---- Step 1: train LightGBM (v8 spec) ----
    cutoff_ts = pd.Timestamp(args.train_cutoff)
    window_start = cutoff_ts - pd.Timedelta(days=TRAIN_WINDOW_DAYS)
    s1 = (fm["date"] < cutoff_ts).values
    recent = s1 & (fm["date"] >= window_start).values
    patch_counts_recent = fm.loc[recent, "patch"].value_counts()
    valid_patches = set(
        patch_counts_recent[patch_counts_recent >= PATCH_MIN_RECENT].index
    )
    train_mask = recent & fm["patch"].isin(valid_patches).values
    full_counts = fm.loc[s1, "patch"].value_counts()
    sample_w = fm.loc[train_mask, "patch"].map(
        lambda p: 1.0 / full_counts.get(p, 1)).values
    sample_w = sample_w / sample_w.mean()
    log(f"  train slice: n={train_mask.sum()}  window={window_start.date()}→{cutoff_ts.date()}")
    log(f"  unique patches kept: {len(valid_patches)}")

    clf = lgb.LGBMClassifier(
        n_estimators=500, max_depth=6, learning_rate=0.05,
        num_leaves=31, min_child_samples=30, reg_lambda=1.0,
        random_state=42, verbose=-1,
    )
    clf.fit(X_all[train_mask], y_all[train_mask], sample_weight=sample_w)
    log(f"  LightGBM trained on {int(train_mask.sum())} rows")

    # ---- Step 2: predict p_fund on ALL PM rows ----
    pm_mask = fm["p_a_pm"].notna().values
    p_fund_all = clf.predict_proba(X_all)[:, 1]

    # ---- Step 3: define cal slice and fit iso + α/γ ----
    cal_end_ts = pd.Timestamp(args.cal_end)
    cal_mask = pm_mask & (fm["date"] < cal_end_ts).values
    log(f"  cal slice: n={cal_mask.sum()}  through {cal_end_ts.date()}")
    if cal_mask.sum() < 100:
        log(f"  WARN: cal slice <100 rows — fits may be unstable")

    p_fund_cal = p_fund_all[cal_mask]
    p_pm_cal = fm.loc[cal_mask, "p_a_pm"].values
    y_cal = fm.loc[cal_mask, "won_by_team_a"].astype(int).values

    iso = IsotonicRegression(out_of_bounds="clip").fit(p_fund_cal, y_cal)
    p_cal_after_iso = np.clip(iso.predict(p_fund_cal),
                                1 - ISO_CAP, ISO_CAP)
    alpha, gamma = fit_ag(p_cal_after_iso, p_pm_cal, y_cal)
    log(f"  α = {alpha:+.4f}  γ = {gamma:+.4f}  (frozen at deploy)")

    # ---- Step 4: validate on cal slice (sanity) ----
    p_pm_cal_c = np.clip(p_pm_cal, EPS, 1 - EPS)
    p_blend_cal = expit(alpha * logit(p_cal_after_iso) + gamma * logit(p_pm_cal_c))
    hit_cal = float(np.mean((p_blend_cal >= 0.5).astype(int) == y_cal))
    edge_cal = p_blend_cal - p_pm_cal_c
    n_bettable = int((np.abs(edge_cal) >= 0.06).sum())
    log(f"  cal sanity: hit={hit_cal:.3f}  n_bettable@thr=0.06={n_bettable}")

    # ---- Step 5: save bundle ----
    bundle = {
        "version": "v8.0",
        "model": clf,
        "iso": iso,
        "alpha": alpha,
        "gamma": gamma,
        "feature_cols": cols,
        "iso_cap": ISO_CAP,
        "metadata": {
            "trained_at_utc": datetime.now(timezone.utc).isoformat(),
            "train_cutoff": args.train_cutoff,
            "train_window_start": window_start.date().isoformat(),
            "n_train": int(train_mask.sum()),
            "n_patches_kept": len(valid_patches),
            "cal_end": args.cal_end,
            "n_cal": int(cal_mask.sum()),
            "cal_hit_rate": hit_cal,
            "cal_n_bettable_at_thr_0p06": n_bettable,
            "model_type": "lightgbm",
            "train_spec": "patch_recent_balanced_v8",
            "blend_alpha": alpha,
            "blend_gamma": gamma,
        },
    }

    out_path = DATA / "production_artifact.pkl"
    with out_path.open("wb") as f:
        pickle.dump(bundle, f)
    log(f"  wrote {out_path.name} ({out_path.stat().st_size / 1024:.1f} KB)")

    meta_path = DATA / "production_metadata.json"
    meta_path.write_text(json.dumps(bundle["metadata"], indent=2))
    log(f"  wrote {meta_path.name}")

    log("=== build_production_artifact DONE ===")
    return 0


if __name__ == "__main__":
    sys.exit(main())
