#!/usr/bin/env python3
"""Build the leak-clean xgb-linear LoL artifact.

This is the production-bundle version of the PMXT model-sweep winner:

  * feature rows are rebuilt with the v8d leak-clean inference-style logic
  * the fundamental model is XGBoost's linear booster (``booster=gblinear``)
  * isotonic + alpha/gamma are fit on settled PMXT book rows available before
    activation, matching the "online as of today" calibration shape

By default this writes a candidate artifact:

    data/historical/production_artifact_v8d_xgb_linear.pkl

Use ``--activate`` to also replace ``production_artifact_v8c.pkl``, which is
the file loaded by ``predict_today.py``.
"""
from __future__ import annotations

import argparse
import json
import pickle
import shutil
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import xgboost as xgb
from scipy.special import expit, logit
from sklearn.isotonic import IsotonicRegression

sys.path.insert(0, str(Path(__file__).resolve().parent))
from backtest_v8d_leak_clean import (  # noqa: E402
    CAL_END,
    DATA,
    EPS,
    ISO_CAP,
    PATCH_MIN_RECENT,
    TRAIN_CUTOFF,
    TRAIN_WINDOW_DAYS,
    build_inference_matrix,
    fit_ag,
)

ROOT = Path(__file__).resolve().parent.parent

XGB_LINEAR_PARAMS = {
    "booster": "gblinear",
    "n_estimators": 350,
    "learning_rate": 0.03,
    "reg_lambda": 3.0,
    "reg_alpha": 0.05,
    "random_state": 48,
    "eval_metric": "logloss",
}


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--ask-file", default="series_dataset_with_pmxt_ask.parquet",
                    help="PMXT ASK Parquet under data/historical, or absolute path.")
    ap.add_argument("--out", default="production_artifact_v8d_xgb_linear.pkl",
                    help="Candidate artifact under data/historical, or absolute path.")
    ap.add_argument("--metadata-out", default="production_metadata_v8d_xgb_linear.json",
                    help="Candidate metadata JSON under data/historical, or absolute path.")
    ap.add_argument("--activate", action="store_true",
                    help="Also replace production_artifact_v8c.pkl and metadata_v8c.json.")
    ap.add_argument("--min-cal-rows", type=int, default=50,
                    help="Fail if fewer PMXT calibration rows are available.")
    ap.add_argument("--cal-start", default=None,
                    help="Optional PMXT calibration start date YYYY-MM-DD.")
    ap.add_argument("--cal-end", default=None,
                    help="Optional PMXT calibration end date YYYY-MM-DD, exclusive.")
    return ap.parse_args()


def data_path(value: str) -> Path:
    path = Path(value)
    return path if path.is_absolute() else DATA / path


def train_masks(df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    cutoff = TRAIN_CUTOFF
    window_start = cutoff - pd.Timedelta(days=TRAIN_WINDOW_DAYS)
    s1 = (df["date"] < cutoff).to_numpy()
    recent = s1 & (df["date"] >= window_start).to_numpy()
    pcs = df.loc[recent, "patch"].value_counts()
    valid = set(pcs[pcs >= PATCH_MIN_RECENT].index)
    usable = df["state_ok"].to_numpy() & df["feature_ok"].to_numpy()
    train_mask = recent & df["patch"].isin(valid).to_numpy() & usable
    full_counts = df.loc[s1, "patch"].value_counts()
    sw = df.loc[train_mask, "patch"].map(
        lambda p: 1.0 / full_counts.get(p, 1)).to_numpy()
    sw = sw / sw.mean()
    return train_mask, sw


def main() -> int:
    args = parse_args()
    now = datetime.now(timezone.utc)
    ask_path = data_path(args.ask_file)
    out_path = data_path(args.out)
    metadata_path = data_path(args.metadata_out)

    print("=" * 72, file=sys.stderr)
    print("v8d xgb-linear leak-clean artifact", file=sys.stderr)
    print("=" * 72, file=sys.stderr)

    fm = pd.read_parquet(DATA / "feature_matrix_v8b.parquet")
    fm["date"] = pd.to_datetime(fm["date"])
    base_cols = json.loads((DATA / "feature_cols_v8b.json").read_text())
    clean, cols = build_inference_matrix(fm, base_cols)
    print(f"  clean matrix: {len(clean):,} rows x {len(cols)} features",
          file=sys.stderr)

    ask = pd.read_parquet(ask_path)
    ask["date"] = pd.to_datetime(ask["date"])
    df = clean.merge(
        ask[["series_id", "slug", "mid_a", "best_ask_a", "best_ask_b"]],
        on="series_id", how="left")

    X = df[cols].fillna(0.0).astype(float).to_numpy()
    y = df["won_by_team_a"].astype(int).to_numpy()
    train_mask, sample_weight = train_masks(df)
    print(f"  train rows: {int(train_mask.sum()):,}", file=sys.stderr)

    model = xgb.XGBClassifier(**XGB_LINEAR_PARAMS)
    model.fit(X[train_mask], y[train_mask], sample_weight=sample_weight)
    p_fund = np.clip(model.predict_proba(X)[:, 1], EPS, 1 - EPS)
    print("  trained XGBoost gblinear", file=sys.stderr)

    have_book = (df["mid_a"].notna().to_numpy()
                 & df["best_ask_a"].notna().to_numpy()
                 & df["best_ask_b"].notna().to_numpy())
    usable = df["state_ok"].to_numpy() & df["feature_ok"].to_numpy()
    cal_mask = have_book & usable
    if args.cal_start:
        cal_mask &= (df["date"] >= pd.Timestamp(args.cal_start)).to_numpy()
    if args.cal_end:
        cal_mask &= (df["date"] < pd.Timestamp(args.cal_end)).to_numpy()

    n_cal = int(cal_mask.sum())
    print(f"  PMXT calibration rows: {n_cal:,}", file=sys.stderr)
    if n_cal < args.min_cal_rows:
        raise SystemExit(
            f"ERROR: only {n_cal} PMXT calibration rows; need {args.min_cal_rows}")

    iso = IsotonicRegression(out_of_bounds="clip").fit(p_fund[cal_mask], y[cal_mask])
    p_iso_cal = np.clip(iso.predict(p_fund[cal_mask]), 1 - ISO_CAP, ISO_CAP)
    p_mkt_cal = np.clip(df.loc[cal_mask, "mid_a"].astype(float).to_numpy(),
                        EPS, 1 - EPS)
    alpha, gamma = fit_ag(p_iso_cal, p_mkt_cal, y[cal_mask])
    p_blend_cal = np.clip(
        expit(alpha * logit(np.clip(p_iso_cal, EPS, 1 - EPS))
              + gamma * logit(p_mkt_cal)),
        EPS, 1 - EPS)
    cal_logloss = float(
        -np.mean(y[cal_mask] * np.log(p_blend_cal)
                 + (1 - y[cal_mask]) * np.log(1 - p_blend_cal)))
    market_logloss = float(
        -np.mean(y[cal_mask] * np.log(p_mkt_cal)
                 + (1 - y[cal_mask]) * np.log(1 - p_mkt_cal)))
    print(f"  fitted alpha={alpha:+.4f} gamma={gamma:+.4f}",
          file=sys.stderr)
    print(f"  cal logloss blend={cal_logloss:.4f} market={market_logloss:.4f}",
          file=sys.stderr)

    cal_dates = pd.to_datetime(df.loc[cal_mask, "date"])
    metadata = {
        "trained_at_utc": now.isoformat(),
        "version": "v8d.0_xgb_linear_pmxt_calibrated",
        "train_cutoff": str(TRAIN_CUTOFF.date()),
        "train_window_start": str((TRAIN_CUTOFF - pd.Timedelta(days=TRAIN_WINDOW_DAYS)).date()),
        "n_train": int(train_mask.sum()),
        "n_patches_kept": int(df.loc[train_mask, "patch"].nunique()),
        "cal_source": "PMXT settled book rows",
        "cal_start": str(cal_dates.min()),
        "cal_end": str(cal_dates.max()),
        "n_cal": n_cal,
        "model_type": "xgboost_gblinear",
        "model_hps": XGB_LINEAR_PARAMS,
        "train_spec": "v8d_xgb_linear_leak_clean_pmxt_calibrated",
        "feature_spec": "v8d_leak_clean_inference_style",
        "blend_alpha": float(alpha),
        "blend_gamma": float(gamma),
        "alpha_gamma_source": "fit on all available settled PMXT book rows at build time",
        "n_features": len(cols),
        "deploy_threshold": 0.10,
        "deploy_leagues": ["LCK", "LPL", "LEC", "LCS"],
        "deploy_kelly_frac": 0.10,
        "validation_note": (
            "Selected from PMXT model sweep; still below market on online "
            "probability metrics, so use as paper/candidate until new "
            "out-of-sample data confirms edge."
        ),
        "pmxt_model_sweep_online_auc": 0.8335664335664335,
        "pmxt_model_sweep_online_rho2": 0.25726903259576794,
        "pmxt_model_sweep_market_online_auc": 0.8458041958041957,
        "pmxt_model_sweep_market_online_rho2": 0.2778551684533739,
        "pmxt_model_sweep_thr_10_pnl_per_dollar": 0.12333596020483013,
        "pmxt_model_sweep_thr_10_n_bets": 17,
    }
    bundle = {
        "version": metadata["version"],
        "model": model,
        "iso": iso,
        "alpha": float(alpha),
        "gamma": float(gamma),
        "feature_cols": cols,
        "iso_cap": ISO_CAP,
        "metadata": metadata,
    }

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("wb") as f:
        pickle.dump(bundle, f)
    metadata_path.write_text(json.dumps(metadata, indent=2))
    print(f"\nwrote {out_path} ({out_path.stat().st_size / 1024:.1f} KB)",
          file=sys.stderr)
    print(f"wrote {metadata_path}", file=sys.stderr)

    if args.activate:
        active_art = DATA / "production_artifact_v8c.pkl"
        active_meta = DATA / "production_metadata_v8c.json"
        stamp = now.strftime("%Y%m%dT%H%M%SZ")
        if active_art.exists():
            backup_art = DATA / f"production_artifact_v8c.before_xgb_linear.{stamp}.pkl"
            shutil.copy2(active_art, backup_art)
            print(f"backup {backup_art}", file=sys.stderr)
        if active_meta.exists():
            backup_meta = DATA / f"production_metadata_v8c.before_xgb_linear.{stamp}.json"
            shutil.copy2(active_meta, backup_meta)
            print(f"backup {backup_meta}", file=sys.stderr)
        shutil.copy2(out_path, active_art)
        shutil.copy2(metadata_path, active_meta)
        print(f"activated {active_art}", file=sys.stderr)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
