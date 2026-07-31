#!/usr/bin/env python3
"""Train per-game v8 model + fit iso + α/γ on per-map PM cal slice.

Mirrors build_production_artifact.py exactly (same v8 spec: trailing-12mo +
1/patch_count weighting + frozen iso/α/γ) but at PER-GAME granularity:

  - target: team_a_won_game (per-game outcome)
  - features: feature_cols.json + game-level features (game_idx_in_series,
              games_won_a_before, games_won_b_before, score_state_diff,
              blue_side_team_a, first_pick_team_a, is_elimination)
  - cal: per-map PM markets (per_map_dataset.parquet) where
         date < cal_end_ts, on per-game predictions

Output:
    data/historical/per_game_artifact.pkl       — model + iso + α/γ bundle
    data/historical/per_game_metadata.json      — human-readable metadata

Comparison to series artifact:
    n_train (per-game in trailing-12mo) should be ~2× series n_train
    α/γ are fit on different distribution — expect different magnitudes

Phase B2 of the per-map expansion (2026-05-18). Does NOT touch the
deployed production_artifact.pkl — runs in parallel as a research artifact.
"""
from __future__ import annotations

import argparse
import json
import pickle
import sys
from datetime import datetime, timezone
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit, logit
from sklearn.isotonic import IsotonicRegression

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data" / "historical"
LOG_PATH = DATA / "build_per_game_artifact.log"

# Same v8 spec constants as build_production_artifact.py
TRAIN_CUTOFF = "2025-09-01"
TRAIN_WINDOW_DAYS = 365
PATCH_MIN_RECENT = 5
DEFAULT_CAL_END = "2026-03-01"
ISO_CAP = 0.90
EPS = 1e-9

# Game-level features added on top of feature_cols.json.
#
# Score-state features (games_won_a_before, games_won_b_before,
# score_state_diff, is_elimination) USE THE OE PER-GAME ANCHOR for the
# PM price snapshot — not PM's series-level gameStartTime. That fix lives
# in per_map_dataset_pergame.parquet (rebuilt 2026-05-17 with
# refetch_per_map_prices_pergame.py). With the corrected anchor, both
# the model and the market know score state at snapshot time, so these
# features are legitimate.
#
# If you point this script at per_map_dataset.parquet (the legacy
# series-anchored prices) WITH score-state features enabled, you'll see
# the +0.19 Δρ² lookahead leak. See feedback_lol_per_map_leak.md.
GAME_FEATURE_COLS = [
    "game_idx_in_series",
    "is_first_game",
    "games_won_a_before",
    "games_won_b_before",
    "score_state_diff",
    "is_elimination",
    "blue_side_team_a",
    "first_pick_team_a",
]

# Which per-map dataset to read. The _pergame variant uses the OE per-game
# date as the price snapshot anchor (correct). The legacy variant uses
# PM's series-level gameStartTime (LEAK with score-state features).
PER_MAP_PATH_DEFAULT = "per_map_dataset_pergame.parquet"


def log(msg: str) -> None:
    line = f"{datetime.now(timezone.utc).isoformat(timespec='seconds')} {msg}"
    print(line, flush=True)
    with LOG_PATH.open("a") as f:
        f.write(line + "\n")


def fit_ag(p_solo: np.ndarray, p_mkt: np.ndarray,
            y: np.ndarray) -> tuple[float, float]:
    """Fit α/γ via Nelder-Mead minimization of log-loss (same as v8 path)."""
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
    ap.add_argument("--per-map-path", default=PER_MAP_PATH_DEFAULT,
                    help="Filename under data/historical/ to read per-map "
                         "PM data from. Default is the per-game-anchored "
                         "build (correct). Pass per_map_dataset.parquet to "
                         "reproduce the legacy leaky setup.")
    args = ap.parse_args()

    log("=== build_per_game_artifact START ===")
    log(f"  train_cutoff = {args.train_cutoff}  cal_end = {args.cal_end}")

    # Load per-game dataset
    pg = pd.read_parquet(DATA / "per_game_dataset.parquet")
    pg["date"] = pd.to_datetime(pg["date"])
    base_cols = json.loads((DATA / "feature_cols.json").read_text())

    # Filter base_cols to those actually in pg (some series-only fields
    # may have been dropped during the per-game build)
    available_base = [c for c in base_cols if c in pg.columns]
    missing_base = [c for c in base_cols if c not in pg.columns]
    feature_cols = available_base + [
        c for c in GAME_FEATURE_COLS if c in pg.columns
    ]
    log(f"  base feature cols available: {len(available_base)}/{len(base_cols)}")
    if missing_base:
        log(f"  base feature cols missing:   {missing_base[:5]}...")
    log(f"  game-level feature cols added: "
        f"{[c for c in GAME_FEATURE_COLS if c in pg.columns]}")
    log(f"  total feature dim: {len(feature_cols)}")

    # Load per-map PM joined dataset (one row per matched (PM market, OE game))
    pm_path = DATA / args.per_map_path
    pm = pd.read_parquet(pm_path)
    pm["date"] = pd.to_datetime(pm["date"])
    log(f"  per-map source: {pm_path.name}")
    if "snapshot_anchor" in pm.columns:
        log(f"  snapshot_anchor: {pm['snapshot_anchor'].iloc[0]}")
    else:
        log(f"  snapshot_anchor: series_gst (LEGACY — score-state leaks here)")

    # Merge p_a_pm onto per-game dataset by (gameid)
    pm_keep = pm[["gameid", "p_a_pm", "map_idx"]].rename(
        columns={"map_idx": "pm_map_idx"})
    pg = pg.merge(pm_keep, on="gameid", how="left")
    pm_mask = pg["p_a_pm"].notna().values
    log(f"  per-game rows total:    {len(pg):>5}")
    log(f"  per-game rows w/ PM:    {int(pm_mask.sum()):>5}")

    X_all = pg[feature_cols].fillna(0.0).astype(float).values
    y_all = pg["team_a_won_game"].astype(int).values

    # ---- Step 1: train LightGBM (v8 spec, per-game) ----
    cutoff_ts = pd.Timestamp(args.train_cutoff)
    window_start = cutoff_ts - pd.Timedelta(days=TRAIN_WINDOW_DAYS)
    s1 = (pg["date"] < cutoff_ts).values
    recent = s1 & (pg["date"] >= window_start).values
    patch_counts_recent = pg.loc[recent, "patch"].value_counts()
    valid_patches = set(
        patch_counts_recent[patch_counts_recent >= PATCH_MIN_RECENT].index
    )
    train_mask = recent & pg["patch"].isin(valid_patches).values
    full_counts = pg.loc[s1, "patch"].value_counts()
    sample_w = pg.loc[train_mask, "patch"].map(
        lambda p: 1.0 / full_counts.get(p, 1)).values
    sample_w = sample_w / sample_w.mean()
    log(f"  train slice: n={int(train_mask.sum())}  "
        f"window={window_start.date()}→{cutoff_ts.date()}")
    log(f"  unique patches kept: {len(valid_patches)}")

    clf = lgb.LGBMClassifier(
        n_estimators=500, max_depth=6, learning_rate=0.05,
        num_leaves=31, min_child_samples=30, reg_lambda=1.0,
        random_state=42, verbose=-1,
    )
    clf.fit(X_all[train_mask], y_all[train_mask], sample_weight=sample_w)
    log(f"  LightGBM trained on {int(train_mask.sum())} per-game rows")

    # ---- Step 2: predict p_fund on all rows ----
    p_fund_all = clf.predict_proba(X_all)[:, 1]

    # ---- Step 3: cal slice = PM-matched + before cal_end ----
    cal_end_ts = pd.Timestamp(args.cal_end)
    cal_mask = pm_mask & (pg["date"] < cal_end_ts).values
    log(f"  cal slice: n={int(cal_mask.sum())}  "
        f"through {cal_end_ts.date()}")
    if cal_mask.sum() < 30:
        log(f"  WARN: cal slice <30 rows — fits may be unstable")

    p_fund_cal = p_fund_all[cal_mask]
    p_pm_cal = pg.loc[cal_mask, "p_a_pm"].values
    y_cal = pg.loc[cal_mask, "team_a_won_game"].astype(int).values

    iso = IsotonicRegression(out_of_bounds="clip").fit(p_fund_cal, y_cal)
    p_cal_after_iso = np.clip(iso.predict(p_fund_cal),
                                1 - ISO_CAP, ISO_CAP)
    alpha, gamma = fit_ag(p_cal_after_iso, p_pm_cal, y_cal)
    log(f"  α = {alpha:+.4f}  γ = {gamma:+.4f}  (frozen at deploy)")

    # ---- Step 4: validate on cal slice ----
    p_pm_cal_c = np.clip(p_pm_cal, EPS, 1 - EPS)
    p_blend_cal = expit(
        alpha * logit(p_cal_after_iso) + gamma * logit(p_pm_cal_c))
    hit_cal = float(np.mean((p_blend_cal >= 0.5).astype(int) == y_cal))
    edge_cal = p_blend_cal - p_pm_cal_c
    n_bettable = int((np.abs(edge_cal) >= 0.06).sum())
    log(f"  cal sanity: hit={hit_cal:.3f}  n_bettable@thr=0.06={n_bettable}")

    # ---- Step 5: HOLDOUT eval — same model + iso + α/γ on PM rows after cal_end ----
    holdout_mask = pm_mask & (pg["date"] >= cal_end_ts).values
    n_holdout = int(holdout_mask.sum())
    log(f"\n  HOLDOUT slice: n={n_holdout}  (date ≥ {cal_end_ts.date()})")
    if n_holdout:
        p_fund_ho = p_fund_all[holdout_mask]
        p_iso_ho = np.clip(iso.predict(p_fund_ho), 1 - ISO_CAP, ISO_CAP)
        p_pm_ho = np.clip(pg.loc[holdout_mask, "p_a_pm"].values, EPS, 1 - EPS)
        y_ho = pg.loc[holdout_mask, "team_a_won_game"].astype(int).values
        p_blend_ho = expit(alpha * logit(p_iso_ho) + gamma * logit(p_pm_ho))
        hit_ho = float(np.mean((p_blend_ho >= 0.5).astype(int) == y_ho))
        # Δρ²: 1 - LL(model)/LL(market)
        ll_blend = -np.mean(
            y_ho * np.log(np.clip(p_blend_ho, EPS, 1-EPS))
            + (1-y_ho) * np.log(np.clip(1-p_blend_ho, EPS, 1-EPS)))
        ll_mkt = -np.mean(
            y_ho * np.log(p_pm_ho) + (1-y_ho) * np.log(1-p_pm_ho))
        # Use null = uniform (0.5) baseline for ρ² scale
        ll_null = -np.log(0.5)
        rho2_blend = 1 - ll_blend / ll_null
        rho2_mkt = 1 - ll_mkt / ll_null
        delta_rho2 = rho2_blend - rho2_mkt
        edge_ho = p_blend_ho - p_pm_ho
        n_bettable_ho = int((np.abs(edge_ho) >= 0.06).sum())
        log(f"    hit={hit_ho:.3f}  ll_blend={ll_blend:.4f}  ll_mkt={ll_mkt:.4f}")
        log(f"    Δρ² = {delta_rho2:+.4f}  (model − market)")
        log(f"    n_bettable@thr=0.06: {n_bettable_ho}")
    else:
        hit_ho = None; delta_rho2 = None; n_bettable_ho = 0

    # ---- Step 6: save bundle ----
    bundle = {
        "version": "per_game_v8.0",
        "model": clf,
        "iso": iso,
        "alpha": alpha,
        "gamma": gamma,
        "feature_cols": feature_cols,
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
            "n_holdout": n_holdout,
            "holdout_hit_rate": hit_ho,
            "holdout_delta_rho2": delta_rho2,
            "holdout_n_bettable_at_thr_0p06": n_bettable_ho,
            "model_type": "lightgbm",
            "train_spec": "per_game_patch_recent_balanced_v8",
            "blend_alpha": alpha,
            "blend_gamma": gamma,
            "n_features": len(feature_cols),
        },
    }

    out_path = DATA / "per_game_artifact.pkl"
    with out_path.open("wb") as f:
        pickle.dump(bundle, f)
    log(f"  wrote {out_path.name} ({out_path.stat().st_size / 1024:.1f} KB)")

    meta_path = DATA / "per_game_metadata.json"
    meta_path.write_text(json.dumps(bundle["metadata"], indent=2))
    log(f"  wrote {meta_path.name}")

    log("=== build_per_game_artifact DONE ===")
    return 0


if __name__ == "__main__":
    sys.exit(main())
