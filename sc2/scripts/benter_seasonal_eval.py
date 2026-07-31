#!/usr/bin/env python3
"""Strict-Benter Sample 1/2/3 eval for the SC2 Polymarket model — v0.

Single-tour (SC2 is one sport). Mirrors tennis/scripts/benter_seasonal_eval.py
but with a much tighter PM-covered window (PM's gamma API caps at 100
closed events; v0 panel is ~100 PM events spanning 2026-02-24 → 2026-05-17).

Sample partitions (locked per MODEL_FRAMEWORK §4):
  Sample 1 (train fundamental):  2016-01-01 → 2026-02-01 (all aligulac)
  Sample 2 (cal iso + α/γ):      2026-02-24 → 2026-04-30 PM-covered
  Sample 3 (test, never seen):   2026-05-01 → 2026-05-17 PM-covered

Model: ExtraTrees baseline (matches tennis v0; CatBoost ablation in v1).
Calibration: isotonic on Sample 2. Blend: log-pool with α/γ fit by
Nelder-Mead on Sample 2.

Run:
    python3 sc2/scripts/benter_seasonal_eval.py
"""
from __future__ import annotations

import argparse
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import expit, logit
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.isotonic import IsotonicRegression

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data" / "historical"

# shared/ — Benter framework helpers (the math is sport-agnostic)
for cand in (ROOT.parent / "shared", Path("/opt/shared")):
    if cand.exists() and str(cand) not in sys.path:
        sys.path.insert(0, str(cand))
from benter import (   # type: ignore  # noqa: E402
    fit_alpha_gamma, compute_delta_rho2, bootstrap_delta_rho2,
    EPS, CAP,
)

warnings.filterwarnings("ignore")

TRAIN_END = "2026-02-01"   # everything before this is Sample 1 (train)
VAL_END = "2026-05-01"     # 02-24 → 04-30 is Sample 2 (cal)
TEST_END = "2026-05-18"    # 05-01 → today is Sample 3 (test)

# Feature set for v0 — 22 features. See MODEL_FRAMEWORK §7.
FEATURES = [
    # Aligulac per-match rating (already includes race-aware deltas)
    "rt1_rating", "rt2_rating", "rating_diff",
    "rt1_matchup_rating", "rt2_matchup_rating", "rating_diff_matchup",
    "dev_max",
    # Match context
    "mirror", "bo_canon", "is_premier_strict", "offline_int",
    # Rolling form (per player)
    "winrate_l30_p1", "winrate_l30_p2",
    "winrate_l90_p1", "winrate_l90_p2",
    "matchup_winrate_l90_p1", "matchup_winrate_l90_p2",
    "days_since_last_match_p1", "days_since_last_match_p2",
    "current_streak_p1", "current_streak_p2",
    "career_winrate_p1", "career_winrate_p2",
    # H2H
    "h2h_p1_winrate", "h2h_total_matches",
]


def assemble_features() -> pd.DataFrame:
    """Join base + form + h2h + pm_features into one match-keyed dataframe."""
    base = pd.read_parquet(DATA / "base.parquet")
    form = pd.read_parquet(DATA / "form.parquet")
    h2h = pd.read_parquet(DATA / "h2h.parquet")
    pm = pd.read_parquet(DATA / "pm_features.parquet")

    df = base.merge(form, on="match_id", how="left", validate="1:1")
    df = df.merge(h2h, on="match_id", how="left", validate="1:1")
    df = df.merge(pm, on="match_id", how="left", validate="1:m")

    df["offline_int"] = df.offline.astype(int)
    # Drop the weird Bo9+ matches that survived bo_canon NaN (shouldn't happen
    # after build_base, but be defensive)
    df = df[df.bo_canon.notna()].copy()
    df["bo_canon"] = df.bo_canon.astype(int)

    return df


def partition(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    has_pm = df.p_pm_p1.notna()
    date = df.date.astype("datetime64[ns]")
    s1 = df[date < TRAIN_END].copy()
    s2 = df[(date >= TRAIN_END) & (date < VAL_END) & has_pm].copy()
    s3 = df[(date >= VAL_END) & (date < TEST_END) & has_pm].copy()
    return s1, s2, s3


def evaluate() -> None:
    print(f"\n{'='*70}\n  SC2 v0 Benter eval\n{'='*70}")
    df = assemble_features()
    print(f"  total aligulac matches: {len(df):,}")
    print(f"  PM-covered matches:     {int(df.p_pm_p1.notna().sum()):,}")
    print(f"  features (v0):          {len(FEATURES)}")

    s1, s2, s3 = partition(df)
    print(f"\n  Sample 1 (train, pre-{TRAIN_END}):           {len(s1):,}")
    print(f"  Sample 2 (cal, {TRAIN_END} → {VAL_END}):  {len(s2):,}")
    print(f"  Sample 3 (test, {VAL_END} → {TEST_END}):    {len(s3):,}")

    if len(s2) < 30 or len(s3) < 20:
        print(f"\n  WARN: tiny calibration/test panel — results will be noisy.")

    # --- Train fundamental on Sample 1 ---
    X_tr = s1[FEATURES].values
    y_tr = s1.won_by_p1.astype(int).values
    print(f"\n  training ExtraTrees fundamental (n=300, max_depth=10)...")
    et = ExtraTreesClassifier(
        n_estimators=300, max_depth=10, min_samples_leaf=20,
        n_jobs=-1, random_state=42)
    et.fit(X_tr, y_tr)

    # --- Calibrate on Sample 2 ---
    X_s2 = s2[FEATURES].values
    y_s2 = s2.won_by_p1.astype(int).values
    p_fund_s2 = et.predict_proba(X_s2)[:, 1]
    p_pm_s2 = s2.p_pm_p1.astype(float).values
    iso = IsotonicRegression(out_of_bounds="clip").fit(p_fund_s2, y_s2)
    p_cal_s2 = np.clip(iso.predict(p_fund_s2), 1 - CAP, CAP)
    a, g, a_lo, a_hi, g_lo, g_hi = fit_alpha_gamma(p_cal_s2, p_pm_s2, y_s2)
    print(f"\n  α = {a:+.3f}  CI95 = [{a_lo:+.3f}, {a_hi:+.3f}]  "
          f"{'PASS' if a_lo > 0 else 'FAIL'}")
    print(f"  γ = {g:+.3f}  CI95 = [{g_lo:+.3f}, {g_hi:+.3f}]  "
          f"{'clean (γ>0)' if g_lo > 0 else 'leak risk (γ<0 lower bound)'}")

    # --- Score Sample 3 ---
    X_s3 = s3[FEATURES].values
    y_s3 = s3.won_by_p1.astype(int).values
    p_fund_s3 = et.predict_proba(X_s3)[:, 1]
    p_cal_s3 = np.clip(iso.predict(p_fund_s3), 1 - CAP, CAP)
    p_pm_s3 = np.clip(s3.p_pm_p1.astype(float).values, EPS, 1 - EPS)
    lf = a * logit(np.clip(p_cal_s3, EPS, 1-EPS))
    lm = g * logit(p_pm_s3)
    p_blend_s3 = np.clip(expit(lf + lm), EPS, 1 - EPS)

    r2_mkt, r2_blend, d_rho2 = compute_delta_rho2(p_pm_s3, p_blend_s3, y_s3)
    d_lo, d_hi = bootstrap_delta_rho2(p_pm_s3, p_blend_s3, y_s3)
    print(f"\n  Sample 3 (n={len(s3)}):")
    print(f"    ρ²(market) = {r2_mkt:+.4f}")
    print(f"    ρ²(blend)  = {r2_blend:+.4f}")
    print(f"    Δρ²        = {d_rho2:+.4f}  CI95 = [{d_lo:+.4f}, {d_hi:+.4f}]")
    print(f"    {'beats market' if d_rho2 > 0 else 'LOSES to market'}")
    print(f"    {'CI excludes 0 (PASS)' if d_lo > 0 else 'CI straddles 0 (UNCONFIRMED)' if d_lo < 0 < d_hi else 'CI all negative (FAIL)'}")

    # --- Bulk Sample 2 + Sample 3 — bigger n to see if signal exists at all ---
    bulk = pd.concat([s2, s3], ignore_index=True)
    X_b = bulk[FEATURES].values
    y_b = bulk.won_by_p1.astype(int).values
    p_fund_b = et.predict_proba(X_b)[:, 1]
    p_cal_b = np.clip(iso.predict(p_fund_b), 1 - CAP, CAP)
    p_pm_b = np.clip(bulk.p_pm_p1.astype(float).values, EPS, 1 - EPS)
    lf_b = a * logit(np.clip(p_cal_b, EPS, 1-EPS))
    lm_b = g * logit(p_pm_b)
    p_blend_b = np.clip(expit(lf_b + lm_b), EPS, 1 - EPS)
    r2_mkt_b, r2_blend_b, d_rho2_b = compute_delta_rho2(p_pm_b, p_blend_b, y_b)
    d_lo_b, d_hi_b = bootstrap_delta_rho2(p_pm_b, p_blend_b, y_b)
    print(f"\n  Bulk S2+S3 (n={len(bulk)}):")
    print(f"    Δρ² = {d_rho2_b:+.4f}  CI95 = [{d_lo_b:+.4f}, {d_hi_b:+.4f}]")

    # --- Coverage sanity ---
    print(f"\n  Sample 3 diagnostic:")
    print(f"    market accuracy (p_pm side): {(np.where(p_pm_s3 > 0.5, 1, 0) == y_s3).mean():.3f}")
    print(f"    blend accuracy:              {(np.where(p_blend_s3 > 0.5, 1, 0) == y_s3).mean():.3f}")
    print(f"    p_pm vs p_blend disagreement: "
          f"{(np.sign(p_pm_s3 - 0.5) != np.sign(p_blend_s3 - 0.5)).mean():.3f}")
    print(f"    mean p_pm:    {p_pm_s3.mean():.3f}")
    print(f"    mean p_blend: {p_blend_s3.mean():.3f}")
    print(f"    mean y:       {y_s3.mean():.3f}")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.parse_args()
    evaluate()
    return 0


if __name__ == "__main__":
    sys.exit(main())
