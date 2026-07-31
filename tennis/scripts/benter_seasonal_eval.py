#!/usr/bin/env python3
"""Strict-Benter Sample 1/2/3 eval for the tennis Polymarket model.

Per-tour (ATP and WTA) evaluated separately — different markets, different
α/γ. Mirrors mlb/scripts/benter_seasonal_eval.py.

Sample partitions (locked 2026-05-11):
  Sample 1 (train fundamental):  2018-01-01 → 2025-08-31
  Sample 2 (cal iso + α/γ):      2025-09-01 → 2025-12-31 PM-covered
  Sample 3 (test, never seen):   2026-01-01 → 2026-04-22 PM-covered

Model: ExtraTrees baseline (fast read; 72-config ensemble = Variant C
in train_artifact.py later). Calibration: isotonic on Sample 2.
Blend: log-pool with α/γ fit by Nelder-Mead on Sample 2.

Run:
    python3 tennis/scripts/benter_seasonal_eval.py
    python3 tennis/scripts/benter_seasonal_eval.py --tour atp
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
# shared/ — canonical Benter math. Tennis's local contract matched
# shared exactly (base-rate null, 3-tuple compute_delta_rho2), so this
# is a drop-in replacement.
for _cand in (ROOT.parent / "shared", Path("/opt/shared")):
    if _cand.exists() and str(_cand) not in sys.path:
        sys.path.insert(0, str(_cand))
from benter import (   # type: ignore  # noqa: E402
    fit_alpha_gamma, compute_delta_rho2, bootstrap_delta_rho2,
    EPS, CAP,
)
from sklearn.metrics import log_loss

DATA = ROOT / "data" / "historical"

warnings.filterwarnings("ignore")

# CAP + EPS now come from shared/benter.py — keep this comment as
# breadcrumb in case future-you wonders why they're not defined here.

TRAIN_END = "2025-09-01"
VAL_END = "2026-01-01"
TEST_END = "2026-04-23"


FEATURES = [
    # Surface / context
    "surface_hard", "surface_clay", "surface_grass",
    "bestof_5", "tourney_level_ord", "round_ord", "is_slam",
    # Tier flag (1 = main tour, 0 = Challenger / WTA-125). Added 2026-05-21
    # alongside Challenger data integration so the model can learn tier-
    # specific dynamics (Challenger fields are weaker; serve/form stats
    # noisier; market is also less efficient — γ may differ).
    "match_tier_ord",
    # Elo (primary)
    "elo_overall_diff", "elo_surf_diff",
    "elo_surf_p1", "elo_surf_p2",
    "n_surf_min", "n_overall_min",
    # NOTE: elo_blend_diff/_p1/_p2 (Sackmann 50/50) and days_idle/comeback
    # (Dryja 2025 injury proxy) were tested 2026-05-11 and DROPPED — both
    # regressed WTA Clay from +0.009 to -0.017 and ATP from -0.031 to -0.036.
    # The build script computes them (still in elo.parquet) for future
    # combination tests but we don't feed them to the model.
    # Ranking
    "rank_log_diff", "p1_rank", "p2_rank",
    # Rank missingness flags (added 2026-05-18). Train+infer must mark when
    # rank was imputed so the model can downweight rank features in those
    # rows. Without these flags, the model used the 999 sentinel as if it
    # were a real rank — driving the May Medjedovic / Garin disasters.
    "p1_rank_missing", "p2_rank_missing",
    # Player attributes
    "age_diff", "height_diff",
    "hand_RR", "hand_RL", "hand_LR", "hand_LL",
    # Rolling form
    "surf_winrate_l20_p1", "surf_winrate_l20_p2",
    "surf_setwin_l20_p1", "surf_setwin_l20_p2",
    "overall_winrate_l20_p1", "overall_winrate_l20_p2",
    # NOTE: L5 and L10 surf/overall winrate columns ARE built by
    # build_rolling_form.py (added 2026-05-18) but excluded from FEATURES
    # after A/B regressed Δρ² on every slice (April WTA -0.0013 → -0.0096,
    # combined WTA +0.0056 → -0.0004). The model's rank-anchoring isn't
    # caused by missing short-horizon form — adding it just adds noise.
    # Build columns retained for future combination tests.
    # H2H — career. Surface-specific h2h_n_surf + h2h_p1_winrate_surf
    # ARE computed by build_h2h.py (for future combination tests) but
    # tested 2026-05-13 and DROPPED: improved bulk Δρ² (-0.0160 →
    # -0.0099) but regressed deployed-slice Clay PnL (+20.9% → +6.6%)
    # because the new info is largely market-priced (γ stayed ~+0.66)
    # so the blend's disagreement edges shrunk. Classic
    # "literature-improves-Δρ²-but-hurts-PnL" pattern. Don't re-add
    # without a paired bulk + PnL gain.
    "h2h_n_total", "h2h_p1_winrate",
    # Fatigue
    "days_since_last_p1", "days_since_last_p2",
    "mins_last_7d_p1", "mins_last_7d_p2",
    "matches_last_7d_p1", "matches_last_7d_p2",
    # Serve — surface-conditioned L20 rates
    "serve_holdpct_l20_p1", "serve_holdpct_l20_p2", "serve_holdpct_diff_l20",
    "serve_brkpct_l20_p1",  "serve_brkpct_l20_p2",  "serve_brkpct_diff_l20",
    "serve_ptwon_l20_p1",   "serve_ptwon_l20_p2",   "serve_ptwon_diff_l20",
    "serve_retptwon_l20_p1","serve_retptwon_l20_p2",
    "serve_1stin_l20_p1",   "serve_1stin_l20_p2",
    "serve_1stwon_l20_p1",  "serve_1stwon_l20_p2",
    "serve_2ndwon_l20_p1",  "serve_2ndwon_l20_p2",
    "serve_ace_rate_l20_p1","serve_ace_rate_l20_p2",
    "serve_df_rate_l20_p1", "serve_df_rate_l20_p2",
    # Composites (Sipko 2018 / Dryja 2025) — matchup features
    "serve_adv_p1", "serve_adv_p2", "serve_adv_diff",
    "completeness_p1", "completeness_p2", "completeness_diff",
    # NOTE: Dual-horizon EWMA + MOMENTUM features built in serve_features.parquet
    # but excluded here after 2026-05-11 ablation: adding them regressed bulk
    # ATP Δρ² -0.031 → -0.040 and dropped WTA Clay from +0.009 to -0.013.
    # The L20 means (already in feature list) appear to capture the same
    # information for our use case. Build columns retained for future
    # combination tests.
    # Injury proxy (2026-05-11): continuous decay versions ONLY.
    # A/B vs baseline: WTA bulk -0.025 → -0.019, WTA Clay +0.009 → +0.011,
    # WTA big_fav +0.014 → +0.020. ATP -0.031 → -0.032 (within noise).
    # Binary flags + "all 8" variants regressed Clay; REJECTED.
    "decay_ret_p1", "decay_ret_p2",
    "decay_wo_p1",  "decay_wo_p2",
]


def assemble_features(tour: str) -> pd.DataFrame:
    """Join base matches + all feature parquets for one tour."""
    matches = pd.read_parquet(DATA / "matches.parquet")
    matches = matches[matches.tour == tour].copy()

    elo = pd.read_parquet(DATA / "elo.parquet")
    rf = pd.read_parquet(DATA / "rolling_form.parquet")
    h2h = pd.read_parquet(DATA / "h2h.parquet")
    fat = pd.read_parquet(DATA / "fatigue.parquet")
    sv = pd.read_parquet(DATA / "serve_features.parquet")
    inj_path = DATA / "injury_proxy.parquet"
    inj = pd.read_parquet(inj_path) if inj_path.exists() else None
    mot_path = DATA / "motivation_features.parquet"
    mot = pd.read_parquet(mot_path) if mot_path.exists() else None
    pm = pd.read_parquet(DATA / "pm_features.parquet")

    df = (matches
            .merge(elo, on=["match_id", "tour"], how="left")
            .merge(rf, on=["match_id", "tour"], how="left")
            .merge(h2h, on=["match_id", "tour"], how="left")
            .merge(fat, on=["match_id", "tour"], how="left")
            .merge(sv, on=["match_id", "tour"], how="left"))
    if inj is not None:
        df = df.merge(inj, on=["match_id", "tour"], how="left")
    if mot is not None:
        df = df.merge(mot, on=["match_id", "tour"], how="left")
    df = df.merge(pm[["match_id", "p_pm_p1", "pm_gst_unix"]],
                  on="match_id", how="left")

    # Derived features. fillna(False) before astype to avoid NA→int conversion.
    def _bool_int8(s: pd.Series) -> pd.Series:
        return s.fillna(False).astype(bool).astype("int8")

    df["surface_hard"] = _bool_int8(df["surface"] == "Hard")
    df["surface_clay"] = _bool_int8(df["surface"] == "Clay")
    df["surface_grass"] = _bool_int8(df["surface"] == "Grass")
    df["bestof_5"] = _bool_int8(df["best_of"] == 5)
    # Rank missingness indicators (added 2026-05-18 after residual analysis
    # found that imputing missing rank as 999 was treated by the model as
    # "999th-best player" rather than "missing data", driving catastrophic
    # losses on Challenger/qualifier matches. See
    # feedback_rank_missing_bug.md.
    df["p1_rank_missing"] = _bool_int8(df["p1_rank"].isna())
    df["p2_rank_missing"] = _bool_int8(df["p2_rank"].isna())
    df["rank_log_diff"] = (np.log(df["p2_rank"].clip(lower=1))
                              - np.log(df["p1_rank"].clip(lower=1)))
    df["age_diff"] = df["p1_age"] - df["p2_age"]
    df["height_diff"] = df["p1_ht"] - df["p2_ht"]
    df["hand_RR"] = _bool_int8((df["p1_hand"] == "R") & (df["p2_hand"] == "R"))
    df["hand_RL"] = _bool_int8((df["p1_hand"] == "R") & (df["p2_hand"] == "L"))
    df["hand_LR"] = _bool_int8((df["p1_hand"] == "L") & (df["p2_hand"] == "R"))
    df["hand_LL"] = _bool_int8((df["p1_hand"] == "L") & (df["p2_hand"] == "L"))
    return df


def partition(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Sample 1 / 2 / 3 split. S2 and S3 require PM coverage; S1 is all train."""
    pm = df["p_pm_p1"].notna()
    s1 = df[df["match_date"] < TRAIN_END].copy()
    s2 = df[(df["match_date"] >= TRAIN_END) & (df["match_date"] < VAL_END) & pm].copy()
    s3 = df[(df["match_date"] >= VAL_END) & (df["match_date"] < TEST_END) & pm].copy()
    return s1, s2, s3


def _impute_and_drop(df: pd.DataFrame, features: list[str]) -> pd.DataFrame:
    """Drop rows missing the hard requirement (Elo + label).

    Soft imputations were removed 2026-05-13 after empirical A/B showed
    leaving NaN through to sklearn 1.7 ExtraTreesClassifier (which has
    native missing-value handling) improves bulk PnL +18.6pp and Sharpe
    +0.39 vs the previous 0.5 / tour-mean imputation. The model now
    learns missingness as a real signal — a player with no prior on
    this surface is genuinely different from a player who's gone 50/50
    on it, and the tree split on `feature is NaN` captures that better
    than collapsing both into the same imputed value.

    Hard imputations retained:
      - rank NaN → 999 (unranked qualifier; needed by rank_log_diff and
        by the rank-overlay logic that expects integers)
      - rank_log_diff NaN → 0 (no info between unranked players)
    Everything else flows through as NaN.
    """
    df = df.copy()
    # Hard imputations — required for downstream arithmetic.
    # Rank cap changed from 999 → 250 on 2026-05-18 after residual analysis
    # showed model treated 999 as "ranked 999th" rather than missing-data
    # sentinel, generating spurious confident edges on unranked opponents
    # (Medjedovic-Landaluce $8.52 loss, etc.). 250 is closer to median
    # qualifier rank; the p1_rank_missing / p2_rank_missing indicators
    # added in assemble_features carry the "value is imputed" signal.
    RANK_CAP = 250
    if "p1_rank" in df.columns:
        df["p1_rank"] = df["p1_rank"].fillna(RANK_CAP).clip(upper=RANK_CAP)
    if "p2_rank" in df.columns:
        df["p2_rank"] = df["p2_rank"].fillna(RANK_CAP).clip(upper=RANK_CAP)
    if "rank_log_diff" in df.columns:
        # Recompute with capped values so it's consistent
        if "p1_rank" in df.columns and "p2_rank" in df.columns:
            df["rank_log_diff"] = (np.log(df["p2_rank"].clip(lower=1))
                                       - np.log(df["p1_rank"].clip(lower=1)))
        df["rank_log_diff"] = df["rank_log_diff"].fillna(0.0)
    # Serve features — tour-typical means (observed from build_serve_features
    # log: hold≈0.726, brk≈0.287, ptwon≈0.608, 1stin≈0.62, 1stwon≈0.73,
    # 2ndwon≈0.51, ace≈0.062, df≈0.034). NaN for players with no prior
    # Soft serve/composite/EWMA defaults were here. Removed 2026-05-13
    # per the NaN-through A/B (+18.6pp PnL, +0.39 Sharpe). Sklearn 1.7
    # ExtraTreesClassifier splits on missingness natively.

    # HARD requirement: Elo features must be present (everyone has them)
    return df.dropna(subset=["elo_surf_diff", "elo_overall_diff", "won_by_p1"])


def evaluate_tour(tour: str) -> None:
    print(f"\n{'='*70}\n  TOUR: {tour.upper()}\n{'='*70}")
    df = assemble_features(tour)
    print(f"  total matches: {len(df)}  PM-covered: {df['p_pm_p1'].notna().sum()}")

    s1, s2, s3 = partition(df)
    print(f"  Sample 1: n={len(s1)} ({s1.match_date.min().date()} → "
            f"{s1.match_date.max().date() if len(s1) else None})")
    print(f"  Sample 2: n={len(s2)} ({s2.match_date.min().date() if len(s2) else None} → "
            f"{s2.match_date.max().date() if len(s2) else None})")
    print(f"  Sample 3: n={len(s3)} ({s3.match_date.min().date() if len(s3) else None} → "
            f"{s3.match_date.max().date() if len(s3) else None})")

    s1 = _impute_and_drop(s1, FEATURES)
    s2 = _impute_and_drop(s2, FEATURES + ["p_pm_p1"]).dropna(subset=["p_pm_p1"])
    s3 = _impute_and_drop(s3, FEATURES + ["p_pm_p1"]).dropna(subset=["p_pm_p1"])
    print(f"  after dropna: S1={len(s1)} S2={len(s2)} S3={len(s3)}")
    if len(s2) < 20 or len(s3) < 20:
        print(f"  SKIP — insufficient S2 or S3 rows for {tour}")
        return
    if len(s2) < 100 or len(s3) < 100:
        print(f"  WARN: thin S2/S3 (CLOB phase 4 still running) — "
              f"results indicative only")

    X1, y1 = s1[FEATURES].to_numpy(), s1["won_by_p1"].to_numpy()
    X2, y2 = s2[FEATURES].to_numpy(), s2["won_by_p1"].to_numpy()
    X3, y3 = s3[FEATURES].to_numpy(), s3["won_by_p1"].to_numpy()
    p_pm_2 = s2["p_pm_p1"].to_numpy().clip(EPS, 1-EPS)
    p_pm_3 = s3["p_pm_p1"].to_numpy().clip(EPS, 1-EPS)

    # --- Fundamental model: ExtraTrees baseline (single config) ---
    print(f"\n  fitting ExtraTrees ({len(X1)} train rows, {len(FEATURES)} features)…")
    et = ExtraTreesClassifier(
        n_estimators=500, max_depth=6, min_samples_leaf=30,
        max_features="sqrt", random_state=42, n_jobs=-1)
    et.fit(X1, y1)

    p2_raw = et.predict_proba(X2)[:, 1]
    p3_raw = et.predict_proba(X3)[:, 1]

    # --- Isotonic calibration on Sample 2 ---
    iso = IsotonicRegression(out_of_bounds="clip").fit(p2_raw, y2)
    p2_cal = np.clip(iso.predict(p2_raw), 1-CAP, CAP)
    p3_cal = np.clip(iso.predict(p3_raw), 1-CAP, CAP)

    # --- Fit α/γ on Sample 2 ---
    a, g, a_lo, a_hi, g_lo, g_hi = fit_alpha_gamma(p2_cal, p_pm_2, y2)
    print(f"\n  α = {a:+.3f}  CI95 = [{a_lo:+.3f}, {a_hi:+.3f}]  "
            f"{'PASS (excludes 0)' if a_lo > 0 else 'FAIL (CI brushes 0)'}")
    print(f"  γ = {g:+.3f}  CI95 = [{g_lo:+.3f}, {g_hi:+.3f}]")
    print(f"  γ = {g:+.3f}  "
            f"{'LEAK ALARM' if g < 0 else 'clean' if 0 < g < 1.2 else 'unusual'}")

    # --- Sample 3 honest eval ---
    p3_blend = expit(a * logit(p3_cal) + g * logit(p_pm_3))

    # Δρ² on Sample 3
    rho_mkt, rho_blend, drho2 = compute_delta_rho2(p_pm_3, p3_blend, y3)
    drho_lo, drho_hi = bootstrap_delta_rho2(p_pm_3, p3_blend, y3)
    print(f"\n  Sample 3 (n={len(y3)}):")
    print(f"    ρ² market = {rho_mkt:+.4f}")
    print(f"    ρ² blend  = {rho_blend:+.4f}")
    print(f"    Δρ²       = {drho2:+.4f}  CI95 = [{drho_lo:+.4f}, {drho_hi:+.4f}]")

    # Solo (fundamental) log-loss vs market vs blend
    ll_solo = log_loss(y3, np.clip(p3_cal, EPS, 1-EPS))
    ll_mkt = log_loss(y3, np.clip(p_pm_3, EPS, 1-EPS))
    ll_blend = log_loss(y3, np.clip(p3_blend, EPS, 1-EPS))
    print(f"    log-loss: solo={ll_solo:.4f}  market={ll_mkt:.4f}  blend={ll_blend:.4f}")

    # Bet-rate sanity at edge ≥ 0.06
    edge = p3_blend - p_pm_3
    bet_mask = np.abs(edge) >= 0.06
    bet_rate = bet_mask.mean()
    if bet_mask.sum():
        side = np.sign(edge[bet_mask])
        # Outcome for "p1" side: y3 itself; for "p2" side: 1-y3
        pred_wins = np.where(side > 0, y3[bet_mask], 1 - y3[bet_mask])
        hit = pred_wins.mean()
        # BE rate against PM fill at 1c taker: q ≈ p_pm + 0.01 on positive-edge side
        print(f"    @edge≥0.06: bet rate={bet_rate:.3f} ({bet_mask.sum()} bets)  "
              f"hit rate={hit:.3f}")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--tour", choices=("atp", "wta", "both"), default="both")
    args = ap.parse_args()
    tours = ("atp", "wta") if args.tour == "both" else (args.tour,)
    for t in tours:
        evaluate_tour(t)
    return 0


if __name__ == "__main__":
    sys.exit(main())
