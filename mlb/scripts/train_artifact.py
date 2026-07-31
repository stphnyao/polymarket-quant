#!/usr/bin/env python3
"""Train and freeze production MLB artifacts (variants A / B / C).

CURRENT PRODUCTION (locked 2026-05-12):

  C  — PRIMARY (sends Discord pings to MLB_DISCORD_WEBHOOK).
       Extra Trees 72-config ensemble + walk-forward panel α/γ + 4 new
       SP luck-residual features (91 features total). 2026 OOS:
       Δρ²=+0.0020, bk +$22.11, Sharpe +2.61, DD -6.9% (vs A's
       Δρ²=+0.0005, bk +$9.21, Sharpe +0.64, DD -8.1%).

  A  — legacy production: v1 CatBoost HPs, 87 features, NO iso, S2-only α/γ.
       Kept for comparison and backward compatibility.

  B  — scaffolding for future feature experiments. CatBoost + 97 features
       (T1.3 + T4.18/19/20) + iso. RETAINED; not run by default.

Outputs:
  data/historical/artifact_A.pkl
  data/historical/artifact_B.pkl
  data/historical/artifact_C.pkl   (primary; ~370 MB)
  data/historical/artifact.pkl     (copy of variant C, for backward compat)

Training partitions:
  A/B: Sample 1 train (2019-2024), Sample 2 cal (2025 H1)
  C  : Pool = 2019-2025 (Model B trained on full pool); walk-forward
       panel α/γ fit on stacked monthly OOS predictions (May-Sep 2025).

Usage:
    python3 mlb/scripts/train_artifact.py                # trains A + B + C
    python3 mlb/scripts/train_artifact.py --variant C    # variant C only
"""

from __future__ import annotations

import argparse
import itertools
import json
import pickle
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit, logit
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.isotonic import IsotonicRegression
from sklearn.metrics import log_loss
import catboost as cb

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data" / "historical"
PRIMARY_OUT = DATA / "artifact.pkl"
PREV_PATH = DATA / "artifact_prev.pkl"

sys.path.insert(0, str(ROOT / "scripts"))
import benter_seasonal_eval as ev  # noqa: E402

CAP = 0.90
SEED = 42
EDGE_THRESHOLD = 0.06
KELLY_FRAC = 0.10


# ---------------------------------------------------------------------------
# Variant configurations (locked from hp_sweep results)
# ---------------------------------------------------------------------------

VARIANTS = {
    "A": {
        "model_type": "catboost",
        "iterations": 50, "depth": 3, "learning_rate": 0.05,
        "l2_leaf_reg": 3,
        "feature_kwargs": dict(include_team_batter_prev=False,
                                 include_regime_flags=False),
        "use_iso": False,  # raw probs feed α/γ directly (locked 2026-05-11)
        "train_seasons": range(2019, 2025),
        "cal_source": "s2_half",
        "notes": "legacy production: v1 HPs, 87 features, NO iso",
    },
    "B": {
        "model_type": "catboost",
        "iterations": 50, "depth": 3, "learning_rate": 0.05,
        "l2_leaf_reg": 3,
        "feature_kwargs": dict(include_team_batter_prev=False,
                                 include_regime_flags=False),
        "use_iso": False,
        # Repurposed 2026-05-11: B is now "train through 2025, calibrate on
        # 2026". Fundamental model trains on full 2019-2025 pool; α/γ fit
        # on 2026 PM-covered games (n≈534 at retraining time). Trade-off:
        # Δρ²(2026) of the BLEND becomes in-sample for α/γ, so we lose
        # OOS measurement of the blend on 2026 until enough new 2026 games
        # accumulate (or 2027 begins). The fundamental model itself stays
        # OOS on future 2026 games (trained only through 2025).
        "train_seasons": range(2019, 2026),
        "cal_source": "2026",
        "notes": ("freshest-cal variant: 2019-2025 train + α/γ fit on full "
                    "2026 forward data (canonical 87 features, no iso)"),
    },
    "D": {
        "model_type": "catboost",
        "iterations": 200, "depth": 3, "learning_rate": 0.02,
        "l2_leaf_reg": 3,
        "feature_kwargs": dict(include_team_batter_prev=False,
                                 include_regime_flags=False),
        "use_iso": True,
        "edge_threshold": 0.02,  # wider net than C's 0.06 — sim showed
        # thr=0.02 gives 921 bets / +6.2% PnL/$ / Sharpe +0.73 / MaxDD -12.9%
        # vs thr=0.06's 319 bets / +12.4% / Sharpe +1.48. Tradeoff:
        # higher bet volume + lower per-bet edge.
        # Online walk-forward analog (locked 2026-05-12 after sim showed
        # +1.48 Sharpe / -14% MaxDD vs A's S3 frozen-cal +1.39 / -22%).
        # CatBoost trained ONCE on 2019-2024 (no PM data), iso + α/γ refit
        # daily on ALL prior settled PM rows. As cal panel grows past 1000
        # rows (already 2,700+ on launch day), α/γ stabilize.
        "train_seasons": range(2019, 2025),
        "cal_source": "all_pm_prior",
        "notes": ("H3 HPs (200/3/0.02/3, locked 2026-05-15 via season-wise eval): 2019-2024 train + iso + α/γ "
                    "on ALL prior PM data (87 features, with iso, thr=0.02)"),
    },
    "D1": {
        # SHADOW variant of D — same HPs, same calibration, +5 career L/R
        # splits (own lineup's career OPS/K%/BB%/HR-rate vs opp SP hand,
        # plus sample size). Built 2026-05-15 from session-wise eval +
        # 2026 OOS comparison vs D. PASSES season-wise gate (Δll +0.0002,
        # ΔAUC +0.0020, no single-season regression). On 2026 reserved
        # OOS: PnL/$ +5.1% (vs D's +3.6%), Sharpe +0.53 (vs +0.41), but
        # Δρ²(blend) -0.0034 (vs -0.0023). Both CIs straddle zero so the
        # trading-metric lift is within bootstrap noise — running this
        # variant in shadow mode for 2-4 weeks of forward paper trade to
        # see if the edge sustains before promoting to primary.
        "model_type": "catboost",
        "iterations": 200, "depth": 3, "learning_rate": 0.02,
        "l2_leaf_reg": 3,
        "feature_kwargs": dict(include_team_batter_prev=False,
                                 include_regime_flags=False),
        "use_iso": True,
        "edge_threshold": 0.02,
        "merge_career_splits": True,
        "extra_features": [
            "lineup_career_ops_vs_oppSP",
            "lineup_career_k_pct_vs_oppSP",
            "lineup_career_bb_pct_vs_oppSP",
            "lineup_career_hr_rate_vs_oppSP",
            "lineup_career_n_pa_vs_oppSP",
        ],
        "train_seasons": range(2019, 2025),
        "cal_source": "all_pm_prior",
        "notes": ("D1 SHADOW: D + 5 own-team career L/R splits "
                    "(92 features). Staged 2026-05-15. Not authoritative — "
                    "logged for side-by-side comparison only."),
    },
    "D12": {
        # D12 = MLP 3-arch ensemble on D2's 93 features. PROMOTED
        # 2026-05-19 after 5-fold CV: wins 3/5 PnL + 3/5 AUC folds,
        # stacked AUC blend +0.0029 vs D2, log-loss -0.0006 vs D2,
        # PnL/$ better at every threshold (especially +0.214 at thr=0.06,
        # +0.272 at thr=0.10). α/γ blend weights (~0.80/0.25) match D2 —
        # gains are real model signal, not market-leaning. Bootstrap CI
        # on Δ-logloss still crosses zero ([-0.003, +0.004]) so it's
        # a directional win, not statistically clean. Auto-trader
        # stays on D2 (real money safety) until D12 has 30+ days
        # forward-paper-trade history.
        # 2026-05-18: trap_band dropped (was (0.06, 0.08)). predict_today
        # has never enforced it — only ablation/backtest scripts read it —
        # so this is config hygiene + the band was D2-specific anyway.
        # Removing it lifts D12's deployed thr=0.02 OOS PnL/$ from -0.013
        # (vs D2 with the band applied) to honest live behavior.
        "model_type": "mlp_ensemble",
        # No HPs at this level — handled inside MLPEnsemble class
        "iterations": 0, "depth": 0, "learning_rate": 0.0, "l2_leaf_reg": 0,
        "feature_kwargs": dict(include_team_batter_prev=False,
                                 include_regime_flags=False),
        "use_iso": True,
        # threshold raised 0.02 → 0.06 on 2026-05-21 after cold streak.
        # CV stacked sweep had shown thr=0.06 was structurally better
        # than 0.02 for D12 (BULK PnL/$ +0.210 vs -0.264; CLAY irrelevant
        # for MLB). Live first-week (5/19-5/20) confirmed the marginal-
        # edge bets at 0.02-0.04 were the losers. Lower volume (3-5 bets/
        # day expected instead of 8-11), better PnL/$ in expectation.
        "edge_threshold": 0.06,
        # Smooth daily calibration refits. The new alpha/gamma estimate is
        # noisy because it includes the newest PM-covered outcomes; deploy an
        # EWMA instead of letting one day yank the live blend weights.
        "cal_smooth_weight": 0.25,
        "merge_career_splits": True,
        "n_pa_shrinkage_threshold": 1500,
        "trap_band": None,
        "extra_features": [
            "lineup_career_ops_vs_oppSP",
            "lineup_career_k_pct_vs_oppSP",
            "lineup_career_bb_pct_vs_oppSP",
            "lineup_career_hr_rate_vs_oppSP",
            "lineup_career_n_pa_vs_oppSP",
        ],
        "train_seasons": range(2019, 2025),
        "cal_source": "all_pm_prior",
        "notes": ("D12: 3-arch MLP mini-ensemble on D2's 93 features. "
                    "Promoted 2026-05-19 after passing 5-fold CV."),
    },
    "D2": {
        # D2 = D1 + n_pa shrinkage. Identical to D1 but NaN-outs the four
        # OPS/K%/BB%/HR features when lineup_career_n_pa_vs_oppSP < 500.
        # Discovered 2026-05-17: per-row 5-fold CV showed D1's lineup
        # features carried signal only for high-sample matchups; treating
        # low-n_pa cases as "no info" recovers most of D's calibration
        # while ADDING the high-n_pa signal. 5-fold CV: Δρ² -0.0016 (best),
        # PnL/$ +8.4%, final BK $1,313 (vs D $1,143, D1 $714). HPs match
        # D (50/3/0.05/l2=3) not D1 (200/3/0.02) — the simpler D HPs proved
        # to be the right config in the head-to-head.
        "model_type": "catboost",
        "iterations": 50, "depth": 3, "learning_rate": 0.05,
        "l2_leaf_reg": 3,
        "feature_kwargs": dict(include_team_batter_prev=False,
                                 include_regime_flags=False),
        "use_iso": True,
        "edge_threshold": 0.02,
        # Smooth daily calibration refits. See D12 comment above.
        "cal_smooth_weight": 0.25,
        "merge_career_splits": True,
        "n_pa_shrinkage_threshold": 1500,
        "trap_band": (0.06, 0.08),  # skip |edge| in [0.06, 0.08) — see project_mlb_d2_promoted.md
        "extra_features": [
            "lineup_career_ops_vs_oppSP",
            "lineup_career_k_pct_vs_oppSP",
            "lineup_career_bb_pct_vs_oppSP",
            "lineup_career_hr_rate_vs_oppSP",
            "lineup_career_n_pa_vs_oppSP",
        ],
        "train_seasons": range(2019, 2025),
        "cal_source": "all_pm_prior",
        "notes": ("D2: D HPs + 5 career L/R splits with n_pa>=500 shrinkage. "
                    "Discovered 2026-05-17 as response to D1 rollback. "
                    "Beats both D and D1 on 5-fold CV calibration + PnL."),
    },
    "D10": {
        # D10 = D2 + per-team Weight-of-Evidence features.
        # Discovered 2026-05-18 from residual analysis: TOR/CHC under-predicted,
        # WSH/COL over-predicted by both market AND model. WoE captures the
        # team-specific home-win bias in a single feature per team.
        # YoY r = 0.82-0.84 for woe_home_win — very stable signal.
        # New features (4): own + opp team's home-win WoE + woe_rs + woe_ra
        # Same HPs as D2.
        "model_type": "catboost",
        "iterations": 50, "depth": 3, "learning_rate": 0.05,
        "l2_leaf_reg": 3,
        "feature_kwargs": dict(include_team_batter_prev=False,
                                 include_regime_flags=False),
        "use_iso": True,
        "edge_threshold": 0.02,
        "merge_career_splits": True,
        "merge_team_woe": True,
        "n_pa_shrinkage_threshold": 1500,
        "trap_band": (0.06, 0.08),
        "extra_features": [
            "lineup_career_ops_vs_oppSP",
            "lineup_career_k_pct_vs_oppSP",
            "lineup_career_bb_pct_vs_oppSP",
            "lineup_career_hr_rate_vs_oppSP",
            "lineup_career_n_pa_vs_oppSP",
            "team_woe_home_win",
            "team_woe_rs_per_g",
            "team_woe_ra_per_g",
            "opp_team_woe_home_win",
            "opp_team_woe_rs_per_g",
            "opp_team_woe_ra_per_g",
        ],
        "train_seasons": range(2019, 2025),
        "cal_source": "all_pm_prior",
        "notes": ("D10: D2 + 6 team-WoE features. Targets the team-specific "
                    "biases the residual analysis found (TOR/CHC undervalued, "
                    "WSH/COL overvalued). Built 2026-05-18."),
    },
    "E1": {
        # E1 = D2 + 20 bullpen-deep features (10 own + 10 opp).
        # Targets the 2026-05-22 D12-live diagnostic: D12's losses
        # concentrated in close-home-game zone (5 of 10 fills had
        # p_blend ∈ [0.45, 0.55] AND side=home, 4 lost). Hypothesis:
        # close games are decided by relief + bullpen depth + closer
        # availability, which neither D2's bullpen_features.parquet
        # (5 cols: L14d ERA / K% / BB% / yesterday_pitches /
        # active_arms_L3) nor D's bp features capture beyond coarse
        # season-average usage.
        # bullpen_deep adds: top-3 reliever performance L21d,
        # closer-days-since-last-appearance, closer-pitches-in-last-
        # appearance, top-2-setup-min-days, high-leverage-arms-
        # available today, expected SP IP L5, expected total bullpen
        # workload. Built 2026-05-22.
        "model_type": "catboost",
        "iterations": 50, "depth": 3, "learning_rate": 0.05,
        "l2_leaf_reg": 3,
        "feature_kwargs": dict(include_team_batter_prev=False,
                                 include_regime_flags=False),
        "use_iso": True,
        "edge_threshold": 0.02,
        "merge_career_splits": True,
        "merge_bullpen_deep": True,
        "n_pa_shrinkage_threshold": 1500,
        "extra_features": [
            # Inherited from D2
            "lineup_career_ops_vs_oppSP",
            "lineup_career_k_pct_vs_oppSP",
            "lineup_career_bb_pct_vs_oppSP",
            "lineup_career_hr_rate_vs_oppSP",
            "lineup_career_n_pa_vs_oppSP",
            # NEW: own-team bullpen-deep
            "bp_top3_n_apps_l21d",
            "bp_top3_outs_l21d",
            "bp_top3_era_l21d",
            "bp_top3_kbb_per_bf_l21d",
            "bp_closer_days_since",
            "bp_closer_pitches_last",
            "bp_top2_setup_days_min",
            "bp_high_lev_arms_avail",
            "bp_sp_expected_ip_l5",
            "bp_expected_workload",
            # NEW: opp-team bullpen-deep
            "opp_bp_top3_n_apps_l21d",
            "opp_bp_top3_outs_l21d",
            "opp_bp_top3_era_l21d",
            "opp_bp_top3_kbb_per_bf_l21d",
            "opp_bp_closer_days_since",
            "opp_bp_closer_pitches_last",
            "opp_bp_top2_setup_days_min",
            "opp_bp_high_lev_arms_avail",
            "opp_bp_sp_expected_ip_l5",
            "opp_bp_expected_workload",
        ],
        "train_seasons": range(2019, 2025),
        "cal_source": "all_pm_prior",
        "notes": ("E1: D2 HPs + 5 career-vs-oppSP lineup features + 20 "
                    "bullpen-deep features (own + opp). Built 2026-05-22 "
                    "after D12 live-vs-holdout diagnostic showed close-home-"
                    "game losses, motivating bullpen-depth signal."),
    },
    "D8": {
        # D8 = trimmed D7. Same joins as D7 but extra_features keeps only
        # the features that scored imp > 0.10 in D7 feature-importance.
        # Drops 14 dead-weight features (bat-tracking, expected_xwoba
        # matchup product, near-zero pitch-mix usage features).
        # 10 advanced new features (down from D7's 24).
        # Built 2026-05-18 after D7 showed RAPM + xwoba-by-pt are signal
        # but bat-tracking + matchup product are noise.
        "model_type": "catboost",
        "iterations": 50, "depth": 3, "learning_rate": 0.05,
        "l2_leaf_reg": 3,
        "feature_kwargs": dict(include_team_batter_prev=False,
                                 include_regime_flags=False),
        "use_iso": True,
        "edge_threshold": 0.02,
        "merge_career_splits": True,
        "merge_pbp_advanced": True,
        "merge_lineup_pbp": True,
        "n_pa_shrinkage_threshold": 1500,
        "trap_band": (0.06, 0.08),
        "extra_features": [
            # D2 lineup career splits
            "lineup_career_ops_vs_oppSP",
            "lineup_career_k_pct_vs_oppSP",
            "lineup_career_bb_pct_vs_oppSP",
            "lineup_career_hr_rate_vs_oppSP",
            "lineup_career_n_pa_vs_oppSP",
            # D8 high-importance keepers (imp > 0.10 in D7)
            "sp_prev_year_pitching_rapm",        # imp 2.21
            "lineup_avg_batting_rapm",            # imp 1.39
            "lineup_xwoba_vs_FB",                  # imp 1.25
            "opp_sp_prev_year_pitching_rapm",    # imp 0.89
            "opp_lineup_avg_batting_rapm",        # imp 0.73
            "lineup_xwoba_vs_OS",                  # imp 0.36
            "opp_lineup_xwoba_vs_BR",              # imp 0.29
            "sp_prev_year_fb_usage",               # imp 0.21
            "lineup_xwoba_vs_BR",                  # imp 0.15
            "opp_lineup_bat_speed_mean",           # imp 0.12
        ],
        "train_seasons": range(2019, 2025),
        "cal_source": "all_pm_prior",
        "notes": ("D8: D7 trimmed to high-importance features only "
                    "(10 advanced new features, 108 total). Built "
                    "2026-05-18."),
    },
    "D7": {
        # D7 = D2 + SP-side advanced (RAPM + pitch mix from D6)
        #             + LINEUP-aggregate advanced (own + opp lineup):
        #   * bat-tracking mean (bat_speed, good_swing_pct)
        #   * lineup-avg batting_rapm (prev season)
        #   * lineup xwOBA by pitch group (FB, BR, OS) prev season
        #   * lineup expected xwOBA vs opp_SP pitch mix — the matchup
        # 8 SP-side + 16 lineup features = 24 new features.
        # Same HPs / iso / α/γ as D2.
        "model_type": "catboost",
        "iterations": 50, "depth": 3, "learning_rate": 0.05,
        "l2_leaf_reg": 3,
        "feature_kwargs": dict(include_team_batter_prev=False,
                                 include_regime_flags=False),
        "use_iso": True,
        "edge_threshold": 0.02,
        "merge_career_splits": True,
        "merge_pbp_advanced": True,
        "merge_lineup_pbp": True,
        "n_pa_shrinkage_threshold": 1500,
        "trap_band": (0.06, 0.08),
        "extra_features": [
            "lineup_career_ops_vs_oppSP",
            "lineup_career_k_pct_vs_oppSP",
            "lineup_career_bb_pct_vs_oppSP",
            "lineup_career_hr_rate_vs_oppSP",
            "lineup_career_n_pa_vs_oppSP",
            # SP-side advanced (from D6)
            "sp_prev_year_pitching_rapm",
            "opp_sp_prev_year_pitching_rapm",
            "sp_prev_year_fb_usage",
            "sp_prev_year_br_usage",
            "sp_prev_year_os_usage",
            "opp_sp_prev_year_fb_usage",
            "opp_sp_prev_year_br_usage",
            "opp_sp_prev_year_os_usage",
            # Own-team lineup
            "lineup_bat_speed_mean",
            "lineup_good_swing_pct",
            "lineup_avg_batting_rapm",
            "lineup_xwoba_vs_FB",
            "lineup_xwoba_vs_BR",
            "lineup_xwoba_vs_OS",
            "lineup_expected_xwoba_vs_oppSP",
            # Opp-team lineup
            "opp_lineup_bat_speed_mean",
            "opp_lineup_good_swing_pct",
            "opp_lineup_avg_batting_rapm",
            "opp_lineup_xwoba_vs_FB",
            "opp_lineup_xwoba_vs_BR",
            "opp_lineup_xwoba_vs_OS",
            "opp_lineup_expected_xwoba_vs_oppSP",
        ],
        "train_seasons": range(2019, 2025),
        "cal_source": "all_pm_prior",
        "notes": ("D7: D2 + 24 advanced PBP features (SP-side + own/opp "
                    "lineup aggregates). Built 2026-05-18."),
    },
    "D6": {
        # D6 = D2 + advanced PBP features:
        #   RAPM (prev-year pitching_rapm for own + opp SP) — 2 features
        #   Pitch mix usage (prev-year fb/br/os usage for own + opp) — 6 features
        # 8 new features total. Same HPs / iso / α/γ / threshold / trap_band
        # as D2 to make the ablation apples-to-apples. Pre-promotion gate:
        # must beat D2 by Δρ²≥+0.0025 AND 5-fold CV PnL/$ p<0.025.
        # Built 2026-05-18; RAPM YoY r=0.70 batting / 0.45-0.55 pitching.
        "model_type": "catboost",
        "iterations": 50, "depth": 3, "learning_rate": 0.05,
        "l2_leaf_reg": 3,
        "feature_kwargs": dict(include_team_batter_prev=False,
                                 include_regime_flags=False),
        "use_iso": True,
        "edge_threshold": 0.02,
        "merge_career_splits": True,
        "merge_pbp_advanced": True,
        "n_pa_shrinkage_threshold": 1500,
        "trap_band": (0.06, 0.08),
        "extra_features": [
            "lineup_career_ops_vs_oppSP",
            "lineup_career_k_pct_vs_oppSP",
            "lineup_career_bb_pct_vs_oppSP",
            "lineup_career_hr_rate_vs_oppSP",
            "lineup_career_n_pa_vs_oppSP",
            "sp_prev_year_pitching_rapm",
            "opp_sp_prev_year_pitching_rapm",
            "sp_prev_year_fb_usage",
            "sp_prev_year_br_usage",
            "sp_prev_year_os_usage",
            "opp_sp_prev_year_fb_usage",
            "opp_sp_prev_year_br_usage",
            "opp_sp_prev_year_os_usage",
        ],
        "train_seasons": range(2019, 2025),
        "cal_source": "all_pm_prior",
        "notes": ("D6: D2 + RAPM (per-PA wOBA ridge) + per-pitch-type "
                    "usage. 101 features total. Built 2026-05-18 after "
                    "D3/D4/D5 ablations."),
    },
    "D5": {
        # D5 = Poisson 2-stage. Same 93 features as D2, but instead of
        # one binary classifier we train TWO regressors (Poisson loss):
        #   model_rs: target = home_rs (runs scored by home team)
        #   model_ra: target = home_ra (runs allowed by home team)
        # Derive P(home wins) via Skellam:
        #   P(home wins) = 1 - F_skellam(0, λ_rs, λ_ra) + 0.5 * P(tie)
        # In-sample probe (2026-05-18) showed slight AUC LOSS (-0.002 on
        # blend) but BETTER PnL/$ at every threshold sweep — the Poisson
        # output is shrunk-to-mean which kills extreme-edge false bets
        # the classifier sometimes fires. CAVEAT: Poisson 2-stage
        # underestimates home win rate by ~6pp (HFA leak) — iso step
        # corrects but bias may inflate the PnL via away-side underdogs.
        # Treat as a real ablation candidate alongside D2.
        "model_type": "poisson_2stage",
        # Bigger budget than D2: regression needs more capacity to extract
        # the few percent of run-diff variance the features capture.
        "iterations": 200, "depth": 4, "learning_rate": 0.05,
        "l2_leaf_reg": 3,
        "feature_kwargs": dict(include_team_batter_prev=False,
                                 include_regime_flags=False),
        "use_iso": True,
        "edge_threshold": 0.02,
        "merge_career_splits": True,
        "n_pa_shrinkage_threshold": 1500,
        "trap_band": (0.06, 0.08),
        "extra_features": [
            "lineup_career_ops_vs_oppSP",
            "lineup_career_k_pct_vs_oppSP",
            "lineup_career_bb_pct_vs_oppSP",
            "lineup_career_hr_rate_vs_oppSP",
            "lineup_career_n_pa_vs_oppSP",
        ],
        "train_seasons": range(2019, 2025),
        "cal_source": "all_pm_prior",
        "notes": ("D5: Poisson 2-stage (separate rs / ra regressors) "
                    "via Skellam. Same 93 features as D2. Built "
                    "2026-05-18 after binary classifier head-to-head."),
    },
    "D4": {
        # D4 = D2 + ROLLING-L30d Stuff+ / plate-discipline (replaces D3's
        # prev-year aggregates which regressed on PnL/$). The rolling
        # version is responsive to in-season velocity / pitch-mix changes
        # AND covers rookies / 2019 entries that prev-year missed.
        # Same HPs / iso / α/γ / threshold / trap_band as D2.
        "model_type": "catboost",
        "iterations": 50, "depth": 3, "learning_rate": 0.05,
        "l2_leaf_reg": 3,
        "feature_kwargs": dict(include_team_batter_prev=False,
                                 include_regime_flags=False),
        "use_iso": True,
        "edge_threshold": 0.02,
        "merge_career_splits": True,
        "merge_pbp_rolling": True,
        "n_pa_shrinkage_threshold": 1500,
        "trap_band": (0.06, 0.08),
        "extra_features": [
            "lineup_career_ops_vs_oppSP",
            "lineup_career_k_pct_vs_oppSP",
            "lineup_career_bb_pct_vs_oppSP",
            "lineup_career_hr_rate_vs_oppSP",
            "lineup_career_n_pa_vs_oppSP",
            # D4 rolling L30d PBP-derived features (8 per side)
            "sp_rolling_stuff_plus",
            "sp_rolling_swstr_pct",
            "sp_rolling_csw_pct",
            "sp_rolling_z_whiff_pct",
            "sp_rolling_chase_pct",
            "sp_rolling_first_strike_pct",
            "opp_sp_rolling_stuff_plus",
            "opp_sp_rolling_swstr_pct",
            "opp_sp_rolling_csw_pct",
            "opp_sp_rolling_z_whiff_pct",
            "opp_sp_rolling_chase_pct",
            "opp_sp_rolling_first_strike_pct",
            "bp_lev_weighted_dre_l14d",
            "bp_avg_lev_used_l14d",
            "opp_bp_lev_weighted_dre_l14d",
            "opp_bp_avg_lev_used_l14d",
        ],
        "train_seasons": range(2019, 2025),
        "cal_source": "all_pm_prior",
        "notes": ("D4: D2 + ROLLING-L30d Stuff+/plate-discipline + "
                    "leverage bullpen (16 features). Built 2026-05-18 "
                    "after D3 prev-year version failed ablation."),
    },
    "D3": {
        # D3 = D2 + Statcast PBP features (Stuff+, plate discipline rates,
        # leverage-weighted bullpen quality). Built 2026-05-18.
        # Same HPs / iso / α/γ / threshold / trap_band / shrinkage as D2.
        # New features (18 total):
        #   SP prev-year (×2 for own + opp):
        #     sp_prev_year_stuff_plus, sp_prev_year_results_plus,
        #     sp_prev_year_swstr_pct, sp_prev_year_csw_pct,
        #     sp_prev_year_z_whiff_pct, sp_prev_year_chase_pct,
        #     sp_prev_year_first_strike_pct
        #   Team bullpen (×2 for own + opp), trailing-14d:
        #     bp_lev_weighted_dre_l14d, bp_avg_lev_used_l14d
        # Pre-promotion ablation required: D3 must beat D2 by Δρ²≥+0.0025 AND
        # PnL/$ p<0.025 on both bootstrap CI lower bound and 5-fold CV
        # (the D1 rollback lesson). Run with --variant D3 to train.
        "model_type": "catboost",
        "iterations": 50, "depth": 3, "learning_rate": 0.05,
        "l2_leaf_reg": 3,
        "feature_kwargs": dict(include_team_batter_prev=False,
                                 include_regime_flags=False),
        "use_iso": True,
        "edge_threshold": 0.02,
        "merge_career_splits": True,
        "merge_pbp_features": True,
        "n_pa_shrinkage_threshold": 1500,
        "trap_band": (0.06, 0.08),
        "extra_features": [
            # D2 lineup features
            "lineup_career_ops_vs_oppSP",
            "lineup_career_k_pct_vs_oppSP",
            "lineup_career_bb_pct_vs_oppSP",
            "lineup_career_hr_rate_vs_oppSP",
            "lineup_career_n_pa_vs_oppSP",
            # D3 PBP-derived features
            "sp_prev_year_stuff_plus",
            "sp_prev_year_results_plus",
            "sp_prev_year_swstr_pct",
            "sp_prev_year_csw_pct",
            "sp_prev_year_z_whiff_pct",
            "sp_prev_year_chase_pct",
            "sp_prev_year_first_strike_pct",
            "opp_sp_prev_year_stuff_plus",
            "opp_sp_prev_year_results_plus",
            "opp_sp_prev_year_swstr_pct",
            "opp_sp_prev_year_csw_pct",
            "opp_sp_prev_year_z_whiff_pct",
            "opp_sp_prev_year_chase_pct",
            "opp_sp_prev_year_first_strike_pct",
            "bp_lev_weighted_dre_l14d",
            "bp_avg_lev_used_l14d",
            "opp_bp_lev_weighted_dre_l14d",
            "opp_bp_avg_lev_used_l14d",
        ],
        "train_seasons": range(2019, 2025),
        "cal_source": "all_pm_prior",
        "notes": ("D3: D2 + 18 Statcast-PBP features (Stuff+, plate "
                    "discipline, leverage-weighted bullpen). Built "
                    "2026-05-18; pending ablation vs D2 on 2025 OOS."),
    },
    "C": {
        "model_type": "et_ensemble",
        "feature_kwargs": dict(include_team_batter_prev=False,
                                 include_regime_flags=False),
        "extra_features": [
            "sp_prev_year_era_minus_xera",
            "sp_prev_year_woba_minus_xwoba",
            "opp_sp_prev_year_era_minus_xera",
            "opp_sp_prev_year_woba_minus_xwoba",
        ],
        "use_iso": False,
        "scaffolding_months": [5, 6, 7, 8, 9],  # Oct empty in 2025 PM-covered
        # 72-config Extra Trees grid. All d4 winners on 2026 Δρ² in HP sweep;
        # full ensemble is the no-selection-bias deployment choice (panel-
        # selection is biased toward deep trees that overfit; full ensemble
        # avoids that bias entirely).
        "et_grid": list(itertools.product(
            [300, 500, 1000],  # n_estimators
            [4, 5, 6, 8],      # max_depth
            [20, 30, 50],      # min_samples_leaf
            ["sqrt", 0.5],     # max_features
        )),
        "notes": ("PRIMARY: ET 72-config ensemble + walk-forward panel α/γ "
                    "+ 4 SP luck residual features (91 features total)"),
    },
}


SCAFFOLDING_MONTHS = [5, 6, 7, 8, 9]


def _fit_alpha_gamma_bs(p_fund, p_mk, y, n_bootstrap=300, seed=42):
    """Bootstrap α-CI on the logit-pool fit (same as ev.fit_alpha_gamma but
    inlined here for the panel-fit path in variant C)."""
    res = minimize(ev.neg_ll, [0.0, 1.0],
                    args=(logit(p_fund), logit(p_mk), y),
                    method='Nelder-Mead')
    a, gm = float(res.x[0]), float(res.x[1])
    rng = np.random.default_rng(seed)
    boots = []
    for _ in range(n_bootstrap):
        idx = rng.integers(0, len(y), len(y))
        rb = minimize(ev.neg_ll, [0.0, 1.0],
                       args=(logit(p_fund[idx]), logit(p_mk[idx]), y[idx]),
                       method='Nelder-Mead',
                       options={"maxiter": 150, "xatol": 1e-3})
        boots.append(rb.x[0])
    return a, gm, float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))


def train_variant_c(g: pd.DataFrame) -> Path:
    """Variant C — ET 72-config ensemble + walk-forward panel α/γ.

    Two phases:
      1. SCAFFOLDING (discarded after panel built): for each test month
         in {May..Sep 2025}, train all 72 ET configs on (2019-2024 + 2025
         prior months) → score test month. Stack 5 monthly OOS blocks ×
         72 configs, average across configs → ensemble panel p_fund.
      2. DEPLOY: train all 72 ET configs on the full 2019-2025 pool with
         the same HPs. These are saved in the artifact as `models` list.

    α/γ is fit ONCE on the ensemble's panel (the 5-month stack averaged
    across 72 configs). Saved in bundle.
    """
    cfg = VARIANTS["C"]
    out_path = DATA / "artifact_C.pkl"
    prev_path = DATA / "artifact_C_prev.pkl"

    feats = ev.get_features(**cfg["feature_kwargs"]) + cfg["extra_features"]
    g = g.copy()
    g["game_date"] = pd.to_datetime(g["game_date"])
    g["month"] = g["game_date"].dt.month
    train_base = g[g.season.isin(range(2019, 2025))].dropna(
        subset=["prev_pythag_winpct", "opp_prev_pythag_winpct"]).copy()
    pm_2025 = g[(g.season == 2025) & g.pm_p.notna()].copy()
    pm_2025 = pm_2025.sort_values(["game_date", "gamePk"]).reset_index(drop=True)
    pool = pd.concat([train_base, pm_2025], ignore_index=True)

    print(f"\n=== variant C ({cfg['notes']}) ===", file=sys.stderr)
    print(f"  features: {len(feats)}", file=sys.stderr)
    print(f"  pool (2019-2025): {len(pool):,} rows", file=sys.stderr)
    print(f"  ET configs: {len(cfg['et_grid'])}", file=sys.stderr)

    # === Phase 1: scaffolding panel ===
    X_pool = pool[feats].fillna(0).values
    y_pool = pool["y"].values
    print(f"\n  building walk-forward panel ...", file=sys.stderr)
    t0 = time.time()
    panel_blocks = []  # list of length 72; each is list of (5 months) of p_fund arrays
    # Pre-compute panel skeleton (y + p_mk) once — same across all configs.
    panel_meta = []
    for tm in cfg["scaffolding_months"]:
        te = pm_2025[pm_2025.month == tm]
        panel_meta.append({
            "month": tm,
            "y": te["y"].values,
            "p_mk": np.clip(te["pm_p"].values, 1e-3, 1 - 1e-3),
        })
    panel_y = np.concatenate([m["y"] for m in panel_meta])
    panel_p_mk = np.concatenate([m["p_mk"] for m in panel_meta])

    # For each ET config, run 5 scaffolding fits and collect p_fund for the test month
    config_panel_p = np.zeros((len(cfg["et_grid"]), len(panel_y)))
    for ci, (n_est, depth, leaf, max_feat) in enumerate(cfg["et_grid"]):
        offsets = []
        offset = 0
        for tm in cfg["scaffolding_months"]:
            tr = pd.concat([train_base, pm_2025[pm_2025.month < tm]],
                                ignore_index=True)
            te = pm_2025[pm_2025.month == tm]
            m = ExtraTreesClassifier(
                n_estimators=n_est, max_depth=depth,
                min_samples_leaf=leaf, max_features=max_feat,
                n_jobs=-1, random_state=SEED,
            ).fit(tr[feats].fillna(0).values, tr["y"].values)
            pf = np.clip(m.predict_proba(te[feats].fillna(0).values)[:, 1],
                              1e-2, 1 - 1e-2)
            config_panel_p[ci, offset:offset + len(pf)] = pf
            offset += len(pf)
        if (ci + 1) % 12 == 0:
            print(f"    [{ci+1}/{len(cfg['et_grid'])}] scaffolding elapsed "
                      f"{time.time()-t0:.0f}s", file=sys.stderr)

    # Ensemble panel: arithmetic mean across configs
    p_panel_ens = np.clip(np.mean(config_panel_p, axis=0), 1e-2, 1 - 1e-2)

    # === Fit α/γ on ensemble panel ===
    print(f"\n  fitting α/γ on ensemble panel (n={len(panel_y)}) ...", file=sys.stderr)
    a, gm, a_lo, a_hi = _fit_alpha_gamma_bs(p_panel_ens, panel_p_mk, panel_y)
    p_blend_panel = np.clip(expit(a * logit(p_panel_ens) + gm * logit(panel_p_mk)),
                                     1e-3, 1 - 1e-3)
    _, _, drho_panel, _ = ev.compute_delta_rho2(panel_p_mk, p_blend_panel, panel_y)
    excl = "✓" if (a_lo > 0 or a_hi < 0) else "✗"
    print(f"  α = {a:+.3f}  [95% CI {a_lo:+.3f}, {a_hi:+.3f}]  {excl}")
    print(f"  γ = {gm:+.3f}")
    print(f"  Δρ² on panel (in-sample for α/γ): {drho_panel:+.4f}")

    # === Phase 2: deploy models — train all 72 configs on full 2019-2025 ===
    print(f"\n  training {len(cfg['et_grid'])} deploy models on full pool ...",
              file=sys.stderr)
    t1 = time.time()
    models = []
    for ci, (n_est, depth, leaf, max_feat) in enumerate(cfg["et_grid"]):
        m = ExtraTreesClassifier(
            n_estimators=n_est, max_depth=depth,
            min_samples_leaf=leaf, max_features=max_feat,
            n_jobs=-1, random_state=SEED,
        ).fit(X_pool, y_pool)
        models.append(m)
        if (ci + 1) % 12 == 0:
            print(f"    [{ci+1}/{len(cfg['et_grid'])}] deploy fit elapsed "
                      f"{time.time()-t1:.0f}s", file=sys.stderr)

    # === Rotate & save ===
    if out_path.exists():
        if prev_path.exists():
            prev_path.unlink()
        out_path.rename(prev_path)
        print(f"  rotated {out_path.name} → {prev_path.name}", file=sys.stderr)

    bundle = {
        "variant": "C",
        "model_type": "et_ensemble",
        "feature_set": feats,
        "models": models,         # list of 72 ExtraTreesClassifier
        "iso": None,              # not used for variant C
        "use_iso": False,
        "alpha": a, "gamma": gm,
        "alpha_ci": (a_lo, a_hi),
        "cap": CAP,
        "edge_threshold": EDGE_THRESHOLD,
        "kelly_frac": KELLY_FRAC,
        "trained_thru": str(pool["game_date"].max().date()),
        "val_thru": str(pm_2025["game_date"].max().date()),
        "drho_panel_in_sample": drho_panel,
        "meta": {
            "model_class": "ExtraTreesEnsemble",
            "n_models": len(models),
            "et_grid": cfg["et_grid"],
            "seed": SEED,
            "use_iso": False,
            "n_pool": len(pool),
            "n_panel": len(panel_y),
            "n_features": len(feats),
            "scaffolding_months": cfg["scaffolding_months"],
            "variant_notes": cfg["notes"],
        },
    }
    with out_path.open("wb") as f:
        pickle.dump(bundle, f, protocol=pickle.HIGHEST_PROTOCOL)
    size_mb = out_path.stat().st_size / 1e6
    print(f"\n  wrote {out_path.name} ({size_mb:.1f} MB)", file=sys.stderr)
    return out_path


def _merge_career_splits(g: pd.DataFrame,
                              n_pa_threshold: float = 0) -> pd.DataFrame:
    """Merge career_splits_features.parquet (per-game lineup L/R splits vs
    opp SP hand) onto g. Used by variant D1.

    When n_pa_threshold > 0 (variant D2): NaN-out the OPS/K%/BB%/HR features
    when lineup_career_n_pa_vs_oppSP < threshold. Lets CatBoost treat
    low-sample matchups as 'no info' rather than committing to noisy stats.
    Empirically (5-fold CV) thr=500 gives best Brier; thr=1500 best PnL/$.
    See feedback_mlb_d1_rollback.md for the diagnosis."""
    cs_path = DATA / "career_splits_features.parquet"
    if not cs_path.exists():
        raise FileNotFoundError(
            f"{cs_path} not found — run build_career_splits.py first")
    cs = pd.read_parquet(cs_path)
    cs["gamePk"] = cs["gamePk"].astype(int)
    cs["team_id"] = cs["team_id"].astype(int)
    merge_cols = [c for c in cs.columns if c.startswith("lineup_career_")]
    g = g.merge(cs[["gamePk", "team_id"] + merge_cols],
                  on=["gamePk", "team_id"], how="left")
    if n_pa_threshold > 0:
        scalable = [c for c in merge_cols if c != "lineup_career_n_pa_vs_oppSP"]
        mask = g["lineup_career_n_pa_vs_oppSP"] < n_pa_threshold
        for c in scalable:
            g.loc[mask, c] = float("nan")
    return g


def _merge_pbp_features(g: pd.DataFrame) -> pd.DataFrame:
    """Merge Statcast-PBP-derived features onto g for variant D3.

    Joins three parquets:
      stuff_plus.parquet       (pitcher_id, season) →
        sp_prev_year_stuff_plus, sp_prev_year_results_plus
      plate_discipline.parquet (pitcher_id, season) →
        sp_prev_year_swstr_pct, sp_prev_year_csw_pct,
        sp_prev_year_z_whiff_pct, sp_prev_year_chase_pct,
        sp_prev_year_first_strike_pct
      leverage_bullpen.parquet (team_abbr, asof_date) →
        bp_lev_weighted_dre_l14d, bp_avg_lev_used_l14d

    Each is joined twice: own-side (team_id) and opp-side (opp_id). The
    SP feature key is (sp_id, season-1) — prev-year to avoid leakage,
    same convention as sp_prev_year_xera. The bullpen feature is
    trailing-14d ending the day BEFORE game_date (the parquet bakes the
    shift in), so we join on game_date directly.
    """
    # Pull sp_id per (gamePk, team_id) and (gamePk, opp_id) from
    # starter_features.parquet — add_starter_features drops sp_id when
    # joining onto features.parquet, so we re-read it here.
    sf_path = DATA / "starter_features.parquet"
    if not sf_path.exists():
        raise FileNotFoundError(
            f"{sf_path} not found — run build_starter_features.py first")
    sf_ids = pd.read_parquet(sf_path, columns=["gamePk", "team_id", "sp_id"])
    sf_ids["gamePk"] = sf_ids["gamePk"].astype(int)
    sf_ids["team_id"] = sf_ids["team_id"].astype(int)
    g = g.merge(sf_ids.rename(columns={"sp_id": "_own_sp_id"}),
                  on=["gamePk", "team_id"], how="left")
    g = g.merge(sf_ids.rename(columns={"team_id": "opp_id",
                                              "sp_id": "_opp_sp_id"}),
                  on=["gamePk", "opp_id"], how="left")

    # ---- SP prev-year features ----
    sp_path = DATA / "stuff_plus.parquet"
    pd_path = DATA / "plate_discipline.parquet"
    if not sp_path.exists() or not pd_path.exists():
        raise FileNotFoundError(
            "stuff_plus.parquet or plate_discipline.parquet missing — "
            "run build_stuff_plus.py + build_plate_discipline.py")
    stuff = pd.read_parquet(sp_path)
    disc = pd.read_parquet(pd_path)
    # Rename plate discipline o_swing_pct → chase_pct for consistency
    disc = disc.rename(columns={"o_swing_pct": "chase_pct",
                                  "first_pitch_strike_pct": "first_strike_pct"})

    sp_keep = ["pitcher_id", "season", "stuff_plus", "results_plus"]
    pd_keep = ["pitcher_id", "season", "swstr_pct", "csw_pct",
                "z_whiff_pct", "chase_pct", "first_strike_pct"]
    sp_tab = stuff[sp_keep].rename(columns={
        "stuff_plus": "stuff_plus_raw",
        "results_plus": "results_plus_raw",
    })
    pd_tab = disc[pd_keep]

    g["prev_season"] = g["season"] - 1

    def _attach_sp(side: str, sp_id_col: str) -> None:
        # Stuff+
        prefix = "sp" if side == "own" else "opp_sp"
        s = sp_tab.rename(columns={
            "pitcher_id": sp_id_col, "season": "prev_season",
            "stuff_plus_raw": f"{prefix}_prev_year_stuff_plus",
            "results_plus_raw": f"{prefix}_prev_year_results_plus",
        })
        d = pd_tab.rename(columns={
            "pitcher_id": sp_id_col, "season": "prev_season",
            "swstr_pct": f"{prefix}_prev_year_swstr_pct",
            "csw_pct": f"{prefix}_prev_year_csw_pct",
            "z_whiff_pct": f"{prefix}_prev_year_z_whiff_pct",
            "chase_pct": f"{prefix}_prev_year_chase_pct",
            "first_strike_pct": f"{prefix}_prev_year_first_strike_pct",
        })
        nonlocal g_state
        g_state[0] = g_state[0].merge(
            s, on=[sp_id_col, "prev_season"], how="left")
        g_state[0] = g_state[0].merge(
            d, on=[sp_id_col, "prev_season"], how="left")

    g_state = [g]
    _attach_sp("own", "_own_sp_id")
    _attach_sp("opp", "_opp_sp_id")
    g = g_state[0]

    # ---- Bullpen leverage (team-day, trailing-14d) ----
    bp_path = DATA / "leverage_bullpen.parquet"
    if not bp_path.exists():
        raise FileNotFoundError(
            f"{bp_path} missing — run build_leverage_bullpen.py")
    bp = pd.read_parquet(bp_path)
    bp = bp.rename(columns={"asof_date": "game_date"})
    bp["game_date"] = pd.to_datetime(bp["game_date"])
    bp_keep = ["team_abbr", "game_date",
                "bp_lev_weighted_dre_l14d", "bp_avg_lev_used_l14d"]
    bp = bp[bp_keep]
    g["game_date"] = pd.to_datetime(g["game_date"])
    g = g.merge(bp, on=["team_abbr", "game_date"], how="left")
    g = g.merge(
        bp.rename(columns={"team_abbr": "opp_abbr",
                              "bp_lev_weighted_dre_l14d":
                                  "opp_bp_lev_weighted_dre_l14d",
                              "bp_avg_lev_used_l14d":
                                  "opp_bp_avg_lev_used_l14d"}),
        on=["opp_abbr", "game_date"], how="left")

    # Cleanup: drop the join-only columns
    g = g.drop(columns=["_own_sp_id", "_opp_sp_id", "prev_season"],
                errors="ignore")
    return g


def _merge_pbp_rolling(g: pd.DataFrame) -> pd.DataFrame:
    """Merge ROLLING-L30d PBP features onto g for variant D4.

    Uses an as-of join: for each (game_pk, sp_id, game_date), look up the
    pitcher's most recent rolling row with asof_date < game_date. This
    is leakproof — we never use pitches from the same day or later.

    Joins:
      pbp_rolling.parquet (pitcher_id, asof_date) →
        sp_rolling_stuff_plus, sp_rolling_swstr_pct, etc.
      leverage_bullpen.parquet (team_abbr, asof_date) → bullpen features
    """
    sf_path = DATA / "starter_features.parquet"
    if not sf_path.exists():
        raise FileNotFoundError(f"{sf_path} missing")
    sf_ids = pd.read_parquet(sf_path, columns=["gamePk", "team_id", "sp_id"])
    sf_ids["gamePk"] = sf_ids["gamePk"].astype(int)
    sf_ids["team_id"] = sf_ids["team_id"].astype(int)
    g = g.merge(sf_ids.rename(columns={"sp_id": "_own_sp_id"}),
                  on=["gamePk", "team_id"], how="left")
    g = g.merge(sf_ids.rename(columns={"team_id": "opp_id",
                                              "sp_id": "_opp_sp_id"}),
                  on=["gamePk", "opp_id"], how="left")

    roll_path = DATA / "pbp_rolling.parquet"
    if not roll_path.exists():
        raise FileNotFoundError(
            f"{roll_path} missing — run build_pbp_rolling.py")
    roll = pd.read_parquet(roll_path)
    roll["asof_date"] = pd.to_datetime(roll["asof_date"])
    roll["pitcher_id"] = roll["pitcher_id"].astype(float)
    g["game_date"] = pd.to_datetime(g["game_date"])

    rolling_cols = ["rolling_stuff_plus", "rolling_swstr_pct",
                    "rolling_csw_pct", "rolling_z_whiff_pct",
                    "rolling_chase_pct", "rolling_first_strike_pct"]

    def _asof_attach(side: str, sp_id_col: str) -> pd.DataFrame:
        """Per-side as-of merge. pandas merge_asof requires the `on`/
        `left_on` column to be globally sorted in both frames."""
        prefix = "sp" if side == "own" else "opp_sp"
        g_sub = g[["game_date", sp_id_col]].copy()
        g_sub["pitcher_id"] = g_sub[sp_id_col]
        g_sub = g_sub.dropna(subset=["pitcher_id"]).copy()
        g_sub["pitcher_id"] = g_sub["pitcher_id"].astype(float)
        # merge_asof requires both frames sorted on the time col
        g_sub = g_sub.sort_values("game_date").reset_index()
        r = roll.sort_values("asof_date").reset_index(drop=True)
        merged = pd.merge_asof(
            g_sub, r[["pitcher_id", "asof_date"] + rolling_cols],
            by="pitcher_id", left_on="game_date", right_on="asof_date",
            direction="backward", allow_exact_matches=False)
        rename = {c: c.replace("rolling_", f"{prefix}_rolling_")
                  for c in rolling_cols}
        merged = merged.rename(columns=rename)
        merged = merged.set_index("index")
        cols = [c.replace("rolling_", f"{prefix}_rolling_")
                for c in rolling_cols]
        return merged[cols]

    own = _asof_attach("own", "_own_sp_id")
    opp = _asof_attach("opp", "_opp_sp_id")
    # Re-attach to g by index alignment
    for col in own.columns: g[col] = own[col]
    for col in opp.columns: g[col] = opp[col]

    # Bullpen leverage (same as in _merge_pbp_features)
    bp_path = DATA / "leverage_bullpen.parquet"
    if bp_path.exists():
        bp = pd.read_parquet(bp_path).rename(columns={"asof_date": "game_date"})
        bp["game_date"] = pd.to_datetime(bp["game_date"])
        bp_keep = ["team_abbr", "game_date",
                    "bp_lev_weighted_dre_l14d", "bp_avg_lev_used_l14d"]
        bp = bp[bp_keep]
        g = g.merge(bp, on=["team_abbr", "game_date"], how="left")
        g = g.merge(
            bp.rename(columns={"team_abbr": "opp_abbr",
                                  "bp_lev_weighted_dre_l14d":
                                      "opp_bp_lev_weighted_dre_l14d",
                                  "bp_avg_lev_used_l14d":
                                      "opp_bp_avg_lev_used_l14d"}),
            on=["opp_abbr", "game_date"], how="left")
    g = g.drop(columns=["_own_sp_id", "_opp_sp_id"], errors="ignore")
    return g


def _merge_pbp_advanced(g: pd.DataFrame) -> pd.DataFrame:
    """Merge per-(SP, prev_season) advanced PBP features onto g for D6.

    Adds 3 feature groups, all SP-side (own + opp, 2 columns each):
      RAPM:         pitching_rapm  → per-PA wOBA prevented (ridge-regressed)
      Pitch mix:    fb_usage, br_usage, os_usage   (% pitches by group)
      Bat-tracking: SKIPPED for now (needs lineup aggregation, future work)
                    Pitch-type batter splits also need lineup agg → future.

    Joins via starter_features.parquet's (gamePk, team_id) → sp_id.
    """
    sf_path = DATA / "starter_features.parquet"
    if not sf_path.exists():
        raise FileNotFoundError(f"{sf_path} missing")
    sf_ids = pd.read_parquet(sf_path,
                                  columns=["gamePk", "team_id", "sp_id"])
    sf_ids["gamePk"] = sf_ids["gamePk"].astype(int)
    sf_ids["team_id"] = sf_ids["team_id"].astype(int)
    g = g.merge(sf_ids.rename(columns={"sp_id": "_own_sp_id"}),
                  on=["gamePk", "team_id"], how="left")
    g = g.merge(sf_ids.rename(columns={"team_id": "opp_id",
                                              "sp_id": "_opp_sp_id"}),
                  on=["gamePk", "opp_id"], how="left")
    g["prev_season"] = g["season"] - 1

    # ---- RAPM (prev-year, pitching only) ----
    rapm_path = DATA / "mlb_rapm.parquet"
    if not rapm_path.exists():
        raise FileNotFoundError(
            f"{rapm_path} missing — run build_mlb_rapm.py first")
    rapm = pd.read_parquet(rapm_path)
    rapm_pit = rapm[rapm["role"] == "pitching"][
        ["player_id", "season", "rapm", "n_pa"]].copy()
    rapm_pit = rapm_pit.rename(columns={
        "rapm": "pitching_rapm",
        "n_pa": "rapm_n_pa",
    })

    for side, sp_col in (("own", "_own_sp_id"), ("opp", "_opp_sp_id")):
        prefix = "sp" if side == "own" else "opp_sp"
        s = rapm_pit.rename(columns={
            "player_id": sp_col, "season": "prev_season",
            "pitching_rapm": f"{prefix}_prev_year_pitching_rapm",
            "rapm_n_pa": f"{prefix}_prev_year_rapm_n_pa",
        })
        g = g.merge(s, on=[sp_col, "prev_season"], how="left")

    # ---- Pitch type usage (prev-year) ----
    pt_path = DATA / "pitch_type_splits_pitcher.parquet"
    if not pt_path.exists():
        raise FileNotFoundError(f"{pt_path} missing")
    pt = pd.read_parquet(pt_path)
    pt_wide = pt.pivot_table(index=["pitcher_id", "season"],
                                  columns="pt_group",
                                  values="usage_pct",
                                  fill_value=0.0).reset_index()
    pt_wide.columns.name = None
    pt_wide = pt_wide.rename(columns={"FB": "fb_usage",
                                              "BR": "br_usage",
                                              "OS": "os_usage"})

    for side, sp_col in (("own", "_own_sp_id"), ("opp", "_opp_sp_id")):
        prefix = "sp" if side == "own" else "opp_sp"
        s = pt_wide.rename(columns={
            "pitcher_id": sp_col, "season": "prev_season",
            "fb_usage": f"{prefix}_prev_year_fb_usage",
            "br_usage": f"{prefix}_prev_year_br_usage",
            "os_usage": f"{prefix}_prev_year_os_usage",
        })
        g = g.merge(s, on=[sp_col, "prev_season"], how="left")

    g = g.drop(columns=["_own_sp_id", "_opp_sp_id", "prev_season"],
                 errors="ignore")
    return g


def _merge_team_woe(g: pd.DataFrame) -> pd.DataFrame:
    """Merge team Weight-of-Evidence features per (team, season) for D10.

    Joins per (team_id, season) → woe_home_win, woe_rs_per_g, woe_ra_per_g.
    Then re-joins for opp_id to get opp_team_woe_* columns.
    """
    woe_path = DATA / "team_woe.parquet"
    if not woe_path.exists():
        raise FileNotFoundError(f"{woe_path} missing — run build_team_woe.py")
    woe = pd.read_parquet(woe_path)
    woe["team_id"] = woe["team_id"].astype(int)
    woe["season"] = woe["season"].astype(int)

    keep = ["team_id", "season", "woe_home_win",
            "woe_rs_per_g", "woe_ra_per_g"]
    own = woe[keep].rename(columns={
        "woe_home_win": "team_woe_home_win",
        "woe_rs_per_g": "team_woe_rs_per_g",
        "woe_ra_per_g": "team_woe_ra_per_g",
    })
    opp = woe[keep].rename(columns={
        "team_id": "opp_id",
        "woe_home_win": "opp_team_woe_home_win",
        "woe_rs_per_g": "opp_team_woe_rs_per_g",
        "woe_ra_per_g": "opp_team_woe_ra_per_g",
    })
    g = g.merge(own, on=["team_id", "season"], how="left")
    g = g.merge(opp, on=["opp_id", "season"], how="left")
    return g


def _merge_bullpen_deep(g: pd.DataFrame) -> pd.DataFrame:
    """Merge bullpen_deep_features.parquet for own-team AND opp-team.

    Adds 10 features per side targeting close-game bullpen quality +
    workload state (top-3 reliever performance L21d, closer days
    since last appearance, high-leverage arms available today,
    expected starter IP). Built 2026-05-22 as E1 candidate after
    diagnostic showed D12 losses concentrated in close-home-game zone
    where bullpen + late-inning depth decides games.
    """
    lpath = DATA / "bullpen_deep_features.parquet"
    if not lpath.exists():
        raise FileNotFoundError(
            f"{lpath} missing — run build_bullpen_deep_features.py")
    bp = pd.read_parquet(lpath)
    bp["gamePk"] = bp["gamePk"].astype(int)
    bp["team_id"] = bp["team_id"].astype(int)

    own_cols = [c for c in bp.columns
                       if c.startswith("bp_") and c not in ("gamePk", "team_id")]
    # Own-team merge keeps bp_* prefix
    g = g.merge(bp[["gamePk", "team_id"] + own_cols],
                  on=["gamePk", "team_id"], how="left")
    # Opp-team merge → opp_bp_*
    opp_rename = {c: f"opp_{c}" for c in own_cols}
    bp_opp = bp[["gamePk", "team_id"] + own_cols].rename(
        columns={"team_id": "opp_id", **opp_rename})
    g = g.merge(bp_opp, on=["gamePk", "opp_id"], how="left")
    return g


def _merge_lineup_pbp(g: pd.DataFrame) -> pd.DataFrame:
    """Merge lineup_pbp_features.parquet for own-team AND opp-team.

    The parquet is keyed by (gamePk, team_id) and gives the starting-9
    aggregate. Own-team merge keeps the lineup_* prefix; opp-team merge
    renames to opp_lineup_*.
    """
    lpath = DATA / "lineup_pbp_features.parquet"
    if not lpath.exists():
        raise FileNotFoundError(
            f"{lpath} missing — run build_lineup_pbp_features.py")
    lp = pd.read_parquet(lpath)
    lp["gamePk"] = lp["gamePk"].astype(int)
    lp["team_id"] = lp["team_id"].astype(int)

    own_cols = [c for c in lp.columns if c.startswith("lineup_")]
    # Own-team merge
    g = g.merge(lp[["gamePk", "team_id"] + own_cols],
                  on=["gamePk", "team_id"], how="left")
    # Opp-team merge
    opp_rename = {c: f"opp_{c}" for c in own_cols}
    lp_opp = lp[["gamePk", "team_id"] + own_cols].rename(
        columns={"team_id": "opp_id", **opp_rename})
    g = g.merge(lp_opp, on=["gamePk", "opp_id"], how="left")
    return g


def _smooth_alpha_gamma(variant: str, cfg: dict, out_path: Path,
                        raw_alpha: float, raw_gamma: float) -> tuple[float, float, dict]:
    """Deploy an EWMA-smoothed alpha/gamma calibration.

    Daily PM-covered outcomes are informative but noisy. For D2/D12 we fit the
    fresh calibration each run, pass it through the existing safety checks, then
    deploy only a fraction of that move versus the currently live artifact.
    """
    weight = cfg.get("cal_smooth_weight")
    meta = {
        "enabled": bool(weight is not None),
        "weight": float(weight) if weight is not None else None,
        "raw_alpha": float(raw_alpha),
        "raw_gamma": float(raw_gamma),
    }
    if weight is None:
        return raw_alpha, raw_gamma, meta
    weight = float(weight)
    if not (0.0 < weight <= 1.0):
        raise ValueError(f"{variant} cal_smooth_weight must be in (0, 1], got {weight}")
    if weight >= 1.0 or not out_path.exists():
        meta.update({
            "applied": False,
            "reason": "no_previous_artifact" if not out_path.exists() else "weight_1",
        })
        return raw_alpha, raw_gamma, meta
    try:
        with out_path.open("rb") as f:
            prev = pickle.load(f)
        prev_alpha = float(prev["alpha"])
        prev_gamma = float(prev["gamma"])
    except Exception as exc:
        meta.update({"applied": False, "reason": f"previous_unreadable:{exc}"})
        return raw_alpha, raw_gamma, meta

    alpha = (weight * raw_alpha) + ((1.0 - weight) * prev_alpha)
    gamma = (weight * raw_gamma) + ((1.0 - weight) * prev_gamma)
    meta.update({
        "applied": True,
        "previous_alpha": prev_alpha,
        "previous_gamma": prev_gamma,
        "deployed_alpha": float(alpha),
        "deployed_gamma": float(gamma),
    })
    print(f"  calibration EWMA ({variant}): weight={weight:.2f}  "
          f"alpha raw {raw_alpha:+.3f} -> deployed {alpha:+.3f} "
          f"(prev {prev_alpha:+.3f})")
    print(f"  calibration EWMA ({variant}): weight={weight:.2f}  "
          f"gamma raw {raw_gamma:+.3f} -> deployed {gamma:+.3f} "
          f"(prev {prev_gamma:+.3f})")
    return float(alpha), float(gamma), meta


def train_one(variant: str, g: pd.DataFrame) -> Path:
    cfg = VARIANTS[variant]
    out_path = DATA / f"artifact_{variant}.pkl"
    prev_path = DATA / f"artifact_{variant}_prev.pkl"

    feats = ev.get_features(**cfg["feature_kwargs"])
    # D1 extends D with own-team career splits (5 features). The merge has
    # to happen on a working copy of g so other variants in the same run
    # aren't affected by leftover columns.
    extra_feats = cfg.get("extra_features", [])
    if cfg.get("merge_career_splits"):
        thr = cfg.get("n_pa_shrinkage_threshold", 0)
        g = _merge_career_splits(g, n_pa_threshold=thr)
    if cfg.get("merge_pbp_features"):
        g = _merge_pbp_features(g)
    if cfg.get("merge_pbp_rolling"):
        g = _merge_pbp_rolling(g)
    if cfg.get("merge_pbp_advanced"):
        g = _merge_pbp_advanced(g)
    if cfg.get("merge_lineup_pbp"):
        g = _merge_lineup_pbp(g)
    if cfg.get("merge_team_woe"):
        g = _merge_team_woe(g)
    if cfg.get("merge_bullpen_deep"):
        g = _merge_bullpen_deep(g)
    feats = feats + extra_feats
    train_seasons = cfg.get("train_seasons", range(2019, 2025))
    cal_source = cfg.get("cal_source", "s2_half")
    train = g[g.season.isin(train_seasons)].dropna(
        subset=["prev_pythag_winpct", "opp_prev_pythag_winpct"]).copy()
    if cal_source == "s2_half":
        g_2025_pm = g[(g.season == 2025) & g.pm_p.notna()].copy()
        g_2025_pm = g_2025_pm.sort_values(
            ["game_date", "gamePk"]).reset_index(drop=True)
        half = len(g_2025_pm) // 2
        val = g_2025_pm.iloc[:half].copy()
        val_label = "Sample 2 (2025 H1 PM-covered)"
    elif cal_source == "2026":
        val = g[(g.season == 2026) & g.pm_p.notna()].copy()
        val = val.sort_values(["game_date", "gamePk"]).reset_index(drop=True)
        val_label = "2026 PM-covered (forward — in-sample for α/γ)"
    elif cal_source == "all_pm_prior":
        # Online walk-forward analog: iso + α/γ on ALL settled PM data
        # (everything PM-covered with a non-null outcome).
        val = g[g.pm_p.notna() & g["y"].notna()].copy()
        val = val.sort_values(["game_date", "gamePk"]).reset_index(drop=True)
        val_label = "ALL prior PM-covered (online-walkforward analog)"
    else:
        raise ValueError(f"unknown cal_source={cal_source!r}")

    print(f"\n=== variant {variant} ({cfg['notes']}) ===", file=sys.stderr)
    print(f"  features: {len(feats)}", file=sys.stderr)
    print(f"  train seasons: {list(train_seasons)}  → {len(train)} rows",
              file=sys.stderr)
    print(f"  val ({val_label}): {len(val)} rows  "
          f"({val.game_date.min().date()} → {val.game_date.max().date()})",
          file=sys.stderr)
    print(f"  hp: iters={cfg['iterations']} depth={cfg['depth']} "
          f"lr={cfg['learning_rate']} l2={cfg['l2_leaf_reg']}",
          file=sys.stderr)

    t0 = time.time()
    if cfg["model_type"] == "mlp_ensemble":
        # 3-arch MLP ensemble. The wrapper class exposes predict_proba()
        # so the rest of this function treats it like any other model.
        from mlp_ensemble import MLPEnsemble
        model = MLPEnsemble(seed=SEED)
        Xt_arr = train[feats].fillna(0).astype(float).values
        yt_arr = train["y"].values
        model.fit(Xt_arr, yt_arr)
        Xv_arr = val[feats].fillna(0).astype(float).values
        p_val_raw = model.predict_proba(Xv_arr)[:, 1]
        rs_model = None; ra_model = None
    elif cfg["model_type"] == "poisson_2stage":
        # Train TWO Poisson regressors (rs and ra) on the same features,
        # then derive P(home wins) via the Skellam distribution.
        from scipy.stats import skellam   # local import — only D5 needs it
        rs_model = cb.CatBoostRegressor(
            iterations=cfg["iterations"], depth=cfg["depth"],
            learning_rate=cfg["learning_rate"],
            l2_leaf_reg=cfg["l2_leaf_reg"],
            loss_function="Poisson", verbose=0, random_seed=SEED)
        ra_model = cb.CatBoostRegressor(
            iterations=cfg["iterations"], depth=cfg["depth"],
            learning_rate=cfg["learning_rate"],
            l2_leaf_reg=cfg["l2_leaf_reg"],
            loss_function="Poisson", verbose=0, random_seed=SEED + 1)
        Xt = train[feats].fillna(0).values
        rs_model.fit(Xt, train["rs"].astype(float).values)
        ra_model.fit(Xt, train["ra"].astype(float).values)
        Xv = val[feats].fillna(0).values
        lam_rs = np.clip(rs_model.predict(Xv), 0.5, 15.0)
        lam_ra = np.clip(ra_model.predict(Xv), 0.5, 15.0)
        # P(home wins) = P(rs > ra) + 0.5 * P(rs == ra)
        p_strict_win = 1 - skellam.cdf(0, lam_rs, lam_ra)
        p_tie = skellam.pmf(0, lam_rs, lam_ra)
        p_val_raw = np.clip(p_strict_win + 0.5 * p_tie, 1e-3, 1 - 1e-3)
        model = None   # back-compat slot; rs_model / ra_model are the real ones
    else:
        model = cb.CatBoostClassifier(
            iterations=cfg["iterations"], depth=cfg["depth"],
            learning_rate=cfg["learning_rate"],
            l2_leaf_reg=cfg["l2_leaf_reg"],
            loss_function="Logloss", verbose=0, random_seed=SEED)
        model.fit(train[feats].fillna(0).values, train["y"].values)
        p_val_raw = model.predict_proba(val[feats].fillna(0).values)[:, 1]
        rs_model = None
        ra_model = None
    print(f"  fit in {time.time()-t0:.1f}s", file=sys.stderr)

    p_mk_val = np.clip(val["pm_p"].values, 1e-3, 1 - 1e-3)

    use_iso = cfg.get("use_iso", True)
    # Always fit iso (cheap; stored for diagnostics). Whether we USE it for
    # α/γ fitting + prediction is controlled by use_iso.
    iso = IsotonicRegression(out_of_bounds="clip").fit(p_val_raw, val["y"].values)
    if use_iso:
        p_val_fund = np.clip(iso.predict(p_val_raw), 1 - CAP, CAP)
    else:
        # Raw probs (clipped) feed α/γ directly. Skip iso entirely.
        p_val_fund = np.clip(p_val_raw, 1e-2, 1 - 1e-2)
    a, gm, a_lo, a_hi = ev.fit_alpha_gamma(p_val_fund, p_mk_val,
                                                val["y"].values,
                                                n_bootstrap=300)
    print(f"  use_iso = {use_iso}")
    print(f"  α = {a:+.3f}  [95% CI {a_lo:+.3f}, {a_hi:+.3f}]")
    print(f"  γ = {gm:+.3f}")

    # SAFETY GUARD (added 2026-05-25 — mirrors tennis fix). Refuse to
    # ship a pathological calibration. Tennis had its calibration
    # silently corrupted for 3 days by a daily refit on n=9-20 panels
    # producing γ<0 ("market signal inversion"). Same failure mode is
    # possible here if pm_features.parquet or val slice ever shrinks.
    MIN_PANEL = 200          # require ≥200 val rows for α/γ fit
    MAX_ALPHA_CI_WIDTH = 2.0  # bootstrap CI on α can't span > 2.0
    safety_violations: list[str] = []
    if len(val) < MIN_PANEL:
        safety_violations.append(
            f"val panel {len(val)} < {MIN_PANEL} (calibration unstable)")
    if gm < 0:
        safety_violations.append(
            f"γ = {gm:+.3f} < 0 (market signal inversion — likely leak)")
    if (a_hi - a_lo) > MAX_ALPHA_CI_WIDTH:
        safety_violations.append(
            f"α CI width {a_hi - a_lo:.2f} > {MAX_ALPHA_CI_WIDTH} "
            f"(bootstrap can't pin α down)")
    if a_lo <= 0:
        safety_violations.append(
            f"α CI {a_lo:+.3f} → {a_hi:+.3f} crosses 0 (not stat sig)")
    if safety_violations:
        print(f"  ⛔ SAFETY: refusing to ship pathological calibration "
                  f"for variant {variant}:", file=sys.stderr)
        for v in safety_violations:
            print(f"    - {v}", file=sys.stderr)
        print(f"    Restoring previous artifact_{variant}.pkl.",
                  file=sys.stderr)
        # Roll the previous-rotation back into place if possible.
        if prev_path.exists():
            if out_path.exists():
                out_path.unlink()
            prev_path.rename(out_path)
            print(f"    rolled back: {prev_path.name} → {out_path.name}",
                      file=sys.stderr)
        else:
                print(f"    WARN: no previous artifact to restore for "
                      f"{variant}", file=sys.stderr)
        return out_path   # caller treats this as no-op
    raw_a, raw_gm = a, gm
    a, gm, cal_smoothing = _smooth_alpha_gamma(variant, cfg, out_path,
                                                raw_a, raw_gm)
    p_blend = np.clip(expit(a * logit(p_val_fund) + gm * logit(p_mk_val)),
                       1e-3, 1 - 1e-3)
    print(f"  val log-loss:  market={log_loss(val['y'].values, p_mk_val):.4f}"
          f"  blend={log_loss(val['y'].values, p_blend):.4f}")

    # Rotate this variant's previous artifact
    if out_path.exists():
        if prev_path.exists():
            prev_path.unlink()
        out_path.rename(prev_path)
        print(f"  rotated {out_path.name} → {prev_path.name}", file=sys.stderr)

    bundle = {
        "variant": variant,
        "model_type": cfg["model_type"],
        "feature_set": feats,
        "model": model,                # None for poisson_2stage
        "rs_model": rs_model,          # None for binary classifier
        "ra_model": ra_model,
        "iso": iso,
        "use_iso": use_iso,
        "alpha": a, "gamma": gm,
        "raw_alpha": raw_a, "raw_gamma": raw_gm,
        "calibration_smoothing": cal_smoothing,
        "alpha_ci": (a_lo, a_hi),
        "cap": CAP,
        "edge_threshold": cfg.get("edge_threshold", EDGE_THRESHOLD),
        "trap_band": cfg.get("trap_band"),
        "n_pa_shrinkage_threshold": cfg.get("n_pa_shrinkage_threshold", 0),
        "kelly_frac": KELLY_FRAC,
        "trained_thru": str(train.game_date.max().date()),
        "val_thru": str(val.game_date.max().date()),
        "meta": {
            "model_class": ("Poisson2Stage" if cfg["model_type"] == "poisson_2stage"
                                 else "MLPEnsemble" if cfg["model_type"] == "mlp_ensemble"
                                 else "CatBoost"),
            "iterations": cfg["iterations"],
            "depth": cfg["depth"],
            "lr": cfg["learning_rate"],
            "l2_leaf_reg": cfg["l2_leaf_reg"],
            "seed": SEED,
            "use_iso": use_iso,
            "n_train": len(train), "n_val": len(val),
            "n_features": len(feats),
            "calibration_smoothing": cal_smoothing,
            "variant_notes": cfg["notes"],
        },
    }
    with out_path.open("wb") as f:
        pickle.dump(bundle, f)
    size_mb = out_path.stat().st_size / 1e6
    print(f"  wrote {out_path.name} ({size_mb:.2f} MB)", file=sys.stderr)

    # JSON sidecar — dashboard + regime monitor both read this when the
    # pickle can't be loaded (e.g. D12 requires mlp_ensemble module not
    # in dashboard venv). Added 2026-05-25, mirrors the tennis pattern.
    meta_path = DATA / f"artifact_{variant}.meta.json"
    try:
        with meta_path.open("w") as f:
            json.dump({
                "variant": variant,
                "alpha": float(a), "gamma": float(gm),
                "raw_alpha": float(raw_a), "raw_gamma": float(raw_gm),
                "calibration_smoothing": cal_smoothing,
                "alpha_ci": [float(a_lo), float(a_hi)],
                "cap": float(CAP),
                "edge_threshold": float(cfg.get("edge_threshold",
                                                                  EDGE_THRESHOLD)),
            }, f, indent=2)
        print(f"  wrote {meta_path.name}", file=sys.stderr)
    except Exception as exc:
        print(f"  WARN: meta.json write failed: {exc}", file=sys.stderr)
    return out_path


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", choices=["A", "B", "C", "D", "D1", "D2", "D3", "D4", "D5", "D6", "D7", "D8", "D10", "D12", "E1", "all"],
                       default="all")
    args = ap.parse_args()

    print("preparing dataframe ...", file=sys.stderr)
    g = ev._prep_dataframe()

    # D1 is shadow — never included in --variant all. Caller must opt in
    # explicitly (`--variant D1`).
    variants = ["A", "B", "C", "D"] if args.variant == "all" else [args.variant]
    paths = {}
    for v in variants:
        if VARIANTS[v]["model_type"] == "et_ensemble":
            paths[v] = train_variant_c(g)
        else:
            paths[v] = train_one(v, g)

    # Primary artifact.pkl = copy of variant C (the primary signal source
    # as of 2026-05-12). Falls back to A if C wasn't trained this run.
    primary_src = paths.get("C") or paths.get("A")
    if primary_src is not None:
        if PRIMARY_OUT.exists() or PRIMARY_OUT.is_symlink():
            if PREV_PATH.exists():
                PREV_PATH.unlink()
            try:
                PRIMARY_OUT.rename(PREV_PATH)
            except OSError:
                PRIMARY_OUT.unlink()
        shutil.copyfile(primary_src, PRIMARY_OUT)
        primary_v = "C" if primary_src is paths.get("C") else "A"
        print(f"\nartifact.pkl → copy of variant {primary_v} (primary)",
                  file=sys.stderr)

    print(f"\n  edge_threshold = {EDGE_THRESHOLD}, kelly_frac = {KELLY_FRAC}",
          file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
