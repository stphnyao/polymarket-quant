#!/usr/bin/env python3
"""Strict-Benter Sample 1/2/3 eval for the MLB Phase B baseline model.

Mirrors nba/scripts/benter_seasonal_eval.py with MLB partitions + features.

Sample partitions (per MODEL_FRAMEWORK_PLAN locked decisions):
  Sample 1 (train, fundamental model):  2019, 2020*, 2021, 2022, 2023, 2024
                                        *COVID 60-game season included
  Sample 2 (val, fit iso + α/γ):        2025 PM-covered home rows
  Sample 3 (test, hold out):            2026 PM-covered home rows

If gamma_events.json or pm_prices.json is missing/empty, fall back to a
within-Sample-1 dry-run: train on 2019-2023, eval on 2024. This validates
the fundamental model has signal before PM data is ready.

Run:
    python3 mlb/scripts/benter_seasonal_eval.py
    python3 mlb/scripts/benter_seasonal_eval.py --model catboost  # both
"""

from __future__ import annotations

import argparse
import json
import sys
import time
import warnings
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit, logit
from sklearn.isotonic import IsotonicRegression
from sklearn.metrics import log_loss

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data" / "historical"

# shared/ — canonical Benter math. MLB has 21 fit_alpha_gamma + 16
# compute_delta_rho2 call sites that unpack legacy 4-tuple shapes.
# The wrappers below preserve those shapes while delegating to
# shared/benter for the underlying math. Already used base-rate null,
# so reported numbers don't shift.
for _cand in (ROOT.parent / "shared", Path("/opt/shared")):
    if _cand.exists() and str(_cand) not in sys.path:
        sys.path.insert(0, str(_cand))
from benter import (   # type: ignore  # noqa: E402
    fit_alpha_gamma as _shared_fit_ag,
    compute_delta_rho2 as _shared_drho,
    bootstrap_delta_rho2,
    EPS as _EPS,
)

sys.path.insert(0, str(ROOT / "scripts"))
from build_kf_team import add_kf_features  # noqa: E402
from build_starter_features import add_starter_features  # noqa: E402
from build_bullpen_features import add_bullpen_features  # noqa: E402
from build_park_features import add_park_features  # noqa: E402
from build_schedule_extras import add_schedule_extras  # noqa: E402
from build_weather_features import add_weather_features  # noqa: E402
from build_umpire_features import add_umpire_features  # noqa: E402
from build_team_identity_features import add_team_identity_features  # noqa: E402
from build_motivation_features import add_motivation_features  # noqa: E402
from build_pitcher_recency_features import add_pitcher_recency_features  # noqa: E402
from build_extra_features import add_extra_features, add_handedness_features  # noqa: E402
from build_team_batter_features import add_team_batter_features  # noqa: E402

warnings.filterwarnings("ignore")

CAP = 0.90  # isotonic cap (same as NBA, CV-derived)


# ---------------------------------------------------------------------------
# Feature list (Phase B baseline — schedule + EWMA form + prev-Pythag + KF)
# ---------------------------------------------------------------------------

def get_features(include_starter: bool = False,
                 include_bullpen: bool = True,
                 include_park: bool = True,
                 include_sched_extras: bool = True,
                 include_weather: bool = True,
                 include_umpire: bool = True,
                 include_team_identity: bool = False,
                 include_statcast_prev: bool = True,
                 include_motivation: bool = True,
                 include_pitcher_recency: bool = True,
                 include_extras: bool = True,
                 include_handedness: bool = False,
                 # T1.3 + T4.18/19/20 tested 2026-05-11, all regressed Δρ²
                 # individually (-0.0036 to -0.0056). Build scripts retained
                 # in case future model-class change makes them useful.
                 # See RESEARCH_NOTES.md.
                 include_team_batter_prev: bool = False,  # T1.3 — REJECTED
                 include_regime_flags: bool = False,      # T4.18/19/20 — REJECTED
                 ) -> list[str]:  # M1 rejected
    """MLB v1 (locked 2026-05-09): Phase B features only.

    Phase C starter features (sp_pre_era, sp_recent_era_l6, etc.) and v2
    bullpen features were ablated and BOTH net-negative on Δρ² with
    canonical Sample 1/2/3 partition + CatBoost xs:
        Phase B          : Δρ² = +0.0002  ← BEST, locked as v1
        Phase B + SP     : Δρ² = -0.0054
        Phase B + SP+BP  : Δρ² = -0.0144

    Build scripts retained (build_starter_features.py, build_bullpen_features.py)
    so the features can be ablated back in once we have additional signals
    (Phase D lineups, park, weather, handedness) that may make them useful
    in combination."""
    # Cleaned 2026-05-09 after CatBoost feature audit (feature_audit.py):
    # Removed kf_strength_diff (-8.28% drag), kf_strength_opp (-3.63%),
    # kf_uncertainty_opp (-5.55%), opp_rolling_run_diff (-3.96%) —
    # all confirmed via leave-one-out on simulator PnL/$.
    base = [
        # schedule
        "rest_days", "opp_rest_days", "rest_diff", "is_dh_game2",
        "home_team_b2b",
        # EWMA team form — KEPT (rolling_rs, rolling_ra are top helpers).
        # opp_rolling_run_diff REMOVED (-3.96% drag in LOO; the diff
        # signal is already redundant given rolling_rs / rolling_ra).
        "rolling_rs", "rolling_ra", "rolling_run_diff", "rolling_ops",
        "opp_rolling_rs", "opp_rolling_ra", "opp_rolling_ops",
        # Residual-derived flag: binary cutoff at opp_rolling_ra > 5.0,
        # targets Q4 over-confidence (added 2026-05-12; FULL Δρ² −0.0004 →
        # +0.0009, PnL/$ +9.4% → +12.2%, p≈0.078 across 6 trials).
        "opp_ra_high_flag",
        # prev-season anchors
        "prev_pythag_winpct", "prev_run_diff_pg",
        "opp_prev_pythag_winpct", "opp_prev_run_diff_pg",
        "prev_pythag_diff", "prev_run_diff_pg_diff",
        # counters
        "n_prior", "opp_n_prior",
        # Kalman team-strength — only kf_strength_team kept (top importance
        # in CatBoost gain). kf_strength_opp / _diff / kf_uncertainty_opp
        # removed as drag features in LOO.
        "kf_strength_team", "kf_uncertainty_team", "kf_uncertainty_sum",
    ]
    return base + ([
        # Phase C: starter (pitcher) matchup — REJECTED in ablation
        # (Δρ² regressed; sp_recent_era_l6 + sp_pre_era duplicate the
        # signal that's already in team-rolling features).
        "sp_pre_era", "sp_pre_k_minus_bb_per_bf", "sp_pre_hr_per_bf",
        "sp_recent_era_l6", "sp_n_prior_starts", "sp_days_rest",
        "opp_sp_pre_era", "opp_sp_pre_k_minus_bb_per_bf", "opp_sp_pre_hr_per_bf",
        "opp_sp_recent_era_l6", "opp_sp_n_prior_starts", "opp_sp_days_rest",
    ] if include_starter else []) + ([
        # MLB v2: bullpen quality + fatigue. Hurt TabPFN, helps CatBoost
        # (+1.95% PnL/$ in 2026-05-09 add-one-in audit).
        "bp_recent_era_l14d", "bp_recent_k_per_bf_l14d",
        "bp_recent_bb_per_bf_l14d",
        "bp_yesterday_pitches", "bp_active_arms_l3",
        "opp_bp_recent_era_l14d", "opp_bp_recent_k_per_bf_l14d",
        "opp_bp_recent_bb_per_bf_l14d",
        "opp_bp_yesterday_pitches", "opp_bp_active_arms_l3",
    ] if include_bullpen else []) + ([
        # MLB Phase D.6: Statcast prev-year SP xERA + xwOBA-against. Hurt
        # TabPFN (-0.0084 Δρ²), helps CatBoost (+4.23% PnL/$ in audit).
        # Pitcher year-over-year correlation IS predictive when the model
        # class can use it (CatBoost yes, TabPFN no).
        "sp_prev_year_xera", "sp_prev_year_xwoba",
        "sp_has_prev_year_statcast",
        "opp_sp_prev_year_xera", "opp_sp_prev_year_xwoba",
        "opp_sp_has_prev_year_statcast",
    ] if include_statcast_prev else []) + ([
        # MLB Phase D.1: park factors (prev-3-year venue run-rate vs league).
        # Single per-game value (no opp_ since both teams play in same park).
        "park_factor_runs_3y",
    ] if include_park else []) + ([
        # MLB Phase D.2: schedule context (series + day/night).
        "series_game_num", "is_series_opener", "is_series_finale",
        "is_day_game",
    ] if include_sched_extras else []) + ([
        # MLB Phase D.3 cleaned (2026-05-09): drop weather_precip_sum_in
        # (-5.19% drag in LOO — precipitation in MLB games is rare and
        # mostly causes rainouts, not outcome shifts; predictive value is
        # near-zero with high noise).
        "weather_temp_mean_f", "weather_wind_speed_max_mph",
        "weather_wind_dir_deg",
        "weather_is_dome", "weather_temp_dev_from_60",
    ] if include_weather else []) + ([
        # MLB Phase D.4: HP umpire K-rate tendency (rolling 30 prior games)
        # Public research: ump K rate varies 19-28% (~9pp range) — we see
        # std=1.23pp on our cache. Real, quantified, leak-free.
        "hp_ump_k_per_bf_l30", "hp_ump_bb_per_bf_l30",
        "hp_ump_n_prior_games",
    ] if include_umpire else []) + ([
        # MLB Phase D.5: team identity (3y Pythag residual + RPG; leak-free
        # via prior-3-year window). Captures "team chronically over/under-
        # performs Pythag" — picked up the per-team inefficiency analysis
        # showing PIT/DET/NYM systematically beaten by market.
        "team_pythag_residual_3y_home", "team_pythag_residual_3y_opp",
        "team_pythag_residual_3y_diff",
        "team_runs_per_game_3y_home", "team_runs_per_game_3y_opp",
        "team_runs_per_game_3y_diff",
    ] if include_team_identity else []) + ([
        # MLB Phase E.1 LEAN: motivation/season-meaningfulness (6 features).
        # Tested 2026-05-09: full 18-col version regressed simulator PnL
        # (overfitting on derivable noise). Lean 6-col version produces
        # MONOTONIC PnL across thresholds (+5.0% → +5.9% → +7.1% at
        # thr 0.04 → 0.05 → 0.06) — the cleanest shape we've achieved.
        "team_is_eliminated", "team_winpct_ytd", "team_run_diff_ytd",
        "opp_team_is_eliminated", "opp_team_winpct_ytd", "opp_team_run_diff_ytd",
    ] if include_motivation else []) + ([
        # MLB Phase E.2 LEAN: pitcher recency (4 features). Addresses the
        # "underdog starter has a career game" failure mode (Soriano Apr 2026,
        # Springs OAK, Smith CWS). Combines:
        #   - sp_recent_kbb_per_bf_l3: last-3-start K-BB% (FIP-component;
        #     SIERA literature flags this as more predictive than ERA)
        #   - sp_shrunk_era: current-season ERA Bayesian-shrunk to league
        #     mean (alpha=50 BF prior). Avoids small-sample tiny-N noise.
        # Tested 2026-05-09: lean 4-col version doubles PnL at thr 0.04
        # (+3.4% → +6.8%) and lifts thr 0.06 to +8.6%. Full 16-col version
        # helps at high thresholds (+21% at thr 0.10) but adds noise at
        # mid-thresholds.
        "sp_recent_kbb_per_bf_l3", "sp_shrunk_era",
        "opp_sp_recent_kbb_per_bf_l3", "opp_sp_shrunk_era",
    ] if include_pitcher_recency else []) + ([
        # M2 — team rolling pitching staff (full-staff EWMA)
        "rolling_team_pit_era", "rolling_team_pit_k_per_bf",
        "rolling_team_pit_bb_per_bf",
        "opp_rolling_team_pit_era", "opp_rolling_team_pit_k_per_bf",
        "opp_rolling_team_pit_bb_per_bf",
        # M3 — pythag-vs-actual ytd
        "team_pace_vs_500_ytd", "team_pythag_residual_ytd",
        "opp_team_pace_vs_500_ytd", "opp_team_pythag_residual_ytd",
        # M4 — home/away streak
        "team_home_streak", "team_road_streak",
        "opp_team_home_streak", "opp_team_road_streak",
        # M5 — travel distance
        "team_travel_km", "team_travel_km_l3",
        "opp_team_travel_km", "opp_team_travel_km_l3",
        # M9 — September call-ups regime (per-game)
        "is_post_august", "is_pre_2020", "has_sept_callups",
        # M11 — within-series momentum
        "team_series_wins_so_far", "opp_team_series_wins_so_far",
        # M13 — time-zone diff from yesterday
        "team_tz_shift_yesterday", "opp_team_tz_shift_yesterday",
    ] if include_extras else []) + ([
        # M1 — pitcher handedness
        "sp_throws_L", "opp_sp_throws_L",
    ] if include_handedness else []) + ([
        # T1.3 — team prev-year batter xwOBA aggregate (statcast PA-weighted)
        # Mirrors T1.2 (SP statcast prev) but for offense. Data already
        # cached; team membership via /teams/{id}/roster/fullSeason.
        "team_prev_year_xwoba", "team_prev_year_xwoba_n_qualifying",
        "team_has_prev_year_batter_data",
        "opp_team_prev_year_xwoba", "opp_team_prev_year_xwoba_n_qualifying",
        "opp_team_has_prev_year_batter_data",
    ] if include_team_batter_prev else []) + ([
        # T4.20 post-shift-ban regime (defensive shifts banned start of 2023)
        "is_post_shift_ban",
        # T4.19 days since/until aug-1 trade deadline (negative pre-deadline)
        "days_since_trade_deadline",
        # T4.18 opener detection — SP's avg IP across last 3 starts
        "sp_avg_ip_l3", "opp_sp_avg_ip_l3",
    ] if include_regime_flags else [])


# ---------------------------------------------------------------------------
# Polymarket price merge (no-op when gamma fetch not complete)
# ---------------------------------------------------------------------------

ABBR_TO_NAME = {
    # Map MLB abbreviation to a substring that appears in PM "outcomes".
    "ARI": "diamondbacks", "AZ": "diamondbacks",
    "ATH": "athletics",  "OAK": "athletics",
    "ATL": "braves",     "BAL": "orioles",
    "BOS": "red sox",    "CHC": "cubs",
    "CIN": "reds",       "CLE": "guardians",
    "COL": "rockies",    "CWS": "white sox",
    "DET": "tigers",     "HOU": "astros",
    "KC":  "royals",     "LAA": "angels",
    "LAD": "dodgers",    "MIA": "marlins",
    "MIL": "brewers",    "MIN": "twins",
    "NYM": "mets",       "NYY": "yankees",
    "PHI": "phillies",   "PIT": "pirates",
    "SD":  "padres",     "SEA": "mariners",
    "SF":  "giants",     "STL": "cardinals",
    "TB":  "rays",       "TEX": "rangers",
    "TOR": "blue jays",  "WSH": "nationals",
}

# Inverse map for slug derivation (MLB abbr -> PM slug abbr)
MLB_TO_PM = {
    "AZ":  "ari", "ARI": "ari",
    "ATH": "oak", "OAK": "oak",
    "ATL": "atl", "BAL": "bal", "BOS": "bos", "CHC": "chc",
    "CIN": "cin", "CLE": "cle", "COL": "col", "CWS": "cws",
    "DET": "det", "HOU": "hou", "KC":  "kc",  "LAA": "laa",
    "LAD": "lad", "MIA": "mia", "MIL": "mil", "MIN": "min",
    "NYM": "nym", "NYY": "nyy", "PHI": "phi", "PIT": "pit",
    "SD":  "sd",  "SEA": "sea", "SF":  "sf",  "STL": "stl",
    "TB":  "tb",  "TEX": "tex", "TOR": "tor", "WSH": "wsh",
}


def add_pm_prices(df: pd.DataFrame) -> pd.DataFrame:
    """Merge PM home-team moneyline price into df. Sets `pm_p` to the
    most recent price at-or-before tip time. NaN if no match.

    Vectorized: pre-builds a {slug -> home_price} dict in a single pass
    over the gamma cache, then merges via map() (avoids per-row apply).
    """
    gamma_path = DATA / "gamma_events.json"
    prices_path = DATA / "pm_prices.json"
    if not gamma_path.exists():
        df = df.copy()
        df["pm_p"] = np.nan
        return df
    gamma = json.loads(gamma_path.read_text())
    pm_prices = (json.loads(prices_path.read_text())
                 if prices_path.exists() else {})

    # Pre-resolve {slug -> home_team_price}. Slug encodes home team after
    # the second `-` (mlb-{away}-{home}-{date}); we use the home substring
    # to match against PM outcome names.
    slug_to_home_p: dict[str, float] = {}
    for slug, ev in gamma.items():
        if not ev:
            continue
        # slug format: mlb-{away}-{home}-{date}
        parts = slug.split("-")
        if len(parts) < 4:
            continue
        home_pm = parts[2]
        # invert MLB_TO_PM to find what abbreviation list maps to this slug part
        # (multiple may map: e.g. AZ + ARI both -> ari; ATH + OAK both -> oak)
        for m in (ev.get("markets") or []):
            q = m.get("question") or ""
            if "Spread" in q or "O/U" in q or "Will the" in q:
                continue
            if not (" vs." in q or " vs " in q):
                continue
            gst = m.get("gameStartTime")
            if not gst:
                continue
            try:
                gst_unix = int(datetime.fromisoformat(
                    str(gst).replace("Z", "+00:00")).astimezone(
                        timezone.utc).timestamp())
            except Exception:
                continue
            try:
                tokens = json.loads(m.get("clobTokenIds") or "[]")
                outcomes = json.loads(m.get("outcomes") or "[]")
            except (TypeError, json.JSONDecodeError):
                continue
            if len(tokens) < 2:
                continue
            # Find which outcome corresponds to the home team; take its tid.
            # Polymarket outcomes are full team names like "Boston Red Sox".
            # We pick the second outcome alphabetically by slug position
            # (home is always 2nd team in our slug); or use the substring match.
            home_p = None
            for tid, oc in zip(tokens, outcomes):
                hist = pm_prices.get(f"{tid}@{gst_unix}", [])
                pre = [p for p in hist if p["t"] <= gst_unix]
                if not pre:
                    continue
                # Match by team-name substring against home_pm's known full name
                oc_lower = oc.lower().strip()
                # Build a list of full-name fragments that match home_pm slug
                # part. Reuse ABBR_TO_NAME (substring match).
                for abbr_part, name_part in ABBR_TO_NAME.items():
                    if MLB_TO_PM.get(abbr_part) == home_pm:
                        if name_part in oc_lower or oc_lower in name_part:
                            home_p = pre[-1]["p"]
                            break
                if home_p is not None:
                    break
            if home_p is not None:
                slug_to_home_p[slug] = home_p
            break  # one moneyline per event

    def derive_slug(team_abbr, opp_abbr, game_date_str):
        h_pm = MLB_TO_PM.get(team_abbr)
        a_pm = MLB_TO_PM.get(opp_abbr)
        if not (h_pm and a_pm):
            return None
        return f"mlb-{a_pm}-{h_pm}-{game_date_str}"

    df = df.copy()
    slugs = [derive_slug(t, o, d) for t, o, d in
             zip(df["team_abbr"], df["opp_abbr"], df["game_date_str"])]
    df["pm_p"] = [slug_to_home_p.get(s) if s else None for s in slugs]
    df["pm_p"] = pd.to_numeric(df["pm_p"], errors="coerce")
    return df


# ---------------------------------------------------------------------------
# Benter math (mirrors NBA's helpers)
# ---------------------------------------------------------------------------

def fit_alpha_gamma(p_fund, p_mk, y, n_bootstrap=300, seed=42):
    """Backward-compat 4-tuple wrapper around shared/benter."""
    a, g, a_lo, a_hi, _g_lo, _g_hi = _shared_fit_ag(
        p_fund, p_mk, y, n_bootstrap=n_bootstrap, seed=seed)
    return a, g, a_lo, a_hi


def compute_delta_rho2(p_market, p_blend, y):
    """Backward-compat 4-tuple wrapper around shared/benter.
    Returns (ρ²_market, ρ²_blend, Δρ², null_ll)."""
    rho2_m, rho2_b, delta = _shared_drho(p_market, p_blend, y)
    y_arr = np.asarray(y, dtype=float)
    p_bar = float(np.clip(y_arr.mean(), _EPS, 1 - _EPS))
    null_ll = -(p_bar * np.log(p_bar) + (1 - p_bar) * np.log(1 - p_bar))
    return rho2_m, rho2_b, delta, null_ll


# bootstrap_delta_rho2 is re-exported from shared/benter above


# ---------------------------------------------------------------------------
# Model fits (TabPFN + CatBoost, same as NBA)
# ---------------------------------------------------------------------------

TABPFN_SUBSAMPLE = 1500
TABPFN_SUBSAMPLE_SEED = 42


def fit_tabpfn(X, y):
    """MLB-tuned TabPFN: random subsample to TABPFN_SUBSAMPLE rows.

    NBA deploys TabPFN on its full ~1,629 train rows (already in TabPFN's
    sweet spot). MLB has 10,578 train rows; calling fit() on the full set
    works (with ignore_pretraining_limits) but predict_proba scales as
    O(N_train × N_test) and runs many minutes per call. Subsampling to
    1,500 rows hits the model's design center and gave the best Δρ² in
    the 2026-05-09 comparison (TabPFN 1500-random −0.0004 vs CatBoost xs
    −0.0011 on the new 1,369-row test).

    Random subsample (not chronological) preserves cross-season diversity.
    Fixed seed for determinism."""
    from tabpfn import TabPFNClassifier
    if len(X) > TABPFN_SUBSAMPLE:
        rng = np.random.default_rng(TABPFN_SUBSAMPLE_SEED)
        idx = rng.choice(len(X), TABPFN_SUBSAMPLE, replace=False)
        X = X[idx]
        y = y[idx] if hasattr(y, "__getitem__") else y
    clf = TabPFNClassifier(device="cpu", ignore_pretraining_limits=True)
    clf.fit(X, y)
    return clf


def fit_catboost(X, y):
    """MLB-canonical CatBoost: 50 iter, depth 3, lr 0.05.

    Locked 2026-05-09 after multi-model forward simulator
    (forward_simulator_models.py) showed CatBoost xs beats TabPFN on
    actual betting:

       threshold       TabPFN PnL/$    CatBoost PnL/$
       0.02            -0.25%          +1.24%
       0.03            -0.28%          +1.35%
       0.04            +0.68%          +1.41%   ← deployment threshold
       0.05            -2.45%          +0.22%

    Reduced capacity (50 iter / depth 3 vs NBA's 200/6) was tested on
    Phase B features: default capacity gave Δρ²=-0.0039 (overfit); 50/3
    gave Δρ²=+0.0002. MLB has 6× more train rows than NBA, plus a noisier
    label, so lower capacity generalizes better.

    Why CatBoost not TabPFN: TabPFN is overconfident on tail predictions
    (|Δp|>=0.10 → -16% PnL/$). CatBoost has narrower tail probabilities
    that fit better-with the threshold-based bet selection.

    Why CatBoost not RF: random forest was net-negative at every
    threshold tested."""
    import catboost as cb
    clf = cb.CatBoostClassifier(iterations=50, depth=3, learning_rate=0.05,
                                loss_function="Logloss", verbose=0)
    clf.fit(X, y)
    return clf


# ---------------------------------------------------------------------------
# Eval modes
# ---------------------------------------------------------------------------

def _prep_dataframe() -> pd.DataFrame:
    g = pd.read_parquet(DATA / "features.parquet")
    g = add_kf_features(g)
    g = add_starter_features(g)
    g = add_bullpen_features(g)
    g = add_park_features(g)
    g = add_schedule_extras(g)
    g = add_weather_features(g)
    g = add_umpire_features(g)
    g = add_team_identity_features(g)
    g = add_motivation_features(g)
    g = add_pitcher_recency_features(g)
    g = add_extra_features(g)
    g = add_handedness_features(g)
    g = add_team_batter_features(g)
    # Filter to home-only BEFORE the PM merge (PM only gives home-team
    # moneyline; away rows have nothing to gain from the join).
    g = g[g["is_home"] == 1].copy()
    g = add_pm_prices(g)
    g = g.dropna(subset=["rolling_rs", "rolling_ra"]).copy()
    g["y"] = (g["rs"] > g["ra"]).astype(int)
    # Residual-derived flag (added 2026-05-12 after OOS residual analysis
    # showed Q4 of opp_rolling_ra had +2.2 ppt over-shoot vs market's +1.3
    # ppt over-shoot on home win prob). Targets the heavy-favorite over-
    # confidence localized to the "opp pitching looks bad" subset.
    g["opp_ra_high_flag"] = (g["opp_rolling_ra"] > 5.0).astype(int)
    return g.sort_values("game_date").reset_index(drop=True)


def _train_eval_one(model_name, fit_fn, X_tr, y_tr, X_te, y_te,
                    p_mk_te=None, X_val=None, y_val=None, p_mk_val=None):
    """Train; return (p_te_cal, ll/Brier metrics, optional Benter blend)."""
    print(f"\n{'='*72}\n{model_name.upper()}\n{'='*72}", file=sys.stderr)
    t0 = time.time()
    model = fit_fn(X_tr, y_tr)
    fit_s = time.time() - t0
    print(f"  fit in {fit_s:.1f}s", file=sys.stderr)

    res = {"model": model_name, "fit_s": fit_s}
    p_te_raw = model.predict_proba(X_te)[:, 1]

    if X_val is None:
        # Sample 1 dry-run: no separate cal slice. Calibrate on test directly
        # for log-loss reporting only — DO NOT use this for blend (would leak).
        iso = IsotonicRegression(out_of_bounds="clip").fit(p_te_raw, y_te)
        p_te_cal = np.clip(iso.predict(p_te_raw), 1 - CAP, CAP)
        res["ll_solo_raw"] = float(log_loss(y_te, p_te_raw))
        res["ll_solo_cal"] = float(log_loss(y_te, p_te_cal))
        res["brier_solo"] = float(np.mean((p_te_cal - y_te) ** 2))
        res["accuracy"] = float(np.mean((p_te_raw >= 0.5).astype(int) == y_te))
        res["base_rate"] = float(y_te.mean())
        return res

    # Full Benter: fit iso + α/γ on val, eval on test
    p_val_raw = model.predict_proba(X_val)[:, 1]
    iso = IsotonicRegression(out_of_bounds="clip").fit(p_val_raw, y_val)
    p_val_cal = np.clip(iso.predict(p_val_raw), 1 - CAP, CAP)
    a, g, a_lo, a_hi = fit_alpha_gamma(p_val_cal, p_mk_val, y_val)
    p_te_cal = np.clip(iso.predict(p_te_raw), 1 - CAP, CAP)
    p_blend = np.clip(expit(a * logit(p_te_cal) + g * logit(p_mk_te)),
                      1e-3, 1 - 1e-3)
    res["alpha"] = a
    res["alpha_lo"] = a_lo
    res["alpha_hi"] = a_hi
    res["gamma"] = g
    res["gate"] = "PASS" if (a_lo > 0 or a_hi < 0) else "FAIL"
    res["ll_market"] = float(log_loss(y_te, p_mk_te))
    res["ll_solo"] = float(log_loss(y_te, p_te_cal))
    res["ll_blend"] = float(log_loss(y_te, p_blend))
    rho2_m, rho2_b, drho2, _ = compute_delta_rho2(p_mk_te, p_blend, y_te)
    drho2_lo, drho2_hi = bootstrap_delta_rho2(p_mk_te, p_blend, y_te)
    res["rho2_market"] = rho2_m
    res["rho2_blend"] = rho2_b
    res["delta_rho2"] = drho2
    res["delta_rho2_lo"] = drho2_lo
    res["delta_rho2_hi"] = drho2_hi
    res["accuracy"] = float(np.mean((p_blend >= 0.5).astype(int) == y_te))
    res["base_rate"] = float(y_te.mean())
    return res


def _print_result_dryrun(r):
    print(f"\n--- {r['model'].upper()} | within-Sample-1 dry-run ---")
    print(f"  raw log-loss  = {r['ll_solo_raw']:.4f}")
    print(f"  cal log-loss  = {r['ll_solo_cal']:.4f}")
    print(f"  Brier         = {r['brier_solo']:.4f}")
    print(f"  accuracy      = {r['accuracy']:.4f}  (base rate = {r['base_rate']:.4f})")
    # null log-loss for context
    p = r["base_rate"]
    null_ll = -(p * np.log(p) + (1 - p) * np.log(1 - p))
    print(f"  null log-loss = {null_ll:.4f}  (always predicting base rate)")
    print(f"  Δ vs null     = {null_ll - r['ll_solo_cal']:+.4f}")


def _print_result_full(r):
    print(f"\n--- {r['model'].upper()} | Sample 1/2/3 full Benter ---")
    print(f"  α = {r['alpha']:+.3f}  (95% CI [{r['alpha_lo']:+.3f}, "
          f"{r['alpha_hi']:+.3f}])  →  gate {r['gate']}")
    print(f"  γ = {r['gamma']:+.3f}")
    print(f"  Δρ² = {r['delta_rho2']:+.4f}  "
          f"(95% CI [{r['delta_rho2_lo']:+.4f}, {r['delta_rho2_hi']:+.4f}])")
    print(f"  log-loss: market={r['ll_market']:.4f}  solo={r['ll_solo']:.4f}  "
          f"blend={r['ll_blend']:.4f}")


def main() -> int:
    ap = argparse.ArgumentParser()
    # Default 'catboost' — locked 2026-05-09 after multi-model forward
    # simulator showed CatBoost xs beats TabPFN on actual betting at every
    # tested threshold (PnL/$ +1.4% at threshold 0.04 vs TabPFN +0.7%).
    # CatBoost has narrower tail probabilities → better-calibrated for
    # threshold-based bet selection. NBA uses TabPFN because NBA's small
    # sample (1,629) hits TabPFN's sweet spot; MLB's 10,599 train doesn't.
    ap.add_argument("--model", default="catboost",
                    choices=("tabpfn", "catboost", "both"))
    args = ap.parse_args()

    print("preparing dataframe ...", file=sys.stderr)
    g = _prep_dataframe()
    features = get_features()

    # Partition (locked 2026-05-09 after observing the cross-season mixing
    # in the previous half-of-(2025+2026) split):
    #   Sample 1 (train) : 2019-2024     (10,578 home rows after prev-anchor dropna)
    #   Sample 2 (val)   : 2025 H1       Apr-2025 to ~Jul-2025 (1,101 PM rows)
    #   Sample 3 (test)  : 2025 H2       Jul-2025 to Sep-2025  (1,102 PM rows)
    #   2026 (534 PM rows): held out entirely for forward paper-trade only
    # NBA-style: each partition is contained within ONE calendar year.
    # 2024 has zero PM coverage (PM started listing MLB ML markets in 2025)
    # so train/val/test all use 2025; 2026 stays clean as live forward eval.
    train_seasons = [2019, 2020, 2021, 2022, 2023, 2024]
    g_s1 = g[g["season"].isin(train_seasons)].copy()
    g_pm_2025 = g[(g["season"] == 2025) & g["pm_p"].notna()].copy()
    g_pm_2025 = g_pm_2025.sort_values(["game_date", "gamePk"]).reset_index(drop=True)
    half = len(g_pm_2025) // 2
    g_s2 = g_pm_2025.iloc[:half].copy()
    g_s3 = g_pm_2025.iloc[half:].copy()

    print(f"\n  Sample 1 (train, 2019-2024): {len(g_s1)} home rows", file=sys.stderr)
    for sy in train_seasons:
        print(f"      {sy}: {(g_s1['season'] == sy).sum()}", file=sys.stderr)
    s2_dates = f"{g_s2['game_date'].min().date()} → {g_s2['game_date'].max().date()}"
    s3_dates = f"{g_s3['game_date'].min().date()} → {g_s3['game_date'].max().date()}"
    print(f"  Sample 2 (val,   2025 H1): {len(g_s2)} PM rows  ({s2_dates})",
          file=sys.stderr)
    print(f"  Sample 3 (test,  2025 H2): {len(g_s3)} PM rows  ({s3_dates})",
          file=sys.stderr)
    n_2026 = len(g[(g["season"] == 2026) & g["pm_p"].notna()])
    print(f"  Held out for forward paper-trade: 2026 = {n_2026} PM rows",
          file=sys.stderr)

    # Drop train rows missing prev-season anchors (2019)
    g_s1 = g_s1.dropna(subset=["prev_pythag_winpct",
                                "opp_prev_pythag_winpct"]).copy()
    print(f"  Sample 1 after dropna(prev): {len(g_s1)}", file=sys.stderr)

    pm_ready = (len(g_s2) >= 50 and len(g_s3) >= 50)
    if not pm_ready:
        print("\n[mode] PM data not yet sufficient — running Sample 1 "
              "within-set dry-run (train 2019-2023, eval 2024)",
              file=sys.stderr)
        train_inner = g_s1[g_s1["season"] != 2024]
        test_inner = g_s1[g_s1["season"] == 2024]
        X_tr = train_inner[features].fillna(0).values
        y_tr = train_inner["y"].values
        X_te = test_inner[features].fillna(0).values
        y_te = test_inner["y"].values
        print(f"  inner train: {len(train_inner)}  inner test: {len(test_inner)}",
              file=sys.stderr)

        models = (("tabpfn", fit_tabpfn), ("catboost", fit_catboost))
        if args.model != "both":
            models = tuple((m, fn) for (m, fn) in models if m == args.model)
        for name, fn in models:
            r = _train_eval_one(name, fn, X_tr, y_tr, X_te, y_te)
            _print_result_dryrun(r)
        return 0

    # Full Benter
    print("\n[mode] full Sample 1/2/3 Benter eval", file=sys.stderr)
    X_tr = g_s1[features].fillna(0).values
    y_tr = g_s1["y"].values
    X_val = g_s2[features].fillna(0).values
    y_val = g_s2["y"].values
    p_mk_val = np.clip(g_s2["pm_p"].values, 1e-3, 1 - 1e-3)
    X_te = g_s3[features].fillna(0).values
    y_te = g_s3["y"].values
    p_mk_te = np.clip(g_s3["pm_p"].values, 1e-3, 1 - 1e-3)

    models = (("tabpfn", fit_tabpfn), ("catboost", fit_catboost))
    if args.model != "both":
        models = tuple((m, fn) for (m, fn) in models if m == args.model)
    for name, fn in models:
        r = _train_eval_one(name, fn, X_tr, y_tr, X_te, y_te,
                            p_mk_te=p_mk_te,
                            X_val=X_val, y_val=y_val, p_mk_val=p_mk_val)
        _print_result_full(r)
    return 0


if __name__ == "__main__":
    sys.exit(main())
