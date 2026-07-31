#!/usr/bin/env python3
"""Master feature assembly + Benter framework math for WNBA.

Mirrors mlb/scripts/benter_seasonal_eval.py with WNBA-tuned defaults.

Public API:
  _prep_dataframe()     — assemble the master per-game dataframe with all
                           feature builders + PM prices merged
  get_features(...)     — return the active feature column list
  fit_alpha_gamma(...)  — bootstrap α/γ fit (Benter logit-pool)
  compute_delta_rho2(...) — McFadden pseudo-R² primary metric
  neg_ll(...)           — log-loss for α/γ optimization

For training scripts, _prep_dataframe is the one-stop entry point.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import expit, logit

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data" / "historical"

# shared/ — canonical Benter math. WNBA has 13 internal callers that
# unpack the legacy 4-tuple shapes (fit_alpha_gamma → a,g,a_lo,a_hi;
# compute_delta_rho2 → rho2_m,rho2_b,delta,null_ll). The wrappers
# below preserve those shapes while delegating to shared/benter for
# the actual math.
#
# NOTE — null model change (2026-05-18):
# Previously WNBA used p_uniform=0.5 as the null reference for ρ²;
# every other sport (and shared) uses the empirical base rate. This
# shifts WNBA's ρ²(market) + ρ²(blend) ABSOLUTE values slightly. The
# DIFFERENCE Δρ² is robust to null choice and is ~unchanged. Updated
# baseline captured in memory: feedback_wnba_benter_rebaseline.md.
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
from build_rolling_team import add_rolling_features  # noqa: E402
from build_schedule_features import add_schedule_features  # noqa: E402
from build_kf_team import add_kf_features  # noqa: E402
from build_prev_season import add_prev_season  # noqa: E402
from build_rapm_lineup import add_rapm_lineup_features  # noqa: E402
from build_injury_features import add_injury_features  # noqa: E402
from build_situational_features import add_situational_features  # noqa: E402
from build_tier1_features import add_tier1_features  # noqa: E402


# ---------------------------------------------------------------------------
# Polymarket price merge
# ---------------------------------------------------------------------------

def add_pm_prices(df: pd.DataFrame) -> pd.DataFrame:
    """Merge per-game Polymarket tip-time price into df.

    Uses gamma_events.json (the slug→event cache) + pm_prices.json (the
    CLOB price history per token). For each game row, attach pm_p (home
    team P(win)) at tip time. Games without PM coverage get NaN.
    """
    gamma_path = DATA / "gamma_events.json"
    prices_path = DATA / "pm_prices.json"
    if not gamma_path.exists():
        df = df.copy()
        df["pm_p"] = np.nan
        return df

    gamma = json.loads(gamma_path.read_text())
    prices = json.loads(prices_path.read_text()) if prices_path.exists() else {}

    # Build (slug → tip-time home P(win)) lookup
    slug_to_phome: dict[str, float] = {}
    for slug, ev in gamma.items():
        if not ev:
            continue
        for m in (ev.get("markets") or []):
            q = (m.get("question") or "")
            if "Spread" in q or "O/U" in q or "Will the" in q or "Series" in q:
                continue
            if not (" vs." in q or " vs " in q):
                continue
            outcomes = m.get("outcomes") or "[]"
            if isinstance(outcomes, str):
                try:
                    outcomes = json.loads(outcomes)
                except Exception:
                    outcomes = []
            tokens = m.get("clobTokenIds") or "[]"
            if isinstance(tokens, str):
                try:
                    tokens = json.loads(tokens)
                except Exception:
                    tokens = []
            gst = m.get("gameStartTime")
            if not gst:
                continue
            try:
                gst_unix = int(pd.to_datetime(gst, utc=True).timestamp())
            except Exception:
                continue
            # WNBA slug format: wnba-{away}-{home}-{date}; market question
            # follows the same order: "Away Team vs. Home Team". The TWO
            # outcomes represent (Away wins, Home wins). pm_p in our
            # convention is P(home wins).
            outcome_to_tid = {}
            for tid, oc in zip(tokens, outcomes):
                outcome_to_tid[(oc or "").lower()] = tid
            # Find latest pre-tip price for each token
            outcome_to_price = {}
            for oc, tid in outcome_to_tid.items():
                key = f"{tid}@{gst_unix}"
                hist = prices.get(key) or []
                # Filter to pre-tip
                pre = [p for p in hist if int(p.get("t", 0)) <= gst_unix]
                if pre:
                    outcome_to_price[oc] = float(pre[-1].get("p", 0.5))
                else:
                    outcome_to_price[oc] = None

            # Identify home team from slug (third segment)
            parts = slug.split("-")
            if len(parts) < 6:
                continue
            home_abbr_pm = parts[2]
            # Match price-side to home_abbr_pm by lowercase outcome name
            # containing the team's PM abbreviation OR by being the second
            # of the two outcomes (away first by slug-convention).
            p_home = None
            for oc, p in outcome_to_price.items():
                if p is None:
                    continue
                if home_abbr_pm in oc.replace(" ", ""):
                    p_home = p
                    break
            if p_home is None:
                # Fallback: assume order in outcomes list is [away, home]
                # (matches slug ordering)
                names = list(outcome_to_price.keys())
                vals = list(outcome_to_price.values())
                if len(vals) == 2 and vals[1] is not None:
                    p_home = vals[1]
            if p_home is not None:
                slug_to_phome[slug] = p_home
            break  # one moneyline market per event

    print(f"  add_pm_prices: {len(slug_to_phome)} slugs with tip-time prices",
              file=sys.stderr)

    # Re-derive slug from each row to merge
    from build_base_dataframe import WNBA_ABBRS  # for sanity
    from fetch_historical import ESPN_TO_PM

    def _slug_for(row) -> str | None:
        if row["team_abbr"] not in WNBA_ABBRS or row["opp_abbr"] not in WNBA_ABBRS:
            return None
        if row["is_home"]:
            away_abbr, home_abbr = row["opp_abbr"], row["team_abbr"]
        else:
            away_abbr, home_abbr = row["team_abbr"], row["opp_abbr"]
        a = ESPN_TO_PM.get(away_abbr, away_abbr.lower())
        h = ESPN_TO_PM.get(home_abbr, home_abbr.lower())
        gd = pd.to_datetime(row["game_date"]).date().isoformat()
        return f"wnba-{a}-{h}-{gd}"

    df = df.copy()
    df["pm_slug"] = df.apply(_slug_for, axis=1)
    df["pm_p_home"] = df["pm_slug"].map(slug_to_phome)
    # pm_p column = P(team wins). For home rows = pm_p_home; for away = 1-pm_p_home
    df["pm_p"] = np.where(df["is_home"] == 1,
                                    df["pm_p_home"], 1.0 - df["pm_p_home"])
    return df


# ---------------------------------------------------------------------------
# Master dataframe assembly
# ---------------------------------------------------------------------------

def _prep_dataframe() -> pd.DataFrame:
    """Assemble the master per-game dataframe with all feature builders
    merged on. Returns a per-(gamePk, team_id) dataframe; downstream
    code typically filters to is_home==1 for Benter home-only modeling."""
    games = pd.read_parquet(DATA / "games.parquet")
    games["game_date"] = pd.to_datetime(games["game_date"])
    df = games.copy()
    df = add_rolling_features(df)
    df = add_schedule_features(df)
    df = add_kf_features(df)
    df = add_prev_season(df)
    df = add_rapm_lineup_features(df)
    df = add_injury_features(df)
    df = add_situational_features(df)
    df = add_tier1_features(df)
    df = add_pm_prices(df)
    df = df.sort_values(["game_date", "gamePk", "is_home"],
                              ascending=[True, True, False]).reset_index(drop=True)
    return df


# ---------------------------------------------------------------------------
# Feature list
# ---------------------------------------------------------------------------

def get_features(
    include_rolling: bool = True,
    include_schedule: bool = True,
    include_kf: bool = True,
    include_prev: bool = True,
    include_rapm: bool = True,
    include_injury: bool = True,
    include_situational: bool = True,
    include_tier1: bool = True,
) -> list[str]:
    """Return the active feature column list.

    v0 spec (~25 features, all from MODEL_FRAMEWORK.md §6):
      Schedule (5): rest_days, opp_rest_days, rest_diff, is_b2b,
                    is_post_fiba_break, days_since_fiba, is_expansion_team,
                    is_year_2_team, is_first_year_coach
      Rolling (14): rolling_net_rating_ewma, rolling_off_rtg_ewma,
                    rolling_def_rtg_ewma, rolling_pace_ewma,
                    rolling_efg_ewma, rolling_tov_rate_ewma,
                    rolling_oreb_pct_ewma, rolling_margin_l5_mean,
                    rolling_margin_l5_vel, rolling_winpct_l10, + opp mirrors
      KF (4):       kf_strength_team, kf_strength_opp, kf_strength_diff,
                    kf_uncertainty_sum
      Prev (6):     prev_year_net_rating, prev_year_winpct,
                    prev_year_pythag_winpct, has_prev_year_data,
                    prev_year_net_rating_diff, prev_year_winpct_diff
    """
    feats: list[str] = []
    if include_schedule:
        feats += [
            "rest_days", "opp_rest_days", "rest_diff",
            "is_b2b", "is_post_fiba_break", "days_since_fiba",
            "is_expansion_team", "is_year_2_team", "is_first_year_coach",
            "returning_minutes_pct",
        ]
    if include_rolling:
        feats += [
            "rolling_net_rating_ewma",
            "rolling_off_rtg_ewma", "rolling_def_rtg_ewma",
            "rolling_pace_ewma", "rolling_efg_ewma",
            "rolling_tov_rate_ewma", "rolling_oreb_pct_ewma",
            "rolling_margin_l5_mean", "rolling_margin_l5_vel",
            "rolling_winpct_l10",
            "opp_rolling_net_rating_ewma",
            "opp_rolling_pace_ewma", "opp_rolling_efg_ewma",
            "opp_rolling_winpct_l10",
        ]
    if include_kf:
        feats += [
            "kf_strength_team", "kf_strength_opp",
            "kf_strength_diff", "kf_uncertainty_sum",
        ]
    if include_prev:
        feats += [
            "prev_year_net_rating", "opp_prev_year_net_rating",
            "prev_year_winpct", "opp_prev_year_winpct",
            "prev_year_pythag_winpct", "opp_prev_year_pythag_winpct",
            "has_prev_year_data", "opp_has_prev_year_data",
            "prev_year_net_rating_diff", "prev_year_winpct_diff",
        ]
    if include_rapm:
        feats += [
            "rapm_lineup_impact", "opp_rapm_lineup_impact",
            "rapm_lineup_diff",
            "n_active", "opp_n_active", "rapm_n_active_diff",
        ]
    if include_injury:
        feats += [
            "injured_rapm_out", "opp_injured_rapm_out",
            "injured_rapm_out_diff",
            "injured_n_out", "opp_injured_n_out",
            "rapm_lineup_available", "opp_rapm_lineup_available",
            "rapm_lineup_available_diff",
        ]
    if include_situational:
        feats += [
            "is_team_season_opener", "opp_is_team_season_opener",
            "is_ring_ceremony",
            "top_injured_rapm", "opp_top_injured_rapm",
            "top_injured_rapm_diff",
            "pct_minutes_new_signing", "opp_pct_minutes_new_signing",
            "pct_minutes_new_signing_diff",
        ]
    if include_tier1:
        # Winning subset from 2026-05-11 ablation: starter-split + streak.
        # Dropped from the active list (still in tier1_features.parquet for
        # future ablation): 3PT recency, pace_mismatch, tz_shift.
        # Reasoning:
        #   - starter_*: theoretically motivated by ATL@MIN miss (full-roster
        #     RAPM under-weights star absence vs starter-only)
        #   - win_streak: captures momentum EWMA smooths over
        #   - 3PT/pace/tz: regressed on 2026 OOS in ablation; possibly noise
        #     or redundant with existing features. May revisit at n>500 cal.
        feats += [
            "starter_lineup_impact", "opp_starter_lineup_impact",
            "starter_lineup_diff", "starter_bench_gap",
            "win_streak", "opp_win_streak", "win_streak_diff",
        ]
    return feats


# ---------------------------------------------------------------------------
# Benter math
# ---------------------------------------------------------------------------

def fit_alpha_gamma(p_fund, p_mk, y, n_bootstrap=300, seed=42):
    """Backward-compat wrapper around shared/benter.fit_alpha_gamma.

    Returns the legacy 4-tuple (alpha, gamma, alpha_lo, alpha_hi);
    γ CIs from shared are dropped. Math is identical to shared
    (base-rate null, 1e-9 clip)."""
    a, g, a_lo, a_hi, _g_lo, _g_hi = _shared_fit_ag(
        p_fund, p_mk, y, n_bootstrap=n_bootstrap, seed=seed)
    return a, g, a_lo, a_hi


def compute_delta_rho2(p_market, p_blend, y):
    """Backward-compat wrapper around shared/benter.compute_delta_rho2.

    Returns the legacy 4-tuple (ρ²_market, ρ²_blend, Δρ², null_ll).
    Δρ² uses the empirical base rate as the null reference (matches
    all other sports). null_ll is recomputed here for callers that
    used to read it from the 4-tuple."""
    rho2_m, rho2_b, delta = _shared_drho(p_market, p_blend, y)
    y_arr = np.asarray(y, dtype=float)
    p_bar = float(np.clip(y_arr.mean(), _EPS, 1 - _EPS))
    null_ll = -(p_bar * np.log(p_bar) + (1 - p_bar) * np.log(1 - p_bar))
    return rho2_m, rho2_b, delta, null_ll


# ---------------------------------------------------------------------------
# CLI: quick eval
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    df = _prep_dataframe()
    print(f"\nassembled: {len(df)} rows × {len(df.columns)} cols",
              file=sys.stderr)
    feats = get_features()
    print(f"features: {len(feats)}", file=sys.stderr)
    home = df[df.is_home == 1]
    pm_covered = home[home.pm_p.notna()]
    print(f"home rows: {len(home)}", file=sys.stderr)
    print(f"PM-covered home rows: {len(pm_covered)}", file=sys.stderr)
    print(f"  by season:", file=sys.stderr)
    for s, sub in pm_covered.groupby("season"):
        print(f"    {s}: {len(sub)} games", file=sys.stderr)
