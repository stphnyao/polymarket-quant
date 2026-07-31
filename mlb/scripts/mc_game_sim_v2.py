"""Monte Carlo MLB game simulator v2 — recalibrated.

Fixes vs v1 (the prior D11 attempt):
  1. PA-WEIGHTED LEAGUE PRIOR. v1 used a simple-mean league prior over
     all batter-seasons, which is dominated by ~1000 low-PA bench guys
     who K a lot and rarely hit HRs. PA-weighting brings K rate from
     28.8% → 22.8% (matches 2024 actual) and HR rate from 2.3% → 3.0%
     (matches 2024 actual). v1's mean total runs was 6.3 vs actual ~9;
     this fix alone should close most of that gap.
  2. PARK FACTOR. v1 used the same league prior for every game. v2
     applies a park_factor_runs multiplier on base-reaching outcomes
     (1B, 2B, 3B, HR) per game. Coors (~1.33) and Petco (~0.82) now
     produce visibly different runs distributions. Adds cross-game
     variance the v1 sim was missing.

Future v3+: variable SP innings, platoon splits, bullpen-tier,
weather wind on HR rate.
"""
from __future__ import annotations
from pathlib import Path

import numpy as np
import pandas as pd

DATA = Path("/opt/paper-mlb/data/historical")
OUTCOMES = ("K", "BB", "HBP", "single", "double", "triple", "HR", "out")
N_OUTCOMES = len(OUTCOMES)
IDX = {o: i for i, o in enumerate(OUTCOMES)}
K, BB, HBP, S1, S2, S3, HR, OUT = 0, 1, 2, 3, 4, 5, 6, 7
INNINGS_REG = 9

# Outcomes whose probability scales with park_factor_runs. Park-factor
# 1.30 means a 30% runs boost; we apply it to all base-reaching events
# (which is what drives runs). K and BB rates are park-invariant.
PARK_SCALED = (S1, S2, S3, HR)


# ---------------------------------------------------------------- league prior
def pa_weighted_league_prior(season: int,
                                          min_pa: int = 100) -> np.ndarray:
    """PA-weighted league outcome probabilities for `season`.

    min_pa filter excludes ultra-low-PA call-ups whose rates are
    statistical noise. Default 100 PA keeps ~470 batter-seasons
    in 2024 (the regulars + most platoon partners)."""
    df = pd.read_parquet(DATA / "pa_rates_batter.parquet")
    df = df[(df["season"] == season) & (df["n_pa"] >= min_pa)]
    if not len(df):
        raise ValueError(f"no batter-seasons for season={season} "
                              f"with min_pa>={min_pa}")
    w = df["n_pa"].to_numpy()
    probs = np.array([
        (df[f"{o.lower()}_rate"].to_numpy() * w).sum() / w.sum()
        for o in OUTCOMES
    ])
    return probs / probs.sum()


def apply_park_to_matchup(matchup_probs: np.ndarray,
                                       park_factor: float) -> np.ndarray:
    """Scale the matchup's base-reaching outcomes (1B/2B/3B/HR) by
    park_factor, then renormalize so probabilities still sum to 1.

    Applied AFTER matchup_probs() because matchup_probs uses an
    odds-ratio formula with league in the DENOMINATOR — pushing the
    park adjustment through the league prior would invert the sign
    (Coors → lower HR rate). Instead we adjust the final per-matchup
    distribution directly.

    park_factor=1.0 returns unchanged. >1.0 boosts hits + HRs (Coors,
    wind out). <1.0 dampens (Petco, wind in).
    """
    if park_factor == 1.0:
        return matchup_probs
    out = matchup_probs.copy()
    scaled = np.array(PARK_SCALED)
    out[scaled] = out[scaled] * park_factor
    return out / out.sum()


# ---------------------------------------------------------------- matchup combo
def matchup_probs(b_probs: np.ndarray, p_probs: np.ndarray,
                       lg_probs: np.ndarray, eps: float = 1e-4) -> np.ndarray:
    """Odds-ratio combination (Bayes-ish blend). Each outcome's combined
    probability scales with batter_rate × pitcher_rate / league_rate."""
    b = np.clip(b_probs, eps, 1.0)
    p = np.clip(p_probs, eps, 1.0)
    l = np.clip(lg_probs, eps, 1.0)
    r = b * p / l
    return r / r.sum()


# ---------------------------------------------------------------- base/out state
def _apply_outcome(bases: int, outs: int, oc: int,
                       rng: np.random.Generator) -> tuple[int, int, int]:
    """Apply outcome to state. Returns (new_bases, new_outs, runs).

    Bases bitmask: bit0=1B occupied, bit1=2B, bit2=3B.
    Advancement probs follow MLB averages: ~50% of runners on 2B score
    on a single, ~35% of runners on 3B score on a productive out."""
    runs = 0
    on1 = bases & 1
    on2 = (bases >> 1) & 1
    on3 = (bases >> 2) & 1

    if oc == K:
        outs += 1
    elif oc == OUT:
        outs += 1
        if on3 and outs <= 2 and rng.random() < 0.35:
            runs += 1; on3 = 0
    elif oc == BB or oc == HBP:
        if on1 and on2 and on3:
            runs += 1
        elif on1 and on2:
            on3 = 1
        elif on1:
            on2 = 1
        on1 = 1
    elif oc == S1:
        if on3: runs += 1; on3 = 0
        if on2:
            if rng.random() < 0.50:
                runs += 1; on2 = 0
            else:
                on3 = 1; on2 = 0
        if on1:
            on2 = 1; on1 = 0
        on1 = 1
    elif oc == S2:
        if on3: runs += 1; on3 = 0
        if on2: runs += 1; on2 = 0
        if on1: on3 = 1; on1 = 0
        on2 = 1
    elif oc == S3:
        runs += on1 + on2 + on3
        on1 = on2 = 0
        on3 = 1
    elif oc == HR:
        runs += on1 + on2 + on3 + 1
        on1 = on2 = on3 = 0
    return on1 | (on2 << 1) | (on3 << 2), outs, runs


# ---------------------------------------------------------------- simulator
def simulate_game(home_lineup: np.ndarray, away_lineup: np.ndarray,
                       sp_home: np.ndarray, sp_away: np.ndarray,
                       bp_home: np.ndarray, bp_away: np.ndarray,
                       lg_probs: np.ndarray,
                       park_factor: float = 1.0,
                       n_sims: int = 1000,
                       sp_innings: int = 5,
                       seed: int = 42,
                       extra_innings: bool = True) -> np.ndarray:
    """Run n_sims simulations of one MLB game.

    Returns (n_sims, 2) of [home_runs, away_runs].

    park_factor scales base-reaching outcomes (1B/2B/3B/HR) in the
    league prior used for matchup_probs — same prior applies to both
    teams since both bat in the same park.

    extra_innings=True continues until non-tie (no walk-off cap).
    """
    rng = np.random.default_rng(seed)

    # Step 1: matchup_probs with NEUTRAL league prior. Odds-ratio
    # formula expects league as the "expected rate" baseline.
    # Step 2: park-factor scaling applied to the final matchup probs
    # so it can't be inverted by the denominator term (see
    # apply_park_to_matchup() docstring for why).
    home_v_sp = np.array([
        apply_park_to_matchup(matchup_probs(b, sp_away, lg_probs),
                                          park_factor)
        for b in home_lineup])
    home_v_bp = np.array([
        apply_park_to_matchup(matchup_probs(b, bp_away, lg_probs),
                                          park_factor)
        for b in home_lineup])
    away_v_sp = np.array([
        apply_park_to_matchup(matchup_probs(b, sp_home, lg_probs),
                                          park_factor)
        for b in away_lineup])
    away_v_bp = np.array([
        apply_park_to_matchup(matchup_probs(b, bp_home, lg_probs),
                                          park_factor)
        for b in away_lineup])
    home_v_sp_cdf = np.cumsum(home_v_sp, axis=1)
    home_v_bp_cdf = np.cumsum(home_v_bp, axis=1)
    away_v_sp_cdf = np.cumsum(away_v_sp, axis=1)
    away_v_bp_cdf = np.cumsum(away_v_bp, axis=1)

    home_runs = np.empty(n_sims, dtype=np.int32)
    away_runs = np.empty(n_sims, dtype=np.int32)

    for sim in range(n_sims):
        hr_total = 0
        ar_total = 0
        home_idx = 0
        away_idx = 0
        inning = 1
        while inning <= INNINGS_REG or (
            extra_innings and inning <= 20 and hr_total == ar_total
        ):
            # SP rules out after sp_innings; extras always use BP.
            home_is_sp = inning <= sp_innings
            away_is_sp = inning <= sp_innings
            # Top half: away bats
            outs = 0; bases = 0
            cdf_table = away_v_sp_cdf if home_is_sp else away_v_bp_cdf
            while outs < 3:
                bidx = away_idx % 9
                u = rng.random()
                oc = np.searchsorted(cdf_table[bidx], u, side="right")
                bases, outs, r = _apply_outcome(bases, outs, int(oc), rng)
                ar_total += r
                away_idx += 1
            # Don't play bottom half if home leads after top of 9+
            if inning >= INNINGS_REG and hr_total > ar_total:
                break
            # Bottom half: home bats
            outs = 0; bases = 0
            cdf_table = home_v_sp_cdf if away_is_sp else home_v_bp_cdf
            while outs < 3:
                bidx = home_idx % 9
                u = rng.random()
                oc = np.searchsorted(cdf_table[bidx], u, side="right")
                bases, outs, r = _apply_outcome(bases, outs, int(oc), rng)
                hr_total += r
                home_idx += 1
                # Walk-off: stop scoring once home takes the lead in
                # the bottom of 9+ (or extras).
                if inning >= INNINGS_REG and hr_total > ar_total:
                    break
            inning += 1
        home_runs[sim] = hr_total
        away_runs[sim] = ar_total
    return np.column_stack([home_runs, away_runs])


def p_home_wins(sim_runs: np.ndarray) -> float:
    home = sim_runs[:, 0]; away = sim_runs[:, 1]
    return float((home > away).mean() + 0.5 * (home == away).mean())


def expected_total_runs(sim_runs: np.ndarray) -> float:
    return float((sim_runs[:, 0] + sim_runs[:, 1]).mean())
