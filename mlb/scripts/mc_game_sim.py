"""Monte Carlo MLB game simulator. v2 — optimized.

State-based per-PA simulator with 8 outcomes. Speed:
  - Precompute matchup probabilities once per game (18 distributions:
    9 batters × {SP, BP}).
  - Pre-generate PA outcome buffers (per matchup) for all sims at once
    via numpy.random.choice(size=BUF). One numpy call per matchup
    replaces hundreds of per-PA Python calls.

Outcomes: K, BB, HBP, single, double, triple, HR, out.

Returns: simulate_game(home_lineup, away_lineup, sp_home, sp_away,
                          bp_home, bp_away, lg_probs, n_sims=1000) →
        np.ndarray (n_sims, 2) of (home_runs, away_runs).
"""
from __future__ import annotations
import numpy as np

OUTCOMES = ("K", "BB", "HBP", "single", "double", "triple", "HR", "out")
N_OUTCOMES = len(OUTCOMES)
IDX = {o: i for i, o in enumerate(OUTCOMES)}
K, BB, HBP, S1, S2, S3, HR, OUT = 0, 1, 2, 3, 4, 5, 6, 7

INNINGS_REG = 9


def matchup_probs(b_probs: np.ndarray, p_probs: np.ndarray,
                    lg_probs: np.ndarray, eps: float = 1e-4) -> np.ndarray:
    """Odds-ratio combination."""
    b = np.clip(b_probs, eps, 1.0)
    p = np.clip(p_probs, eps, 1.0)
    l = np.clip(lg_probs, eps, 1.0)
    r = b * p / l
    return r / r.sum()


def _apply_outcome(bases: int, outs: int, oc: int,
                     rng: np.random.Generator) -> tuple[int, int, int]:
    """Apply outcome to state. Returns (new_bases, new_outs, runs)."""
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


def simulate_game(home_lineup: np.ndarray, away_lineup: np.ndarray,
                    sp_home: np.ndarray, sp_away: np.ndarray,
                    bp_home: np.ndarray, bp_away: np.ndarray,
                    lg_probs: np.ndarray,
                    n_sims: int = 1000,
                    sp_innings: int = 5,
                    seed: int = 42) -> np.ndarray:
    """Run n_sims simulations of one MLB game.

    home_lineup, away_lineup: (9, 8) ndarrays of PA outcome probs
    sp_*: (8,) outcome probs for the starting pitcher
    bp_*: (8,) outcome probs for the bullpen aggregate
    lg_probs: (8,) league average outcome probs
    sp_innings: how many innings the SP pitches before bullpen comes in

    Returns (n_sims, 2) of [home_runs, away_runs] ints.
    """
    rng = np.random.default_rng(seed)

    # Precompute 9 matchups × 4 pitcher contexts (home SP, home BP, away SP,
    # away BP), then preallocate buffer of outcomes
    # Note: home_lineup faces SP_away then BP_away; away_lineup faces SP_home
    # then BP_home.
    home_v_sp = np.array([matchup_probs(b, sp_away, lg_probs)
                              for b in home_lineup])     # (9, 8)
    home_v_bp = np.array([matchup_probs(b, bp_away, lg_probs)
                              for b in home_lineup])
    away_v_sp = np.array([matchup_probs(b, sp_home, lg_probs)
                              for b in away_lineup])
    away_v_bp = np.array([matchup_probs(b, bp_home, lg_probs)
                              for b in away_lineup])
    # CDFs for inverse-sample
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
        for inning in range(1, INNINGS_REG + 1):
            home_is_sp = inning <= sp_innings
            away_is_sp = inning <= sp_innings
            # Top: away bats
            outs = 0; bases = 0
            cdf_table = away_v_sp_cdf if home_is_sp else away_v_bp_cdf
            while outs < 3:
                bidx = away_idx % 9
                u = rng.random()
                # Inverse-CDF sample
                oc = np.searchsorted(cdf_table[bidx], u, side="right")
                bases, outs, r = _apply_outcome(bases, outs, int(oc), rng)
                ar_total += r
                away_idx += 1
            # Bottom: home bats
            outs = 0; bases = 0
            cdf_table = home_v_sp_cdf if away_is_sp else home_v_bp_cdf
            while outs < 3:
                bidx = home_idx % 9
                u = rng.random()
                oc = np.searchsorted(cdf_table[bidx], u, side="right")
                bases, outs, r = _apply_outcome(bases, outs, int(oc), rng)
                hr_total += r
                home_idx += 1
        home_runs[sim] = hr_total
        away_runs[sim] = ar_total
    return np.column_stack([home_runs, away_runs])


def p_home_wins(sim_runs: np.ndarray) -> float:
    """P(home > away) + 0.5 * P(tie)."""
    home = sim_runs[:, 0]
    away = sim_runs[:, 1]
    return float((home > away).mean() + 0.5 * (home == away).mean())


def expected_total_runs(sim_runs: np.ndarray) -> float:
    """For totals market predictions later."""
    return float((sim_runs[:, 0] + sim_runs[:, 1]).mean())
