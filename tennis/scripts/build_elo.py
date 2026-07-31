#!/usr/bin/env python3
"""Build per-match Elo snapshots for each player.

Inputs:
  data/historical/matches.parquet  (canonical-ordered, from build_base_dataframe.py)

Outputs:
  data/historical/elo.parquet
    one row per match with the PRE-MATCH Elo for (p1, p2) on:
      - overall Elo
      - surface-specific Elo (hard / clay / grass)
    plus matches-played-on-surface counts (proxy for rating uncertainty).

Algorithm:
  Standard Elo with logistic expectation:
    E(p1 beats p2) = 1 / (1 + 10^((R_p2 - R_p1) / 400))
  Update:
    R_p1' = R_p1 + K * (won_by_p1 - E)
    R_p2' = R_p2 - K * (won_by_p1 - E)

  K-factor uses FiveThirtyEight's tennis-Elo decay:
    K = 250 / (n + 5)^0.4
  where n = number of completed matches for that player (on that
  surface for the surface variant). This decays the new-player update
  size as their rating becomes more informed.

Walk-forward discipline (MODEL_FRAMEWORK §3):
  We iterate matches in (match_date, tourney_id, match_num) order. For
  each match we READ the current Elo for (p1, p2) into the output row,
  then UPDATE the Elo state. Thus the row's elo_p1/p2 values reflect
  state BEFORE this match. Leak-free by construction.

Cold-start (per surface):
  When a player has never played on a surface, their surface Elo is
  initialized from their overall Elo (warm-start from same-tour
  generalist rating). This is the canonical Tennis Abstract approach.
  Players with zero career matches start at 1500.

Per-tour Elo spaces:
  ATP and WTA are separate. Elo on one tour does NOT inform the other.

Run:
    python3 tennis/scripts/build_elo.py
"""

from __future__ import annotations

import argparse
import math
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data" / "historical"

MATCHES_PATH = DATA / "matches.parquet"
OUT_PATH = DATA / "elo.parquet"

INITIAL_ELO = 1500.0
K_BASE = 250.0
K_SHAPE = 0.4

# Challenger / WTA-125 matches share the Elo space with the main tour
# (a player IS the same player whether they're in Roland Garros or in a
# Cary Challenger), but the field is weaker so a single result carries
# less information. Tennis Abstract uses a K ≈ 0.5 multiplier for
# Challenger matches to dampen their influence on the unified rating.
CHALLENGER_K_MULT = 0.5

SURFACES = ("Hard", "Clay", "Grass")

# Inactivity decay (Dryja 2025) — DISABLED 2026-05-11 after ablation.
# Empirically the decay hurt ATP bulk Δρ² by ~0.012 and WTA Clay by ~0.022.
# Plausible cause: in the modern ATP/WTA tour most pros play 60+ matches/yr
# so the 90-day threshold rarely triggers. When it does, the decay
# underestimates a returning player's rating (e.g., Nadal coming back at
# full form trades like a 1500 player for the first match), and our test
# set is too short to amortize the post-injury K-boost benefit.
# Comeback flags and days_idle features are KEPT so the model can still
# learn the effect from the data without forcing the prior.
IDLE_THRESHOLD = 9999     # effectively disable
DECAY_LAMBDA = 0.0        # no decay
COMEBACK_BOOST = 1.0      # no boost
COMEBACK_MATCHES = 0


def k_factor(n_matches: int) -> float:
    """FiveThirtyEight tennis-Elo K decay."""
    return K_BASE / ((n_matches + 5) ** K_SHAPE)


def decay_overall(r: float, days_idle: int) -> float:
    """Decay rating toward 1500 after IDLE_THRESHOLD days of inactivity."""
    if days_idle <= IDLE_THRESHOLD:
        return r
    extra_idle = days_idle - IDLE_THRESHOLD
    return INITIAL_ELO + (r - INITIAL_ELO) * math.exp(-DECAY_LAMBDA * extra_idle)


def expected_score(r_p1: float, r_p2: float) -> float:
    """Logistic expectation that p1 beats p2."""
    return 1.0 / (1.0 + 10.0 ** ((r_p2 - r_p1) / 400.0))


def _build_for_tour(df: pd.DataFrame, tour: str) -> pd.DataFrame:
    """Walk forward through one tour's matches and snapshot pre-match Elo."""
    sub = df[df["tour"] == tour].copy()
    sub = sub.sort_values(
        ["match_date", "tourney_id", "match_num"],
        kind="mergesort",
    ).reset_index(drop=True)
    print(f"  {tour}: {len(sub)} matches", file=sys.stderr)

    # State: overall + per-surface rating + match counts
    elo_overall: dict[int, float] = defaultdict(lambda: INITIAL_ELO)
    n_overall: dict[int, int] = defaultdict(int)
    elo_surf: dict[str, dict[int, float]] = {
        s: {} for s in SURFACES
    }
    n_surf: dict[str, dict[int, int]] = {
        s: defaultdict(int) for s in SURFACES
    }
    # Last-match date per (tour, player) for inactivity decay
    last_match_day: dict[int, int] = {}
    # Comeback-boost countdown per player: how many post-comeback matches
    # still get an inflated K. Decremented on each player's next match.
    comeback_remaining: dict[int, int] = defaultdict(int)

    # match date in days since epoch (for diffs)
    match_day = ((sub["match_date"] - pd.Timestamp("1970-01-01"))
                  .dt.days.to_numpy())

    # Pre-allocate output columns (row-aligned with sub).
    n = len(sub)
    out = {
        "match_id": sub["match_id"].to_numpy(),
        "elo_overall_p1": np.full(n, np.nan, dtype="float64"),
        "elo_overall_p2": np.full(n, np.nan, dtype="float64"),
        "elo_surf_p1": np.full(n, np.nan, dtype="float64"),
        "elo_surf_p2": np.full(n, np.nan, dtype="float64"),
        "n_overall_p1": np.zeros(n, dtype="int32"),
        "n_overall_p2": np.zeros(n, dtype="int32"),
        "n_surf_p1": np.zeros(n, dtype="int32"),
        "n_surf_p2": np.zeros(n, dtype="int32"),
        # New (Dryja 2025): days since each player's last match — used as a
        # downstream feature too (separate signal from Elo decay).
        "days_idle_p1": np.full(n, np.nan, dtype="float32"),
        "days_idle_p2": np.full(n, np.nan, dtype="float32"),
        # Whether a comeback boost was active for either player on this match.
        # Useful for debugging + as an interaction feature later.
        "comeback_p1": np.zeros(n, dtype="int8"),
        "comeback_p2": np.zeros(n, dtype="int8"),
    }

    surf_arr = sub["surface"].to_numpy()
    p1_arr = sub["p1_id"].astype("int64").to_numpy()
    p2_arr = sub["p2_id"].astype("int64").to_numpy()
    y_arr = sub["won_by_p1"].astype("int8").to_numpy()
    # Per-match K-factor multiplier: Challenger / WTA-125 matches get
    # CHALLENGER_K_MULT (0.5); main-tour matches get 1.0. Missing match_tier
    # column (older parquets) defaults to 1.0 — safe.
    if "match_tier" in sub.columns:
        tier_mult_arr = np.where(
            sub["match_tier"].astype(str).to_numpy() == "challenger",
            CHALLENGER_K_MULT, 1.0,
        ).astype("float64")
    else:
        tier_mult_arr = np.ones(len(sub), dtype="float64")

    for i in range(n):
        surf = surf_arr[i]
        p1, p2 = int(p1_arr[i]), int(p2_arr[i])
        today = int(match_day[i])

        # Days idle since each player's last seen match.
        d1_idle = today - last_match_day[p1] if p1 in last_match_day else 0
        d2_idle = today - last_match_day[p2] if p2 in last_match_day else 0
        out["days_idle_p1"][i] = float(d1_idle)
        out["days_idle_p2"][i] = float(d2_idle)

        # Apply inactivity decay to overall Elo (surface Elo unchanged per
        # Dryja — surface seasons are inherently periodic).
        r1_o = decay_overall(elo_overall[p1], d1_idle)
        r2_o = decay_overall(elo_overall[p2], d2_idle)
        n1_o = n_overall[p1];   n2_o = n_overall[p2]

        if surf in elo_surf:
            d_surf = elo_surf[surf]
            # cold-start surface Elo from (decayed) overall when first
            # match on surface
            r1_s = d_surf.get(p1, r1_o)
            r2_s = d_surf.get(p2, r2_o)
            n1_s = n_surf[surf][p1]
            n2_s = n_surf[surf][p2]
        else:
            r1_s, r2_s = r1_o, r2_o
            n1_s = n2_s = 0

        out["elo_overall_p1"][i] = r1_o
        out["elo_overall_p2"][i] = r2_o
        out["elo_surf_p1"][i] = r1_s
        out["elo_surf_p2"][i] = r2_s
        out["n_overall_p1"][i] = n1_o
        out["n_overall_p2"][i] = n2_o
        out["n_surf_p1"][i] = n1_s
        out["n_surf_p2"][i] = n2_s

        # Comeback-boost detection: if days_idle > IDLE_THRESHOLD,
        # this match is the first one back — set a multi-match boost
        # window for the player. The boost decrements after each match
        # the player plays.
        boost1 = 1.0; boost2 = 1.0
        if d1_idle > IDLE_THRESHOLD:
            comeback_remaining[p1] = COMEBACK_MATCHES
        if d2_idle > IDLE_THRESHOLD:
            comeback_remaining[p2] = COMEBACK_MATCHES
        if comeback_remaining[p1] > 0:
            boost1 = COMEBACK_BOOST
            out["comeback_p1"][i] = 1
        if comeback_remaining[p2] > 0:
            boost2 = COMEBACK_BOOST
            out["comeback_p2"][i] = 1

        tier_mult = float(tier_mult_arr[i])

        # UPDATE — overall
        e1_o = expected_score(r1_o, r2_o)
        k1_o = k_factor(n1_o) * boost1 * tier_mult
        k2_o = k_factor(n2_o) * boost2 * tier_mult
        elo_overall[p1] = r1_o + k1_o * (y_arr[i] - e1_o)
        elo_overall[p2] = r2_o - k2_o * (y_arr[i] - e1_o)
        n_overall[p1] = n1_o + 1
        n_overall[p2] = n2_o + 1

        # UPDATE — surface (only if surface is one we track)
        if surf in elo_surf:
            d_surf = elo_surf[surf]
            e1_s = expected_score(r1_s, r2_s)
            k1_s = k_factor(n1_s) * boost1 * tier_mult
            k2_s = k_factor(n2_s) * boost2 * tier_mult
            d_surf[p1] = r1_s + k1_s * (y_arr[i] - e1_s)
            d_surf[p2] = r2_s - k2_s * (y_arr[i] - e1_s)
            n_surf[surf][p1] = n1_s + 1
            n_surf[surf][p2] = n2_s + 1

        # Last-match bookkeeping + comeback countdown decrement
        last_match_day[p1] = today
        last_match_day[p2] = today
        if comeback_remaining[p1] > 0:
            comeback_remaining[p1] -= 1
        if comeback_remaining[p2] > 0:
            comeback_remaining[p2] -= 1

    out_df = pd.DataFrame(out)
    out_df["tour"] = tour
    return out_df


def build() -> pd.DataFrame:
    matches = pd.read_parquet(MATCHES_PATH)
    frames = []
    for tour in ("atp", "wta"):
        if (matches["tour"] == tour).sum() == 0:
            print(f"WARN: no {tour} matches", file=sys.stderr)
            continue
        frames.append(_build_for_tour(matches, tour))
    elo = pd.concat(frames, ignore_index=True)

    # Derived feature columns
    elo["elo_overall_diff"] = elo["elo_overall_p1"] - elo["elo_overall_p2"]
    elo["elo_surf_diff"] = elo["elo_surf_p1"] - elo["elo_surf_p2"]
    elo["n_surf_min"] = np.minimum(elo["n_surf_p1"], elo["n_surf_p2"])
    elo["n_overall_min"] = np.minimum(elo["n_overall_p1"], elo["n_overall_p2"])

    # Sackmann 50/50 surface blend (Tennis Abstract recommendation).
    # Trees can derive this from overall + surface separately, but exposing
    # it as a single feature gives the model a cleaner split candidate.
    elo["elo_blend_p1"] = 0.5 * elo["elo_overall_p1"] + 0.5 * elo["elo_surf_p1"]
    elo["elo_blend_p2"] = 0.5 * elo["elo_overall_p2"] + 0.5 * elo["elo_surf_p2"]
    elo["elo_blend_diff"] = elo["elo_blend_p1"] - elo["elo_blend_p2"]

    return elo


def _sanity_log(elo: pd.DataFrame, matches: pd.DataFrame) -> None:
    """Quick LL check: probability from elo_surf_diff vs actual outcomes."""
    merged = matches.merge(elo, on=["match_id", "tour"], how="left")
    p = 1.0 / (1.0 + 10.0 ** (-merged["elo_surf_diff"] / 400.0))
    y = merged["won_by_p1"].astype("float64")
    # baseline = 0.5
    eps = 1e-9
    p_c = p.clip(eps, 1 - eps)
    ll_elo = -(y * np.log(p_c) + (1 - y) * np.log(1 - p_c)).mean()
    ll_baseline = -np.log(0.5)
    rho2 = 1 - ll_elo / ll_baseline
    print(f"  elo_surf logloss = {ll_elo:.4f}  ρ² = {rho2:.4f}  "
          f"(baseline ll = {ll_baseline:.4f})", file=sys.stderr)
    # split by surface
    for s in SURFACES:
        m_s = merged[merged.surface == s]
        if len(m_s) < 100:
            continue
        p_s = 1.0 / (1.0 + 10.0 ** (-m_s["elo_surf_diff"] / 400.0))
        ll_s = -(m_s.won_by_p1 * np.log(p_s.clip(eps, 1-eps))
                  + (1 - m_s.won_by_p1) * np.log((1 - p_s).clip(eps, 1-eps))).mean()
        print(f"    {s}: n={len(m_s)} ll={ll_s:.4f}", file=sys.stderr)


def main() -> int:
    argparse.ArgumentParser(description=__doc__).parse_args()
    print("building per-match Elo snapshots…", file=sys.stderr)
    elo = build()
    elo.to_parquet(OUT_PATH, index=False)
    print(f"wrote {OUT_PATH}: {len(elo)} rows", file=sys.stderr)
    print(f"  range elo_surf_p1: {elo.elo_surf_p1.min():.1f} → {elo.elo_surf_p1.max():.1f}",
              file=sys.stderr)
    print(f"  range elo_surf_diff: {elo.elo_surf_diff.min():.1f} → {elo.elo_surf_diff.max():.1f}",
              file=sys.stderr)
    matches = pd.read_parquet(MATCHES_PATH)
    _sanity_log(elo, matches)
    return 0


if __name__ == "__main__":
    sys.exit(main())
