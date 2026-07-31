#!/usr/bin/env python3
"""Build the canonical-ordered base dataframe for tennis.

Inputs:
  data/historical/atp_matches.parquet   (from fetch_historical.py)
  data/historical/wta_matches.parquet
  data/historical/atp_players.parquet
  data/historical/wta_players.parquet

Output:
  data/historical/matches.parquet
  ONE row per match (vs WNBA's two-row team-perspective layout). Each
  row has:
    - match_id, tour, surface, tourney_*, round, best_of, minutes
    - match_date  (= tourney_date for v0; we don't have per-round dates
      in Sackmann, but build_fatigue.py will refine using tournament
      cumulative play estimate)
    - p1_id, p2_id  (canonical: sorted ascending by Sackmann player_id)
    - p1_name, p2_name, p1_hand, p2_hand, p1_ht, p2_ht, p1_age, p2_age
    - p1_rank, p2_rank, p1_rank_points, p2_rank_points
    - won_by_p1  (binary label)

Single-side training discipline (MODEL_FRAMEWORK §3):
  Each match canonical-ordered by (p1_id < p2_id). Sackmann player_id is
  stable across years and tours. This is the tennis analogue of NBA/MLB
  "home-only training" — exactly one row per match prevents the inverse-
  label leak of training on both perspectives.

Filters applied:
  - score NaN dropped (no outcome)
  - "W/O" (walkover) dropped (label is unreliable — the player who didn't
    play wasn't going to win/lose, the bookmaker just resolves)
  - "RET" (retirement mid-match) dropped only when retirement happens
    before 1 completed set. Late-match retirements are still valid
    outcomes (the trailing player retiring is signal). Heuristic: parse
    sets played; require ≥ 1 completed set before the RET tag.
  - "DEF" (default) dropped — same as walkover, no real outcome
  - missing p1_id or p2_id dropped

Run:
    python3 tennis/scripts/build_base_dataframe.py
"""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data" / "historical"

ATP_MATCHES = DATA / "atp_matches.parquet"
WTA_MATCHES = DATA / "wta_matches.parquet"
ATP_CHALLENGER = DATA / "atp_challenger_matches.parquet"
WTA_CHALLENGER = DATA / "wta_challenger_matches.parquet"
ATP_PLAYERS = DATA / "atp_players.parquet"
WTA_PLAYERS = DATA / "wta_players.parquet"
OUT_PATH = DATA / "matches.parquet"

# Tournament-level ordinal (higher = bigger event).
# Sackmann codes vary by tour:
#   ATP: G=Slam, M=Masters 1000, A=500/250, F=Finals, D=Davis Cup, O=Olympics
#   WTA: G=Slam, PM=Premier Mandatory (1000), P=Premier (500-1000),
#        I=International (250-500), F=Finals, D=Billie Jean King Cup,
#        O=Olympics, W=Tier-IV/special, 50+H/35+H/25/15=ITF
# We map WTA Premier Mandatory and ATP Masters both to ord 4 (1000-tier).
TOURNEY_LEVEL_ORD = {
    "G":  6,
    "F":  5,
    "M":  4, "PM": 4,
    "P":  3, "A":  3, "I": 3,
    "O":  2, "W":  2,
    "D":  1,
    # 'C' = ATP Challenger / WTA-125 (sub-tour, but Polymarket trades many of
    # them so we now include in training). Ord 0 keeps the tier dial monotonic
    # — lower ord = lower stakes / less elite field.
    "C":  0,
}

# Tournament levels we EXCLUDE entirely (ITF / Challenger lower-tier).
# Polymarket doesn't cover these; including them adds noise to ratings.
DROP_LEVELS = {"15", "25", "50+H", "35+H", "15+H", "25+H"}

# Round ordinal. Higher = deeper in draw.
ROUND_ORD = {
    "R128": 1, "R64": 2, "R32": 3, "R16": 4, "QF": 5, "SF": 6,
    "F": 7, "BR": 4, "RR": 3,  # BR=bronze, RR=round-robin
    # Qualifying rounds. Mostly seen in Challenger qual_chall / qual_itf
    # files. PM doesn't trade these but we keep them so the model can use
    # qualifying wins in a player's L20 form lookback. Set to 0 (before
    # the main draw) so they're below R128 but distinguishable from NaN.
    "Q1": 0, "Q2": 0, "Q3": 0,
}


def _set_count_from_score(score: str) -> int:
    """Number of completed sets parsed from a Sackmann score string.
    '6-4 6-3'        -> 2
    '6-4 3-6 7-5'    -> 3
    '6-4 3-6 RET'    -> 2 (1 retired/incomplete set excluded)
    'W/O' or empty   -> 0
    """
    if not isinstance(score, str) or not score.strip():
        return 0
    out = 0
    # Set tokens look like "6-4" or "7-6(4)". Be permissive with tiebreak parens.
    for token in score.split():
        tok = token.upper()
        if tok in {"RET", "RETIRED", "W/O", "WO", "DEF", "ABN"}:
            break
        m = re.match(r"^(\d+)-(\d+)(?:\(\d+\))?$", token)
        if m:
            out += 1
    return out


def _is_walkover(score: str) -> bool:
    if not isinstance(score, str):
        return True  # NaN treated as no-data → exclude
    s = score.upper().strip()
    if not s:
        return True
    return any(tag in s for tag in (" W/O", "W/O ", "WO ", "DEF", " ABN"))  \
        or s in {"W/O", "WO", "DEF", "ABN"}


def _is_early_retirement(score: str) -> bool:
    """RET that happens before 1 completed set. Late-match RETs are kept."""
    if not isinstance(score, str):
        return False
    s = score.upper()
    if "RET" not in s and "RETIRED" not in s:
        return False
    return _set_count_from_score(score) < 1


def _load_tour(matches_path: Path, players_path: Path,
               tour_label: str,
               challenger_path: Path | None = None) -> pd.DataFrame:
    """Load main-draw + (optionally) Challenger matches for a tour.

    Both parquets share the Sackmann column schema (fetched by
    fetch_historical.py), so we concat then add a `match_tier` column
    that downstream features (Elo K multiplier, model feature) consume.
    """
    if not matches_path.exists():
        print(f"WARN: missing {matches_path}", file=sys.stderr)
        return pd.DataFrame()
    m = pd.read_parquet(matches_path)
    m["tour"] = tour_label
    m["match_tier"] = "tour"
    if challenger_path is not None and challenger_path.exists():
        c = pd.read_parquet(challenger_path)
        c["tour"] = tour_label
        c["match_tier"] = "challenger"
        # Align column set (challenger parquet may lack some columns if any
        # rolled in mid-history); fill missing cols with NaN before concat.
        all_cols = list(dict.fromkeys(list(m.columns) + list(c.columns)))
        m = m.reindex(columns=all_cols)
        c = c.reindex(columns=all_cols)
        m = pd.concat([m, c], ignore_index=True)
        print(f"  {tour_label}: added {len(c):,} challenger rows "
              f"(total {len(m):,})", file=sys.stderr)
    return m


def _canonicalize(df: pd.DataFrame) -> pd.DataFrame:
    """Reshape (winner_*, loser_*) into (p1_*, p2_*) by sorted player_id."""
    # Mask: True means winner_id < loser_id (so winner becomes p1).
    winner_is_p1 = df["winner_id"].astype("Int64") < df["loser_id"].astype("Int64")

    def pick(w_col: str, l_col: str) -> pd.Series:
        return np.where(winner_is_p1, df[w_col], df[l_col])

    out = pd.DataFrame({
        "tour": df["tour"],
        "match_tier": df.get("match_tier",
                                pd.Series(["tour"] * len(df), index=df.index)),
        "tourney_id": df["tourney_id"],
        "tourney_name": df["tourney_name"],
        "tourney_date": df["tourney_date"],
        "surface": df["surface"],
        "tourney_level": df["tourney_level"],
        "draw_size": df["draw_size"],
        "round": df["round"],
        "best_of": df["best_of"],
        "match_num": df["match_num"],
        "score": df["score"],
        "minutes": df["minutes"],
        # canonical p1, p2
        "p1_id": pick("winner_id", "loser_id"),
        "p2_id": pick("loser_id", "winner_id"),
        "p1_name": pick("winner_name", "loser_name"),
        "p2_name": pick("loser_name", "winner_name"),
        "p1_hand": pick("winner_hand", "loser_hand"),
        "p2_hand": pick("loser_hand", "winner_hand"),
        "p1_ht": pick("winner_ht", "loser_ht"),
        "p2_ht": pick("loser_ht", "winner_ht"),
        "p1_age": pick("winner_age", "loser_age"),
        "p2_age": pick("loser_age", "winner_age"),
        "p1_ioc": pick("winner_ioc", "loser_ioc"),
        "p2_ioc": pick("loser_ioc", "winner_ioc"),
        "p1_rank": pick("winner_rank", "loser_rank"),
        "p2_rank": pick("loser_rank", "winner_rank"),
        "p1_rank_points": pick("winner_rank_points", "loser_rank_points"),
        "p2_rank_points": pick("loser_rank_points", "winner_rank_points"),
        # serve stats — kept for future variants
        "p1_ace": pick("w_ace", "l_ace"),
        "p2_ace": pick("l_ace", "w_ace"),
        "p1_df": pick("w_df", "l_df"),
        "p2_df": pick("l_df", "w_df"),
        "p1_svpt": pick("w_svpt", "l_svpt"),
        "p2_svpt": pick("l_svpt", "w_svpt"),
        "p1_1stIn": pick("w_1stIn", "l_1stIn"),
        "p2_1stIn": pick("l_1stIn", "w_1stIn"),
        "p1_1stWon": pick("w_1stWon", "l_1stWon"),
        "p2_1stWon": pick("l_1stWon", "w_1stWon"),
        "p1_2ndWon": pick("w_2ndWon", "l_2ndWon"),
        "p2_2ndWon": pick("l_2ndWon", "w_2ndWon"),
        "p1_SvGms": pick("w_SvGms", "l_SvGms"),
        "p2_SvGms": pick("l_SvGms", "w_SvGms"),
        "p1_bpSaved": pick("w_bpSaved", "l_bpSaved"),
        "p2_bpSaved": pick("l_bpSaved", "w_bpSaved"),
        "p1_bpFaced": pick("w_bpFaced", "l_bpFaced"),
        "p2_bpFaced": pick("l_bpFaced", "w_bpFaced"),
        # label
        "won_by_p1": winner_is_p1.astype("int8"),
    })
    # Promote int-likes back to numeric (np.where returns object).
    for col in ("p1_id", "p2_id", "p1_ht", "p2_ht", "p1_rank", "p2_rank",
                "p1_rank_points", "p2_rank_points"):
        out[col] = pd.to_numeric(out[col], errors="coerce")
    for col in ("p1_age", "p2_age", "p1_ace", "p2_ace", "p1_df", "p2_df",
                "p1_svpt", "p2_svpt", "p1_1stIn", "p2_1stIn", "p1_1stWon",
                "p2_1stWon", "p1_2ndWon", "p2_2ndWon", "p1_SvGms", "p2_SvGms",
                "p1_bpSaved", "p2_bpSaved", "p1_bpFaced", "p2_bpFaced"):
        out[col] = pd.to_numeric(out[col], errors="coerce")
    return out


def build() -> pd.DataFrame:
    frames = []
    for tour, m, _p, c in [("atp", ATP_MATCHES, ATP_PLAYERS, ATP_CHALLENGER),
                              ("wta", WTA_MATCHES, WTA_PLAYERS, WTA_CHALLENGER)]:
        df = _load_tour(m, _p, tour, challenger_path=c)
        if df.empty:
            continue
        before = len(df)

        # Drop missing ids and obviously-broken rows
        df = df.dropna(subset=["winner_id", "loser_id", "tourney_date"])

        # Normalize surface casing ("clay" → "Clay")
        df["surface"] = df["surface"].astype("string").str.title()

        # Drop ITF / Challenger tiers — not on Polymarket
        drop_lvl = df["tourney_level"].astype("string").isin(DROP_LEVELS)
        if drop_lvl.any():
            print(f"  {tour}: drop {int(drop_lvl.sum())} ITF-tier rows", file=sys.stderr)
            df = df[~drop_lvl]

        # Drop walkovers / defaults
        wo_mask = df["score"].apply(_is_walkover)
        df = df[~wo_mask]
        wo_count = int(wo_mask.sum())

        # Drop early retirements (<1 set played)
        ret_mask = df["score"].apply(_is_early_retirement)
        df = df[~ret_mask]
        ret_count = int(ret_mask.sum())

        print(f"  {tour}: {before} → {len(df)} rows "
              f"(dropped {wo_count} W/O + {ret_count} early RET)",
              file=sys.stderr)

        df = _canonicalize(df)
        frames.append(df)

    if not frames:
        raise SystemExit("no input tours present — run fetch_historical.py first")

    base = pd.concat(frames, ignore_index=True)
    base["tourney_level_ord"] = base["tourney_level"].map(TOURNEY_LEVEL_ORD).astype("Int64")
    base["round_ord"] = base["round"].map(ROUND_ORD).astype("Int64")
    base["is_slam"] = (base["tourney_level"] == "G").astype("int8")
    # Numeric tier flag for feature consumption: 0 = challenger, 1 = main tour.
    # build_elo.py reads `match_tier` directly to scale K-factor.
    base["match_tier_ord"] = (base["match_tier"] == "tour").astype("int8")

    base["match_id"] = (base["tour"].astype(str) + "/"
                          + base["tourney_id"].astype(str) + "/"
                          + base["match_num"].astype(str))

    # match_date == tourney_date for v0. Round within tournament refines
    # ordering via match_num (Sackmann assigns match_num in draw order,
    # so smaller match_num generally means earlier in the bracket).
    base["match_date"] = pd.to_datetime(base["tourney_date"])

    # Drop rows where canonical ordering produced nulls (very rare; missing
    # winner_id usually)
    n_before = len(base)
    base = base.dropna(subset=["p1_id", "p2_id"])
    base = base[base["p1_id"] != base["p2_id"]]
    if n_before != len(base):
        print(f"  dropped {n_before - len(base)} rows missing p1/p2 ids",
              file=sys.stderr)

    base = base.sort_values(["tour", "match_date", "tourney_id", "match_num"],
                              kind="mergesort").reset_index(drop=True)
    return base


def main() -> int:
    argparse.ArgumentParser(description=__doc__).parse_args()
    print("building canonical-ordered match dataframe…", file=sys.stderr)
    df = build()
    df.to_parquet(OUT_PATH, index=False)
    print(f"wrote {OUT_PATH}: {len(df)} rows", file=sys.stderr)
    print(f"  per tour: {df.groupby('tour').size().to_dict()}", file=sys.stderr)
    print(f"  per surface: {df['surface'].value_counts().to_dict()}", file=sys.stderr)
    print(f"  per level: {df['tourney_level'].value_counts().to_dict()}", file=sys.stderr)
    print(f"  per tier:  {df['match_tier'].value_counts().to_dict()}", file=sys.stderr)
    print(f"  best_of: {df['best_of'].value_counts(dropna=False).to_dict()}",
              file=sys.stderr)
    print(f"  date range: {df.match_date.min()} → {df.match_date.max()}",
              file=sys.stderr)
    print(f"  won_by_p1 fraction: {df['won_by_p1'].mean():.4f} (sanity ≈ 0.5)",
              file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
