#!/usr/bin/env python3
"""Build schedule context features.

Input:  data/historical/games.parquet
Output: data/historical/schedule_features.parquet
        Keyed by (gamePk, team_id, is_home).

Features:
  rest_days            days since this team's previous game (capped at 14)
  is_b2b               1 if rest_days == 0/1 (calendar-day-adjacent games)
  home_team_b2b        team is on B2B AND playing at home (worse outcome)
  days_into_season     days since this team's first game of the calendar year
  is_post_fiba_break   2026 only: 1 if game date >= 2026-09-13 (post-break)
  days_since_fiba      2026 only: days since FIBA resume (decay window)
  is_expansion_team    1 for Portland Fire (POR) and Toronto Tempo (TOR) 2026
                       (any rookie franchise w/ zero prior-season history)
  is_year_2_team       1 for Golden State Valkyries (GS) 2026
  returning_minutes_pct (placeholder; defaults 0.7 — populated later when
                        per-player roster continuity data is fetched)
  is_first_year_coach  1 for Liberty's Chris DeMarco 2026; else 0

Opponent mirror joined as opp_*.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data" / "historical"
IN_PATH = DATA / "games.parquet"
OUT_PATH = DATA / "schedule_features.parquet"

# FIBA Women's World Cup 2026: Sept 4-13, Germany. The league pauses
# during this window. Pre-break games end Sept 3; post-break resumes
# Sept 14+ in our local data (no games scheduled within the window).
FIBA_RESUME = pd.Timestamp("2026-09-14")

# Expansion franchises (no prior-season history → diffuse priors)
EXPANSION_2026 = {"POR", "TOR"}        # both first-year in 2026
YEAR_2_2026    = {"GS"}                # second year (debuted 2025)

# First-year head coaches by (season, team) — keep flat list, easy to update
FIRST_YEAR_COACH = {
    (2026, "NY"),   # Chris DeMarco, ex-Warriors assistant
}


def _team_side(df: pd.DataFrame) -> pd.DataFrame:
    """Compute team-side schedule features."""
    df = df.sort_values(["team_id", "game_date", "gamePk"]).reset_index(drop=True)

    # rest_days = days since previous game by same team
    df["prev_date"] = df.groupby("team_id")["game_date"].shift(1)
    df["rest_days"] = (df["game_date"] - df["prev_date"]).dt.days
    df["rest_days"] = df["rest_days"].fillna(99).clip(0, 14).astype(int)
    df["is_b2b"] = (df["rest_days"] <= 1).astype(int)
    df["home_team_b2b"] = (df["is_b2b"] * df["is_home"]).astype(int)

    # days_into_season — days since team's first game of the calendar year
    df["season_first_date"] = df.groupby(["team_id", "season"])["game_date"].transform("min")
    df["days_into_season"] = (df["game_date"] - df["season_first_date"]).dt.days.astype(int)

    # FIBA break flags (2026 only)
    df["is_post_fiba_break"] = ((df["season"] == 2026)
                                            & (df["game_date"] >= FIBA_RESUME)).astype(int)
    df["days_since_fiba"] = np.where(
        df["is_post_fiba_break"] == 1,
        (df["game_date"] - FIBA_RESUME).dt.days,
        0,
    ).astype(int)

    # Expansion / year-2 flags
    df["is_expansion_team"] = (
        (df["season"] == 2026) & df["team_abbr"].isin(EXPANSION_2026)).astype(int)
    df["is_year_2_team"] = (
        (df["season"] == 2026) & df["team_abbr"].isin(YEAR_2_2026)).astype(int)

    # First-year coach flag
    df["is_first_year_coach"] = df.apply(
        lambda r: 1 if (r["season"], r["team_abbr"]) in FIRST_YEAR_COACH else 0,
        axis=1,
    ).astype(int)

    # Placeholder for roster continuity (populated when player-level data
    # is fetched). Default 0.7 for established teams, 0.0 for expansion.
    df["returning_minutes_pct"] = np.where(
        df["is_expansion_team"] == 1, 0.0, 0.7).astype(float)

    return df


def build():
    games = pd.read_parquet(IN_PATH)
    print(f"input: {len(games)} rows", file=sys.stderr)

    games["game_date"] = pd.to_datetime(games["game_date"])
    feats = _team_side(games)

    keep_team = [
        "gamePk", "team_id", "is_home",
        "rest_days", "is_b2b", "home_team_b2b",
        "days_into_season",
        "is_post_fiba_break", "days_since_fiba",
        "is_expansion_team", "is_year_2_team",
        "is_first_year_coach", "returning_minutes_pct",
    ]
    team_side = feats[keep_team].copy()

    # Build the opponent-side mirror, including team_id columns we'll need
    # for the merge key
    opp_keep = [
        "gamePk", "team_id",
        "rest_days", "is_b2b",
        "is_expansion_team", "is_year_2_team",
        "is_first_year_coach", "returning_minutes_pct",
    ]
    opp_view = feats[opp_keep].rename(columns={
        "team_id": "opp_id",
        **{c: f"opp_{c}" for c in opp_keep if c not in ("gamePk", "team_id")}
    })

    # opp_id is on the base games table — fetch it for merging
    base_keys = games[["gamePk", "team_id", "opp_id"]].drop_duplicates(["gamePk", "team_id"])
    out = team_side.merge(base_keys, on=["gamePk", "team_id"], how="left")
    out = out.merge(opp_view, on=["gamePk", "opp_id"], how="left")
    out = out.drop(columns=["opp_id"])

    # Derived diff features
    out["rest_diff"] = (out["rest_days"] - out["opp_rest_days"]).fillna(0).astype(int)

    out.to_parquet(OUT_PATH, index=False)
    print(f"wrote {OUT_PATH}: {len(out)} rows × {len(out.columns)} cols",
              file=sys.stderr)

    # Sanity prints
    print(f"\nsanity:", file=sys.stderr)
    print(f"  rest_days mean: {out.rest_days.mean():.2f}  "
              f"is_b2b rate: {out.is_b2b.mean()*100:.1f}%", file=sys.stderr)
    e_2026 = out[out.gamePk.isin(games[games.season==2026].gamePk.unique())]
    print(f"  2026 rows: {len(e_2026)}", file=sys.stderr)
    if len(e_2026):
        print(f"    is_expansion_team rate: {e_2026.is_expansion_team.mean()*100:.1f}%",
                  file=sys.stderr)
        print(f"    is_year_2_team rate: {e_2026.is_year_2_team.mean()*100:.1f}%",
                  file=sys.stderr)
    return out


def add_schedule_features(df: pd.DataFrame) -> pd.DataFrame:
    if not OUT_PATH.exists():
        return df
    sf = pd.read_parquet(OUT_PATH)
    return df.merge(sf, on=["gamePk", "team_id", "is_home"], how="left")


if __name__ == "__main__":
    build()
