#!/usr/bin/env python3
"""Compute prev-season anchors per (gamePk, team_id, is_home).

For each game in season Y, attach the team's season-Y-minus-1 aggregate
stats. Provides a stable "carryover strength" feature complementary to
the EWMA in-season rolling features.

Input:  data/historical/games.parquet
Output: data/historical/prev_season.parquet

Features (team-side, with `prev_year_` prefix):
  prev_year_net_rating       per-100 net rating from prev season
  prev_year_off_rtg
  prev_year_def_rtg
  prev_year_pace             per-game possessions
  prev_year_winpct           regular-season win pct
  prev_year_pythag_winpct    Pythagorean expectation = pts^14 / (pts^14 + opp_pts^14)
  prev_year_n_games          for downweighting (expansion → 0, COVID-2020 → 22)
  has_prev_year_data         1 if prev_year_n_games >= 10 (rookie/expansion flag)

Opp-side mirror joined as `opp_prev_year_*`. Plus matchup diffs:
  prev_year_net_rating_diff = team - opp
  prev_year_winpct_diff
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data" / "historical"
IN_PATH = DATA / "games.parquet"
OUT_PATH = DATA / "prev_season.parquet"

# League-mean fill values for expansion / first-season teams. These come
# from the 2018-2024 corpus mean and are stable across years.
LEAGUE_NET   = 0.0
LEAGUE_OFF   = 102.0
LEAGUE_DEF   = 102.0
LEAGUE_PACE  = 80.0      # WNBA average possessions/game
LEAGUE_WINPCT = 0.500


def _season_aggregates(games: pd.DataFrame) -> pd.DataFrame:
    """For each (season, team_id), compute aggregate stats from games
    actually played (regular-season-only). Returns a long-form table."""
    g = games.copy()
    g["game_date"] = pd.to_datetime(g["game_date"])

    # Per-team-season aggregates
    agg = g.groupby(["season", "team_id", "team_abbr"]).agg(
        games=("won", "count"),
        wins=("won", "sum"),
        pts=("team_score", "sum"),
        pts_against=("opp_score", "sum"),
        poss=("possessions", "sum"),
    ).reset_index()
    agg["winpct"] = agg["wins"] / agg["games"]
    # Pythag14 — Daryl Morey form. Use 14 as the WNBA exponent (Bball Ref
    # value; varies 13.91–14.05 across NBA/WNBA studies).
    EXP = 14.0
    agg["pythag_winpct"] = agg["pts"]**EXP / (agg["pts"]**EXP + agg["pts_against"]**EXP)
    # Pace = poss per game (when possessions available)
    agg["pace"] = np.where(agg["games"] > 0, agg["poss"] / agg["games"], np.nan)
    # Net rating = (pts - opp_pts) / poss * 100
    agg["net_rating"] = np.where(
        agg["poss"] > 0,
        (agg["pts"] - agg["pts_against"]) / agg["poss"] * 100,
        np.nan,
    )
    agg["off_rtg"] = np.where(agg["poss"] > 0,
                                          agg["pts"] / agg["poss"] * 100, np.nan)
    agg["def_rtg"] = np.where(agg["poss"] > 0,
                                          agg["pts_against"] / agg["poss"] * 100, np.nan)
    return agg


def build():
    games = pd.read_parquet(IN_PATH)
    games["game_date"] = pd.to_datetime(games["game_date"])
    print(f"input: {len(games)} rows", file=sys.stderr)

    # Compute per-season aggregates from ALL games (both home rows; we
    # have one row per team-perspective so each game is in twice — agg
    # naturally counts each team's games correctly because we groupby
    # team_id and team_score/opp_score are already team-aligned).
    agg = _season_aggregates(games)
    print(f"per-season aggregates: {len(agg)} (season, team) rows", file=sys.stderr)

    # For each game row, look up team's prev-season aggregate.
    games["prev_season"] = games["season"] - 1
    prev = agg.rename(columns={"season": "prev_season"})
    keep = ["prev_season", "team_id",
                "net_rating", "off_rtg", "def_rtg", "pace",
                "winpct", "pythag_winpct", "games"]
    prev = prev[keep].rename(columns={
        "net_rating": "prev_year_net_rating",
        "off_rtg": "prev_year_off_rtg",
        "def_rtg": "prev_year_def_rtg",
        "pace": "prev_year_pace",
        "winpct": "prev_year_winpct",
        "pythag_winpct": "prev_year_pythag_winpct",
        "games": "prev_year_n_games",
    })

    df = games.merge(prev, on=["prev_season", "team_id"], how="left")
    df["prev_year_n_games"] = df["prev_year_n_games"].fillna(0).astype(int)
    df["has_prev_year_data"] = (df["prev_year_n_games"] >= 10).astype(int)

    # Fill missing prev-year (expansion teams) with league means
    for col, fill in [
        ("prev_year_net_rating", LEAGUE_NET),
        ("prev_year_off_rtg", LEAGUE_OFF),
        ("prev_year_def_rtg", LEAGUE_DEF),
        ("prev_year_pace", LEAGUE_PACE),
        ("prev_year_winpct", LEAGUE_WINPCT),
        ("prev_year_pythag_winpct", LEAGUE_WINPCT),
    ]:
        df[col] = df[col].fillna(fill)

    # Opponent mirror
    team_view = df[["gamePk", "team_id"] + [c for c in df.columns
                          if c.startswith("prev_year_")
                          or c == "has_prev_year_data"]]
    opp_view = team_view.rename(columns={
        "team_id": "opp_id",
        **{c: f"opp_{c}" for c in team_view.columns
              if c not in ("gamePk", "team_id")}
    })

    out_base = df[["gamePk", "team_id", "opp_id", "is_home"]
                          + [c for c in df.columns
                                if c.startswith("prev_year_")
                                or c == "has_prev_year_data"]]
    out = out_base.merge(opp_view, on=["gamePk", "opp_id"], how="left")

    # Diffs
    out["prev_year_net_rating_diff"] = (
        out["prev_year_net_rating"] - out["opp_prev_year_net_rating"])
    out["prev_year_winpct_diff"] = (
        out["prev_year_winpct"] - out["opp_prev_year_winpct"])
    out["prev_year_pythag_winpct_diff"] = (
        out["prev_year_pythag_winpct"] - out["opp_prev_year_pythag_winpct"])

    out = out.drop(columns=["opp_id"])
    out.to_parquet(OUT_PATH, index=False)
    print(f"wrote {OUT_PATH}: {len(out)} rows × {len(out.columns)} cols",
              file=sys.stderr)

    # Sanity: 2026 rows for expansion teams
    games26 = games[games.season == 2026]
    if len(games26):
        rookie_2026 = out.merge(
            games26[["gamePk", "team_id", "team_abbr"]],
            on=["gamePk", "team_id"], how="inner"
        )
        for abbr in ("POR", "TOR", "GS", "NY", "IND"):
            sub = rookie_2026[rookie_2026.team_abbr == abbr]
            if len(sub):
                r = sub.iloc[0]
                print(f"  2026 {abbr}: prev_year_net={r.prev_year_net_rating:+.2f}  "
                          f"prev_year_winpct={r.prev_year_winpct:.3f}  "
                          f"has_prev={r.has_prev_year_data}  "
                          f"prev_n_games={r.prev_year_n_games}",
                          file=sys.stderr)
    return out


def add_prev_season(df: pd.DataFrame) -> pd.DataFrame:
    if not OUT_PATH.exists():
        return df
    ps = pd.read_parquet(OUT_PATH)
    return df.merge(ps, on=["gamePk", "team_id", "is_home"], how="left")


if __name__ == "__main__":
    build()
