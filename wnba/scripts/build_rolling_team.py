#!/usr/bin/env python3
"""Build EWMA rolling team form features.

Input:  data/historical/games.parquet (from build_base_dataframe.py)
Output: data/historical/team_rolling.parquet
        Keyed by (gamePk, team_id, is_home). Adds the team's rolling
        averages from PRIOR games (strictly leak-free), plus the
        opponent's rolling averages aligned to the same row.

Features added (team-side, with `rolling_` prefix):
  rolling_net_rating_ewma   exponentially-weighted mean net rating (HL=5)
  rolling_off_rtg_ewma      ditto off rating
  rolling_def_rtg_ewma      ditto def rating
  rolling_pace_ewma         possessions per game
  rolling_efg_ewma
  rolling_tov_rate_ewma
  rolling_oreb_pct_ewma
  rolling_margin_l5_mean    mean point margin over last 5 games (level)
  rolling_margin_l5_vel     m_l5 - m_l10 (velocity / improvement)
  rolling_winpct_l10

For each, an `opp_` mirror joined from the opponent side.

Half-life = 5 games (WNBA-specific: higher per-game variance, fewer
games per season → faster decay than NBA's 10-game half-life).
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data" / "historical"
IN_PATH = DATA / "games.parquet"
OUT_PATH = DATA / "team_rolling.parquet"

EWMA_HL = 5      # half-life in games
MARGIN_L5 = 5
MARGIN_L10 = 10


def _team_rolling(g: pd.DataFrame) -> pd.DataFrame:
    """Compute team-side rolling features. Each row's features use ONLY
    games BEFORE that game (shift(1) before rolling)."""
    g = g.sort_values(["team_id", "game_date", "gamePk"]).reset_index(drop=True)

    # Margin (signed) — useful for "form" signal beyond binary win/loss
    g["margin"] = g["team_score"] - g["opp_score"]

    # EWMA — group by team, shift to make sure we only use prior games
    by_team = g.groupby("team_id", group_keys=False)
    alpha = 1 - 0.5 ** (1 / EWMA_HL)  # half-life → smoothing factor

    def _ewma_prior(s: pd.Series) -> pd.Series:
        # shift(1) so each row's EWMA excludes the current game (no leak)
        return s.shift(1).ewm(alpha=alpha, adjust=False, min_periods=1).mean()

    for src, dst in [
        ("net_rtg",  "rolling_net_rating_ewma"),
        ("off_rtg",  "rolling_off_rtg_ewma"),
        ("def_rtg",  "rolling_def_rtg_ewma"),
        ("possessions", "rolling_pace_ewma"),
        ("efg_pct",  "rolling_efg_ewma"),
        ("tov_rate", "rolling_tov_rate_ewma"),
        ("oreb_pct", "rolling_oreb_pct_ewma"),
    ]:
        g[dst] = by_team[src].transform(_ewma_prior)

    # Margin level + velocity
    def _mean_prior(s, w):
        return s.shift(1).rolling(window=w, min_periods=1).mean()

    g["rolling_margin_l5_mean"] = by_team["margin"].transform(
        lambda s: _mean_prior(s, MARGIN_L5))
    g["rolling_margin_l10_mean"] = by_team["margin"].transform(
        lambda s: _mean_prior(s, MARGIN_L10))
    g["rolling_margin_l5_vel"] = (
        g["rolling_margin_l5_mean"] - g["rolling_margin_l10_mean"])

    # Win pct over last 10
    g["rolling_winpct_l10"] = by_team["won"].transform(
        lambda s: _mean_prior(s, MARGIN_L10))

    # Prior-game count — for downweighting noisy early-season teams
    g["n_prior"] = by_team["gamePk"].transform(
        lambda s: s.shift(1).expanding(min_periods=0).count())

    return g


def build():
    df = pd.read_parquet(IN_PATH)
    print(f"input: {len(df)} rows from {IN_PATH.name}", file=sys.stderr)

    df = _team_rolling(df)

    # Build the opponent-side mirror by self-joining on (gamePk, opp_id) ↔
    # (gamePk, team_id). For each row's opp, look up that opp's rolling
    # features (same gamePk so same time).
    keep_cols = [
        "gamePk", "team_id",
        "rolling_net_rating_ewma", "rolling_off_rtg_ewma",
        "rolling_def_rtg_ewma", "rolling_pace_ewma",
        "rolling_efg_ewma", "rolling_tov_rate_ewma", "rolling_oreb_pct_ewma",
        "rolling_margin_l5_mean", "rolling_margin_l10_mean",
        "rolling_margin_l5_vel", "rolling_winpct_l10",
        "n_prior",
    ]
    opp_view = df[keep_cols].rename(columns={
        "team_id": "opp_id",
        **{c: f"opp_{c}" for c in keep_cols if c not in ("gamePk", "team_id")}
    })
    df = df.merge(opp_view, on=["gamePk", "opp_id"], how="left")

    out_cols = ["gamePk", "team_id", "is_home"] + [
        c for c in df.columns if c.startswith("rolling_")
                                                or c.startswith("opp_rolling_")
                                                or c in ("n_prior", "opp_n_prior")]
    out = df[out_cols].copy()
    out.to_parquet(OUT_PATH, index=False)
    print(f"wrote {OUT_PATH}: {len(out)} rows × {len(out.columns)} cols",
              file=sys.stderr)
    print(f"  feature NaN rates (first game per team is NaN by design):",
              file=sys.stderr)
    for c in ("rolling_net_rating_ewma", "rolling_efg_ewma",
                "rolling_winpct_l10", "n_prior"):
        nan_rate = out[c].isna().mean()
        print(f"    {c}: {nan_rate*100:.1f}% NaN", file=sys.stderr)
    return out


def add_rolling_features(df: pd.DataFrame) -> pd.DataFrame:
    """Merge rolling team features onto a base dataframe."""
    if not OUT_PATH.exists():
        print(f"  WARN: {OUT_PATH.name} missing — run build_rolling_team.py first",
                  file=sys.stderr)
        return df
    rr = pd.read_parquet(OUT_PATH)
    return df.merge(rr, on=["gamePk", "team_id", "is_home"], how="left")


if __name__ == "__main__":
    build()
