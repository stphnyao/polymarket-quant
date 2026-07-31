#!/usr/bin/env python3
"""Build the leak-free per-game feature parquet for the MLB Benter model.

Output: mlb/data/historical/features.parquet  (one row per (game, side) for
home-only training and dual-side eval).

Sample 1 baseline feature set (Phase B per MODEL_FRAMEWORK_PLAN):
  Schedule:          is_home, rest_days, opp_rest_days, is_doubleheader_g2,
                     rest_diff, home_team_b2b
  EWMA team form:    rolling_rs, rolling_ra, rolling_run_diff, rolling_ops
                     (half-life = 15 games), + opp_ versions
  Prev-season:       prev_pythag_winpct, prev_run_diff_pg + opp_ + diffs
  Counters:          n_prior, opp_n_prior

Starter / bullpen / park / weather features are added in Phase C / D — keep
this file's output stable across phases by only ADDING columns there.

Leak-free invariants (mirror NBA):
  - Rolling stats use rows STRICTLY before the current game (`prior =
    grp.iloc[:i]`).
  - Prev-season anchors look up the prior season only.
  - Final scores come from the same boxscore the boxscore aggregates do —
    one `gamePk` is one observation.

Run:
    python3 mlb/scripts/build_features.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data" / "historical"
OUT_PATH = DATA / "features.parquet"

EWMA_HL = 15  # half-life in games (NBA used 8 over 82-game season; 15 here
              # gives same fraction of season)


MLB_TEAM_IDS = {
    108, 109, 110, 111, 112, 113, 114, 115, 116, 117, 118, 119, 120, 121,
    133, 134, 135, 136, 137, 138, 139, 140, 141, 142, 143, 144, 145, 146,
    147, 158,
}


def _season_year(d: pd.Timestamp) -> int:
    """MLB season = calendar year. (Unlike NBA which spans Oct-Jun.)"""
    return d.year


def load_schedule_meta() -> pd.DataFrame:
    """Pull per-game date, gameType, doubleHeader, gamePk from schedules.json.

    We need the date here because boxscore.json doesn't carry it; cache_boxscores
    only kept the boxscore fields. The join key is gamePk.
    """
    sched = json.loads((DATA / "schedules.json").read_text())
    rows = []
    for d, games in sched.items():
        for g in games or []:
            if g.get("gameType") != "R":
                continue
            status = (g.get("status") or {}).get("detailedState", "")
            if status not in ("Final", "Completed Early", "Game Over"):
                continue
            home_id = ((g.get("teams") or {}).get("home") or {}).get("team", {}).get("id")
            away_id = ((g.get("teams") or {}).get("away") or {}).get("team", {}).get("id")
            if home_id not in MLB_TEAM_IDS or away_id not in MLB_TEAM_IDS:
                continue
            iso_date = g.get("officialDate") or d
            rows.append({
                "gamePk": g.get("gamePk"),
                "game_date": iso_date,
                "is_dh_game2": int((g.get("gameNumber") or 1) >= 2),
                "venue_id": (g.get("venue") or {}).get("id"),
            })
    df = pd.DataFrame(rows).dropna(subset=["gamePk"])
    df["gamePk"] = df["gamePk"].astype(int)
    df["game_date"] = pd.to_datetime(df["game_date"]).dt.tz_localize(None)
    # Postponed games appear on BOTH original and rescheduled dates with the
    # same gamePk; status filter above keeps only the final-status copy, but
    # belt-and-suspenders dedup by latest date in case both copies are Final.
    df = df.sort_values("game_date").drop_duplicates(
        subset=["gamePk"], keep="last").reset_index(drop=True)
    df["season"] = df["game_date"].dt.year
    return df


def build_team_game_log(box: pd.DataFrame, sched: pd.DataFrame) -> pd.DataFrame:
    """Stack home + away rows so every game contributes one row per side
    to a single time-sorted per-team log. Rolling features are computed
    over this log strictly using past rows."""
    df = box.merge(sched, on="gamePk", how="inner")
    home = df[["gamePk", "game_date", "season", "is_dh_game2",
               "home_team_id", "away_team_id", "home_abbr", "away_abbr",
               "home_runs", "away_runs",
               "home_bat_ops", "away_bat_ops"]].copy()
    home.columns = ["gamePk", "game_date", "season", "is_dh_game2",
                    "team_id", "opp_id", "team_abbr", "opp_abbr",
                    "rs", "ra", "ops_for", "ops_against"]
    home["is_home"] = 1

    away = df[["gamePk", "game_date", "season", "is_dh_game2",
               "away_team_id", "home_team_id", "away_abbr", "home_abbr",
               "away_runs", "home_runs",
               "away_bat_ops", "home_bat_ops"]].copy()
    away.columns = ["gamePk", "game_date", "season", "is_dh_game2",
                    "team_id", "opp_id", "team_abbr", "opp_abbr",
                    "rs", "ra", "ops_for", "ops_against"]
    away["is_home"] = 0

    g = pd.concat([home, away], ignore_index=True)
    g = g.sort_values(["team_id", "game_date", "gamePk"]).reset_index(drop=True)
    g["run_diff"] = g["rs"] - g["ra"]
    g["won"] = (g["rs"] > g["ra"]).astype(int)
    return g


def add_rolling_features(g: pd.DataFrame) -> pd.DataFrame:
    """Per-team EWMA rolling stats over PRIOR games (leak-free)."""
    g = g.copy()
    g["n_prior"] = g.groupby("team_id").cumcount()

    def _ewma_prior(s: pd.Series) -> pd.Series:
        # shift(1) so the value at game i depends only on games < i
        return s.shift(1).ewm(halflife=EWMA_HL, min_periods=1).mean()

    for col, dst in [("rs", "rolling_rs"),
                     ("ra", "rolling_ra"),
                     ("run_diff", "rolling_run_diff"),
                     ("ops_for", "rolling_ops")]:
        g[dst] = (g.groupby("team_id")[col]
                   .transform(_ewma_prior))

    # rest days (days since prior game for this team)
    g["prev_dt"] = g.groupby("team_id")["game_date"].shift(1)
    g["rest_days"] = (g["game_date"] - g["prev_dt"]).dt.days
    g["rest_days"] = g["rest_days"].fillna(99).astype(int).clip(0, 30)
    g.drop(columns=["prev_dt"], inplace=True)
    return g


def add_prev_season_anchors(g: pd.DataFrame) -> pd.DataFrame:
    """Per-team prior-season Pythagorean win% + run-diff per game."""
    season_agg = (g.groupby(["team_id", "season"])
                    .agg(rs_total=("rs", "sum"),
                         ra_total=("ra", "sum"),
                         games=("gamePk", "count"))
                    .reset_index())
    pyth = season_agg["rs_total"] ** 2
    season_agg["prev_pythag_winpct"] = (
        pyth / (pyth + season_agg["ra_total"] ** 2))
    season_agg["prev_run_diff_pg"] = (
        (season_agg["rs_total"] - season_agg["ra_total"]) / season_agg["games"])
    # Shift season → "prev"
    season_agg["lookup_season"] = season_agg["season"] + 1
    anchors = season_agg[["team_id", "lookup_season",
                          "prev_pythag_winpct", "prev_run_diff_pg"]]
    return g.merge(anchors,
                   left_on=["team_id", "season"],
                   right_on=["team_id", "lookup_season"],
                   how="left").drop(columns=["lookup_season"])


def join_opponent(g: pd.DataFrame) -> pd.DataFrame:
    """Self-join on (gamePk, opp_id) to bring opponent side's prior-game
    rolling features into each row, prefixed with `opp_`."""
    self_cols = ["gamePk", "team_id", "is_home",
                 "rolling_rs", "rolling_ra", "rolling_run_diff",
                 "rolling_ops", "rest_days", "n_prior",
                 "prev_pythag_winpct", "prev_run_diff_pg"]
    opp = g[self_cols].rename(columns={
        "team_id": "opp_lookup_id",
        "rolling_rs": "opp_rolling_rs",
        "rolling_ra": "opp_rolling_ra",
        "rolling_run_diff": "opp_rolling_run_diff",
        "rolling_ops": "opp_rolling_ops",
        "rest_days": "opp_rest_days",
        "n_prior": "opp_n_prior",
        "prev_pythag_winpct": "opp_prev_pythag_winpct",
        "prev_run_diff_pg": "opp_prev_run_diff_pg",
    })
    opp.drop(columns=["is_home"], inplace=True)
    out = g.merge(opp, left_on=["gamePk", "opp_id"],
                  right_on=["gamePk", "opp_lookup_id"], how="left")
    out.drop(columns=["opp_lookup_id"], inplace=True)
    return out


def add_diffs_and_flags(g: pd.DataFrame) -> pd.DataFrame:
    g = g.copy()
    g["rest_diff"] = g["rest_days"] - g["opp_rest_days"]
    g["home_team_b2b"] = ((g["is_home"] == 1) & (g["rest_days"] == 0)).astype(int)
    g["prev_pythag_diff"] = g["prev_pythag_winpct"] - g["opp_prev_pythag_winpct"]
    g["prev_run_diff_pg_diff"] = g["prev_run_diff_pg"] - g["opp_prev_run_diff_pg"]
    return g


def main() -> int:
    print("loading box_cache.parquet ...", file=sys.stderr)
    box = pd.read_parquet(DATA / "box_cache.parquet")

    print("loading schedules.json ...", file=sys.stderr)
    sched = load_schedule_meta()
    print(f"  {len(sched)} regular-season MLB games", file=sys.stderr)

    g = build_team_game_log(box, sched)
    print(f"  team-game log: {len(g)} rows ({len(g) // 2} games × 2 sides)",
          file=sys.stderr)

    g = add_rolling_features(g)
    g = add_prev_season_anchors(g)
    g = join_opponent(g)
    g = add_diffs_and_flags(g)

    # Drop counter rows: by pipeline construction every game has 2 rows
    # (home + away). We keep both — eval scripts can filter to is_home == 1
    # for Benter single-side training, mirroring NBA.

    g["game_date_str"] = g["game_date"].dt.strftime("%Y-%m-%d")
    g.to_parquet(OUT_PATH)
    print(f"\nwrote {OUT_PATH}  ({g.shape[0]} rows × {g.shape[1]} cols)",
          file=sys.stderr)

    # Sanity print
    home = g[g["is_home"] == 1].copy()
    by_season = home.groupby("season").size()
    print("\nhome-only rows by season:", file=sys.stderr)
    for yr, n in by_season.items():
        print(f"  {yr}: {n}", file=sys.stderr)
    print(f"  TOTAL: {len(home)} home rows", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
