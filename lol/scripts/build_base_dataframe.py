#!/usr/bin/env python3
"""Collapse the 12-row-per-game OE schema to one row per series.

Inputs:
    data/historical/oe_games.parquet  (from fetch_historical.py)

Outputs:
    data/historical/oe_games_clean.parquet  (per-game, one row, filtered)
    data/historical/series.parquet           (per-series, canonical-ordered)

Pipeline:
  1. Filter to v0 league inclusion list.
  2. Filter datacompleteness != 'ignore' (keep complete + partial).
  3. Drop forfeits (gamelength < 600 seconds AND no telemetry available).
  4. For each gameid: synthesize one game-level row from the two
     position='team' rows (side, teamid, result, etc.) and aggregate
     the 10 player rows into a starter list.
  5. Group games into series by (date_day, league, sorted-teams).
  6. Canonical-order each series by sorted(team_a_id, team_b_id) and
     emit one row with `won_by_team_a` label.

Run:
    python3 lol/scripts/build_base_dataframe.py
"""

from __future__ import annotations

import argparse
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data" / "historical"
LOG_PATH = DATA / "build_base.log"

# v0 league inclusion. Top regional leagues + international.
# Tier-2 (LCKC, LJL, CBLOL, LFL, etc.) excluded for v0 per framework §4.3.
INCLUDED_LEAGUES = {
    # Regional top-tier
    "LCK", "LPL", "LEC", "LCS",
    # Post-2025 merged / renamed regionals
    "LTA N", "LTA S", "LTA", "LCP",
    # Pre-merger PCS — predecessor of LCP, includes pre-2025 top
    # Asia-Pacific teams (PSG Talon, CTBC Flying Oyster).
    "PCS",
    # International tournaments
    "MSI", "WLDs", "Worlds", "WCS", "First Stand", "FS",
    # Esports World Cup + qualifiers (2024-onward; rotating top-tier teams).
    "EWC",
}


def log(msg: str) -> None:
    line = f"{datetime.now(timezone.utc).isoformat(timespec='seconds')} {msg}"
    print(line, flush=True)
    with LOG_PATH.open("a") as f:
        f.write(line + "\n")


def filter_pool(df: pd.DataFrame) -> pd.DataFrame:
    """Apply league + completeness filters."""
    n0 = len(df)
    df = df[df["league"].isin(INCLUDED_LEAGUES)].copy()
    log(f"  league filter: {n0:,} -> {len(df):,} rows")
    n1 = len(df)
    df = df[df["datacompleteness"].isin(["complete", "partial"])].copy()
    log(f"  completeness filter: {n1:,} -> {len(df):,} rows")
    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    df = df.dropna(subset=["date", "gameid", "teamid"])
    log(f"  date+ID dropna: -> {len(df):,} rows")
    return df


def collapse_to_game(df: pd.DataFrame) -> pd.DataFrame:
    """One row per gameid. Two team-summary rows become one row."""
    teams = df[df["position"] == "team"].copy()
    players = df[df["position"] != "team"].copy()

    # Each game has 2 team-summary rows (blue + red). Pivot.
    grouped = teams.groupby("gameid", sort=False)
    games: list[dict] = []
    for gid, g in grouped:
        if len(g) != 2:
            # Malformed (BYE / forfeit / data error); skip.
            continue
        # Sort so blue is first.
        g_sorted = g.sort_values("side", key=lambda s: s.map({"Blue": 0, "Red": 1}))
        blue = g_sorted.iloc[0]
        red = g_sorted.iloc[1]
        if blue["side"] != "Blue" or red["side"] != "Red":
            continue
        # Game-1 first-pick: column firstPick is 0/1 per side.
        try:
            first_pick_side = "Blue" if int(blue["firstPick"]) == 1 else "Red"
        except (ValueError, TypeError):
            first_pick_side = None
        # Starters per side: 5 player rows with same gameid + side.
        gp = players[players["gameid"] == gid]
        gp_blue = gp[gp["side"] == "Blue"]
        gp_red = gp[gp["side"] == "Red"]
        if len(gp_blue) != 5 or len(gp_red) != 5:
            # Probably partial-data game with missing players. Skip
            # cleanly — we need 5 to compute roster-weighted Elo.
            continue
        blue_ids = gp_blue["playerid"].fillna("").astype(str).tolist()
        red_ids = gp_red["playerid"].fillna("").astype(str).tolist()
        if any(p == "" or p == "nan" for p in blue_ids + red_ids):
            continue
        starters_blue = sorted(blue_ids)
        starters_red = sorted(red_ids)

        games.append({
            "gameid": gid,
            "date": blue["date"],
            "league": blue["league"],
            "year": blue["year"],
            "split": blue["split"],
            "playoffs": int(blue["playoffs"]) if pd.notna(blue["playoffs"]) else 0,
            "game_num": int(blue["game"]) if pd.notna(blue["game"]) else None,
            "patch": str(blue["patch"]) if pd.notna(blue["patch"]) else "",
            "gamelength": float(blue["gamelength"]) if pd.notna(blue["gamelength"]) else None,
            "datacompleteness": blue["datacompleteness"],

            "blue_teamid": str(blue["teamid"]),
            "blue_teamname": blue["teamname"],
            "blue_result": int(blue["result"]) if pd.notna(blue["result"]) else None,
            "blue_starters": starters_blue,

            "red_teamid": str(red["teamid"]),
            "red_teamname": red["teamname"],
            "red_result": int(red["result"]) if pd.notna(red["result"]) else None,
            "red_starters": starters_red,

            "first_pick_side": first_pick_side,
        })

    out = pd.DataFrame(games)
    log(f"  collapsed to {len(out):,} game-level rows")
    return out


def group_into_series(games: pd.DataFrame) -> pd.DataFrame:
    """Group games into series by (date_day, league, sorted-teams).

    OE has no explicit series_id; this is the standard convention.
    BO1 events produce 1-game series; BO3 produce 1-3 games; BO5 1-5.
    """
    g = games.copy()
    g["date_day"] = g["date"].dt.normalize()
    g["team_lo"] = g[["blue_teamid", "red_teamid"]].min(axis=1)
    g["team_hi"] = g[["blue_teamid", "red_teamid"]].max(axis=1)
    g["series_key"] = (
        g["date_day"].dt.strftime("%Y-%m-%d")
        + "|" + g["league"].astype(str)
        + "|" + g["team_lo"]
        + "|" + g["team_hi"]
    )
    series_rows: list[dict] = []
    for skey, sg in g.groupby("series_key", sort=False):
        sg = sg.sort_values(["date", "game_num"]).reset_index(drop=True)
        first = sg.iloc[0]
        team_a_id = first["team_lo"]
        team_b_id = first["team_hi"]
        # Wins per side via canonical team mapping.
        wins_a = 0
        wins_b = 0
        starters_a_count: Counter = Counter()
        starters_b_count: Counter = Counter()
        for _, row in sg.iterrows():
            if row["blue_teamid"] == team_a_id:
                if row["blue_result"] == 1:
                    wins_a += 1
                else:
                    wins_b += 1
                starters_a_count.update(row["blue_starters"])
                starters_b_count.update(row["red_starters"])
            else:
                if row["red_result"] == 1:
                    wins_a += 1
                else:
                    wins_b += 1
                starters_a_count.update(row["red_starters"])
                starters_b_count.update(row["blue_starters"])
        # Most-frequent 5 starters per team across the series.
        starters_a = [pid for pid, _ in starters_a_count.most_common(5)]
        starters_b = [pid for pid, _ in starters_b_count.most_common(5)]
        # Drop series with <5 distinct starters per side (data error).
        if len(starters_a) < 5 or len(starters_b) < 5:
            continue
        # Modal patch in series.
        patches = [p for p in sg["patch"].tolist() if p]
        patch = Counter(patches).most_common(1)[0][0] if patches else ""
        # Names for human-readable logs.
        name_a = (sg[sg["blue_teamid"] == team_a_id]["blue_teamname"].iloc[0]
                  if (sg["blue_teamid"] == team_a_id).any()
                  else sg[sg["red_teamid"] == team_a_id]["red_teamname"].iloc[0])
        name_b = (sg[sg["blue_teamid"] == team_b_id]["blue_teamname"].iloc[0]
                  if (sg["blue_teamid"] == team_b_id).any()
                  else sg[sg["red_teamid"] == team_b_id]["red_teamname"].iloc[0])
        # Game-1 blue-side team (in canonical id terms).
        g1 = sg.iloc[0]
        side_blue_g1_a = (g1["blue_teamid"] == team_a_id)
        series_rows.append({
            "series_id": skey,
            "date": first["date"],
            "date_day": first["date_day"],
            "league": first["league"],
            "year": int(first["year"]) if pd.notna(first["year"]) else None,
            "split": first["split"],
            "playoffs": int(first["playoffs"]),
            "patch": patch,
            "bo_games": int(len(sg)),
            "team_a_id": team_a_id,
            "team_a_name": name_a,
            "team_b_id": team_b_id,
            "team_b_name": name_b,
            "games_won_a": wins_a,
            "games_won_b": wins_b,
            "won_by_team_a": int(wins_a > wins_b),
            "starters_a": starters_a,
            "starters_b": starters_b,
            "side_blue_g1_a": int(side_blue_g1_a),
            "first_pick_side_g1": g1["first_pick_side"],
            "is_fearless_era": int(first["date_day"] >= pd.Timestamp("2025-01-01", tz=first["date_day"].tz)
                                    if first["date_day"].tz is not None
                                    else first["date_day"] >= pd.Timestamp("2025-01-01")),
        })

    out = pd.DataFrame(series_rows)
    if not out.empty:
        out = out.sort_values("date").reset_index(drop=True)
    log(f"  grouped into {len(out):,} series rows")
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--input", default=str(DATA / "oe_games.parquet"))
    args = ap.parse_args()

    log(f"=== build_base_dataframe START ===")
    df = pd.read_parquet(args.input)
    log(f"loaded {len(df):,} rows from {args.input}")

    df = filter_pool(df)

    log("collapsing to game-level...")
    games = collapse_to_game(df)
    games_out = DATA / "oe_games_clean.parquet"
    games.to_parquet(games_out, index=False)
    log(f"wrote {games_out.name}")

    log("grouping into series...")
    series = group_into_series(games)
    series_out = DATA / "series.parquet"
    series.to_parquet(series_out, index=False)
    log(f"wrote {series_out.name}")

    log(f"summary: leagues={sorted(games['league'].unique())} "
        f"date_range={games['date'].min()} -> {games['date'].max()}")
    log("=== build_base_dataframe DONE ===")
    return 0


if __name__ == "__main__":
    sys.exit(main())
