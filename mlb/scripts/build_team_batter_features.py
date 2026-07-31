#!/usr/bin/env python3
"""Build team-aggregate prev-year batter xwOBA features (T1.3).

For each (team_id, season), aggregate qualifying batters' prior-year
xwOBA + PA from statcast:
  team_batter_features.parquet
    team_id, season, prev_year_xwoba_pa_weighted,
    prev_year_xwoba_n_qualifying, has_prev_year_batter_data

At inference, predict_today looks up by (team_id, today_season). The
parquet stores values for season N derived from team's season N-1
roster + statcast — strictly leak-free.

Sources:
  - team_rosters.json       team_id_season -> [player_id, ...]
  - statcast/batter_YYYY.parquet  per-batter xwOBA (est_woba) + PA

Run:
    python3 mlb/scripts/build_team_batter_features.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data" / "historical"
STATCAST = DATA / "statcast"
ROSTERS_PATH = DATA / "team_rosters.json"
OUT_PATH = DATA / "team_batter_features.parquet"

# Qualifying batter threshold (statcast files already filter ~250 PA min,
# but we apply a slightly tighter floor for aggregation stability)
MIN_PA = 100


def main() -> int:
    if not ROSTERS_PATH.exists():
        print("ERROR: team_rosters.json missing — run fetch_team_rosters.py first",
              file=sys.stderr)
        return 1
    rosters = json.loads(ROSTERS_PATH.read_text())
    print(f"loaded {len(rosters)} (team, season) rosters", file=sys.stderr)

    # Build a long table: (team_id, season, player_id)
    member_rows = []
    for key, ids in rosters.items():
        team_id_str, season_str = key.split("_")
        team_id = int(team_id_str); season = int(season_str)
        for pid in ids:
            member_rows.append((team_id, season, int(pid)))
    members = pd.DataFrame(member_rows, columns=["team_id", "season", "player_id"])
    print(f"  total team-player memberships: {len(members)}",
          file=sys.stderr)

    # Load all statcast batter parquets, tag with year, concat
    batter_frames = []
    for path in sorted(STATCAST.glob("batter_*.parquet")):
        df = pd.read_parquet(path)
        if "year" not in df.columns:
            year = int(path.stem.split("_")[1])
            df["year"] = year
        if "season" not in df.columns:
            df["season"] = df["year"]
        df = df[["player_id", "season", "pa", "est_woba"]].copy()
        df = df[df["pa"] >= MIN_PA]
        df["player_id"] = df["player_id"].astype(int)
        batter_frames.append(df)
    batters = pd.concat(batter_frames, ignore_index=True)
    print(f"  qualifying batter-seasons (PA≥{MIN_PA}): {len(batters)}",
          file=sys.stderr)

    # Join: (team, season, player) ⨯ (player, season) → batter on team in that season
    joined = members.merge(batters, on=["player_id", "season"], how="inner")
    print(f"  matched batters to teams: {len(joined)}", file=sys.stderr)

    # PA-weighted aggregate per (team, season). Compute weighted xwOBA
    # numerator + count via standard groupby agg (no apply gymnastics).
    joined["wx"] = joined["est_woba"] * joined["pa"]
    agg = (joined.groupby(["team_id", "season"], as_index=False)
                  .agg(wx=("wx", "sum"), pa=("pa", "sum"),
                        n_qualifying=("player_id", "count")))
    agg["team_xwoba"] = agg["wx"] / agg["pa"]
    agg = agg.drop(columns=["wx", "pa"])

    print(f"  team-season aggregates: {len(agg)}", file=sys.stderr)
    print(f"  team_xwoba: mean={agg['team_xwoba'].mean():.3f} "
          f"std={agg['team_xwoba'].std():.3f} "
          f"min={agg['team_xwoba'].min():.3f} "
          f"max={agg['team_xwoba'].max():.3f}", file=sys.stderr)

    # Shift season +1 so that team_2024 aggregate becomes the prev-year feature
    # for games in 2025. Output schema: row for (team_id, target_season) where
    # values are derived from target_season - 1.
    agg["target_season"] = agg["season"] + 1
    agg = agg.rename(columns={
        "team_xwoba": "team_prev_year_xwoba",
        "n_qualifying": "team_prev_year_xwoba_n_qualifying",
    })
    out = agg[["team_id", "target_season",
                "team_prev_year_xwoba",
                "team_prev_year_xwoba_n_qualifying"]].copy()
    out = out.rename(columns={"target_season": "season"})
    out["team_has_prev_year_batter_data"] = 1
    out["team_id"] = out["team_id"].astype(int)
    out["season"] = out["season"].astype(int)

    # Write
    out.to_parquet(OUT_PATH, index=False)
    size_kb = OUT_PATH.stat().st_size / 1024
    print(f"\nwrote {OUT_PATH} ({size_kb:.1f} KB, {len(out)} rows)",
          file=sys.stderr)

    # Sanity peek: latest year for a few known teams
    latest = out[out.season == out.season.max()].sort_values("team_prev_year_xwoba", ascending=False)
    print(f"\nTop 5 prev-year xwOBA for season {out.season.max()}:")
    print(latest.head(5).to_string(index=False))
    print(f"\nBottom 5:")
    print(latest.tail(5).to_string(index=False))
    return 0


def add_team_batter_features(df: pd.DataFrame) -> pd.DataFrame:
    """Merge team prev-year batter xwOBA + opp_ version onto df.

    df must have team_id, opp_id, season columns (i.e. post-Phase B).
    """
    if not OUT_PATH.exists():
        out = df.copy()
        for c in ("team_prev_year_xwoba", "team_prev_year_xwoba_n_qualifying",
                   "team_has_prev_year_batter_data"):
            out[c] = float("nan")
            out[f"opp_{c}"] = float("nan")
        return out
    tb = pd.read_parquet(OUT_PATH)
    # team side
    team_join = tb.rename(columns={
        "team_id": "team_id_join", "season": "season_join"})
    out = df.merge(
        tb.rename(columns={"team_id": "team_id"}),
        on=["team_id", "season"], how="left")
    # opp side — re-merge with opp_ prefixed columns
    opp_tb = tb.rename(columns={
        "team_id": "opp_id",
        "team_prev_year_xwoba": "opp_team_prev_year_xwoba",
        "team_prev_year_xwoba_n_qualifying": "opp_team_prev_year_xwoba_n_qualifying",
        "team_has_prev_year_batter_data": "opp_team_has_prev_year_batter_data",
    })
    out = out.merge(opp_tb, on=["opp_id", "season"], how="left")
    # Fill missing (team didn't exist in prior year or insufficient PA)
    for c in ("team_prev_year_xwoba", "opp_team_prev_year_xwoba"):
        out[c] = pd.to_numeric(out[c], errors="coerce").fillna(0.320)  # league mean
    for c in ("team_prev_year_xwoba_n_qualifying",
                "opp_team_prev_year_xwoba_n_qualifying"):
        out[c] = pd.to_numeric(out[c], errors="coerce").fillna(0).astype(int)
    for c in ("team_has_prev_year_batter_data",
                "opp_team_has_prev_year_batter_data"):
        out[c] = pd.to_numeric(out[c], errors="coerce").fillna(0).astype(int)
    return out


if __name__ == "__main__":
    sys.exit(main())
