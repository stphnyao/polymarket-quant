#!/usr/bin/env python3
"""Team-identity features that capture systematic over/under-performance.

Two related features per team, computed from STRICTLY PRIOR seasons
(leak-free):

  team_pythag_residual_3y  — mean(actual_winpct - pythag_winpct) over the
                              team's prior 3 calendar seasons.
                              Positive = team chronically beats Pythag
                              ("clutch", strong bullpen, manager edge).
                              Negative = chronically underperforms.
  team_runs_per_game_3y    — mean RPG (RS/162) over prior 3 seasons.
                              Captures stable team scoring "level" beyond
                              just last-season's Pythag.

These are deliberately distinct from prev_pythag_winpct (which is just
ONE prior season) — these average over three years to surface stable
team identity vs noise.

Output: mlb/data/historical/team_identity.parquet
        per (gamePk):
          team_pythag_residual_3y, opp_pythag_residual_3y, *_diff
          team_runs_per_game_3y, opp_runs_per_game_3y, *_diff

Run:
    python3 mlb/scripts/build_team_identity_features.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data" / "historical"
OUT_PATH = DATA / "team_identity.parquet"


def main() -> int:
    g = pd.read_parquet(DATA / "features.parquet")
    home = g[g["is_home"] == 1].copy()

    # Per (team, season) totals
    team_year = (home.groupby(["team_id", "season"])
                     .agg(rs_total=("rs", "sum"),
                          ra_total=("ra", "sum"),
                          wins=("won", "sum"),
                          games=("gamePk", "count"))
                     .reset_index())
    # Pythag and actual win pct
    rs2 = team_year["rs_total"] ** 2
    team_year["pythag"] = rs2 / (rs2 + team_year["ra_total"] ** 2)
    team_year["actual_winpct"] = team_year["wins"] / team_year["games"]
    team_year["residual"] = team_year["actual_winpct"] - team_year["pythag"]
    team_year["rpg"] = team_year["rs_total"] / team_year["games"]

    # 3-year prior averages (leak-free; uses only seasons strictly before
    # current). For each (team, season), average over prior 3 seasons that
    # exist in our cache.
    rows = []
    for tid in sorted(team_year["team_id"].unique()):
        sub = team_year[team_year["team_id"] == tid].sort_values("season")
        seasons = sub["season"].values
        for yr in seasons:
            prev3 = sub[(sub["season"] >= yr - 3) & (sub["season"] < yr)]
            if len(prev3) == 0:
                resid = 0.0
                rpg = 4.5  # league mean fallback
            else:
                # Weight by games (longer prior seasons get more weight)
                w = prev3["games"].values
                resid = float(np.average(prev3["residual"].values, weights=w))
                rpg = float(np.average(prev3["rpg"].values, weights=w))
            rows.append({"team_id": tid, "season": yr,
                         "team_pythag_residual_3y": resid,
                         "team_runs_per_game_3y": rpg})
    teams_3y = pd.DataFrame(rows)

    # Merge into per-game features (home perspective + opp perspective)
    home_view = teams_3y.rename(columns={
        "team_pythag_residual_3y": "team_pythag_residual_3y_home",
        "team_runs_per_game_3y": "team_runs_per_game_3y_home",
    })
    opp_view = teams_3y.rename(columns={
        "team_id": "opp_id",
        "team_pythag_residual_3y": "team_pythag_residual_3y_opp",
        "team_runs_per_game_3y": "team_runs_per_game_3y_opp",
    })

    # Build per-game lookup keyed by gamePk + team perspective (home)
    home_keys = g[g["is_home"] == 1][["gamePk", "team_id", "opp_id", "season"]]
    out = (home_keys.merge(home_view, left_on=["team_id", "season"],
                            right_on=["team_id", "season"], how="left")
                    .merge(opp_view, left_on=["opp_id", "season"],
                           right_on=["opp_id", "season"], how="left"))
    out["team_pythag_residual_3y_diff"] = (
        out["team_pythag_residual_3y_home"] -
        out["team_pythag_residual_3y_opp"])
    out["team_runs_per_game_3y_diff"] = (
        out["team_runs_per_game_3y_home"] -
        out["team_runs_per_game_3y_opp"])

    keep = ["gamePk",
            "team_pythag_residual_3y_home", "team_pythag_residual_3y_opp",
            "team_pythag_residual_3y_diff",
            "team_runs_per_game_3y_home", "team_runs_per_game_3y_opp",
            "team_runs_per_game_3y_diff"]
    out = out[keep].copy()
    for c in keep:
        if c == "gamePk":
            continue
        out[c] = pd.to_numeric(out[c], errors="coerce").astype("float64")
    out.to_parquet(OUT_PATH, index=False)
    print(f"wrote {OUT_PATH}: {len(out)} rows", file=sys.stderr)

    # Sanity print
    print(f"\nteam Pythag residual (3y) distribution:", file=sys.stderr)
    s = out["team_pythag_residual_3y_home"]
    print(f"  mean={s.mean():.4f}  std={s.std():.4f}  "
          f"range=[{s.min():.3f}, {s.max():.3f}]", file=sys.stderr)

    # Top + bottom teams from latest 3y residual snapshot
    latest = team_year[team_year["season"] == team_year["season"].max() - 1]
    print(f"\n2024 actual winpct - Pythag (single-year):", file=sys.stderr)
    if len(latest):
        latest_sorted = latest.sort_values("residual", ascending=False)
        for _, r in latest_sorted.head(5).iterrows():
            print(f"  team {int(r['team_id'])}: actual={r['actual_winpct']:.3f}  "
                  f"pythag={r['pythag']:.3f}  resid={r['residual']:+.4f}",
                  file=sys.stderr)
        print("  ...")
        for _, r in latest_sorted.tail(5).iterrows():
            print(f"  team {int(r['team_id'])}: actual={r['actual_winpct']:.3f}  "
                  f"pythag={r['pythag']:.3f}  resid={r['residual']:+.4f}",
                  file=sys.stderr)
    return 0


def add_team_identity_features(df: pd.DataFrame) -> pd.DataFrame:
    if not OUT_PATH.exists():
        out = df.copy()
        for c in ("team_pythag_residual_3y_home", "team_pythag_residual_3y_opp",
                  "team_pythag_residual_3y_diff",
                  "team_runs_per_game_3y_home", "team_runs_per_game_3y_opp",
                  "team_runs_per_game_3y_diff"):
            out[c] = float("nan")
        return out
    ti = pd.read_parquet(OUT_PATH)
    return df.merge(ti, on="gamePk", how="left")


if __name__ == "__main__":
    sys.exit(main())
