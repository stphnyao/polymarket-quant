#!/usr/bin/env python3
"""Park factor features (leak-free, computed from cached games).

Public sources publish 1- or 3-year park factors. We compute the same
ourselves from our 7-year game cache so the signal is leak-free by
construction (each game's park factor uses ONLY data from STRICTLY
PRIOR calendar years).

For each game, we attach:
  park_factor_runs_1y  — last full calendar year's park run-rate vs
                         league mean (1.00 = neutral, >1 = hitter friendly)
  park_factor_runs_3y  — prev 3-year window run-rate vs league mean
                         (more stable; preferred for v1)

Output: mlb/data/historical/park_features.parquet
        (one row per gamePk with park_factor_runs_{1y,3y})

Run:
    python3 mlb/scripts/build_park_features.py
"""

from __future__ import annotations

import json
import sys
from collections import defaultdict
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data" / "historical"
SCHED_PATH = DATA / "schedules.json"
OUT_PATH = DATA / "park_features.parquet"

MLB_TEAM_IDS = {
    108, 109, 110, 111, 112, 113, 114, 115, 116, 117, 118, 119, 120, 121,
    133, 134, 135, 136, 137, 138, 139, 140, 141, 142, 143, 144, 145, 146,
    147, 158,
}


def main() -> int:
    sched = json.loads(SCHED_PATH.read_text())

    # Build per-(venue_id, year) aggregate: total runs, games count.
    # Also collect venue_id per gamePk for the final merge.
    rows = []  # list of (gamePk, year, venue_id, home_runs+away_runs)
    venue_year_runs: dict[tuple[int, int], list[int]] = defaultdict(list)
    league_year_runs: dict[int, list[int]] = defaultdict(list)
    venue_to_name = {}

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
            v = g.get("venue") or {}
            vid = v.get("id")
            if not vid:
                continue
            venue_to_name[vid] = v.get("name", "?")
            ls = g.get("linescore") or {}
            h_runs = (ls.get("teams") or {}).get("home", {}).get("runs")
            a_runs = (ls.get("teams") or {}).get("away", {}).get("runs")
            if h_runs is None or a_runs is None:
                continue
            year = int(d[:4])
            total = int(h_runs) + int(a_runs)
            gamePk = g.get("gamePk")
            rows.append({
                "gamePk": int(gamePk),
                "year": year,
                "venue_id": vid,
                "total_runs": total,
            })
            venue_year_runs[(vid, year)].append(total)
            league_year_runs[year].append(total)

    df = pd.DataFrame(rows)
    print(f"  ingested {len(df)} games; {len(venue_to_name)} venues",
          file=sys.stderr)

    # Per-(venue, year): mean runs, n games
    vy = (df.groupby(["venue_id", "year"])
            .agg(runs_total=("total_runs", "sum"),
                 games=("total_runs", "count"))
            .reset_index())
    # League per year
    league = (df.groupby("year")
                .agg(lg_runs=("total_runs", "sum"),
                     lg_games=("total_runs", "count"))
                .reset_index())
    vy = vy.merge(league, on="year", how="left")
    vy["venue_avg"] = vy["runs_total"] / vy["games"]
    vy["league_avg"] = vy["lg_runs"] / vy["lg_games"]

    # Compute prev-1-year and prev-3-year park factor for each (venue, year).
    factors = []
    for vid in vy["venue_id"].unique():
        sub = vy[vy["venue_id"] == vid].sort_values("year")
        for _, r in sub.iterrows():
            yr = int(r["year"])
            # prev-1y: just last year
            prev1 = sub[sub["year"] == yr - 1]
            if len(prev1) and prev1["games"].iloc[0] >= 50:
                pf1 = prev1["venue_avg"].iloc[0] / prev1["league_avg"].iloc[0]
            else:
                pf1 = 1.0  # neutral fallback
            # prev-3y: any of yr-3, yr-2, yr-1
            prev3 = sub[sub["year"].between(yr - 3, yr - 1)]
            if len(prev3) and prev3["games"].sum() >= 100:
                pf3 = (prev3["runs_total"].sum() / prev3["games"].sum() /
                       (prev3["lg_runs"].sum() / prev3["lg_games"].sum()))
            else:
                pf3 = pf1  # fall back to 1y
            factors.append({"venue_id": vid, "year": yr,
                            "park_factor_runs_1y": pf1,
                            "park_factor_runs_3y": pf3})
    fdf = pd.DataFrame(factors)

    out = (df[["gamePk", "year", "venue_id"]]
              .merge(fdf, on=["venue_id", "year"], how="left"))
    # Fill any remaining NaN with 1.0 (neutral)
    out["park_factor_runs_1y"] = out["park_factor_runs_1y"].fillna(1.0)
    out["park_factor_runs_3y"] = out["park_factor_runs_3y"].fillna(1.0)
    out = out[["gamePk", "park_factor_runs_1y", "park_factor_runs_3y"]]
    out.to_parquet(OUT_PATH, index=False)
    print(f"\nwrote {OUT_PATH}: {OUT_PATH.stat().st_size/1024:.1f} KB  "
          f"({len(out)} rows)", file=sys.stderr)

    print("\npark factor distribution (3y):", file=sys.stderr)
    print(f"  mean = {out['park_factor_runs_3y'].mean():.4f}  "
          f"std = {out['park_factor_runs_3y'].std():.4f}", file=sys.stderr)
    # Top + bottom 5 venues by latest 3y factor
    last_year = int(fdf["year"].max())
    last = fdf[fdf["year"] == last_year].sort_values(
        "park_factor_runs_3y", ascending=False)
    print(f"\nlatest year ({last_year}) park factors (3y):", file=sys.stderr)
    for _, r in last.head(5).iterrows():
        print(f"  {venue_to_name.get(int(r['venue_id']),'?'):<30} "
              f"PF={r['park_factor_runs_3y']:.3f}", file=sys.stderr)
    print("  ...", file=sys.stderr)
    for _, r in last.tail(5).iterrows():
        print(f"  {venue_to_name.get(int(r['venue_id']),'?'):<30} "
              f"PF={r['park_factor_runs_3y']:.3f}", file=sys.stderr)
    return 0


def add_park_features(df: pd.DataFrame) -> pd.DataFrame:
    """Merge park_features.parquet onto df. Adds park_factor_runs_{1y,3y}."""
    if not OUT_PATH.exists():
        out = df.copy()
        out["park_factor_runs_1y"] = 1.0
        out["park_factor_runs_3y"] = 1.0
        return out
    pf = pd.read_parquet(OUT_PATH)
    return df.merge(pf, on="gamePk", how="left")


if __name__ == "__main__":
    sys.exit(main())
