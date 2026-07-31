#!/usr/bin/env python3
"""Schedule-derived extras: series context + day/night.

Cheap features already in schedules.json:
  series_game_num     — 1, 2, 3, 4 (which game in the current series)
  games_in_series     — typical 3 or 4
  is_series_opener    — game 1 of series (often features each team's ace)
  is_series_finale    — last game of series (mop-up rotations more common)
  is_day_game         — binary; some teams day-game performers, K-zone differs

Output: mlb/data/historical/schedule_extras.parquet
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data" / "historical"
OUT_PATH = DATA / "schedule_extras.parquet"


def main() -> int:
    sched = json.loads((DATA / "schedules.json").read_text())
    rows = []
    for d, games in sched.items():
        for g in games or []:
            if g.get("gameType") != "R":
                continue
            status = (g.get("status") or {}).get("detailedState", "")
            if status not in ("Final", "Completed Early", "Game Over"):
                continue
            pk = g.get("gamePk")
            if pk is None:
                continue
            sgn = int(g.get("seriesGameNumber") or 1)
            gis = int(g.get("gamesInSeries") or 1)
            day_night = (g.get("dayNight") or "").lower()
            rows.append({
                "gamePk": int(pk),
                "series_game_num": sgn,
                "games_in_series": gis,
                "is_series_opener": int(sgn == 1),
                "is_series_finale": int(sgn == gis),
                "is_day_game": int(day_night == "day"),
            })

    df = pd.DataFrame(rows).drop_duplicates("gamePk", keep="last")
    df.to_parquet(OUT_PATH, index=False)
    print(f"wrote {OUT_PATH}: {len(df)} rows", file=sys.stderr)
    print(f"\nseries_game_num distribution: "
          f"{df.series_game_num.value_counts().sort_index().to_dict()}", file=sys.stderr)
    print(f"is_day_game rate: {df.is_day_game.mean():.3f}", file=sys.stderr)
    return 0


def add_schedule_extras(df: pd.DataFrame) -> pd.DataFrame:
    if not OUT_PATH.exists():
        out = df.copy()
        for c in ("series_game_num", "games_in_series", "is_series_opener",
                  "is_series_finale", "is_day_game"):
            out[c] = 0
        return out
    se = pd.read_parquet(OUT_PATH)
    return df.merge(se, on="gamePk", how="left")


if __name__ == "__main__":
    sys.exit(main())
