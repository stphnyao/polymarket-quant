#!/usr/bin/env python3
"""Weather features per game (leak-free, since weather is the conditions
the game was actually played in — known by tip time).

For each gamePk join (venue_id, game_date) → daily weather, exposing:

  weather_temp_mean_f
  weather_wind_speed_max_mph
  weather_wind_dir_deg
  weather_precip_sum_in
  weather_is_dome           — binary, derived from venue list
  weather_temp_dev_from_60  — abs(temp - 60); 60°F is "neutral" baseball temp

Domes / retractable roofs are flagged separately so the model knows
weather doesn't apply (roofed games have whatever outside conditions
are reported but they don't affect the field).

Output: mlb/data/historical/weather_features.parquet
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data" / "historical"
OUT_PATH = DATA / "weather_features.parquet"

# Permanent domes + retractable-roof venues (often closed). We don't
# track per-game roof status; the binary flag tells the model "weather
# may not matter here".
DOME_OR_ROOF_VENUE_IDS = {
    14,    # Rogers Centre (Toronto) - retractable
    2392,  # Chase Field (Arizona) - retractable
    2680,  # Tropicana Field (Tampa) - dome
    2602,  # T-Mobile Park (Seattle) - retractable
    3289,  # Globe Life Field (Texas) - retractable
    4969,  # Minute Maid Park / Daikin (Houston) - retractable
    5325,  # loanDepot park (Miami) - retractable
    32,    # Miller Park / American Family Field (Milwaukee) - retractable
}


def main() -> int:
    feat = pd.read_parquet(DATA / "features.parquet")
    weather = pd.read_parquet(DATA / "weather.parquet")

    # Bring in venue_id from schedules (features.parquet doesn't have it)
    sched = json.loads((DATA / "schedules.json").read_text())
    pk_to_venue = {}
    for d, games in sched.items():
        for g in games or []:
            pk = g.get("gamePk")
            v = (g.get("venue") or {}).get("id")
            if pk and v:
                pk_to_venue[int(pk)] = int(v)

    # Build per-game lookup
    rows = []
    miss_venue = 0
    miss_weather = 0
    weather_idx = weather.set_index(["venue_id", "date"])
    feat_keys = feat[["gamePk", "game_date"]].drop_duplicates()
    for _, r in feat_keys.iterrows():
        pk = int(r["gamePk"])
        vid = pk_to_venue.get(pk)
        if vid is None:
            miss_venue += 1
            continue
        d = r["game_date"]
        try:
            w = weather_idx.loc[(vid, d)]
        except KeyError:
            miss_weather += 1
            continue
        rows.append({
            "gamePk": pk,
            "weather_temp_mean_f": w["temperature_2m_mean"],
            "weather_temp_max_f": w["temperature_2m_max"],
            "weather_wind_speed_max_mph": w["wind_speed_10m_max"],
            "weather_wind_dir_deg": w["wind_direction_10m_dominant"],
            "weather_precip_sum_in": w["precipitation_sum"],
            "weather_is_dome": int(vid in DOME_OR_ROOF_VENUE_IDS),
        })
    print(f"  built {len(rows)} rows  (missing venue: {miss_venue}, "
          f"missing weather: {miss_weather})", file=sys.stderr)

    df = pd.DataFrame(rows)
    df["weather_temp_dev_from_60"] = (df["weather_temp_mean_f"] - 60).abs()
    df.to_parquet(OUT_PATH, index=False)
    print(f"\nwrote {OUT_PATH}: {len(df)} rows  "
          f"({OUT_PATH.stat().st_size/1024:.1f} KB)", file=sys.stderr)

    # Sanity
    print(f"\nfeature distributions:", file=sys.stderr)
    for c in ["weather_temp_mean_f", "weather_wind_speed_max_mph",
              "weather_precip_sum_in", "weather_is_dome",
              "weather_temp_dev_from_60"]:
        s = df[c]
        print(f"  {c:<32} mean={s.mean():.2f}  std={s.std():.2f}  "
              f"NaN={s.isna().sum()}", file=sys.stderr)
    return 0


def add_weather_features(df: pd.DataFrame) -> pd.DataFrame:
    if not OUT_PATH.exists():
        out = df.copy()
        for c in ("weather_temp_mean_f", "weather_temp_max_f",
                  "weather_wind_speed_max_mph", "weather_wind_dir_deg",
                  "weather_precip_sum_in", "weather_is_dome",
                  "weather_temp_dev_from_60"):
            out[c] = float("nan")
        return out
    wf = pd.read_parquet(OUT_PATH)
    return df.merge(wf, on="gamePk", how="left")


if __name__ == "__main__":
    sys.exit(main())
