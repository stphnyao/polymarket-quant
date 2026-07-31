#!/usr/bin/env python3
"""Fetch historical daily weather for each MLB venue via Open-Meteo.

Open-Meteo Archive API (https://open-meteo.com/en/docs/historical-weather-api)
is free and unlimited; no API key. One request per venue covers our entire
2019-04-01 → today window (returns daily array).

Per-venue daily fields:
  temperature_2m_max
  temperature_2m_mean
  temperature_2m_min
  wind_speed_10m_max          (km/h, max in the day)
  wind_direction_10m_dominant (degrees, prevailing)
  precipitation_sum           (mm)
  rain_sum                    (mm)

Output: mlb/data/historical/weather.parquet
        one row per (venue_id, date) — long form
"""

from __future__ import annotations

import json
import sys
import time
from datetime import date, datetime, timezone
from pathlib import Path

import pandas as pd
import requests

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data" / "historical"
LOCS_PATH = DATA / "venue_locations.json"
SCHED_PATH = DATA / "schedules.json"
OUT_PATH = DATA / "weather.parquet"

ARCHIVE = "https://archive-api.open-meteo.com/v1/archive"
UA = {"User-Agent": "polymarket-more-research/0.1"}

DAILY_FIELDS = [
    "temperature_2m_max", "temperature_2m_mean", "temperature_2m_min",
    "wind_speed_10m_max", "wind_direction_10m_dominant",
    "precipitation_sum", "rain_sum",
]


def main() -> int:
    locs = json.loads(LOCS_PATH.read_text())

    # Collect MLB-only venues that we actually played at
    sched = json.loads(SCHED_PATH.read_text())
    used_venues = set()
    MLB_TEAM_IDS = {
        108, 109, 110, 111, 112, 113, 114, 115, 116, 117, 118, 119, 120, 121,
        133, 134, 135, 136, 137, 138, 139, 140, 141, 142, 143, 144, 145, 146,
        147, 158,
    }
    for d, games in sched.items():
        for g in games or []:
            if g.get("gameType") != "R":
                continue
            home_id = ((g.get("teams") or {}).get("home") or {}).get("team", {}).get("id")
            away_id = ((g.get("teams") or {}).get("away") or {}).get("team", {}).get("id")
            if home_id not in MLB_TEAM_IDS or away_id not in MLB_TEAM_IDS:
                continue
            v = (g.get("venue") or {}).get("id")
            if v:
                used_venues.add(v)
    print(f"  unique MLB regular-season venues used: {len(used_venues)}",
          file=sys.stderr)

    todo = []
    for vid in used_venues:
        loc = locs.get(str(vid))
        if not loc or loc.get("lat") is None:
            continue
        todo.append({
            "venue_id": vid,
            "name": loc.get("name", "?"),
            "lat": loc.get("lat"),
            "lon": loc.get("lon"),
        })
    print(f"  with lat/lon: {len(todo)}", file=sys.stderr)

    start_date = "2019-04-01"
    end_date = (date.today()).isoformat()

    # Incremental: load existing cache, only fetch missing venues
    existing = pd.DataFrame()
    if OUT_PATH.exists():
        existing = pd.read_parquet(OUT_PATH)
        done = set(existing["venue_id"].unique())
        before = len(todo)
        todo = [v for v in todo if v["venue_id"] not in done]
        print(f"  cache: {len(done)} venues already done, "
              f"{len(todo)}/{before} remaining", file=sys.stderr)

    sess = requests.Session()
    rows = []
    for i, v in enumerate(todo, 1):
        backoff = 5
        for attempt in range(5):
            try:
                r = sess.get(ARCHIVE, params={
                    "latitude": v["lat"],
                    "longitude": v["lon"],
                    "start_date": start_date,
                    "end_date": end_date,
                    "daily": ",".join(DAILY_FIELDS),
                    "timezone": "America/New_York",
                    "temperature_unit": "fahrenheit",
                    "wind_speed_unit": "mph",
                    "precipitation_unit": "inch",
                }, headers=UA, timeout=60)
                if r.status_code == 429:
                    print(f"  [{i}/{len(todo)}] {v['name']}: 429, "
                          f"sleeping {backoff}s ...", file=sys.stderr)
                    time.sleep(backoff)
                    backoff *= 2
                    continue
                if not r.ok:
                    print(f"  fail {v['name']}: HTTP {r.status_code}",
                          file=sys.stderr)
                    break
                data = r.json()
                daily = data.get("daily", {})
                dates = daily.get("time", [])
                n = len(dates)
                for j in range(n):
                    row = {"venue_id": v["venue_id"], "date": dates[j]}
                    for f in DAILY_FIELDS:
                        arr = daily.get(f, [])
                        row[f] = arr[j] if j < len(arr) else None
                    rows.append(row)
                print(f"  [{i}/{len(todo)}] {v['name']}: {n} daily rows",
                      file=sys.stderr)
                break
            except Exception as exc:
                print(f"  fail {v['name']}: {exc}", file=sys.stderr)
                break
        # Save after every venue (idempotent restart)
        if rows:
            new_df = pd.DataFrame(rows)
            new_df["date"] = pd.to_datetime(new_df["date"])
            combined = pd.concat([existing, new_df], ignore_index=True)
            combined = combined.drop_duplicates(["venue_id", "date"], keep="last")
            combined.to_parquet(OUT_PATH, index=False)
            existing = combined
            rows = []
        time.sleep(2.0)  # avoid burst rate limit

    df = existing if len(existing) else pd.DataFrame(rows)
    if "date" in df.columns and df["date"].dtype == object:
        df["date"] = pd.to_datetime(df["date"])
    if len(df):
        df.to_parquet(OUT_PATH, index=False)
    print(f"\nwrote {OUT_PATH}: {len(df)} (venue, date) rows  "
          f"({OUT_PATH.stat().st_size/1e6:.1f} MB)", file=sys.stderr)

    # Quick sanity
    print(f"\ntemp_mean range: {df['temperature_2m_mean'].min():.1f}°F → "
          f"{df['temperature_2m_mean'].max():.1f}°F", file=sys.stderr)
    print(f"wind_speed_max range: {df['wind_speed_10m_max'].min():.1f} → "
          f"{df['wind_speed_10m_max'].max():.1f} mph", file=sys.stderr)
    print(f"precip_sum > 0 rate: {(df['precipitation_sum']>0).mean():.3f}",
          file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
