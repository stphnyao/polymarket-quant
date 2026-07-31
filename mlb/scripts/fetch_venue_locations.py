#!/usr/bin/env python3
"""Fetch lat/lon for all MLB venues from MLB Stats API.

For each unique venue_id we've seen in our cached schedules, query
/api/v1/venues/{id}?hydrate=location and cache (lat, lon, name).

Output: mlb/data/historical/venue_locations.json
        { "venue_id": {"name": ..., "lat": ..., "lon": ...} }

One-time idempotent fetch. ~45 venues total.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import requests

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data" / "historical"
SCHED_PATH = DATA / "schedules.json"
OUT_PATH = DATA / "venue_locations.json"

STATS_BASE = "https://statsapi.mlb.com/api/v1"
UA = {"User-Agent": "polymarket-more-research/0.1 (research)"}


def main() -> int:
    sched = json.loads(SCHED_PATH.read_text())
    venue_ids = set()
    venue_names = {}
    for d, games in sched.items():
        for g in games or []:
            v = g.get("venue") or {}
            vid = v.get("id")
            if vid:
                venue_ids.add(vid)
                venue_names[vid] = v.get("name", "?")

    cache = {}
    if OUT_PATH.exists():
        cache = json.loads(OUT_PATH.read_text())

    todo = [v for v in venue_ids if str(v) not in cache]
    print(f"venues seen: {len(venue_ids)}, todo: {len(todo)}", file=sys.stderr)

    sess = requests.Session()
    for i, vid in enumerate(sorted(todo), 1):
        try:
            r = sess.get(f"{STATS_BASE}/venues/{vid}",
                         params={"hydrate": "location"},
                         headers=UA, timeout=10)
            data = r.json() if r.ok else {}
            v = (data.get("venues") or [{}])[0]
            loc = v.get("location") or {}
            lat = loc.get("defaultCoordinates", {}).get("latitude")
            lon = loc.get("defaultCoordinates", {}).get("longitude")
            cache[str(vid)] = {
                "name": v.get("name") or venue_names.get(vid, "?"),
                "lat": lat,
                "lon": lon,
            }
            tz = (loc.get("defaultCoordinates", {}).get("tz")
                  or v.get("timeZone", {}).get("id"))
            if tz:
                cache[str(vid)]["tz"] = tz
        except Exception as exc:
            print(f"  fail {vid}: {exc}", file=sys.stderr)
            cache[str(vid)] = {"name": venue_names.get(vid, "?"),
                               "lat": None, "lon": None}
        if i % 10 == 0:
            print(f"  {i}/{len(todo)}", file=sys.stderr)
        time.sleep(0.05)

    OUT_PATH.write_text(json.dumps(cache, indent=2, sort_keys=True))
    print(f"\nwrote {OUT_PATH}: {len(cache)} venues", file=sys.stderr)

    # Sanity print
    valid = [v for v in cache.values() if v.get("lat") is not None]
    print(f"  with lat/lon: {len(valid)}/{len(cache)}", file=sys.stderr)
    print(f"\nsample 5 venues:", file=sys.stderr)
    for v in list(cache.values())[:5]:
        print(f"  {v.get('name','?'):<30} lat={v.get('lat')} lon={v.get('lon')}",
              file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
