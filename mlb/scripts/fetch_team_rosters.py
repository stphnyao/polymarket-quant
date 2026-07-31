#!/usr/bin/env python3
"""Fetch full-season rosters per (team_id, season) for 30 MLB teams × 8 years.

For each (team_id, season), MLB Stats API's
  /teams/{team_id}/roster/fullSeason?season={season}
returns every player who appeared. We use this to map statcast batter
xwOBA back to team aggregates without re-streaming the 4.5 GB boxscores.

Output: data/historical/team_rosters.json
  { "<team_id>_<season>": [player_id, ...], ... }

Run:
    python3 mlb/scripts/fetch_team_rosters.py
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import requests

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data" / "historical"
OUT_PATH = DATA / "team_rosters.json"

STATS_BASE = "https://statsapi.mlb.com/api/v1"
UA = {"User-Agent": "polymarket-more-research/0.1"}
TIMEOUT = 15

# 30 MLB teams by team_id (same set as fetch_polymarket)
MLB_TEAM_IDS = [
    108, 109, 110, 111, 112, 113, 114, 115, 116, 117,
    118, 119, 120, 121, 133, 134, 135, 136, 137, 138,
    139, 140, 141, 142, 143, 144, 145, 146, 147, 158,
]
SEASONS = list(range(2018, 2026 + 1))  # 2018..2026 to support prev-year lookup


def fetch_roster(team_id: int, season: int) -> list[int]:
    try:
        r = requests.get(f"{STATS_BASE}/teams/{team_id}/roster/fullSeason",
                         params={"season": season}, headers=UA, timeout=TIMEOUT)
        if not r.ok:
            return []
        return [
            int(p.get("person", {}).get("id"))
            for p in (r.json() or {}).get("roster", []) or []
            if (p.get("person") or {}).get("id")
        ]
    except Exception as exc:
        print(f"  ! fail team={team_id} season={season}: {exc}",
              file=sys.stderr)
        return []


def main() -> int:
    cache: dict[str, list[int]] = {}
    if OUT_PATH.exists():
        cache = json.loads(OUT_PATH.read_text())
        print(f"loaded existing cache: {len(cache)} entries", file=sys.stderr)

    todo = [(t, s) for t in MLB_TEAM_IDS for s in SEASONS
             if f"{t}_{s}" not in cache]
    print(f"fetching {len(todo)} new (team, season) rosters", file=sys.stderr)

    for i, (team_id, season) in enumerate(todo, 1):
        ids = fetch_roster(team_id, season)
        cache[f"{team_id}_{season}"] = ids
        if i % 30 == 0:
            OUT_PATH.write_text(json.dumps(cache))
            print(f"  {i}/{len(todo)} ({len(ids)} players)",
                  file=sys.stderr)
        time.sleep(0.05)
    OUT_PATH.write_text(json.dumps(cache))
    print(f"wrote {OUT_PATH}: {len(cache)} (team, season) entries",
          file=sys.stderr)

    # Sanity stats
    counts = [len(v) for v in cache.values()]
    print(f"  per-roster size: mean={sum(counts)/len(counts):.0f}  "
          f"min={min(counts)}  max={max(counts)}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
