#!/usr/bin/env python3
"""Build latest_lineup_per_team.json — fallback lineup when today's lineup
hasn't been announced yet at pretip.

For each team, find the chronologically-latest game in boxscores.json
and extract its starting 9 batter IDs (battingOrder ending '00').

Output: data/historical/latest_lineup_per_team.json
  {
    "<team_id>": {
      "gamePk": <int>, "game_date": "YYYY-MM-DD",
      "starters": [<batter_id>, ...]  # 9 entries usually
    }
  }
"""
from __future__ import annotations
import json
import sys
from pathlib import Path
import ijson

ROOT = Path("/opt/paper-mlb")
DATA = ROOT / "data" / "historical"
BOX_PATH = DATA / "boxscores.json"
OUT_PATH = DATA / "latest_lineup_per_team.json"


def main() -> int:
    if not BOX_PATH.exists():
        print(f"ERROR: {BOX_PATH} not found", file=sys.stderr)
        return 1
    # team_id -> {gamePk, game_date, starters}
    latest: dict[int, dict] = {}
    games_seen = 0
    print(f"  streaming {BOX_PATH.stat().st_size/1e9:.1f} GB ...", file=sys.stderr)
    with BOX_PATH.open("rb") as f:
        for gpk, game in ijson.kvitems(f, ""):
            games_seen += 1
            game_date = (game.get("officialDate")
                            or game.get("gameDate", "")[:10] or "")
            teams = (game.get("liveData", {}) or {}).get(
                "boxscore", {}).get("teams") or {}
            if not teams:
                teams = game.get("teams") or {}
            for side in ("home", "away"):
                t = teams.get(side, {}) or {}
                team_id_raw = (t.get("team") or {}).get("id")
                if team_id_raw is None:
                    continue
                team_id = int(team_id_raw)
                pl = t.get("players") or {}
                starters = []
                for _, p in pl.items():
                    bo = str(p.get("battingOrder") or "")
                    if not (len(bo) >= 3 and bo.endswith("00") and bo != "0"):
                        continue
                    pid_raw = (p.get("person") or {}).get("id")
                    if pid_raw is None:
                        continue
                    # Insert in batting-order position
                    try:
                        pos = int(bo[:-2])  # "100" → 1, "200" → 2, etc.
                    except ValueError:
                        continue
                    starters.append((pos, int(pid_raw)))
                if len(starters) < 9:
                    continue
                starters.sort()
                ids_in_order = [pid for _, pid in starters[:9]]
                # gamePk strictly increases chronologically in MLB Stats API,
                # so use it as the ordering key (more reliable than the often-
                # absent officialDate field on the boxscore root).
                prev = latest.get(team_id)
                if prev is None or int(gpk) > prev["gamePk"]:
                    latest[team_id] = {
                        "gamePk": int(gpk),
                        "game_date": game_date,
                        "starters": ids_in_order,
                    }
            if games_seen % 5000 == 0:
                print(f"    {games_seen:,} games / {len(latest)} teams",
                        file=sys.stderr)

    out = {str(tid): rec for tid, rec in latest.items()}
    OUT_PATH.write_text(json.dumps(out, indent=2))
    print(f"\n  wrote {OUT_PATH}: {OUT_PATH.stat().st_size/1024:.1f} KB",
            file=sys.stderr)
    print(f"  teams: {len(out):,}", file=sys.stderr)
    # Sample
    for tid in list(out.keys())[:3]:
        rec = out[tid]
        print(f"    team {tid}: gamePk={rec['gamePk']} date={rec['game_date']} "
                f"n_starters={len(rec['starters'])}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
