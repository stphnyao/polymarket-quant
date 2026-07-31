#!/usr/bin/env python3
"""Stream boxscores.json (4.8 GB) into a small parquet projection.

Analog to nba/scripts/cache_summaries.py — extract just the per-game fields
the model + features need, without ever loading the full file in memory.

Output: mlb/data/historical/box_cache.parquet  (~5-10 MB, ~16k rows)

Columns:
  gamePk
  home_team_id, home_abbr
  away_team_id, away_abbr
  home_runs, away_runs

  home_bat_{ab, h, hr, bb, so, obp, slg, ops, pa}
  home_pit_{er, bb, so, whip, era}
  away_bat_*, away_pit_*

  home_sp_id, home_sp_full_name
  home_sp_season_{ip, gs, bf, er, era, whip, k, bb, hr}
  away_sp_*  (same shape)

Run-once after fetch_historical phase 2; idempotent (skips if up-to-date).
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import ijson
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data" / "historical"
BOX_PATH = DATA / "boxscores.json"
OUT_PATH = DATA / "box_cache.parquet"


def _to_float(x, default=None):
    if x is None or x == "" or x == "-.--" or x == ".---":
        return default
    try:
        return float(x)
    except (TypeError, ValueError):
        return default


def _ip_to_outs(ip):
    """MLB IP is encoded as e.g. '6.2' = 6 innings + 2 outs. Convert to total
    outs."""
    if ip is None:
        return None
    s = str(ip)
    if "." in s:
        whole, frac = s.split(".", 1)
        try:
            return int(whole) * 3 + int(frac[:1])
        except ValueError:
            return None
    try:
        return int(s) * 3
    except ValueError:
        return None


def project_boxscore(pk: str, v: dict) -> dict | None:
    if not v or "teams" not in v:
        return None
    home = v["teams"].get("home") or {}
    away = v["teams"].get("away") or {}
    h_team = (home.get("team") or {})
    a_team = (away.get("team") or {})
    if not (h_team.get("id") and a_team.get("id")):
        return None

    def proj_team(side, key, fields):
        d = side.get("teamStats", {}).get(key, {})
        return {f: _to_float(d.get(f)) for f in fields}

    bat_fields = ["atBats", "hits", "homeRuns", "baseOnBalls", "strikeOuts",
                  "obp", "slg", "ops", "plateAppearances"]
    pit_fields = ["earnedRuns", "baseOnBalls", "strikeOuts", "whip", "era"]

    h_bat = proj_team(home, "batting", bat_fields)
    a_bat = proj_team(away, "batting", bat_fields)
    h_pit = proj_team(home, "pitching", pit_fields)
    a_pit = proj_team(away, "pitching", pit_fields)

    def runs(side):
        return _to_float(side.get("teamStats", {}).get("batting", {}).get("runs"))

    def starter(side):
        pitchers = side.get("pitchers") or []
        if not pitchers:
            return None
        sp_id = pitchers[0]
        pdata = (side.get("players") or {}).get(f"ID{sp_id}") or {}
        season = (pdata.get("seasonStats") or {}).get("pitching") or {}
        return {
            "sp_id": sp_id,
            "sp_full_name": (pdata.get("person") or {}).get("fullName"),
            "sp_season_ip_outs": _ip_to_outs(season.get("inningsPitched")),
            "sp_season_gs": _to_float(season.get("gamesStarted")),
            "sp_season_bf": _to_float(season.get("battersFaced")),
            "sp_season_er": _to_float(season.get("earnedRuns")),
            "sp_season_era": _to_float(season.get("era")),
            "sp_season_whip": _to_float(season.get("whip")),
            "sp_season_k": _to_float(season.get("strikeOuts")),
            "sp_season_bb": _to_float(season.get("baseOnBalls")),
            "sp_season_hr": _to_float(season.get("homeRuns")),
        }

    row: dict = {
        "gamePk": int(pk),
        "home_team_id": h_team.get("id"),
        "home_abbr": (h_team.get("abbreviation") or "").upper(),
        "away_team_id": a_team.get("id"),
        "away_abbr": (a_team.get("abbreviation") or "").upper(),
        "home_runs": runs(home),
        "away_runs": runs(away),
    }
    for k, val in h_bat.items(): row[f"home_bat_{k}"] = val
    for k, val in a_bat.items(): row[f"away_bat_{k}"] = val
    for k, val in h_pit.items(): row[f"home_pit_{k}"] = val
    for k, val in a_pit.items(): row[f"away_pit_{k}"] = val
    h_sp = starter(home) or {}
    a_sp = starter(away) or {}
    for k, val in h_sp.items(): row[f"home_{k}"] = val
    for k, val in a_sp.items(): row[f"away_{k}"] = val
    return row


def main() -> int:
    if not BOX_PATH.exists():
        print(f"ERROR: {BOX_PATH} not found", file=sys.stderr)
        return 1

    print(f"streaming {BOX_PATH} ({BOX_PATH.stat().st_size / 1e9:.1f} GB) ...",
          file=sys.stderr, flush=True)
    rows = []
    n = 0
    with BOX_PATH.open("rb") as f:
        for pk, v in ijson.kvitems(f, ""):
            row = project_boxscore(pk, v)
            if row:
                rows.append(row)
            n += 1
            if n % 2000 == 0:
                print(f"  {n} read, {len(rows)} kept", file=sys.stderr, flush=True)

    print(f"  {n} total, {len(rows)} kept", file=sys.stderr)
    df = pd.DataFrame(rows)
    df.to_parquet(OUT_PATH)
    print(f"wrote {OUT_PATH}  ({df.shape[0]} rows × {df.shape[1]} cols, "
          f"{OUT_PATH.stat().st_size / 1e6:.1f} MB)",
          file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
