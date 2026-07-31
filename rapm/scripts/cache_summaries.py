#!/usr/bin/env python3
"""Stream-extract espn_summaries.json into slim parquet caches.

Why: espn_summaries.json grew past 3 GB and Python's json.loads() blows the
heap to 13+ GB on parse — both build_dataframe (compare_models.py) and
add_rapm_lineup_features (walk_forward.py) hit this. Streaming via ijson
keeps memory bounded by the per-game record (a few KB).

Outputs (all in data/historical/):
    plog_cache.parquet      — per (gid, date, pid, team, min, dnp,
                                  fgm, fga, ftm, fta, points, rebounds,
                                  assists, steals, blocks, turnovers)
                                  → drives rolling player game-score and
                                  rolling-10-min for rapm_lineup_impact.
    box_team_cache.parquet  — per (gid, team) team-level eFG% (from team
                                  boxscore.statistics) → drives rolling
                                  team eFG% rolling features.

After running this, compare_models.build_dataframe + walk_forward
.add_rapm_lineup_features are wired to read from these caches instead of
re-parsing the JSON.

Re-run after each fetch_historical pass.
"""

from __future__ import annotations

import sys
from datetime import datetime
from pathlib import Path

import ijson
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data" / "historical"
SRC = DATA / "espn_summaries.json"
OUT_PLOG = DATA / "plog_cache.parquet"
OUT_BOX = DATA / "box_team_cache.parquet"

MIN_DATE = "2018-09-01"  # broad: covers Benter's 5-yr training window


def to_int(s, default: int = 0) -> int:
    if s in (None, "", "-"):
        return default
    try:
        return int(s)
    except (TypeError, ValueError):
        try:
            return int(float(s))
        except (TypeError, ValueError):
            return default


def parse_ma(s):
    """Parse 'made-attempted' (e.g. '5-12'). Returns (made, attempted)."""
    if not s or "-" not in str(s):
        return 0, 0
    a, b = str(s).split("-", 1)
    return to_int(a), to_int(b)


def main() -> int:
    if not SRC.exists():
        print(f"missing {SRC}", file=sys.stderr)
        return 1

    print(f"streaming {SRC.name} ({SRC.stat().st_size / 1e9:.2f} GB) ...",
          file=sys.stderr)

    plog_rows: list[dict] = []
    box_rows: list[dict] = []
    n_games = n_skipped = 0

    with SRC.open("rb") as f:
        for gid, data in ijson.kvitems(f, ""):
            n_games += 1
            if n_games % 500 == 0:
                print(f"  {n_games} games scanned, "
                      f"{len(plog_rows):,} plog, {len(box_rows):,} team-box",
                      file=sys.stderr)
            if not data:
                n_skipped += 1
                continue
            hdr = data.get("header") or {}
            comp = (hdr.get("competitions") or [{}])[0]
            date_iso = comp.get("date")
            if not date_iso:
                n_skipped += 1
                continue
            try:
                d = datetime.fromisoformat(
                    str(date_iso).replace("Z", "+00:00")).date()
            except ValueError:
                n_skipped += 1
                continue
            if d.isoformat() < MIN_DATE:
                n_skipped += 1
                continue

            # Player-level box stats (plog)
            for tb in (data.get("boxscore", {}) or {}).get("players", []) or []:
                team = (tb.get("team") or {}).get("abbreviation")
                if not team:
                    continue
                for sg in tb.get("statistics") or []:
                    keys = sg.get("keys") or []
                    for ath in sg.get("athletes") or []:
                        a = ath.get("athlete") or {}
                        pid = a.get("id")
                        if not pid:
                            continue
                        stats = ath.get("stats") or []
                        if len(stats) < len(keys):
                            stats = stats + [None] * (len(keys) - len(stats))
                        # build dict by key for lookup; ESPN orders vary
                        sd = {k: v for k, v in zip(keys, stats)}
                        minutes = to_int(
                            sd.get("minutes")
                            or (stats[0] if stats else 0))
                        fgm, fga = parse_ma(
                            sd.get("fieldGoalsMade-fieldGoalsAttempted"))
                        ftm, fta = parse_ma(
                            sd.get("freeThrowsMade-freeThrowsAttempted"))
                        plog_rows.append({
                            "gid": str(gid),
                            "date": d,
                            "pid": str(pid),
                            "team": team,
                            "min": minutes,
                            "dnp": bool(ath.get("didNotPlay")),
                            "fgm": fgm, "fga": fga,
                            "ftm": ftm, "fta": fta,
                            "points": to_int(sd.get("points")),
                            "rebounds": to_int(sd.get("rebounds")),
                            "assists": to_int(sd.get("assists")),
                            "steals": to_int(sd.get("steals")),
                            "blocks": to_int(sd.get("blocks")),
                            "turnovers": to_int(sd.get("turnovers")),
                        })

            # Team-level box stats (eFG% inputs)
            for tb in (data.get("boxscore", {}) or {}).get("teams", []) or []:
                team = (tb.get("team") or {}).get("abbreviation")
                if not team:
                    continue
                stats = tb.get("statistics") or []
                fgm = fga = tpm = None
                for s in stats:
                    name = s.get("name") or ""
                    val = s.get("displayValue") or ""
                    if (name == "fieldGoalsMade-fieldGoalsAttempted"
                            and "-" in str(val)):
                        try:
                            a, b = str(val).split("-")
                            fgm, fga = int(a), int(b)
                        except (ValueError, TypeError):
                            pass
                    elif (name == "threePointFieldGoalsMade-"
                          "threePointFieldGoalsAttempted"
                          and "-" in str(val)):
                        try:
                            a, _ = str(val).split("-")
                            tpm = int(a)
                        except (ValueError, TypeError):
                            pass
                if fga and fgm is not None and tpm is not None and fga > 0:
                    box_rows.append({
                        "gid": str(gid),
                        "team": team,
                        "date": d,
                        "fgm": fgm, "fga": fga, "tpm": tpm,
                        "efg": (fgm + 0.5 * tpm) / fga,
                    })

    print(f"\nscanned {n_games} games, skipped {n_skipped}", file=sys.stderr)
    print(f"  plog rows:    {len(plog_rows):,}", file=sys.stderr)
    print(f"  box-team:     {len(box_rows):,}", file=sys.stderr)

    plog_df = pd.DataFrame(plog_rows)
    box_df = pd.DataFrame(box_rows)
    plog_df.to_parquet(OUT_PLOG, index=False)
    box_df.to_parquet(OUT_BOX, index=False)
    print(f"\nwrote {OUT_PLOG}: {OUT_PLOG.stat().st_size / 1e6:.1f} MB",
          file=sys.stderr)
    print(f"wrote {OUT_BOX}:  {OUT_BOX.stat().st_size / 1e6:.1f} MB",
          file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
