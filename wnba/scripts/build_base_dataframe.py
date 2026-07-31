#!/usr/bin/env python3
"""Build the base per-game dataframe for WNBA.

Inputs:
  data/historical/scoreboards.json     — ESPN scoreboards by date (phase 1)
  data/historical/espn_summaries.json  — ESPN boxscores per game (phase 2)

Output:
  data/historical/games.parquet
  Two rows per game (one for each team's home/away perspective), with:
    - gamePk, season, game_date (ET), is_home
    - team_id, team_abbr, opp_id, opp_abbr
    - won (0/1, this team's outcome) — for training label
    - Final score + box stats (FGM/A, 3PM/A, FTM/A, OREB, DREB, AST, STL,
      BLK, TOV, pts_paint, pts_fb)
    - Estimated possessions + net_rating proxy

Box stats parsed from ESPN's team-level boxscore.statistics blob.

For home-only Benter modeling we filter to is_home==1 downstream; the
two-row format here is more convenient for later EWMA rolling joins
since you can group by team_id and walk through games in order.

Filters applied:
  - Only games where both competitors are WNBA teams (drop Olympic /
    exhibition / international friendlies which ESPN's WNBA endpoint
    includes — e.g. CHINA, BRZL, NIGER, USA, WNBASTARS).
  - Only regular-season tagged games (g.season.slug == 'regular-season').
  - Only games with status 'Final' (skip in-progress / postponed).
"""
from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone, timedelta
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data" / "historical"
SCOREBOARDS_PATH = DATA / "scoreboards.json"
SUMMARIES_PATH = DATA / "espn_summaries.json"
OUT_PATH = DATA / "games.parquet"

# The 15 current WNBA franchises. Used to filter out Olympic and
# exhibition games which ESPN co-mingles into the wnba/scoreboard feed.
WNBA_ABBRS = {
    "ATL", "CHI", "CON", "DAL", "GS", "IND", "LA", "LV",
    "MIN", "NY", "PHX", "POR", "SEA", "TOR", "WSH",
}

# WNBA season runs May-Sept (Oct for playoffs). Bucket games to a season
# year using the year of the game date (all WNBA games happen in the
# same calendar year, unlike NBA's Oct-Apr cross-year season).


def _parse_box_stats(team_box: dict) -> dict:
    """Extract numeric box stats from ESPN's boxscore.teams[].statistics list."""
    out = {
        "fgm": 0, "fga": 0, "fg3m": 0, "fg3a": 0, "ftm": 0, "fta": 0,
        "oreb": 0, "dreb": 0, "treb": 0,
        "ast": 0, "stl": 0, "blk": 0, "tov": 0,
        "pf": 0, "pts_paint": 0, "pts_fb": 0,
    }
    for s in (team_box.get("statistics") or []):
        name = s.get("name") or ""
        dv = s.get("displayValue") or ""
        try:
            if name == "fieldGoalsMade-fieldGoalsAttempted":
                m, a = dv.split("-")
                out["fgm"], out["fga"] = int(m), int(a)
            elif name == "threePointFieldGoalsMade-threePointFieldGoalsAttempted":
                m, a = dv.split("-")
                out["fg3m"], out["fg3a"] = int(m), int(a)
            elif name == "freeThrowsMade-freeThrowsAttempted":
                m, a = dv.split("-")
                out["ftm"], out["fta"] = int(m), int(a)
            elif name == "offensiveRebounds":
                out["oreb"] = int(dv)
            elif name == "defensiveRebounds":
                out["dreb"] = int(dv)
            elif name == "totalRebounds":
                out["treb"] = int(dv)
            elif name == "assists":
                out["ast"] = int(dv)
            elif name == "steals":
                out["stl"] = int(dv)
            elif name == "blocks":
                out["blk"] = int(dv)
            elif name == "totalTurnovers":
                out["tov"] = int(dv)
            elif name == "fouls":
                out["pf"] = int(dv)
            elif name == "pointsInPaint":
                out["pts_paint"] = int(dv)
            elif name == "fastBreakPoints":
                out["pts_fb"] = int(dv)
        except (ValueError, AttributeError):
            pass
    return out


def _is_regular_season(sb_event: dict) -> bool:
    """ESPN's scoreboards.json events have season.slug set."""
    season = sb_event.get("season") or {}
    return season.get("slug") == "regular-season"


def _estimate_possessions(home_box: dict, away_box: dict) -> float:
    """Standard possessions formula (Oliver):
       Poss = 0.5 * ((FGA + 0.4*FTA - 1.07*(OREB/(OREB+oppDREB))*(FGA-FGM) + TOV)
                     + (oppFGA + 0.4*oppFTA - 1.07*(oppOREB/(oppOREB+DREB))*(oppFGA-oppFGM) + oppTOV))

    A symmetric estimate using both teams' box scores; the home and away
    games share the same possession count by definition.
    """
    h_oreb_pct = home_box["oreb"] / max(home_box["oreb"] + away_box["dreb"], 1)
    a_oreb_pct = away_box["oreb"] / max(away_box["oreb"] + home_box["dreb"], 1)
    p_h = (home_box["fga"] + 0.4 * home_box["fta"]
              - 1.07 * h_oreb_pct * (home_box["fga"] - home_box["fgm"])
              + home_box["tov"])
    p_a = (away_box["fga"] + 0.4 * away_box["fta"]
              - 1.07 * a_oreb_pct * (away_box["fga"] - away_box["fgm"])
              + away_box["tov"])
    return 0.5 * (p_h + p_a)


def build():
    sb = json.loads(SCOREBOARDS_PATH.read_text())
    sm = json.loads(SUMMARIES_PATH.read_text()) if SUMMARIES_PATH.exists() else {}
    print(f"scoreboards: {len(sb)} dates, summaries: {len(sm)} games",
              file=sys.stderr)

    rows = []
    skipped = {"nonwnba": 0, "exhibition": 0, "not_final": 0,
                  "no_box": 0, "missing_score": 0}
    for date_str, events in sb.items():
        for ev in events or []:
            comp = (ev.get("competitions") or [{}])[0]
            competitors = comp.get("competitors") or []
            if len(competitors) != 2:
                continue
            home = next((c for c in competitors if c.get("homeAway") == "home"), None)
            away = next((c for c in competitors if c.get("homeAway") == "away"), None)
            if not (home and away):
                continue
            h_abbr = ((home.get("team") or {}).get("abbreviation") or "").upper()
            a_abbr = ((away.get("team") or {}).get("abbreviation") or "").upper()
            if h_abbr not in WNBA_ABBRS or a_abbr not in WNBA_ABBRS:
                skipped["nonwnba"] += 1
                continue
            if not _is_regular_season(ev):
                skipped["exhibition"] += 1
                continue
            status = (ev.get("status") or {}).get("type", {}).get("description")
            # For SCHEDULED/Pre-Game games (future), keep the placeholder
            # row so today's predict can resolve features. Box stats will
            # be NaN and won will be NaN — downstream feature builders
            # (rolling, KF, prev-season) only look at PRIOR games anyway.
            is_future = status in ("Scheduled", "Pre-Game", "Postponed")
            if status != "Final" and not is_future:
                skipped["not_final"] += 1
                continue
            try:
                h_score = int(home.get("score")) if not is_future else None
                a_score = int(away.get("score")) if not is_future else None
                if h_score is None and not is_future:
                    skipped["missing_score"] += 1
                    continue
            except (TypeError, ValueError):
                if is_future:
                    h_score = a_score = None
                else:
                    skipped["missing_score"] += 1
                    continue

            gid = str(ev.get("id") or "")
            summary = sm.get(gid)
            if summary is None or not (summary.get("boxscore") or {}).get("teams"):
                skipped["no_box"] += 1
                # Still emit basic rows (no box stats) so the schedule is
                # complete — features that depend on box stats will be NaN.
                box_h = box_a = None
            else:
                bts = summary["boxscore"]["teams"]
                # Locate by homeAway tag inside boxscore.teams
                h_box = next((t for t in bts if t.get("homeAway") == "home"), None)
                a_box = next((t for t in bts if t.get("homeAway") == "away"), None)
                box_h = _parse_box_stats(h_box) if h_box else None
                box_a = _parse_box_stats(a_box) if a_box else None

            poss = (_estimate_possessions(box_h, box_a)
                       if (box_h and box_a) else None)
            pace40 = None  # filled later when game duration is known

            common = {
                "gamePk": gid,
                "season": int(date_str[:4]),
                "game_date": date_str,
                "h_abbr": h_abbr, "a_abbr": a_abbr,
                "h_team_id": int((home.get("team") or {}).get("id") or 0),
                "a_team_id": int((away.get("team") or {}).get("id") or 0),
                "h_score": h_score, "a_score": a_score,
                "possessions": poss,
            }
            # Two rows: home perspective and away perspective.
            for is_home, team_box, opp_box, team_abbr, team_id, opp_abbr, opp_id, team_score, opp_score in [
                (1, box_h, box_a, h_abbr, common["h_team_id"], a_abbr, common["a_team_id"], h_score, a_score),
                (0, box_a, box_h, a_abbr, common["a_team_id"], h_abbr, common["h_team_id"], a_score, h_score),
            ]:
                won = None
                if team_score is not None and opp_score is not None:
                    won = int(team_score > opp_score)
                row = {
                    **{k: common[k] for k in ("gamePk", "season", "game_date", "possessions")},
                    "is_home": is_home,
                    "team_abbr": team_abbr, "team_id": team_id,
                    "opp_abbr": opp_abbr, "opp_id": opp_id,
                    "team_score": team_score, "opp_score": opp_score,
                    "won": won,
                }
                if team_box:
                    for k, v in team_box.items():
                        row[k] = v
                    # eFG% = (FGM + 0.5*3PM) / FGA
                    fga = team_box["fga"]
                    if fga > 0:
                        row["efg_pct"] = (team_box["fgm"] + 0.5 * team_box["fg3m"]) / fga
                        row["ts_pct"] = team_score / (2 * (fga + 0.44 * team_box["fta"])) if (fga + 0.44 * team_box["fta"]) > 0 else None
                        row["tov_rate"] = team_box["tov"] / (poss if poss else 1)
                        row["oreb_pct"] = team_box["oreb"] / max(team_box["oreb"] + opp_box["dreb"], 1) if opp_box else None
                rows.append(row)

    df = pd.DataFrame(rows)
    df["game_date"] = pd.to_datetime(df["game_date"])
    df = df.sort_values(["game_date", "gamePk", "is_home"], ascending=[True, True, False]).reset_index(drop=True)

    # Add per-100-possessions ratings (only when possessions available)
    has_poss = df.possessions.notna() & (df.possessions > 0)
    df["off_rtg"] = float("nan")
    df["def_rtg"] = float("nan")
    df.loc[has_poss, "off_rtg"] = (df.team_score / df.possessions * 100).where(has_poss)
    df.loc[has_poss, "def_rtg"] = (df.opp_score / df.possessions * 100).where(has_poss)
    df["net_rtg"] = df["off_rtg"] - df["def_rtg"]

    df.to_parquet(OUT_PATH, index=False)
    print(f"wrote {OUT_PATH}: {len(df)} rows ({df['gamePk'].nunique()} games)",
              file=sys.stderr)
    print(f"  skipped: {skipped}", file=sys.stderr)
    print(f"  has_box: {has_poss.sum()}  no_box: {(~has_poss).sum()}",
              file=sys.stderr)
    print(f"  games by season:",
              df.groupby('season').gamePk.nunique().to_dict(),
              file=sys.stderr)
    return df


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.parse_args()
    build()
    return 0


if __name__ == "__main__":
    sys.exit(main())
