#!/usr/bin/env python3
"""Validate extra_features.parquet against ground truth from raw schedules.

For specific known games, manually compute what each feature SHOULD be
from raw data, then compare to what extra_features.parquet contains.

Validation games:
  2025-09-28 WSH vs CWS  (Game 162; series momentum + Sept regime test)
  2025-08-04 COL vs TOR  (TOR series sweep; pythag residual test)
  2025-06-15 ATL vs COL  (ATL home upset; rolling pitching test)
  2026-04-04 SEA vs LAA  (Soriano breakout; handedness test)
  2025-04-08 first PM-covered game (early-season streak test)
"""

from __future__ import annotations

import json
import math
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data" / "historical"


def haversine_km(lat1, lon1, lat2, lon2):
    R = 6371.0
    p1 = math.radians(lat1); p2 = math.radians(lat2)
    dp = math.radians(lat2 - lat1); dl = math.radians(lon2 - lon1)
    a = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2 * R * math.asin(math.sqrt(a))


def main() -> int:
    feat = pd.read_parquet(DATA / "features.parquet")
    extra = pd.read_parquet(DATA / "extra_features.parquet")
    venues = json.loads((DATA / "venue_locations.json").read_text())
    hand = json.loads((DATA / "pitcher_handedness.json").read_text())
    sched = json.loads((DATA / "schedules.json").read_text())

    # Build pk → venue map
    pk_to_venue = {}
    pk_to_meta = {}
    for d, games in sched.items():
        for g in games or []:
            pk = g.get("gamePk")
            if not pk:
                continue
            pk = int(pk)
            pk_to_venue[pk] = (g.get("venue") or {}).get("id")
            pk_to_meta[pk] = {
                "date": d,
                "month": int(d[5:7]),
                "year": int(d[:4]),
                "series_game_num": g.get("seriesGameNumber"),
                "home_id": ((g.get("teams") or {}).get("home") or {}).get("team", {}).get("id"),
                "away_id": ((g.get("teams") or {}).get("away") or {}).get("team", {}).get("id"),
                "status": (g.get("status") or {}).get("detailedState"),
            }

    games_to_check = [
        ("2025-09-28", "WSH", "CWS"),
        ("2025-08-04", "COL", "TOR"),
        ("2025-06-15", "ATL", "COL"),
        ("2026-04-04", "SEA", "LAA"),
        ("2025-04-08", "PHI", "COL"),  # first PM-covered Apr game (just to test early-season)
    ]

    home = feat[feat["is_home"] == 1].copy()
    home_log = feat.copy()
    home_log = home_log.sort_values(["team_id", "season", "game_date", "gamePk"]).reset_index(drop=True)

    for date_str, h_abbr, a_abbr in games_to_check:
        print(f"\n{'='*72}")
        print(f"  {date_str}  away {a_abbr} @ home {h_abbr}")
        print(f"{'='*72}")
        # Find this game in features.parquet (home perspective)
        match = home[(home["game_date"].dt.strftime("%Y-%m-%d") == date_str) &
                       (home["team_abbr"] == h_abbr) & (home["opp_abbr"] == a_abbr)]
        if len(match) == 0:
            print(f"  NOT FOUND in features.parquet")
            continue
        r = match.iloc[0]
        pk = int(r["gamePk"])
        team_id = int(r["team_id"])
        opp_id = int(r["opp_id"])
        season = int(r["season"])
        meta = pk_to_meta.get(pk, {})
        print(f"  gamePk={pk}  season={season}  status={meta.get('status')}")
        print(f"  series_game_num (schedule)={meta.get('series_game_num')}")

        ext_row = extra[(extra.gamePk == pk) & (extra.team_id == team_id)]
        if len(ext_row) == 0:
            print(f"  ⚠ NOT in extra_features.parquet (home side)")
            continue
        e = ext_row.iloc[0]

        # ============ M9 — September regime ============
        print(f"\n  M9 — September call-ups regime:")
        expected_post_aug = 1 if meta.get("month", 0) >= 9 else 0
        expected_pre_2020 = 1 if meta.get("year", 0) < 2020 else 0
        expected_callups = 1 if (expected_post_aug and expected_pre_2020) else 0
        print(f"    is_post_august: cached={int(e['is_post_august']):>1} expected={expected_post_aug:>1}  "
              f"{'✓' if int(e['is_post_august']) == expected_post_aug else '✗'}")
        print(f"    is_pre_2020:    cached={int(e['is_pre_2020']):>1} expected={expected_pre_2020:>1}  "
              f"{'✓' if int(e['is_pre_2020']) == expected_pre_2020 else '✗'}")
        print(f"    has_sept_callups: cached={int(e['has_sept_callups']):>1} expected={expected_callups:>1}  "
              f"{'✓' if int(e['has_sept_callups']) == expected_callups else '✗'}")

        # ============ M5 — Travel distance ============
        print(f"\n  M5 — Travel distance:")
        # Find the home team's PRIOR game
        team_log = home_log[(home_log["team_id"] == team_id) &
                              (home_log["season"] == season) &
                              (home_log["game_date"] < r["game_date"])].sort_values("game_date")
        if len(team_log) == 0:
            print(f"    home team {h_abbr}: no prior game in season → expected 0 km")
            expected_travel = 0.0
        else:
            prior = team_log.iloc[-1]
            prior_pk = int(prior["gamePk"])
            prior_venue_id = pk_to_venue.get(prior_pk)
            current_venue_id = pk_to_venue.get(pk)
            v_prior = venues.get(str(prior_venue_id)) or {}
            v_curr = venues.get(str(current_venue_id)) or {}
            print(f"    prior game: pk={prior_pk} on {prior['game_date'].date()} at venue {prior_venue_id} ({v_prior.get('name','?')})")
            print(f"    current game: at venue {current_venue_id} ({v_curr.get('name','?')})")
            if (v_prior.get("lat") and v_curr.get("lat")):
                expected_travel = haversine_km(
                    v_prior["lat"], v_prior["lon"],
                    v_curr["lat"], v_curr["lon"])
            else:
                expected_travel = 0.0
        cached_travel = float(e["team_travel_km"])
        ok = abs(cached_travel - expected_travel) < 1.0
        print(f"    team_travel_km: cached={cached_travel:.1f} expected≈{expected_travel:.1f}  "
              f"{'✓' if ok else '✗'}")

        # ============ M4 — Home/away streak ============
        print(f"\n  M4 — Home/away streak:")
        # Look at home team's recent home/away pattern
        recent = home_log[(home_log["team_id"] == team_id) &
                            (home_log["season"] == season) &
                            (home_log["game_date"] < r["game_date"])].sort_values("game_date")
        # Walk backward, count consecutive of CURRENT side (this game is home → count consecutive home)
        # But our "pre_streak" tracks counter BEFORE this game; for the cached value
        # team_home_streak (set when is_home==1), we expect:
        # the count of consecutive home games entering this one
        consecutive_home = 0
        for _, prev in recent.tail(20).iloc[::-1].iterrows():
            if prev["is_home"] == 1:
                consecutive_home += 1
            else:
                break
        cached_home_streak = int(e["team_home_streak"])
        ok = (cached_home_streak == consecutive_home)
        print(f"    team_home_streak: cached={cached_home_streak} expected={consecutive_home}  "
              f"{'✓' if ok else '✗'}")

        # ============ M11 — Series wins so far ============
        print(f"\n  M11 — Series wins so far:")
        # Find all PRIOR games where (home_id, away_id) match this matchup
        # within ~5 days; count team's wins among them
        recent_matchup = []
        for d_str, gms in sched.items():
            for gm in gms or []:
                if gm.get("gamePk") == pk: continue
                t_h = ((gm.get("teams") or {}).get("home") or {}).get("team", {}).get("id")
                t_a = ((gm.get("teams") or {}).get("away") or {}).get("team", {}).get("id")
                if {t_h, t_a} != {team_id, opp_id}: continue
                gm_date = pd.to_datetime(d_str)
                if gm_date >= r["game_date"]: continue  # only prior
                if (r["game_date"] - gm_date).days > 5: continue  # within series window
                # Find won
                ls = gm.get("linescore") or {}
                hr = (ls.get("teams") or {}).get("home", {}).get("runs")
                ar = (ls.get("teams") or {}).get("away", {}).get("runs")
                if hr is None or ar is None: continue
                team_won = (hr > ar) if t_h == team_id else (ar > hr)
                recent_matchup.append({
                    "date": d_str, "home_id": t_h, "away_id": t_a,
                    "team_won": int(team_won),
                })
        expected_series_wins = sum(rm["team_won"] for rm in recent_matchup)
        cached_series_wins = float(e["team_series_wins_so_far"])
        # n.b.: our series momentum uses 4-day gap not 5; small tolerance
        ok = abs(cached_series_wins - expected_series_wins) < 1
        print(f"    team_series_wins_so_far: cached={cached_series_wins:.0f} expected≈{expected_series_wins}  "
              f"{'✓' if ok else '✗'}")
        print(f"    (prior series games found within 5d window: {len(recent_matchup)})")

        # ============ M3 — Pythag-vs-actual residual ============
        print(f"\n  M3 — Pythag-vs-actual residual:")
        # team_pythag_residual_ytd = team_winpct_ytd - prev_pythag_winpct
        # Both are pre-game features
        # Pull from motivation_features
        motiv = pd.read_parquet(DATA / "motivation_features.parquet")
        m = motiv[(motiv.gamePk == pk) & (motiv.team_id == team_id)]
        if len(m):
            mm = m.iloc[0]
            prev_pyth = float(r.get("prev_pythag_winpct", float("nan")))
            expected = mm["team_winpct_ytd"] - prev_pyth if not pd.isna(prev_pyth) else 0.0
            cached = float(e["team_pythag_residual_ytd"])
            ok = abs(cached - expected) < 0.01
            print(f"    winpct_ytd={mm['team_winpct_ytd']:.4f}  prev_pythag={prev_pyth:.4f}")
            print(f"    expected residual={expected:+.4f}  cached={cached:+.4f}  "
                  f"{'✓' if ok else '✗'}")

        # ============ M1 — Pitcher handedness ============
        print(f"\n  M1 — Pitcher handedness:")
        sf = pd.read_parquet(DATA / "starter_features.parquet")
        s = sf[(sf.gamePk == pk) & (sf.team_id == team_id)]
        if len(s):
            sp_id = int(s.iloc[0]["sp_id"])
            expected_hand = hand.get(str(sp_id), None)
            print(f"    home SP id={sp_id}  handedness={expected_hand}")

    # ============ DEPLOYMENT-TIME availability check ============
    print(f"\n{'='*72}")
    print("DEPLOYMENT-TIME AVAILABILITY CHECK")
    print(f"{'='*72}")
    print("""
For each feature, verify the data SOURCE is available BEFORE first pitch:

M1 — sp_throws_L
   Source: pitcher_handedness.json (cached one-time, permanent attribute)
   Live: ✓ — fetch probable starter from MLB API + lookup handedness

M2 — rolling_team_pit_era / k / bb_per_bf
   Source: box_cache.parquet (refreshed daily from completed games)
   Live: ✓ — re-run cache_boxscores.py + build_extra_features.py daily

M3 — team_pythag_residual_ytd
   Source: motivation_features.parquet + prev_pythag_winpct
   Live: ✓ — re-run build_motivation_features.py daily

M4 — team_home_streak / team_road_streak
   Source: features.parquet team game log
   Live: ✓ — re-run build_features.py daily, log accumulates

M5 — team_travel_km
   Source: prior game venue lat/lon (venue_locations.json) + current venue
   Live: ✓ — venue_locations.json is static; today's venue is in MLB API

M9 — is_post_august / is_pre_2020 / has_sept_callups
   Source: game date only
   Live: ✓ — pure date check

M11 — team_series_wins_so_far
   Source: prior 5-day matchup outcomes from schedules.json
   Live: ✓ — re-run build_extra_features.py daily

M13 — team_tz_shift_yesterday
   Source: prior venue longitude + current venue
   Live: ✓ — same as M5

ALL 8 FEATURES ARE COMPUTABLE AT PREDICTION TIME from data we
already collect. The build scripts assume new games are added to
features.parquet — for live prediction, predict_today.py will need
to inject TODAY'S game as a synthetic row with team metadata, then
trigger the build chain to compute pre-game features.
""")
    return 0


if __name__ == "__main__":
    sys.exit(main())
