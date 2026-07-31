#!/usr/bin/env python3
"""Tier-1 + extras feature builder.

Single output parquet: mlb/data/historical/extra_features.parquet
Columns added per (gamePk, team_id):

M2 — Team rolling pitching staff (full-staff, EWMA half-life=15):
  team_rolling_team_era         (team's pitching ERA, leak-free EWMA)
  team_rolling_team_whip        (note: WHIP not in box_cache; uses BB/BF)
  team_rolling_team_k_per_bf
  team_rolling_team_bb_per_bf
  + opp_ versions

M3 — Pythag-vs-actual residual (current-season pace minus ytd Pythag):
  team_pythag_resid_ytd         winpct_ytd - pythag_ytd

M4 — Home/away streak (consecutive home/road games):
  team_home_streak              consecutive home games entering this game
  team_road_streak              consecutive road games entering this game

M5 — Travel distance (km from prior venue):
  team_travel_km                great-circle distance from prior game venue
  team_travel_km_l3            3-game rolling sum

M9 — September call-ups regime indicator:
  is_post_august                1 if month >= 9
  is_pre_2020                   1 if year < 2020 (40-man Sept expansion)
  has_sept_callups              is_post_august AND is_pre_2020

M11 — Within-series momentum:
  team_series_wins_so_far       wins by team in this series PRIOR to this game

M13 — Time-zone diff from yesterday's game (jet-lag proxy):
  team_tz_shift_yesterday        current venue UTC offset minus yesterday's

M1 (handedness) is added via separate add_handedness_features() helper
that reads pitcher_handedness.json directly.

All features are leak-free by construction — only prior-game data used.
"""

from __future__ import annotations

import json
import math
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data" / "historical"
OUT_PATH = DATA / "extra_features.parquet"

EWMA_HL = 15


def haversine_km(lat1, lon1, lat2, lon2):
    R = 6371.0
    p1 = math.radians(lat1); p2 = math.radians(lat2)
    dp = math.radians(lat2 - lat1); dl = math.radians(lon2 - lon1)
    a = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2 * R * math.asin(math.sqrt(a))


def venue_tz_offset_hours(lon):
    """Approximate UTC offset from longitude (15° per hour)."""
    if lon is None or pd.isna(lon):
        return 0.0
    return float(lon) / 15.0


def main() -> int:
    box = pd.read_parquet(DATA / "box_cache.parquet")
    feat = pd.read_parquet(DATA / "features.parquet")
    venues_path = DATA / "venue_locations.json"
    venues = json.loads(venues_path.read_text()) if venues_path.exists() else {}

    # Schedule per gamePk for venue + date
    sched = json.loads((DATA / "schedules.json").read_text())
    pk_to_venue = {}
    for d, games in sched.items():
        for g in games or []:
            pk = g.get("gamePk")
            v = (g.get("venue") or {}).get("id")
            if pk and v:
                pk_to_venue[int(pk)] = int(v)

    # =========================================================================
    # Build per-team game log for streaks + travel
    # =========================================================================
    # We need: per (team, season) chronological list of (gamePk, date, is_home,
    # venue_id) so we can derive streaks and travel from prior rows.
    home = feat[feat["is_home"] == 1].copy()
    home["venue_id"] = home["gamePk"].map(pk_to_venue)
    home["lat"] = home["venue_id"].astype(str).map(
        lambda v: (venues.get(v) or {}).get("lat")).astype(float)
    home["lon"] = home["venue_id"].astype(str).map(
        lambda v: (venues.get(v) or {}).get("lon")).astype(float)

    # Stack home/away rows for per-team game log (each game contributes 2 rows)
    home_rows = home[["gamePk", "game_date", "season", "team_id", "team_abbr",
                       "venue_id", "lat", "lon"]].copy()
    home_rows["is_home"] = 1
    away = feat[feat["is_home"] == 0].copy()
    away["venue_id"] = away["gamePk"].map(pk_to_venue)
    away["lat"] = away["venue_id"].astype(str).map(
        lambda v: (venues.get(v) or {}).get("lat")).astype(float)
    away["lon"] = away["venue_id"].astype(str).map(
        lambda v: (venues.get(v) or {}).get("lon")).astype(float)
    away_rows = away[["gamePk", "game_date", "season", "team_id", "team_abbr",
                       "venue_id", "lat", "lon"]].copy()
    away_rows["is_home"] = 0

    log = pd.concat([home_rows, away_rows], ignore_index=True)
    log = log.sort_values(["team_id", "season", "game_date", "gamePk"]).reset_index(drop=True)

    # M4 — home/away streaks (consecutive run entering this row)
    # Group by team+season, walk chronologically
    log["prev_is_home"] = log.groupby(["team_id", "season"])["is_home"].shift(1)
    # Streak counter: reset when home/away changes; otherwise +1
    streaks = []
    last_team = None
    last_was_home = None
    streak_count = 0
    for _, r in log.iterrows():
        if (r["team_id"], r["season"]) != last_team:
            streak_count = 0
            last_team = (r["team_id"], r["season"])
            last_was_home = None
        # The streak entering this game is "consecutive of same kind so far"
        # We track it BEFORE this game's home/away
        streaks.append(streak_count if last_was_home == r["is_home"] else 0)
        if last_was_home == r["is_home"]:
            streak_count += 1
        else:
            streak_count = 1
            last_was_home = int(r["is_home"])
    log["pre_streak"] = streaks
    # Decompose: home streak (only if currently entering home), road streak (vice versa)
    log["team_home_streak"] = np.where(log["is_home"] == 1, log["pre_streak"], 0)
    log["team_road_streak"] = np.where(log["is_home"] == 0, log["pre_streak"], 0)

    # M5 — travel distance (km) from prior game's venue
    log["prev_lat"] = log.groupby(["team_id", "season"])["lat"].shift(1)
    log["prev_lon"] = log.groupby(["team_id", "season"])["lon"].shift(1)

    def _travel(r):
        if pd.isna(r["prev_lat"]) or pd.isna(r["prev_lon"]):
            return 0.0
        if pd.isna(r["lat"]) or pd.isna(r["lon"]):
            return 0.0
        return haversine_km(r["prev_lat"], r["prev_lon"], r["lat"], r["lon"])
    log["team_travel_km"] = log.apply(_travel, axis=1)
    log["team_travel_km_l3"] = (
        log.groupby(["team_id", "season"])["team_travel_km"]
            .transform(lambda s: s.shift(1).rolling(window=3, min_periods=1).sum())
            .fillna(0.0))

    # M13 — time-zone diff from yesterday's game (proxy via longitude-based UTC offset)
    log["tz_offset"] = log["lon"].apply(venue_tz_offset_hours)
    log["prev_tz_offset"] = log.groupby(["team_id", "season"])["tz_offset"].shift(1)
    log["team_tz_shift_yesterday"] = (
        log["tz_offset"] - log["prev_tz_offset"]).fillna(0.0)

    # =========================================================================
    # M2 — Team rolling pitching staff
    # =========================================================================
    # Use box_cache: we have home_pit_era, home_pit_strikeOuts, etc.
    # Build per-team game log of pitching stats (home perspective rows + away)
    box["home_pit_k_per_bf"] = box["home_pit_strikeOuts"] / box["home_pit_battersFaced"].replace(0, np.nan) if "home_pit_battersFaced" in box.columns else np.nan
    box["home_pit_bb_per_bf"] = box["home_pit_baseOnBalls"] / box["home_pit_battersFaced"].replace(0, np.nan) if "home_pit_battersFaced" in box.columns else np.nan
    box["away_pit_k_per_bf"] = box["away_pit_strikeOuts"] / box["away_pit_battersFaced"].replace(0, np.nan) if "away_pit_battersFaced" in box.columns else np.nan
    box["away_pit_bb_per_bf"] = box["away_pit_baseOnBalls"] / box["away_pit_battersFaced"].replace(0, np.nan) if "away_pit_battersFaced" in box.columns else np.nan
    # Note: box_cache may not have battersFaced; use atBats as approximation if missing
    if "home_pit_battersFaced" not in box.columns:
        # Approximate via batting outs
        for side in ("home", "away"):
            bf_proxy = (box[f"{side}_bat_atBats"]
                          + box.get(f"{side}_pit_baseOnBalls", 0))
            box[f"{side}_pit_k_per_bf"] = box.get(f"{side}_pit_strikeOuts") / bf_proxy.replace(0, np.nan)
            box[f"{side}_pit_bb_per_bf"] = box.get(f"{side}_pit_baseOnBalls") / bf_proxy.replace(0, np.nan)

    # Stack per-team pitching: when team is HOME, their pitching stats are home_pit_*
    # When team is AWAY, their pitching stats are away_pit_*
    # Get list of teams per (gamePk) by joining with feat
    feat_min = feat[["gamePk", "team_id", "is_home", "season", "game_date"]].drop_duplicates()
    # Build team pitching per game
    rows = []
    for _, r in feat_min.iterrows():
        side = "home" if r["is_home"] == 1 else "away"
        b = box[box["gamePk"] == r["gamePk"]]
        if len(b) == 0:
            continue
        b = b.iloc[0]
        rows.append({
            "gamePk": r["gamePk"], "team_id": r["team_id"],
            "season": r["season"], "game_date": r["game_date"],
            "team_pit_era": b.get(f"{side}_pit_era", np.nan),
            "team_pit_k_per_bf": b.get(f"{side}_pit_k_per_bf", np.nan),
            "team_pit_bb_per_bf": b.get(f"{side}_pit_bb_per_bf", np.nan),
        })
    pit_log = pd.DataFrame(rows)
    pit_log = pit_log.sort_values(["team_id", "season", "game_date", "gamePk"]).reset_index(drop=True)

    # EWMA shift+rolling — leak-free
    grp = pit_log.groupby(["team_id", "season"])
    for col in ["team_pit_era", "team_pit_k_per_bf", "team_pit_bb_per_bf"]:
        new_col = "rolling_" + col
        pit_log[new_col] = grp[col].transform(
            lambda s: s.shift(1).ewm(halflife=EWMA_HL, min_periods=1).mean())

    # =========================================================================
    # M3 — Pythag-vs-actual ytd (ytd actual W% minus current-season Pythag)
    # =========================================================================
    # We have team_winpct_ytd and team_run_diff_ytd from motivation_features
    motiv = pd.read_parquet(DATA / "motivation_features.parquet")[[
        "gamePk", "team_id", "team_winpct_ytd", "team_run_diff_ytd",
        "team_wins_ytd", "team_losses_ytd",
    ]]
    # Compute current-season Pythag from win/loss history... actually run_diff_ytd
    # is sum of (rs-ra) so we need RS and RA separately. We have run_diff_ytd.
    # Pythag from run differential is hard without RS/RA. Use a simplification:
    # pythag_winpct ≈ 0.5 + run_diff/games × 0.07 (Bill James approximation)
    # Or use: pythag_winpct = RS² / (RS² + RA²). We don't have RS/RA separately
    # in motivation_features. Skip the perfect Pythag and use a simpler residual:
    # team_pace_vs_500 = team_winpct_ytd - 0.5 (simpler, captures pace direction)
    # Plus the prev_pythag_winpct from features.parquet for prior expectation.

    motiv["team_pace_vs_500_ytd"] = motiv["team_winpct_ytd"] - 0.5
    # Residual vs prev-year Pythag: how much team is over/underperforming priors
    feat_keys = feat[["gamePk", "team_id", "prev_pythag_winpct"]].drop_duplicates()
    motiv = motiv.merge(feat_keys, on=["gamePk", "team_id"], how="left")
    motiv["team_pythag_residual_ytd"] = (
        motiv["team_winpct_ytd"] - motiv["prev_pythag_winpct"]).fillna(0.0)

    # =========================================================================
    # M9 — September call-ups / season-stage indicators
    # =========================================================================
    # Build per (gamePk) flags
    sched_meta = []
    for d, games in sched.items():
        for g in games or []:
            pk = g.get("gamePk")
            if pk:
                year = int(d[:4])
                month = int(d[5:7])
                day = int(d[8:10])
                # T4.19 — days since aug-1 trade deadline (negative pre-deadline)
                from datetime import date as _date
                deadline = _date(year, 8, 1)
                game_d = _date(year, month, day)
                days_since_deadline = (game_d - deadline).days
                sched_meta.append({
                    "gamePk": int(pk),
                    "is_post_august": 1 if month >= 9 else 0,
                    "is_pre_2020": 1 if year < 2020 else 0,
                    "has_sept_callups": 1 if (month >= 9 and year < 2020) else 0,
                    # T4.20 — defensive shifts banned from start of 2023 season
                    "is_post_shift_ban": 1 if year >= 2023 else 0,
                    # T4.19 — distance from aug-1 trade deadline
                    "days_since_trade_deadline": days_since_deadline,
                })
    sched_df = pd.DataFrame(sched_meta).drop_duplicates("gamePk")

    # =========================================================================
    # M11 — within-series momentum (wins by team prior to this game in series)
    # =========================================================================
    # Use seriesGameNumber + matchup-tag per series. A series is identified by
    # (date_window, away_id, home_id). For each game we count how many of the
    # PRIOR games in this series the team won.
    # Reuse home_rows + away_rows but with seriesGameNumber from schedules.
    series_meta = []
    for d, games in sched.items():
        for g in games or []:
            pk = g.get("gamePk")
            if not pk: continue
            sgn = int(g.get("seriesGameNumber") or 1)
            home_id = ((g.get("teams") or {}).get("home") or {}).get("team", {}).get("id")
            away_id = ((g.get("teams") or {}).get("away") or {}).get("team", {}).get("id")
            series_meta.append({
                "gamePk": int(pk),
                "series_game_num": sgn,
                "home_id": home_id, "away_id": away_id,
            })
    series_df = pd.DataFrame(series_meta).drop_duplicates("gamePk")
    # Merge with feat to get y for each team
    series_full = (feat[feat["is_home"] == 1][["gamePk", "team_id", "opp_id",
                                                 "won", "game_date", "season"]]
                     .copy())
    series_full = series_full.merge(series_df, on="gamePk", how="left")
    series_full = series_full.sort_values(["season", "home_id", "away_id",
                                             "game_date", "gamePk"]).reset_index(drop=True)
    # For each series-key (season, home_id+away_id sorted, date_proximity) count
    # prior wins by each team. Simpler: groupby (season, home_id, away_id).
    series_full["matchup_key"] = series_full[["home_id", "away_id"]].apply(
        lambda r: tuple(sorted([r["home_id"], r["away_id"]])), axis=1)
    series_full["matchup_key"] = series_full["matchup_key"].astype(str) + "|" + series_full["season"].astype(str)
    # Series identifier: sequential games of same matchup within ~5 days
    series_full = series_full.sort_values(["matchup_key", "game_date", "gamePk"])
    series_full["matchup_gap_days"] = (series_full.groupby("matchup_key")["game_date"]
                                          .diff().dt.days.fillna(0))
    series_full["new_series"] = (series_full["matchup_gap_days"] > 4).astype(int)
    series_full["series_id_num"] = series_full.groupby("matchup_key")["new_series"].cumsum()
    series_full["series_id"] = series_full["matchup_key"] + "|" + series_full["series_id_num"].astype(str)
    # Prior wins by each team within series
    series_full["home_team_wins_in_series_so_far"] = (
        series_full.groupby("series_id")["won"]
                   .transform(lambda s: s.shift(1).cumsum()).fillna(0))
    # Map back to per-(gamePk, team_id)
    series_full["away_team_wins_in_series_so_far"] = (
        series_full.groupby("series_id")
                   .cumcount()  # game number in series (0-indexed)
            - series_full["home_team_wins_in_series_so_far"])

    # =========================================================================
    # Final assembly: merge all components into one parquet keyed (gamePk, team_id)
    # =========================================================================
    streak_keep = log[["gamePk", "team_id", "team_home_streak", "team_road_streak",
                         "team_travel_km", "team_travel_km_l3",
                         "team_tz_shift_yesterday"]].drop_duplicates(["gamePk", "team_id"])
    pit_keep = pit_log[["gamePk", "team_id",
                          "rolling_team_pit_era", "rolling_team_pit_k_per_bf",
                          "rolling_team_pit_bb_per_bf"]]
    motiv_keep = motiv[["gamePk", "team_id",
                          "team_pace_vs_500_ytd", "team_pythag_residual_ytd"]]

    out = streak_keep.merge(pit_keep, on=["gamePk", "team_id"], how="left")
    out = out.merge(motiv_keep, on=["gamePk", "team_id"], how="left")
    out = out.merge(sched_df, on="gamePk", how="left")
    # Series momentum is per-game, not per-(gamePk, team_id), so we need to
    # split by side
    series_home = series_full[["gamePk", "team_id", "home_team_wins_in_series_so_far"]].rename(
        columns={"home_team_wins_in_series_so_far": "team_series_wins_so_far"})
    out = out.merge(series_home, on=["gamePk", "team_id"], how="left")
    out["team_series_wins_so_far"] = out["team_series_wins_so_far"].fillna(0)

    # Coerce floats
    for c in ["rolling_team_pit_era", "rolling_team_pit_k_per_bf",
              "rolling_team_pit_bb_per_bf", "team_pace_vs_500_ytd",
              "team_pythag_residual_ytd", "team_travel_km",
              "team_travel_km_l3", "team_tz_shift_yesterday",
              "team_series_wins_so_far"]:
        if c in out.columns:
            out[c] = pd.to_numeric(out[c], errors="coerce").astype("float64")

    out.to_parquet(OUT_PATH, index=False)
    print(f"wrote {OUT_PATH}: {len(out)} rows × {len(out.columns)} cols",
          file=sys.stderr)
    print(f"\nfeature distributions (n_prior >= 30 not enforced — raw):",
          file=sys.stderr)
    for c in ["team_home_streak", "team_road_streak", "team_travel_km",
              "team_tz_shift_yesterday", "rolling_team_pit_era",
              "team_pace_vs_500_ytd", "team_pythag_residual_ytd",
              "is_post_august", "team_series_wins_so_far"]:
        if c in out.columns:
            s = out[c].astype(float)
            print(f"  {c:<32} mean={s.mean():.3f}  std={s.std():.3f}  NaN={s.isna().sum()}",
                  file=sys.stderr)
    return 0


def add_extra_features(df: pd.DataFrame) -> pd.DataFrame:
    """Merge extra_features.parquet onto df (team_id and opp_id sides)."""
    # Per-game flags (game-level, identical for both teams)
    PER_GAME_FLAGS = ("is_post_august", "is_pre_2020", "has_sept_callups",
                       "is_post_shift_ban", "days_since_trade_deadline")
    if not OUT_PATH.exists():
        out = df.copy()
        for c in ("team_home_streak", "team_road_streak", "team_travel_km",
                  "team_travel_km_l3", "team_tz_shift_yesterday",
                  "rolling_team_pit_era", "rolling_team_pit_k_per_bf",
                  "rolling_team_pit_bb_per_bf",
                  "team_pace_vs_500_ytd", "team_pythag_residual_ytd",
                  *PER_GAME_FLAGS,
                  "team_series_wins_so_far"):
            out[c] = float("nan")
            if c not in PER_GAME_FLAGS:
                out[f"opp_{c}"] = float("nan")
        return out
    ef = pd.read_parquet(OUT_PATH)
    # Per-game cols (same for both teams)
    pg_cols = [c for c in PER_GAME_FLAGS if c in ef.columns]
    per_game = ef[["gamePk"] + pg_cols].drop_duplicates("gamePk")
    # Per-team cols
    team_cols = [c for c in ef.columns if c not in ("gamePk", *PER_GAME_FLAGS)]
    team_view = ef[["gamePk", "team_id"] + [c for c in team_cols if c != "team_id"]]
    opp_view = ef[["gamePk", "team_id"] + [c for c in team_cols if c != "team_id"]].rename(
        columns={"team_id": "opp_id",
                 **{c: f"opp_{c}" for c in team_cols if c != "team_id"}})
    out = df.merge(per_game, on="gamePk", how="left")
    out = out.merge(team_view, on=["gamePk", "team_id"], how="left")
    out = out.merge(opp_view, on=["gamePk", "opp_id"], how="left")
    return out


def add_handedness_features(df: pd.DataFrame) -> pd.DataFrame:
    """M1 — pitcher handedness flags. Uses pitcher_handedness.json + the
    sp_id we already have via build_starter_features."""
    hand_path = DATA / "pitcher_handedness.json"
    if not hand_path.exists():
        out = df.copy()
        out["sp_throws_L"] = float("nan")
        out["opp_sp_throws_L"] = float("nan")
        return out
    hand = json.loads(hand_path.read_text())
    sf = pd.read_parquet(DATA / "starter_features.parquet")[["gamePk", "team_id", "sp_id"]]
    sf["sp_throws_L"] = sf["sp_id"].astype(str).map(
        lambda x: 1 if hand.get(x) == "L" else (0 if hand.get(x) == "R" else None))
    sf["sp_throws_L"] = pd.to_numeric(sf["sp_throws_L"], errors="coerce").astype("float64")
    out = df.merge(sf[["gamePk", "team_id", "sp_throws_L"]],
                    on=["gamePk", "team_id"], how="left")
    opp = sf.rename(columns={"team_id": "opp_id", "sp_throws_L": "opp_sp_throws_L"})[
        ["gamePk", "opp_id", "opp_sp_throws_L"]]
    out = out.merge(opp, on=["gamePk", "opp_id"], how="left")
    return out


if __name__ == "__main__":
    sys.exit(main())
