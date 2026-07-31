#!/usr/bin/env python3
"""Per (gamePk, team_id) lineup-aggregate PBP features.

Builds on the boxscore-streaming pattern of build_career_splits.py:
  1. Stream boxscores.json → (gamePk, team_id, batter_id) for the
     starting 9 (battingOrder ends in '00').
  2. Attach game_date / season / opp_sp_id from features.parquet.
  3. Join three per-batter tables:
     - bat_tracking_rolling.parquet (per asof_date) — bat speed L60d
     - mlb_rapm.parquet            (per prev_season) — batting RAPM
     - pitch_type_splits_batter.parquet (per prev_season) — xwOBA by pitch group
  4. Join opp_SP's pitch-mix from pitch_type_splits_pitcher.parquet
     to derive the matchup expected xwOBA.
  5. Aggregate across starting 9 → mean per (gamePk, team_id).

Output:
    data/historical/lineup_pbp_features.parquet
    columns:
      gamePk, team_id,
      lineup_bat_speed_mean, lineup_good_swing_pct,
      lineup_avg_batting_rapm,
      lineup_xwoba_vs_FB, lineup_xwoba_vs_BR, lineup_xwoba_vs_OS,
      lineup_expected_xwoba_vs_oppSP,   ← MATCHUP feature
      lineup_n_well_sampled             ← how many starters had ≥50 PA prev yr
"""
from __future__ import annotations
import json
import sys
from pathlib import Path

import ijson
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data" / "historical"
BOX_PATH = DATA / "boxscores.json"
FEATURES_PATH = DATA / "features.parquet"
BAT_TRACK_PATH = DATA / "bat_tracking_rolling.parquet"
RAPM_PATH = DATA / "mlb_rapm.parquet"
PT_BAT_PATH = DATA / "pitch_type_splits_batter.parquet"
PT_PIT_PATH = DATA / "pitch_type_splits_pitcher.parquet"
STARTER_FEATS_PATH = DATA / "starter_features.parquet"
OUT_PATH = DATA / "lineup_pbp_features.parquet"

MIN_PA_FOR_PITCH_TYPE = 50  # below this we don't trust per-batter splits


def _to_int(x, default=0):
    if x is None or x == "":
        return default
    try:
        return int(x)
    except (ValueError, TypeError):
        return default


def _stream_starters(box_path: Path):
    """Yield (gamePk, team_id, batter_id) for every game's starting 9."""
    with box_path.open("rb") as f:
        for gpk, gobj in ijson.kvitems(f, ""):
            try:
                gpk_i = int(gpk)
            except (TypeError, ValueError):
                continue
            teams = (gobj or {}).get("teams") or {}
            for side in ("home", "away"):
                t = teams.get(side) or {}
                team_id_raw = (t.get("team") or {}).get("id")
                if team_id_raw is None:
                    continue
                team_id = int(team_id_raw)
                pl = t.get("players") or {}
                for _, p in pl.items():
                    bat_order = str(p.get("battingOrder") or "")
                    # Starters have batting orders 100, 200, ..., 900
                    if not (len(bat_order) >= 3 and bat_order.endswith("00")
                              and bat_order != "0"):
                        continue
                    person = p.get("person") or {}
                    pid = person.get("id")
                    if pid is None:
                        continue
                    yield {"gamePk": gpk_i, "team_id": team_id,
                           "batter_id": int(pid)}


def main() -> int:
    # 1. Stream starters
    print(f"streaming starters from {BOX_PATH.name} "
          f"({BOX_PATH.stat().st_size/1e9:.1f} GB) ...", file=sys.stderr)
    rows = []
    for i, r in enumerate(_stream_starters(BOX_PATH), 1):
        rows.append(r)
        if i % 200_000 == 0:
            print(f"  {i:,} starter rows", file=sys.stderr)
    starters = pd.DataFrame(rows)
    print(f"  total: {len(starters):,} starter rows  "
          f"({starters['gamePk'].nunique()} games)", file=sys.stderr)

    # 2. Attach game_date + season from features.parquet
    feat = pd.read_parquet(FEATURES_PATH,
                              columns=["gamePk", "team_id", "opp_id",
                                       "game_date", "season"])
    feat["gamePk"] = feat["gamePk"].astype(int)
    feat["team_id"] = feat["team_id"].astype(int)
    feat["opp_id"] = feat["opp_id"].astype(int)
    feat["game_date"] = pd.to_datetime(feat["game_date"])
    tg = feat.drop_duplicates(["gamePk", "team_id"])
    starters = starters.merge(tg, on=["gamePk", "team_id"], how="inner")
    print(f"  after date join: {len(starters):,}", file=sys.stderr)

    # 3a. Bat-tracking as-of join (per asof_date < game_date)
    if BAT_TRACK_PATH.exists():
        bt = pd.read_parquet(BAT_TRACK_PATH)
        bt["asof_date"] = pd.to_datetime(bt["asof_date"])
        bt = bt.rename(columns={"batter_id": "batter_id"})
        bt = bt.sort_values("asof_date").reset_index(drop=True)
        s_sorted = starters.sort_values("game_date").reset_index()
        merged = pd.merge_asof(
            s_sorted, bt[["batter_id", "asof_date",
                            "bat_speed_mean", "bat_speed_p90",
                            "good_swing_pct"]],
            by="batter_id", left_on="game_date", right_on="asof_date",
            direction="backward", allow_exact_matches=False)
        starters = merged.set_index("index").loc[starters.index]
        bt_cov = starters["bat_speed_mean"].notna().sum()
        print(f"  bat-tracking coverage: {bt_cov}/{len(starters)} "
              f"({100*bt_cov/len(starters):.0f}%)", file=sys.stderr)

    # 3b. RAPM prev-season
    starters["prev_season"] = starters["season"] - 1
    rapm = pd.read_parquet(RAPM_PATH)
    rapm_bat = rapm[rapm["role"] == "batting"][
        ["player_id", "season", "rapm", "n_pa"]].copy()
    rapm_bat = rapm_bat.rename(columns={"player_id": "batter_id",
                                              "season": "prev_season",
                                              "rapm": "batting_rapm",
                                              "n_pa": "rapm_n_pa"})
    starters = starters.merge(rapm_bat, on=["batter_id", "prev_season"],
                                  how="left")
    rapm_cov = starters["batting_rapm"].notna().sum()
    print(f"  batting RAPM coverage: {rapm_cov}/{len(starters)} "
          f"({100*rapm_cov/len(starters):.0f}%)", file=sys.stderr)

    # 3c. Pitch-type splits — batter side (prev-season)
    pt_bat = pd.read_parquet(PT_BAT_PATH)
    pt_wide = pt_bat[pt_bat["n_pa"] >= MIN_PA_FOR_PITCH_TYPE].pivot_table(
        index=["batter_id", "season"], columns="pt_group", values="xwoba",
        aggfunc="mean").reset_index()
    pt_wide.columns.name = None
    pt_wide = pt_wide.rename(columns={"FB": "xwoba_vs_FB",
                                              "BR": "xwoba_vs_BR",
                                              "OS": "xwoba_vs_OS",
                                              "season": "prev_season"})
    starters = starters.merge(pt_wide, on=["batter_id", "prev_season"],
                                  how="left")

    # 4. Opp SP pitch-mix — need opp_sp_id, then join usage
    sf = pd.read_parquet(STARTER_FEATS_PATH,
                              columns=["gamePk", "team_id", "sp_id"])
    sf["gamePk"] = sf["gamePk"].astype(int)
    sf["team_id"] = sf["team_id"].astype(int)
    starters = starters.merge(sf.rename(columns={"team_id": "opp_id",
                                                          "sp_id": "opp_sp_id"}),
                                  on=["gamePk", "opp_id"], how="left")
    pt_pit = pd.read_parquet(PT_PIT_PATH)
    pt_pit_wide = pt_pit.pivot_table(
        index=["pitcher_id", "season"], columns="pt_group",
        values="usage_pct", fill_value=0.0).reset_index()
    pt_pit_wide.columns.name = None
    pt_pit_wide = pt_pit_wide.rename(columns={
        "pitcher_id": "opp_sp_id", "season": "prev_season",
        "FB": "opp_sp_fb_usage", "BR": "opp_sp_br_usage",
        "OS": "opp_sp_os_usage"})
    starters = starters.merge(pt_pit_wide, on=["opp_sp_id", "prev_season"],
                                  how="left")

    # 5. Aggregate per (gamePk, team_id)
    print(f"  aggregating to lineup level ...", file=sys.stderr)
    # For RAPM: mean across starters (weight = 1 per starter for v1)
    # For bat-tracking: mean
    # For pitch-type xwOBA: mean
    # For matchup expected xwOBA: sum_g( opp_SP_usage[g] × batter_xwoba_vs[g] ),
    #   then aggregated across starters
    s = starters.copy()
    # Matchup score per batter (only computable when we have both ends)
    def _safe_dot(s):
        # weighted sum where opp SP usages and batter xwOBAs are present
        usage = s[["opp_sp_fb_usage", "opp_sp_br_usage", "opp_sp_os_usage"]].fillna(0)
        xwoba = s[["xwoba_vs_FB", "xwoba_vs_BR", "xwoba_vs_OS"]].fillna(0)
        return float(np.nansum(usage.values * xwoba.values))
    # Per-row matchup score (more efficient than groupby+apply)
    usage_arr = s[["opp_sp_fb_usage", "opp_sp_br_usage", "opp_sp_os_usage"]].fillna(0).values
    xwoba_arr = s[["xwoba_vs_FB", "xwoba_vs_BR", "xwoba_vs_OS"]].fillna(0).values
    s["batter_matchup_xwoba"] = (usage_arr * xwoba_arr).sum(axis=1)
    # Set to NaN if any xwoba is missing for the row (we want the matchup
    # signal only when we have data for the batter)
    has_xwoba = s[["xwoba_vs_FB", "xwoba_vs_BR", "xwoba_vs_OS"]].notna().any(axis=1)
    s.loc[~has_xwoba, "batter_matchup_xwoba"] = np.nan

    agg = s.groupby(["gamePk", "team_id"]).agg(
        lineup_bat_speed_mean=("bat_speed_mean", "mean"),
        lineup_bat_speed_p90=("bat_speed_p90", "mean"),
        lineup_good_swing_pct=("good_swing_pct", "mean"),
        lineup_avg_batting_rapm=("batting_rapm", "mean"),
        lineup_xwoba_vs_FB=("xwoba_vs_FB", "mean"),
        lineup_xwoba_vs_BR=("xwoba_vs_BR", "mean"),
        lineup_xwoba_vs_OS=("xwoba_vs_OS", "mean"),
        lineup_expected_xwoba_vs_oppSP=("batter_matchup_xwoba", "mean"),
        lineup_n_well_sampled_pt=("xwoba_vs_FB",
                                       lambda x: int(x.notna().sum())),
        lineup_n_well_sampled_rapm=("batting_rapm",
                                       lambda x: int(x.notna().sum())),
    ).reset_index()
    print(f"  output: {len(agg):,} (gamePk, team_id) rows", file=sys.stderr)
    agg.to_parquet(OUT_PATH, index=False)
    print(f"  wrote {OUT_PATH} ({OUT_PATH.stat().st_size/1e6:.1f} MB)",
          file=sys.stderr)

    # Sanity
    print(f"\n  sample of recent lineups:", file=sys.stderr)
    recent = agg.merge(feat[["gamePk", "team_id", "game_date"]],
                          on=["gamePk", "team_id"], how="left")
    recent = recent[recent["game_date"] >= "2026-05-15"].head(10)
    for _, r in recent.iterrows():
        print(f"    {r['game_date'].date()} team={int(r['team_id']):>3d}  "
              f"bat_speed={r['lineup_bat_speed_mean']:.1f}  "
              f"good_swing%={r['lineup_good_swing_pct']*100:.0f}  "
              f"RAPM={r['lineup_avg_batting_rapm']:+.4f}  "
              f"matchup_xwOBA={r['lineup_expected_xwoba_vs_oppSP']:.3f}",
              file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
