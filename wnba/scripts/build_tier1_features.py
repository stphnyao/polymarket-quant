#!/usr/bin/env python3
"""Tier 1 feature additions for WNBA model.

Five new feature groups (per MODEL_FRAMEWORK research):

  1. Starter-weighted RAPM lineup        starter_rapm_impact + bench
     Split rapm_lineup_impact into starter (boxscore `starter=True`)
     and bench (rest), so the model can learn that starters matter
     disproportionately. Closes part of the ATL@MIN miss (Collier
     was starter; her removal is much bigger than minute-weighted sum).

  2. 3PT recency volume + accuracy       team_3pa_l10, team_3pct_l10
     WNBA's three-point revolution means high-variance high-signal
     indicator. Market may under-react to multi-game 3pt heater/cold spells.

  3. Pace mismatch                        pace_mismatch_abs
     |team_rolling_pace - opp_rolling_pace|. Style mismatches favor
     the faster-pace team historically.

  4. Streak length                        win_streak (signed)
     Consecutive same-result run length. Positive = win streak,
     negative = losing streak. Captures momentum EWMA smooths over.

  5. Time-zone shift from last game       tz_shift_from_last
     Eastward shift (positive) penalizes more than westward.
     Computed from venue city TZ map.

Output: data/historical/tier1_features.parquet
Keyed by (gamePk, team_id, is_home).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data" / "historical"
SUM_PATH = DATA / "espn_summaries.json"
GAMES_PATH = DATA / "games.parquet"
ROLLING_PATH = DATA / "team_rolling.parquet"
RAPM_LINEUP_PATH = DATA / "rapm_lineup.parquet"
OUT_PATH = DATA / "tier1_features.parquet"

GAME_MIN = 40
ROLLING_N = 10

# WNBA cities → UTC offset DURING SEASON (May-Sept; all observe DST except
# Phoenix). Numbers are hours from UTC during DST.
TEAM_TZ = {
    "ATL": -4, "CHI": -5, "DAL": -5, "IND": -4, "LV": -7,
    "LA": -7, "MIN": -5, "NY": -4, "PHX": -7, "SEA": -7,
    "CON": -4, "WSH": -4, "GS": -7, "POR": -7, "TOR": -4,
}


def _load_starter_plog():
    """Build plog with is_starter and per-vintage RAPM."""
    sm = json.loads(SUM_PATH.read_text())
    rows = []
    for gid, data in sm.items():
        if not data: continue
        hdr = data.get("header") or {}
        comp = (hdr.get("competitions") or [{}])[0]
        date_key = (comp.get("date") or comp.get("startDate") or "")[:10]
        if not date_key: continue
        bp = (data.get("boxscore") or {}).get("players", []) or []
        for tb in bp:
            tid = (tb.get("team") or {}).get("id")
            if not tid: continue
            for sg in tb.get("statistics", []) or []:
                keys = sg.get("keys") or []
                if "minutes" not in keys: continue
                midx = keys.index("minutes")
                for ath in sg.get("athletes") or []:
                    a = ath.get("athlete") or {}
                    pid = a.get("id")
                    if not pid: continue
                    stats = ath.get("stats") or []
                    try:
                        mins = float(stats[midx])
                    except (ValueError, TypeError, IndexError):
                        mins = 0.0
                    rows.append({
                        "gid": str(gid), "date": date_key,
                        "team_id": str(tid), "player_id": str(pid),
                        "min": mins,
                        "is_starter": int(bool(ath.get("starter"))),
                        "dnp": int(mins == 0),
                    })
    plog = pd.DataFrame(rows)
    plog["date"] = pd.to_datetime(plog["date"])
    plog["season"] = plog["date"].dt.year
    plog["month"] = plog["date"].dt.month
    plog = plog.sort_values(["player_id", "date", "gid"]).reset_index(drop=True)
    plog["proj_min"] = (
        plog.groupby("player_id")["min"]
            .transform(lambda s: s.shift(1).rolling(ROLLING_N, min_periods=1).mean())
    ).fillna(0.0)
    # Rolling avg of is_starter (proxy for "is this a starter-role player")
    plog["proj_starter"] = (
        plog.groupby("player_id")["is_starter"]
            .transform(lambda s: s.shift(1).rolling(ROLLING_N, min_periods=1).mean())
    ).fillna(0.0)
    return plog


def _load_vintage(season: int, month: int) -> dict[str, float]:
    """Match build_rapm_lineup's vintage selection logic."""
    p_month = DATA / f"rapm_{season}_{month:02d}.parquet"
    if p_month.exists():
        d = pd.read_parquet(p_month)
        return dict(zip(d["player_id"].astype(str),
                                d["rapm"].astype(float)))
    p_season = DATA / f"rapm_{season}.parquet"
    if p_season.exists():
        d = pd.read_parquet(p_season)
        return dict(zip(d["player_id"].astype(str),
                                d["rapm"].astype(float)))
    return {}


def starter_bench_features(plog: pd.DataFrame, games: pd.DataFrame) -> pd.DataFrame:
    """Per-(game, team) split of rapm_lineup_impact into starter vs bench."""
    vintage_cache: dict = {}
    def _rapm(pid, season, month):
        key = (season, month)
        if key not in vintage_cache:
            vintage_cache[key] = _load_vintage(season, month)
        return vintage_cache[key].get(pid, 0.0)

    plog["rapm"] = plog.apply(
        lambda r: _rapm(r["player_id"], int(r["season"]), int(r["month"])),
        axis=1)
    # Only active players in the actual game
    active = plog[plog["dnp"] == 0].copy()
    # Use this game's starter flag — not rolling — since we know who actually
    # started. Equivalent to game-day lineup.
    active["rapm_x_min"] = active["rapm"] * active["proj_min"]
    starter_agg = (active[active["is_starter"] == 1]
                          .groupby(["gid", "team_id"])
                          .agg(starter_rapm_x_min_sum=("rapm_x_min", "sum"))
                          .reset_index())
    bench_agg = (active[active["is_starter"] == 0]
                        .groupby(["gid", "team_id"])
                        .agg(bench_rapm_x_min_sum=("rapm_x_min", "sum"))
                        .reset_index())
    agg = starter_agg.merge(bench_agg, on=["gid", "team_id"], how="outer")
    agg = agg.fillna(0.0)
    agg["starter_lineup_impact"] = agg["starter_rapm_x_min_sum"] / GAME_MIN
    agg["bench_lineup_impact"] = agg["bench_rapm_x_min_sum"] / GAME_MIN
    agg["starter_bench_gap"] = agg["starter_lineup_impact"] - agg["bench_lineup_impact"]
    return agg[["gid", "team_id", "starter_lineup_impact",
                    "bench_lineup_impact", "starter_bench_gap"]]


def three_pt_recency(games: pd.DataFrame) -> pd.DataFrame:
    """EWMA / rolling 3PT volume and accuracy per (game, team)."""
    g = games.copy()
    g["fg3pct"] = np.where(g["fg3a"] > 0, g["fg3m"] / g["fg3a"], np.nan)
    g = g.sort_values(["team_id", "game_date", "gamePk"]).reset_index(drop=True)
    # 3PA per game rolling
    g["team_3pa_pg_l10"] = (
        g.groupby("team_id")["fg3a"]
         .transform(lambda s: s.shift(1).rolling(ROLLING_N, min_periods=1).mean())
    )
    g["team_3pct_l10"] = (
        g.groupby("team_id")["fg3pct"]
         .transform(lambda s: s.shift(1).rolling(ROLLING_N, min_periods=1).mean())
    )
    g["team_3pa_vol_l10"] = (
        g.groupby("team_id")["fg3a"]
         .transform(lambda s: s.shift(1).rolling(ROLLING_N, min_periods=1).std())
    )
    return g[["gamePk", "team_id", "team_3pa_pg_l10",
                  "team_3pct_l10", "team_3pa_vol_l10"]]


def streak_feature(games: pd.DataFrame) -> pd.DataFrame:
    """Signed consecutive-result streak (+ wins, - losses). Strictly prior."""
    g = games.copy()
    g = g.sort_values(["team_id", "game_date", "gamePk"]).reset_index(drop=True)
    g["prev_won"] = g.groupby("team_id")["won"].shift(1)
    # Compute consecutive-same-result run-length
    streaks = []
    cur_team = None
    cur_streak = 0
    cur_sign = 0  # +1 for win, -1 for loss
    for _, r in g.iterrows():
        if r["team_id"] != cur_team:
            cur_team = r["team_id"]
            cur_streak = 0
            cur_sign = 0
        streaks.append(cur_streak * cur_sign)
        # Update for NEXT iteration using THIS game's result
        sign = 1 if r["won"] == 1 else -1
        if sign == cur_sign:
            cur_streak += 1
        else:
            cur_streak = 1
            cur_sign = sign
    g["win_streak"] = streaks
    return g[["gamePk", "team_id", "win_streak"]]


def pace_mismatch(rolling: pd.DataFrame) -> pd.DataFrame:
    """|team_rolling_pace - opp_rolling_pace|, joined per row."""
    rr = rolling[["gamePk", "team_id", "is_home",
                          "rolling_pace_ewma", "opp_rolling_pace_ewma"]].copy()
    rr["pace_mismatch_abs"] = (rr["rolling_pace_ewma"]
                                              - rr["opp_rolling_pace_ewma"]).abs()
    return rr[["gamePk", "team_id", "is_home", "pace_mismatch_abs"]]


def tz_shift(games: pd.DataFrame) -> pd.DataFrame:
    """TZ shift from team's previous game's venue to this game's venue."""
    g = games.copy()
    # Venue TZ = HOME team's TZ for the game (regardless of whether
    # this row's team_id is the home or away participant).
    home_abbr = g.apply(
        lambda r: r["team_abbr"] if r["is_home"] == 1 else r["opp_abbr"],
        axis=1)
    g["venue_tz"] = home_abbr.map(TEAM_TZ).fillna(-5).astype(int)
    g = g.sort_values(["team_id", "game_date", "gamePk"]).reset_index(drop=True)
    g["prev_venue_tz"] = g.groupby("team_id")["venue_tz"].shift(1)
    g["tz_shift_from_last"] = (g["venue_tz"] - g["prev_venue_tz"]).fillna(0).astype(int)
    return g[["gamePk", "team_id", "is_home", "tz_shift_from_last"]]


def main() -> int:
    print("loading data ...", file=sys.stderr)
    games = pd.read_parquet(GAMES_PATH)
    games["gid"] = games["gamePk"].astype(str)
    games["team_id"] = games["team_id"].astype(str)
    games["opp_id"] = games["opp_id"].astype(str)
    games["game_date"] = pd.to_datetime(games["game_date"])
    rolling = pd.read_parquet(ROLLING_PATH)
    rolling["gamePk"] = rolling["gamePk"].astype(str)
    rolling["team_id"] = rolling["team_id"].astype(str)

    print("building starter/bench split ...", file=sys.stderr)
    plog = _load_starter_plog()
    sb = starter_bench_features(plog, games)

    print("3PT recency ...", file=sys.stderr)
    three_pt = three_pt_recency(games)
    three_pt["gamePk"] = three_pt["gamePk"].astype(str)
    three_pt["team_id"] = three_pt["team_id"].astype(str)

    print("streak ...", file=sys.stderr)
    streak = streak_feature(games)
    streak["gamePk"] = streak["gamePk"].astype(str)
    streak["team_id"] = streak["team_id"].astype(str)

    print("pace mismatch ...", file=sys.stderr)
    pm = pace_mismatch(rolling)
    pm["gamePk"] = pm["gamePk"].astype(str)
    pm["team_id"] = pm["team_id"].astype(str)

    print("tz shift ...", file=sys.stderr)
    tz = tz_shift(games)
    tz["gamePk"] = tz["gamePk"].astype(str)
    tz["team_id"] = tz["team_id"].astype(str)

    # Assemble
    base = games[["gamePk", "team_id", "opp_id", "is_home", "gid"]].copy()
    base = base.merge(sb, on=["gid", "team_id"], how="left")
    for c in ("starter_lineup_impact", "bench_lineup_impact", "starter_bench_gap"):
        base[c] = base[c].fillna(0.0)
    base = base.merge(three_pt, on=["gamePk", "team_id"], how="left")
    base = base.merge(streak, on=["gamePk", "team_id"], how="left")
    base = base.merge(pm, on=["gamePk", "team_id", "is_home"], how="left")
    base = base.merge(tz, on=["gamePk", "team_id", "is_home"], how="left")

    # Opp mirrors for the key features
    opp_view = base[["gid", "team_id", "starter_lineup_impact",
                            "bench_lineup_impact", "team_3pa_pg_l10",
                            "team_3pct_l10", "win_streak"]].rename(columns={
        "team_id": "opp_id",
        "starter_lineup_impact": "opp_starter_lineup_impact",
        "bench_lineup_impact": "opp_bench_lineup_impact",
        "team_3pa_pg_l10": "opp_team_3pa_pg_l10",
        "team_3pct_l10": "opp_team_3pct_l10",
        "win_streak": "opp_win_streak",
    })
    out = base.merge(opp_view, on=["gid", "opp_id"], how="left")
    for c in ("opp_starter_lineup_impact", "opp_bench_lineup_impact",
                "opp_team_3pa_pg_l10", "opp_team_3pct_l10", "opp_win_streak"):
        out[c] = out[c].fillna(0.0)

    # Derived diffs
    out["starter_lineup_diff"] = (
        out["starter_lineup_impact"] - out["opp_starter_lineup_impact"])
    out["win_streak_diff"] = out["win_streak"] - out["opp_win_streak"]
    out["team_3pa_diff"] = out["team_3pa_pg_l10"] - out["opp_team_3pa_pg_l10"]
    out["team_3pct_diff"] = out["team_3pct_l10"] - out["opp_team_3pct_l10"]
    out = out.drop(columns=["gid", "opp_id"])

    out.to_parquet(OUT_PATH, index=False)
    print(f"\nwrote {OUT_PATH}: {len(out)} rows × {len(out.columns)} cols",
              file=sys.stderr)
    print(f"  starter_lineup_impact mean: "
              f"{out.starter_lineup_impact.mean():+.3f}  "
              f"std={out.starter_lineup_impact.std():.3f}", file=sys.stderr)
    print(f"  team_3pa_pg_l10 mean: {out.team_3pa_pg_l10.mean():.1f}  "
              f"team_3pct_l10 mean: {out.team_3pct_l10.mean():.3f}",
              file=sys.stderr)
    print(f"  win_streak distribution: "
              f"min={out.win_streak.min()} max={out.win_streak.max()} "
              f"mean={out.win_streak.mean():+.2f}", file=sys.stderr)
    print(f"  pace_mismatch_abs mean: {out.pace_mismatch_abs.mean():.2f}",
              file=sys.stderr)
    print(f"  tz_shift_from_last mean: {out.tz_shift_from_last.mean():+.2f}  "
              f"|>0|: {(out.tz_shift_from_last.abs() > 0).mean()*100:.1f}%",
              file=sys.stderr)
    return 0


def add_tier1_features(df: pd.DataFrame) -> pd.DataFrame:
    if not OUT_PATH.exists():
        out = df.copy()
        for c in ("starter_lineup_impact", "bench_lineup_impact",
                      "starter_bench_gap", "team_3pa_pg_l10", "team_3pct_l10",
                      "team_3pa_vol_l10", "win_streak", "pace_mismatch_abs",
                      "tz_shift_from_last", "opp_starter_lineup_impact",
                      "opp_bench_lineup_impact", "opp_team_3pa_pg_l10",
                      "opp_team_3pct_l10", "opp_win_streak",
                      "starter_lineup_diff", "win_streak_diff",
                      "team_3pa_diff", "team_3pct_diff"):
            out[c] = 0.0
        return out
    t1 = pd.read_parquet(OUT_PATH)
    df = df.copy()
    df["gamePk"] = df["gamePk"].astype(str)
    df["team_id"] = df["team_id"].astype(str)
    t1["gamePk"] = t1["gamePk"].astype(str)
    t1["team_id"] = t1["team_id"].astype(str)
    out = df.merge(t1, on=["gamePk", "team_id", "is_home"], how="left")

    # Carry-forward for today's scheduled games (no boxscore yet → no
    # starter/bench aggregates produced). Same fix pattern as
    # build_rapm_lineup.py's carry-forward.
    if "game_date" in out.columns:
        out["game_date"] = pd.to_datetime(out["game_date"])
        out = out.sort_values(["team_id", "game_date", "gamePk"]
                                    ).reset_index(drop=True)
        CARRY_COLS = ("starter_lineup_impact", "bench_lineup_impact",
                              "team_3pa_pg_l10", "team_3pct_l10",
                              "team_3pa_vol_l10")
        for col in CARRY_COLS:
            if col not in out.columns:
                continue
            if "season" in out.columns:
                grp = out.groupby(["team_id", "season"])[col]
            else:
                grp = out.groupby("team_id")[col]
            shifted = grp.transform(lambda s: s.mask(s == 0).ffill())
            fill_mask = out[col].isna() | (out[col] == 0)
            out.loc[fill_mask, col] = shifted[fill_mask]
            out[col] = out[col].fillna(0.0)
        # Re-derive opp_* mirrors after carry-forward
        if "opp_id" in out.columns:
            keys = ["gamePk", "team_id", "starter_lineup_impact",
                        "bench_lineup_impact", "team_3pa_pg_l10",
                        "team_3pct_l10"]
            keys = [k for k in keys if k in out.columns]
            team_view = out[keys].rename(columns={
                "team_id": "opp_id_match",
                "starter_lineup_impact": "_ff_opp_starter_lineup_impact",
                "bench_lineup_impact": "_ff_opp_bench_lineup_impact",
                "team_3pa_pg_l10": "_ff_opp_team_3pa_pg_l10",
                "team_3pct_l10": "_ff_opp_team_3pct_l10",
            })
            out["opp_id"] = out["opp_id"].astype(str)
            team_view["opp_id_match"] = team_view["opp_id_match"].astype(str)
            out = out.merge(team_view,
                                  left_on=["gamePk", "opp_id"],
                                  right_on=["gamePk", "opp_id_match"],
                                  how="left")
            for src, ff in [
                ("opp_starter_lineup_impact", "_ff_opp_starter_lineup_impact"),
                ("opp_bench_lineup_impact", "_ff_opp_bench_lineup_impact"),
                ("opp_team_3pa_pg_l10", "_ff_opp_team_3pa_pg_l10"),
                ("opp_team_3pct_l10", "_ff_opp_team_3pct_l10"),
            ]:
                if src in out.columns and ff in out.columns:
                    mask = out[src].isna() | (out[src] == 0)
                    out.loc[mask, src] = out.loc[mask, ff]
                    out = out.drop(columns=[ff])
            if "opp_id_match" in out.columns:
                out = out.drop(columns=["opp_id_match"])
        # Re-derive diffs
        out["starter_lineup_diff"] = (
            out["starter_lineup_impact"].fillna(0)
            - out["opp_starter_lineup_impact"].fillna(0))
        out["team_3pa_diff"] = (
            out["team_3pa_pg_l10"].fillna(0)
            - out["opp_team_3pa_pg_l10"].fillna(0))
        out["team_3pct_diff"] = (
            out["team_3pct_l10"].fillna(0)
            - out["opp_team_3pct_l10"].fillna(0))
    return out


if __name__ == "__main__":
    sys.exit(main())
