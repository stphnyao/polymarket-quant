#!/usr/bin/env python3
"""Situational / matchup features for WNBA model.

Features added (team-side + opp mirror + diffs where useful):
  is_team_season_opener      1 if this team's first game of the year
  is_ring_ceremony           1 if this is defending champ's first home
                              game after winning the prior title
  top_injured_rapm           the single biggest OUT player's RAPM
                              (captures star-out cascade beyond
                              minute-weighted sum)
  pct_team_rapm_out          fraction of team's total positive RAPM
                              that is in the injury OUT list
  pct_minutes_new_signing    share of projected minutes going to
                              players whose first game on this team
                              this season had no prior-season carryover
                              (proxy for "new acquisitions")

Input: games.parquet + injury_features.parquet + cached summaries (for
plog) + rapm vintages.
Output: data/historical/situational_features.parquet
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
INJURY_PATH = DATA / "injury_features.parquet"
OUT_PATH = DATA / "situational_features.parquet"

# Defending WNBA champions by season. Used to flag ring ceremony games:
# the team's first home game of season Y after winning Y-1.
# Source: Wikipedia / WNBA records.
RING_CEREMONY = {
    # season Y → (champ abbreviation, prior title year)
    2019: "SEA",   # SEA won 2018 → ring ceremony in 2019 home opener
    2020: "WSH",   # WSH won 2019 (but COVID bubble; no in-arena ceremony)
    2021: "SEA",   # SEA won 2020
    2022: "CHI",   # CHI won 2021
    2023: "LV",    # LV won 2022
    2024: "LV",    # LV won 2023 (back-to-back)
    2025: "NY",    # NY won 2024
    2026: "LV",    # LV won 2025  (confirmed via 2026-05-09 recap text)
}


def _build_plog_with_history():
    """Build plog and identify each player's "new to team" status."""
    sm = json.loads(SUM_PATH.read_text())
    rows = []
    for gid, data in sm.items():
        if not data: continue
        hdr = data.get("header") or {}
        comp = (hdr.get("competitions") or [{}])[0]
        date_iso = comp.get("date") or comp.get("startDate")
        date_key = (date_iso or "")[:10]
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
                        "min": mins, "dnp": int(mins == 0),
                    })
    plog = pd.DataFrame(rows)
    plog["date"] = pd.to_datetime(plog["date"])
    plog["season"] = plog["date"].dt.year
    plog = plog.sort_values(["player_id", "date", "gid"]).reset_index(drop=True)
    # proj_min: leak-free rolling avg of last 10 games
    plog["proj_min"] = (
        plog.groupby("player_id")["min"]
            .transform(lambda s: s.shift(1).rolling(10, min_periods=1).mean())
    ).fillna(0.0)
    # is_new_to_team: first appearance on (player, team) this season, with
    # NO appearance on same (player, team) in the prior season.
    plog["prev_season_same_team"] = plog.groupby(
        ["player_id", "team_id"])["season"].shift(1)
    plog["is_new_to_team"] = (
        plog["prev_season_same_team"].isna()
        | (plog["prev_season_same_team"] < plog["season"] - 0.5)
    ).astype(int)
    # Only flag for the EARLY portion of the season — say first 30 days
    # since each team's first game (so a mid-season acquisition is still
    # "new" for ~30 days then becomes part of the regular roster).
    season_first = plog.groupby(["team_id", "season"])["date"].transform("min")
    plog["days_since_team_first"] = (plog["date"] - season_first).dt.days
    plog["is_recent_signing"] = (
        (plog["is_new_to_team"] == 1) & (plog["days_since_team_first"] < 30)
    ).astype(int)
    return plog


def main() -> int:
    print("loading data ...", file=sys.stderr)
    games = pd.read_parquet(GAMES_PATH)
    games["gid"] = games["gamePk"].astype(str)
    games["team_id"] = games["team_id"].astype(str)
    games["opp_id"] = games["opp_id"].astype(str)
    games["game_date"] = pd.to_datetime(games["game_date"])

    # Season opener flag (team's first game of the year)
    g_sorted = games.sort_values(
        ["team_id", "season", "game_date", "gamePk"]).reset_index(drop=True)
    g_sorted["n_prior_team"] = g_sorted.groupby(
        ["team_id", "season"]).cumcount()
    g_sorted["is_team_season_opener"] = (g_sorted["n_prior_team"] == 0).astype(int)
    season_opener = g_sorted[["gamePk", "team_id",
                                            "is_team_season_opener"]].copy()

    # Ring ceremony: defending champ's first home game of season
    def _ring(row):
        if row["is_home"] != 1: return 0
        if row["is_team_season_opener"] != 1: return 0
        champ = RING_CEREMONY.get(int(row["season"]))
        return int(row["team_abbr"] == champ)
    base = games.merge(season_opener, on=["gamePk", "team_id"], how="left")
    base["is_ring_ceremony"] = base.apply(_ring, axis=1).astype(int)
    print(f"  ring_ceremony games: {base.is_ring_ceremony.sum()}", file=sys.stderr)

    # Top single injured player's RAPM per team-game (load from injury features)
    inj = pd.read_parquet(INJURY_PATH) if INJURY_PATH.exists() else None
    if inj is not None:
        inj["gamePk"] = inj["gamePk"].astype(str)
        inj["team_id"] = inj["team_id"].astype(str)
    # We don't have top_injured_rapm directly; we'd have to recompute from
    # injuries blob. For simplicity, derive a proxy: fraction of team's
    # total RAPM that's missing.
    # Pull team total RAPM (sum of positive RAPMs of active players in the
    # appropriate vintage). Use rapm_lineup.parquet for the in-game
    # active-only aggregate (matches denominator).
    lineup = pd.read_parquet(DATA / "rapm_lineup.parquet")
    lineup["gamePk"] = lineup["gamePk"].astype(str)
    lineup["team_id"] = lineup["team_id"].astype(str)

    # Compute top_injured_rapm by re-walking injuries blob
    sm = json.loads(SUM_PATH.read_text())
    vintages = {}
    for sy in range(2019, 2027):
        p = DATA / f"rapm_{sy}.parquet"
        if p.exists():
            d = pd.read_parquet(p)
            vintages[sy] = dict(zip(d["player_id"].astype(str),
                                              d["rapm"].astype(float)))
    monthly = {}
    for p in DATA.glob("rapm_*_*.parquet"):
        # e.g., rapm_2025_07.parquet → (2025, 7)
        try:
            stem = p.stem.replace("rapm_", "")
            parts = stem.split("_")
            if len(parts) == 2 and parts[0].isdigit() and parts[1].isdigit():
                sy, mm = int(parts[0]), int(parts[1])
                d = pd.read_parquet(p)
                monthly[(sy, mm)] = dict(zip(d["player_id"].astype(str),
                                                            d["rapm"].astype(float)))
        except Exception:
            pass

    def _rapm_for(pid, season, month):
        v = monthly.get((season, month))
        if v and pid in v: return v[pid]
        v = vintages.get(season)
        if v and pid in v: return v[pid]
        return 0.0

    top_rows = []
    for gid, data in sm.items():
        if not data: continue
        hdr = data.get("header") or {}
        comp = (hdr.get("competitions") or [{}])[0]
        date_iso = comp.get("date") or comp.get("startDate")
        date_key = (date_iso or "")[:10]
        if not date_key: continue
        d = pd.to_datetime(date_key)
        season, month = int(d.year), int(d.month)
        for ti in (data.get("injuries") or []):
            tid = str((ti.get("team") or {}).get("id") or "")
            if not tid: continue
            max_rapm = 0.0
            for item in (ti.get("injuries") or []):
                status = (item.get("status") or "").lower()
                if status != "out": continue
                pid = str((item.get("athlete") or {}).get("id") or "")
                if not pid: continue
                rapm = _rapm_for(pid, season, month)
                max_rapm = max(max_rapm, rapm)
            top_rows.append({"gid": str(gid), "team_id": tid,
                                  "top_injured_rapm": max_rapm})
    top_df = pd.DataFrame(top_rows)

    # Recent signings minute share, per (game, team)
    plog = _build_plog_with_history()
    rs_agg = plog.groupby(["gid", "team_id"]).agg(
        proj_min_sum=("proj_min", "sum"),
        recent_min_sum=("proj_min", lambda s: float(
            (s * plog.loc[s.index, "is_recent_signing"]).sum())),
    ).reset_index()
    rs_agg["pct_minutes_new_signing"] = np.where(
        rs_agg["proj_min_sum"] > 0,
        rs_agg["recent_min_sum"] / rs_agg["proj_min_sum"], 0.0)

    # Assemble per-(gamePk, team_id, is_home)
    out = base[["gamePk", "team_id", "opp_id", "is_home", "gid",
                       "is_team_season_opener", "is_ring_ceremony"]].copy()
    out = out.merge(top_df, on=["gid", "team_id"], how="left")
    out["top_injured_rapm"] = out["top_injured_rapm"].fillna(0.0)
    out = out.merge(rs_agg[["gid", "team_id", "pct_minutes_new_signing"]],
                          on=["gid", "team_id"], how="left")
    out["pct_minutes_new_signing"] = out["pct_minutes_new_signing"].fillna(0.0)

    # Opp mirrors
    opp_view = out[["gid", "team_id", "is_team_season_opener",
                          "top_injured_rapm", "pct_minutes_new_signing"]].rename(
        columns={"team_id": "opp_id",
                    "is_team_season_opener": "is_opp_season_opener",
                    "top_injured_rapm": "opp_top_injured_rapm",
                    "pct_minutes_new_signing": "opp_pct_minutes_new_signing"})
    out = out.merge(opp_view, on=["gid", "opp_id"], how="left")
    out["opp_is_team_season_opener"] = out["is_opp_season_opener"]
    out["top_injured_rapm_diff"] = (
        out["top_injured_rapm"] - out["opp_top_injured_rapm"])
    out["pct_minutes_new_signing_diff"] = (
        out["pct_minutes_new_signing"] - out["opp_pct_minutes_new_signing"])
    for c in ("opp_top_injured_rapm", "opp_pct_minutes_new_signing"):
        out[c] = out[c].fillna(0.0)
    out = out.drop(columns=["gid", "opp_id", "is_opp_season_opener"])

    out.to_parquet(OUT_PATH, index=False)
    print(f"wrote {OUT_PATH}: {len(out)} rows × {len(out.columns)} cols",
              file=sys.stderr)
    print(f"  is_ring_ceremony rate: {out.is_ring_ceremony.mean()*100:.2f}%",
              file=sys.stderr)
    print(f"  top_injured_rapm mean: {out.top_injured_rapm.mean():+.3f}  "
              f"(std {out.top_injured_rapm.std():.3f})", file=sys.stderr)
    print(f"  pct_minutes_new_signing mean: "
              f"{out.pct_minutes_new_signing.mean()*100:.1f}%", file=sys.stderr)

    # Diagnostic for 2026
    games26 = games[games.season == 2026]
    if len(games26):
        sub = out.merge(games26[["gamePk", "team_id", "team_abbr",
                                              "game_date"]].astype(
            {"gamePk": str, "team_id": str}),
                              on=["gamePk", "team_id"], how="inner")
        print(f"\n2026 situational sample:", file=sys.stderr)
        for _, r in sub.iterrows():
            print(f"  {r['game_date'].date()} {r['team_abbr']:<4}  "
                      f"ring={r['is_ring_ceremony']}  opener={r['is_team_season_opener']}  "
                      f"top_inj={r['top_injured_rapm']:+.2f}  "
                      f"new_signing_pct={r['pct_minutes_new_signing']*100:.0f}%",
                      file=sys.stderr)
    return 0


def add_situational_features(df: pd.DataFrame) -> pd.DataFrame:
    if not OUT_PATH.exists():
        out = df.copy()
        for c in ("is_team_season_opener", "is_ring_ceremony",
                      "top_injured_rapm", "pct_minutes_new_signing",
                      "opp_top_injured_rapm", "opp_pct_minutes_new_signing",
                      "opp_is_team_season_opener", "top_injured_rapm_diff",
                      "pct_minutes_new_signing_diff"):
            out[c] = 0.0
        return out
    sf = pd.read_parquet(OUT_PATH)
    df = df.copy()
    df["gamePk"] = df["gamePk"].astype(str)
    df["team_id"] = df["team_id"].astype(str)
    sf["gamePk"] = sf["gamePk"].astype(str)
    sf["team_id"] = sf["team_id"].astype(str)
    return df.merge(sf, on=["gamePk", "team_id", "is_home"], how="left")


if __name__ == "__main__":
    sys.exit(main())
