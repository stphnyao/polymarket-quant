#!/usr/bin/env python3
"""Compute per-game RAPM-weighted lineup impact for WNBA.

Two stages:
  1. Build a player-game log (plog) from espn_summaries.json: one row per
     (game, player) with minutes + basic box (pts, reb, ast, stl, blk,
     tov, fouls) + DNP flag.
  2. For each (game, team) compute:
       rapm_lineup_impact = Σ(rolling_avg_minutes × player_RAPM) / 40

RAPM lookup uses the finest-grained leak-free vintage available:
  - 2025 May game → rapm_2025.parquet (season vintage; stints < 2025-05-01)
  - 2025 June game → rapm_2025_06.parquet (stints < 2025-06-01)
  - 2025 Sep game → rapm_2025_09.parquet (stints < 2025-09-01)
  - 2018-2024 games → rapm_<that_year>.parquet
  - 2026 games → rapm_2026.parquet (stints < 2026-05-01)

Missing players (rookies, returnees not in our 2018+ cache) get an
**imputed RAPM** from a Ridge regression of RAPM on per-36-min box stats
(min/g, pts/g, reb/g, ast/g, stl/g, blk/g, tov/g). The regression is
re-fit per-vintage so it only uses leak-free training data. Players
with no prior-stat history (true rookies) get the imputation model's
intercept (which approximates league mean).

Output: data/historical/rapm_lineup.parquet
"""
from __future__ import annotations

import json
import re
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data" / "historical"
SUM_PATH = DATA / "espn_summaries.json"
GAMES_PATH = DATA / "games.parquet"
OUT_PATH = DATA / "rapm_lineup.parquet"

GAME_MIN = 40
ROLLING_N = 10
IMPUTE_FEATS = ["mpg", "ppg", "rpg", "apg", "spg", "bpg", "tpg"]


def _parse_minutes(s):
    if not s or s in ("--", "DNP"):
        return 0.0
    try:
        return float(s)
    except (ValueError, TypeError):
        return 0.0


def _parse_int(s):
    if not s or s in ("--", "DNP"):
        return 0
    try:
        return int(float(s))
    except (ValueError, TypeError):
        return 0


def build_plog() -> pd.DataFrame:
    """Stream espn_summaries.json → per-(game, player) rows with full
    box (minutes, pts, reb, ast, stl, blk, tov, fouls)."""
    sm = json.load(open(SUM_PATH))
    print(f"loaded {len(sm)} summaries", file=sys.stderr)
    rows = []
    skipped = 0
    for gid, data in sm.items():
        if not data:
            skipped += 1
            continue
        hdr = data.get("header") or {}
        comp = (hdr.get("competitions") or [{}])[0]
        date_iso = comp.get("date") or comp.get("startDate")
        date_key = (date_iso or "")[:10]
        if not date_key:
            skipped += 1
            continue
        bp = (data.get("boxscore") or {}).get("players", []) or []
        for tb in bp:
            tid = (tb.get("team") or {}).get("id")
            if not tid: continue
            for sg in tb.get("statistics", []) or []:
                keys = sg.get("keys") or []
                if "minutes" not in keys: continue
                idx = {k: i for i, k in enumerate(keys)}
                for ath in sg.get("athletes") or []:
                    a = ath.get("athlete") or {}
                    pid = a.get("id")
                    if not pid: continue
                    stats = ath.get("stats") or []
                    def _g(k, parser=_parse_int):
                        i = idx.get(k)
                        return parser(stats[i] if i is not None and i < len(stats) else None)
                    mins = _g("minutes", _parse_minutes)
                    pts  = _g("points")
                    reb  = _g("rebounds")
                    ast  = _g("assists")
                    stl  = _g("steals")
                    blk  = _g("blocks")
                    tov  = _g("turnovers")
                    pf   = _g("fouls")
                    dnp = bool(ath.get("didNotPlay")) or (mins == 0)
                    rows.append({
                        "gid": str(gid), "date": date_key,
                        "team_id": str(tid), "player_id": str(pid),
                        "min": mins, "pts": pts, "reb": reb, "ast": ast,
                        "stl": stl, "blk": blk, "tov": tov, "pf": pf,
                        "dnp": int(dnp),
                    })
    print(f"  built plog: {len(rows):,} rows ({skipped} games skipped)",
              file=sys.stderr)
    return pd.DataFrame(rows)


def _vintage_path(season: int, month: int | None = None) -> Path:
    if month is not None:
        return DATA / f"rapm_{season}_{month:02d}.parquet"
    return DATA / f"rapm_{season}.parquet"


def _pick_vintage_path(season: int, month: int) -> Path:
    """For a game in (season, month), return the finest-grained available
    leak-free RAPM vintage path that exists. Prefer monthly when available."""
    # Monthly preferred for 2025-2026 in-season months
    p_month = _vintage_path(season, month)
    if p_month.exists():
        return p_month
    # Otherwise fall back to season vintage (works for any season we built)
    p_season = _vintage_path(season)
    if p_season.exists():
        return p_season
    # Last resort: closest prior season vintage
    for sy in range(season - 1, 2018, -1):
        p = _vintage_path(sy)
        if p.exists():
            return p
    return _vintage_path(2019)  # earliest vintage we have


def _player_stats_before(plog: pd.DataFrame, cutoff: pd.Timestamp) -> pd.DataFrame:
    """Per-player per-game averages over games strictly before cutoff."""
    pre = plog[plog["date"] < cutoff].copy()
    pre = pre[pre["dnp"] == 0]   # only games where player actually played
    if len(pre) == 0:
        return pd.DataFrame(columns=["player_id"] + IMPUTE_FEATS + ["g"])
    agg = pre.groupby("player_id").agg(
        g=("gid", "count"),
        mpg=("min", "mean"),
        ppg=("pts", "mean"),
        rpg=("reb", "mean"),
        apg=("ast", "mean"),
        spg=("stl", "mean"),
        bpg=("blk", "mean"),
        tpg=("tov", "mean"),
    ).reset_index()
    return agg


def _build_imputer(vintage_lookup: dict[str, float],
                          stats_df: pd.DataFrame) -> dict:
    """Fit a Ridge regression: RAPM ~ per-game stats. Train on players
    that have both RAPM (in this vintage) and prior-game stats."""
    if not vintage_lookup or len(stats_df) == 0:
        return {"intercept": 0.0, "weights": np.zeros(len(IMPUTE_FEATS)),
                  "n_train": 0}
    df = stats_df.copy()
    df["rapm"] = df["player_id"].map(vintage_lookup)
    df = df.dropna(subset=["rapm"])
    df = df[df["g"] >= 5]   # at least 5 prior games of stats
    if len(df) < 20:
        return {"intercept": 0.0, "weights": np.zeros(len(IMPUTE_FEATS)),
                  "n_train": len(df)}
    X = df[IMPUTE_FEATS].fillna(0).values
    y = df["rapm"].values
    m = Ridge(alpha=5.0, fit_intercept=True).fit(X, y)
    return {"intercept": float(m.intercept_), "weights": m.coef_,
              "n_train": len(df)}


def _impute_rapm(stats_row, imputer) -> float:
    if stats_row is None:
        return imputer["intercept"]
    X = np.array([stats_row.get(c, 0.0) for c in IMPUTE_FEATS])
    return float(imputer["intercept"] + (imputer["weights"] @ X))


def main() -> int:
    plog = build_plog()
    plog["date"] = pd.to_datetime(plog["date"])
    plog["season"] = plog["date"].dt.year
    plog["month"] = plog["date"].dt.month
    plog = plog.sort_values(["player_id", "date", "gid"]).reset_index(drop=True)

    # Rolling avg minutes (leak-free: shift then roll)
    plog["proj_min"] = (
        plog.groupby("player_id")["min"]
            .transform(lambda s: s.shift(1).rolling(ROLLING_N, min_periods=1).mean())
    ).fillna(0.0)

    # ---- per-game RAPM lookup with vintage selection + imputation ----
    # Cache one (vintage_lookup, imputer, stats_df) per distinct cutoff.
    cutoff_cache: dict[str, dict] = {}

    def _cutoff_for(season: int, month: int) -> tuple[pd.Timestamp, str]:
        # Use the cutoff that matches the vintage path we'd pick
        if (DATA / f"rapm_{season}_{month:02d}.parquet").exists():
            cut = pd.Timestamp(year=season, month=month, day=1)
            key = f"{season}_{month:02d}"
        elif (DATA / f"rapm_{season}.parquet").exists():
            cut = pd.Timestamp(year=season, month=5, day=1)
            key = f"{season}"
        else:
            # Earliest available
            cut = pd.Timestamp(year=2019, month=5, day=1)
            key = "2019"
        return cut, key

    distinct_cutoffs = set()
    for sy in plog.season.unique():
        for mm in plog[plog.season == sy].month.unique():
            distinct_cutoffs.add(_cutoff_for(int(sy), int(mm)))

    for cut, key in distinct_cutoffs:
        path = _vintage_path(*[int(x) for x in key.split("_")] if "_" in key
                                  else [int(key)])
        if not path.exists():
            cutoff_cache[key] = None
            continue
        rapm = pd.read_parquet(path)
        lookup = dict(zip(rapm["player_id"].astype(str),
                                rapm["rapm"].astype(float)))
        stats = _player_stats_before(plog, cut)
        imputer = _build_imputer(lookup, stats)
        stats_idx = stats.set_index("player_id").to_dict("index")
        cutoff_cache[key] = {
            "lookup": lookup,
            "imputer": imputer,
            "stats_idx": stats_idx,
        }
        if key in ("2019", "2022", "2025", "2025_07", "2025_09", "2026"):
            print(f"  vintage {key}: {len(lookup)} RAPM-known players, "
                      f"imputer trained on n={imputer['n_train']} "
                      f"(intercept={imputer['intercept']:+.3f})",
                      file=sys.stderr)

    # Score each (player, game) → RAPM (looked up or imputed)
    def _rapm_for(row):
        cut, key = _cutoff_for(int(row["season"]), int(row["month"]))
        c = cutoff_cache.get(key)
        if c is None:
            return 0.0
        pid = row["player_id"]
        if pid in c["lookup"]:
            return c["lookup"][pid]
        # Imputed from pre-cutoff stats
        return _impute_rapm(c["stats_idx"].get(pid), c["imputer"])

    plog["rapm"] = plog.apply(_rapm_for, axis=1)
    plog["rapm_x_min"] = plog["rapm"] * plog["proj_min"]
    plog["is_active"] = (plog["dnp"] == 0).astype(int)
    plog["was_imputed"] = (
        ~plog.apply(lambda r: r["player_id"] in cutoff_cache.get(
            _cutoff_for(int(r["season"]), int(r["month"]))[1], {}
        ).get("lookup", {}) if cutoff_cache.get(
            _cutoff_for(int(r["season"]), int(r["month"]))[1]) else False,
                       axis=1)
    ).astype(int)

    print(f"\nimputation: {plog.was_imputed.mean()*100:.1f}% of rows imputed "
              f"(of {len(plog):,} total)", file=sys.stderr)

    # CRITICAL: only sum (rapm × proj_min) for players actually active
    # in this game. Players with dnp=1 (e.g., Collier OUT) had non-zero
    # proj_min from prior games, but they didn't play tonight so their
    # contribution must be excluded. Same for proj_min_sum.
    plog_active = plog[plog["is_active"] == 1]
    team_agg = plog_active.groupby(["gid", "team_id"]).agg(
        rapm_min_sum=("rapm_x_min", "sum"),
        proj_min_sum=("proj_min", "sum"),
        n_active=("is_active", "sum"),
        pct_imputed=("was_imputed", "mean"),
    ).reset_index()
    team_agg["rapm_lineup_impact"] = np.where(
        team_agg["proj_min_sum"] >= 24,
        team_agg["rapm_min_sum"] / GAME_MIN, 0.0)

    games = pd.read_parquet(GAMES_PATH)
    games["gid"] = games["gamePk"].astype(str)
    games["team_id"] = games["team_id"].astype(str)
    games["opp_id"] = games["opp_id"].astype(str)
    team_view = team_agg[["gid", "team_id",
                                    "rapm_lineup_impact", "n_active",
                                    "pct_imputed"]].copy()
    opp_view = team_agg[["gid", "team_id",
                                  "rapm_lineup_impact", "n_active"]].rename(columns={
        "team_id": "opp_id",
        "rapm_lineup_impact": "opp_rapm_lineup_impact",
        "n_active": "opp_n_active",
    })
    out = games[["gamePk", "team_id", "opp_id", "is_home", "gid"]].copy()
    out = out.merge(team_view, on=["gid", "team_id"], how="left")
    out = out.merge(opp_view, on=["gid", "opp_id"], how="left")
    out["rapm_lineup_impact"] = out["rapm_lineup_impact"].fillna(0.0)
    out["opp_rapm_lineup_impact"] = out["opp_rapm_lineup_impact"].fillna(0.0)
    out["rapm_lineup_diff"] = (
        out["rapm_lineup_impact"] - out["opp_rapm_lineup_impact"])
    out["n_active"] = out["n_active"].fillna(0).astype(int)
    out["opp_n_active"] = out["opp_n_active"].fillna(0).astype(int)
    out["rapm_n_active_diff"] = out["n_active"] - out["opp_n_active"]
    out["pct_imputed"] = out["pct_imputed"].fillna(0.0)
    out = out.drop(columns=["gid", "opp_id"])

    out.to_parquet(OUT_PATH, index=False)
    print(f"wrote {OUT_PATH}: {len(out)} rows × {len(out.columns)} cols",
              file=sys.stderr)
    print(f"  rapm_lineup_impact: mean={out.rapm_lineup_impact.mean():+.3f}  "
              f"std={out.rapm_lineup_impact.std():.3f}", file=sys.stderr)
    print(f"  pct_imputed mean: {out.pct_imputed.mean()*100:.1f}%",
              file=sys.stderr)
    return 0


def add_rapm_lineup_features(df: pd.DataFrame) -> pd.DataFrame:
    if not OUT_PATH.exists():
        out = df.copy()
        for c in ("rapm_lineup_impact", "opp_rapm_lineup_impact",
                      "rapm_lineup_diff", "n_active", "opp_n_active",
                      "rapm_n_active_diff", "pct_imputed"):
            out[c] = 0.0
        return out
    rl = pd.read_parquet(OUT_PATH)
    df = df.copy()
    df["gamePk"] = df["gamePk"].astype(str)
    df["team_id"] = df["team_id"].astype(str)
    rl["gamePk"] = rl["gamePk"].astype(str)
    rl["team_id"] = rl["team_id"].astype(str)
    out = df.merge(rl, on=["gamePk", "team_id", "is_home"], how="left")

    # Carry-forward for today's scheduled games — they have no boxscore yet,
    # so build_rapm_lineup produced empty (or zero) aggregates. Use each
    # team's most-recent prior-game lineup_impact (same season) as the
    # pre-game estimate. Without this, today's RAPM features are all 0 and
    # the model loses its main signal source.
    if "game_date" in out.columns:
        out["game_date"] = pd.to_datetime(out["game_date"])
        out = out.sort_values(["team_id", "game_date", "gamePk"]
                                    ).reset_index(drop=True)
        for col in ("rapm_lineup_impact", "n_active"):
            if col in out.columns:
                # Replace 0 or NaN with prior-game value (forward-fill)
                # within (team_id, season). Note: build_rapm_lineup
                # default-fills missing matches with 0, so we treat
                # 0 as "no data" for this carry-forward step.
                if "season" in out.columns:
                    grp = out.groupby(["team_id", "season"])[col]
                else:
                    grp = out.groupby("team_id")[col]
                # Replace 0s with NaN so ffill works
                shifted = grp.transform(lambda s: s.mask(s == 0).ffill())
                # Only fill rows where original was 0 or NaN
                fill_mask = out[col].isna() | (out[col] == 0)
                out.loc[fill_mask, col] = shifted[fill_mask]
                out[col] = out[col].fillna(0.0)
        # Re-derive opp-side aggregates from the now-filled team-side
        team_view = out[["gamePk", "team_id", "rapm_lineup_impact",
                                "n_active"]].rename(columns={
            "team_id": "opp_id_match",
            "rapm_lineup_impact": "_ff_opp_rapm_lineup_impact",
            "n_active": "_ff_opp_n_active",
        })
        # The base df has opp_id per row; merge to pull the opp's filled values
        if "opp_id" in out.columns:
            out["opp_id"] = out["opp_id"].astype(str)
            team_view["opp_id_match"] = team_view["opp_id_match"].astype(str)
            out = out.merge(team_view,
                                  left_on=["gamePk", "opp_id"],
                                  right_on=["gamePk", "opp_id_match"],
                                  how="left")
            for src, ff in [("opp_rapm_lineup_impact",
                                    "_ff_opp_rapm_lineup_impact"),
                                  ("opp_n_active", "_ff_opp_n_active")]:
                if src in out.columns and ff in out.columns:
                    mask = out[src].isna() | (out[src] == 0)
                    out.loc[mask, src] = out.loc[mask, ff]
                    out = out.drop(columns=[ff])
            if "opp_id_match" in out.columns:
                out = out.drop(columns=["opp_id_match"])
        out["rapm_lineup_diff"] = (
            out["rapm_lineup_impact"].fillna(0)
            - out["opp_rapm_lineup_impact"].fillna(0))
        out["rapm_n_active_diff"] = (
            out["n_active"].fillna(0).astype(int)
            - out["opp_n_active"].fillna(0).astype(int))
    return out


if __name__ == "__main__":
    sys.exit(main())
