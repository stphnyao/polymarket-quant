#!/usr/bin/env python3
"""Build leak-free starter (SP) features.

Streams boxscores.json once, extracts the starting pitcher's per-game
pitching line for each side of each game, then computes for each
(gamePk, team_id, sp_id) the **pre-game** cumulative stats by subtracting
the current game from the post-game seasonStats — all done in one pass
without an extra historical look-back loop.

Pre-game stats are leak-free:
    pre_game_X = seasonStats_X (post-game) − game_stats_X
where seasonStats are stored alongside each box.

Also tracks each pitcher's chronological start log so we can compute:
- sp_recent_era_l6  : ERA over last 6 prior starts
- sp_days_rest      : days since pitcher's previous start

Output: mlb/data/historical/starter_features.parquet
        (one row per (gamePk, team_id) with sp_pre_* + opp side via merge)

Run:
    python3 mlb/scripts/build_starter_features.py
"""

from __future__ import annotations

import json
import sys
from collections import defaultdict
from datetime import datetime
from pathlib import Path

import ijson
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data" / "historical"
BOX_PATH = DATA / "boxscores.json"
OUT_PATH = DATA / "starter_features.parquet"


def _to_float(x, default=None):
    if x is None or x == "" or x in ("-.--", ".---"):
        return default
    try:
        return float(x)
    except (TypeError, ValueError):
        return default


def _ip_to_outs(ip):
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


def _starter_lines(boxscores_iter):
    """Yield one record per (game, side, starter) with per-game + season-
    to-date pitching stats."""
    for pk, v in boxscores_iter:
        if not v or "teams" not in v:
            continue
        for side in ("home", "away"):
            t = v["teams"].get(side) or {}
            team = t.get("team") or {}
            team_id = team.get("id")
            pitchers = t.get("pitchers") or []
            if not pitchers or not team_id:
                continue
            sp_id = pitchers[0]
            pdata = (t.get("players") or {}).get(f"ID{sp_id}") or {}
            game = (pdata.get("stats") or {}).get("pitching") or {}
            if not game.get("gamesStarted"):
                # Only count starts (avoids opener-then-bulk weirdness; the
                # SP we associate with the game is the labeled starter).
                continue
            season = (pdata.get("seasonStats") or {}).get("pitching") or {}
            yield {
                "gamePk": int(pk),
                "team_id": team_id,
                "sp_id": sp_id,
                "g_ip_outs": _ip_to_outs(game.get("inningsPitched")) or 0,
                "g_er": int(_to_float(game.get("earnedRuns"), 0) or 0),
                "g_k": int(_to_float(game.get("strikeOuts"), 0) or 0),
                "g_bb": int(_to_float(game.get("baseOnBalls"), 0) or 0),
                "g_hr": int(_to_float(game.get("homeRuns"), 0) or 0),
                "g_bf": int(_to_float(game.get("battersFaced"), 0) or 0),
                "s_ip_outs": _ip_to_outs(season.get("inningsPitched")) or 0,
                "s_er": int(_to_float(season.get("earnedRuns"), 0) or 0),
                "s_k": int(_to_float(season.get("strikeOuts"), 0) or 0),
                "s_bb": int(_to_float(season.get("baseOnBalls"), 0) or 0),
                "s_hr": int(_to_float(season.get("homeRuns"), 0) or 0),
                "s_bf": int(_to_float(season.get("battersFaced"), 0) or 0),
            }


def main() -> int:
    if not BOX_PATH.exists():
        print(f"ERROR: {BOX_PATH} not found", file=sys.stderr)
        return 1

    print(f"streaming {BOX_PATH} ({BOX_PATH.stat().st_size / 1e9:.1f} GB) ...",
          file=sys.stderr, flush=True)
    rows = []
    n = 0
    with BOX_PATH.open("rb") as f:
        for r in _starter_lines(ijson.kvitems(f, "")):
            rows.append(r)
            n += 1
            if n % 5000 == 0:
                print(f"  {n} starter-lines", file=sys.stderr, flush=True)
    print(f"  {n} total starter-game rows", file=sys.stderr)

    sl = pd.DataFrame(rows)

    # Attach game_date from features.parquet (single source of truth for
    # postponement-deduped dates). Inner join: drops starter-rows whose
    # game wasn't a final regular-season MLB matchup.
    feat = pd.read_parquet(DATA / "features.parquet")
    dates = feat[["gamePk", "game_date", "team_id"]].drop_duplicates()
    sl = sl.merge(dates, on=["gamePk", "team_id"], how="inner")
    sl = sl.sort_values(["sp_id", "game_date", "gamePk"]).reset_index(drop=True)

    # Pre-game stats by subtracting the current game from post-game season
    # stats. (For pitcher's first start of a season, pre = 0.)
    for c in ("ip_outs", "er", "k", "bb", "hr", "bf"):
        sl[f"pre_{c}"] = sl[f"s_{c}"] - sl[f"g_{c}"]

    # ERA = ER × 9 / IP   (note: IP = ip_outs / 3, so ERA = ER × 27 / ip_outs)
    sl["sp_pre_era"] = (sl["pre_er"] * 27.0 / sl["pre_ip_outs"].replace(0, pd.NA))
    sl["sp_pre_whip"] = ((sl["pre_bb"] + (sl["pre_ip_outs"] / 3 + sl["pre_er"] - sl["pre_er"]))  # placeholder; recompute below
                          ).astype(float)
    # Proper WHIP needs hits, which we don't store — skip and use other rates.
    # K%, BB%, HR% per batter faced (TFP-style)
    sl["sp_pre_k_per_bf"] = sl["pre_k"] / sl["pre_bf"].replace(0, pd.NA)
    sl["sp_pre_bb_per_bf"] = sl["pre_bb"] / sl["pre_bf"].replace(0, pd.NA)
    sl["sp_pre_hr_per_bf"] = sl["pre_hr"] / sl["pre_bf"].replace(0, pd.NA)
    sl["sp_pre_k_minus_bb_per_bf"] = (sl["sp_pre_k_per_bf"] -
                                       sl["sp_pre_bb_per_bf"])
    # n_prior_starts — how many prior starts the pitcher has in this season
    # (per-pitcher cumcount, but reset per season → use start cumulation
    # directly via running count of (sp, season) pairs).
    sl["season"] = pd.to_datetime(sl["game_date"]).dt.year
    sl["sp_n_prior_starts"] = (sl.groupby(["sp_id", "season"])
                                  .cumcount())  # 0 for first start

    # sp_recent_era_l6 = ERA over last 6 prior starts (rolling on same
    # ip_outs / er; uses only past games via shift+rolling)
    sl_sorted = sl.sort_values(["sp_id", "game_date", "gamePk"])
    grp = sl_sorted.groupby("sp_id")
    rolling_ip6 = (grp["g_ip_outs"].shift(1)
                                   .rolling(window=6, min_periods=1).sum())
    rolling_er6 = (grp["g_er"].shift(1)
                              .rolling(window=6, min_periods=1).sum())
    sl_sorted["sp_recent_era_l6"] = rolling_er6 * 27.0 / rolling_ip6.replace(0, pd.NA)
    rolling_k6 = (grp["g_k"].shift(1)
                            .rolling(window=6, min_periods=1).sum())
    rolling_bb6 = (grp["g_bb"].shift(1)
                              .rolling(window=6, min_periods=1).sum())
    rolling_bf6 = (grp["g_bf"].shift(1)
                              .rolling(window=6, min_periods=1).sum())
    sl_sorted["sp_recent_k_per_bf_l6"] = (
        rolling_k6 / rolling_bf6.replace(0, pd.NA))
    sl_sorted["sp_recent_bb_per_bf_l6"] = (
        rolling_bb6 / rolling_bf6.replace(0, pd.NA))

    # sp_days_rest = days since this pitcher's previous start
    sl_sorted["prev_dt"] = (pd.to_datetime(sl_sorted["game_date"])
                              .groupby(sl_sorted["sp_id"]).shift(1))
    sl_sorted["sp_days_rest"] = (
        (pd.to_datetime(sl_sorted["game_date"]) - sl_sorted["prev_dt"]).dt.days
    ).fillna(99).clip(0, 30).astype(int)

    # ---- Statcast prev-year xERA / xwOBA-against (NBA DARKO analog) ----
    # Merge each starter's PRIOR year's Statcast xera + est_woba (xwOBA).
    # Leak-free: prev-year aggregates are fully knowable at game time.
    # Pitchers without qualifying prev-year data (rookies, low-volume,
    # post-trade newcomers) get the prior season's PA-weighted league mean.
    sl_sorted["sp_prev_year_xera"] = float("nan")
    sl_sorted["sp_prev_year_xwoba"] = float("nan")
    sl_sorted["sp_has_prev_year_statcast"] = 0  # binary flag; lets the
                                                # model condition on signal
                                                # quality (rookies vs vets)
    # Luck residuals (regression signal). Positive = pitcher was UNLUCKY
    # last year (ERA/wOBA worse than expected) → expect improvement.
    # Markets tend to price raw ERA; xERA-based view is the edge.
    sl_sorted["sp_prev_year_era_minus_xera"] = float("nan")
    sl_sorted["sp_prev_year_woba_minus_xwoba"] = float("nan")
    for yr in sorted(sl_sorted["season"].unique()):
        prev_yr = yr - 1
        path = DATA / "statcast" / f"pitcher_{prev_yr}.parquet"
        if not path.exists():
            continue
        sc = pd.read_parquet(path)[["player_id", "xera", "est_woba", "pa",
                                                "era", "woba"]].copy()
        # Min-PA threshold: 20 PA is a low bar but still filters out 1-2
        # appearance call-ups whose xERA is dominated by a single inning.
        sc = sc[sc["pa"] >= 20].copy()
        sc["era_minus_xera"] = sc["era"] - sc["xera"]
        sc["woba_minus_xwoba"] = sc["woba"] - sc["est_woba"]
        # League-mean fill values for pitchers absent from prev-year data
        league_xera = float((sc["xera"] * sc["pa"]).sum() / sc["pa"].sum())
        league_xwoba = float((sc["est_woba"] * sc["pa"]).sum() / sc["pa"].sum())
        # Luck residuals are mean-zero by construction across the league,
        # so fill missing pitchers with 0.0 (no information).
        sc = sc[["player_id", "xera", "est_woba",
                    "era_minus_xera", "woba_minus_xwoba"]].rename(columns={
            "player_id": "sp_id",
            "xera": "xera_lookup",
            "est_woba": "xwoba_lookup",
            "era_minus_xera": "era_minus_xera_lookup",
            "woba_minus_xwoba": "woba_minus_xwoba_lookup",
        })
        mask = sl_sorted["season"] == yr
        sub = sl_sorted.loc[mask, ["sp_id"]].merge(sc, on="sp_id", how="left")
        # Filled-in: have prev-year row → use it; else league mean / 0 residual
        has = sub["xera_lookup"].notna()
        sl_sorted.loc[mask, "sp_prev_year_xera"] = (
            sub["xera_lookup"].fillna(league_xera).values)
        sl_sorted.loc[mask, "sp_prev_year_xwoba"] = (
            sub["xwoba_lookup"].fillna(league_xwoba).values)
        sl_sorted.loc[mask, "sp_prev_year_era_minus_xera"] = (
            sub["era_minus_xera_lookup"].fillna(0.0).values)
        sl_sorted.loc[mask, "sp_prev_year_woba_minus_xwoba"] = (
            sub["woba_minus_xwoba_lookup"].fillna(0.0).values)
        sl_sorted.loc[mask, "sp_has_prev_year_statcast"] = has.astype(int).values

    keep = ["gamePk", "team_id", "sp_id",
            "sp_pre_era", "sp_pre_k_per_bf", "sp_pre_bb_per_bf",
            "sp_pre_hr_per_bf", "sp_pre_k_minus_bb_per_bf",
            "sp_n_prior_starts",
            "sp_recent_era_l6", "sp_recent_k_per_bf_l6",
            "sp_recent_bb_per_bf_l6",
            "sp_days_rest",
            "sp_prev_year_xera", "sp_prev_year_xwoba",
            "sp_prev_year_era_minus_xera", "sp_prev_year_woba_minus_xwoba",
            "sp_has_prev_year_statcast"]
    out = sl_sorted[keep].copy()
    # Coerce nullable-with-NA columns to float64 (parquet-friendly + lets
    # downstream nsmallest/sort/etc. work without dtype=object errors).
    for c in ("sp_pre_era", "sp_pre_k_per_bf", "sp_pre_bb_per_bf",
              "sp_pre_hr_per_bf", "sp_pre_k_minus_bb_per_bf",
              "sp_recent_era_l6", "sp_recent_k_per_bf_l6",
              "sp_recent_bb_per_bf_l6",
              "sp_prev_year_xera", "sp_prev_year_xwoba",
              "sp_prev_year_era_minus_xera", "sp_prev_year_woba_minus_xwoba"):
        out[c] = pd.to_numeric(out[c], errors="coerce").astype("float64")
    out.to_parquet(OUT_PATH, index=False)
    print(f"\nwrote {OUT_PATH}: {OUT_PATH.stat().st_size/1024:.1f} KB  "
          f"({len(out)} rows)", file=sys.stderr)

    # Sanity: top-5 lowest sp_pre_era for pitchers with >50 prior starts
    print("\nTop 5 SP pre-game ERA (pitchers w/ >=50 prior starts):",
          file=sys.stderr)
    top = out[out["sp_n_prior_starts"] >= 50].nsmallest(5, "sp_pre_era")
    for _, r in top.iterrows():
        print(f"  pk={r.gamePk}  sp_id={r.sp_id}  "
              f"era={r.sp_pre_era:.2f}  prior_starts={r.sp_n_prior_starts}",
              file=sys.stderr)

    miss_era = out["sp_pre_era"].isna().sum()
    miss_recent = out["sp_recent_era_l6"].isna().sum()
    print(f"\nNaN check: sp_pre_era NaN = {miss_era} ({miss_era/len(out)*100:.1f}%)  "
          f"sp_recent_era_l6 NaN = {miss_recent} "
          f"({miss_recent/len(out)*100:.1f}%)", file=sys.stderr)
    print(f"  (NaNs are first-start-of-season pitchers; leak-free by design)",
          file=sys.stderr)
    return 0


def add_starter_features(df: pd.DataFrame) -> pd.DataFrame:
    """Merge starter_features.parquet onto df. Adds sp_* on the team side
    and opp_sp_* on the opponent side."""
    if not OUT_PATH.exists():
        out = df.copy()
        for c in ("sp_pre_era", "sp_pre_k_per_bf", "sp_pre_bb_per_bf",
                  "sp_pre_k_minus_bb_per_bf", "sp_pre_hr_per_bf",
                  "sp_recent_era_l6", "sp_recent_k_per_bf_l6",
                  "sp_recent_bb_per_bf_l6", "sp_days_rest",
                  "sp_n_prior_starts",
                  "sp_prev_year_xera", "sp_prev_year_xwoba",
                  "sp_prev_year_era_minus_xera",
                  "sp_prev_year_woba_minus_xwoba",
                  "sp_has_prev_year_statcast",
                  "opp_sp_pre_era", "opp_sp_pre_k_per_bf",
                  "opp_sp_pre_bb_per_bf", "opp_sp_pre_k_minus_bb_per_bf",
                  "opp_sp_pre_hr_per_bf", "opp_sp_recent_era_l6",
                  "opp_sp_recent_k_per_bf_l6", "opp_sp_recent_bb_per_bf_l6",
                  "opp_sp_days_rest", "opp_sp_n_prior_starts",
                  "opp_sp_prev_year_xera", "opp_sp_prev_year_xwoba",
                  "opp_sp_prev_year_era_minus_xera",
                  "opp_sp_prev_year_woba_minus_xwoba",
                  "opp_sp_has_prev_year_statcast",
                  "sp_xera_matchup_diff", "sp_xwoba_matchup_diff"):
            out[c] = float("nan")
        return out
    sf = pd.read_parquet(OUT_PATH).drop(columns=["sp_id"])
    team_view = sf.copy()
    opp_view = sf.rename(columns={"team_id": "opp_id",
                                  **{c: f"opp_{c}" for c in sf.columns
                                     if c not in ("gamePk", "team_id")}})
    out = df.merge(team_view, on=["gamePk", "team_id"], how="left")
    out = out.merge(opp_view, on=["gamePk", "opp_id"], how="left")
    # Direct matchup diffs (negative = home SP projects better than away)
    out["sp_xera_matchup_diff"] = (
        out["sp_prev_year_xera"] - out["opp_sp_prev_year_xera"])
    out["sp_xwoba_matchup_diff"] = (
        out["sp_prev_year_xwoba"] - out["opp_sp_prev_year_xwoba"])
    return out


if __name__ == "__main__":
    sys.exit(main())
