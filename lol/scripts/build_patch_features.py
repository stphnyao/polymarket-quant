#!/usr/bin/env python3
"""Patch-specific team form features (A2 of feature research).

Hypothesis (per v4 readout): LPL + LCK markets are sharp because
they price patch-specific meta adaptation. Korean and Chinese pro
scenes systematically out-prep patches. v3/v4 features capture
general form but not patch-specific signal.

Features per team, per series, walk-forward:
  - patch_team_winrate         — team's winrate on current patch
                                 (NaN if no prior games on this patch)
  - patch_team_n_games         — # team games played on current patch
                                 prior to this series
  - patch_team_winrate_delta   — patch winrate − team's trailing
                                 200-game overall winrate
  - patch_team_champ_pool      — # distinct champions used by team
                                 on current patch
  - patch_team_days_active     — days since team's first game on
                                 current patch (0 if none yet)
  - patch_team_recent_trend    — winrate on (current patch ∪ last
                                 patch) minus 2-patches-back winrate
                                 (capture meta-shift response)

Diff features (a − b) included.

Run:
    python3 lol/scripts/build_patch_features.py
"""

from __future__ import annotations

import argparse
import sys
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data" / "historical"
LOG_PATH = DATA / "build_patch_features.log"


def log(msg: str) -> None:
    line = f"{datetime.now(timezone.utc).isoformat(timespec='seconds')} {msg}"
    print(line, flush=True)
    with LOG_PATH.open("a") as f:
        f.write(line + "\n")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    args = ap.parse_args()

    log("=== build_patch_features START ===")
    series = pd.read_parquet(DATA / "series.parquet")
    games = pd.read_parquet(DATA / "oe_games_clean.parquet")
    series["date"] = pd.to_datetime(series["date"])
    games["date"] = pd.to_datetime(games["date"])
    log(f"loaded series={len(series):,} games={len(games):,}")

    # Per-team per-patch state: games-played, wins, first-seen date,
    # champion set (union of pick1..pick5)
    team_patch_games: dict[tuple[str, str], int] = defaultdict(int)
    team_patch_wins: dict[tuple[str, str], int] = defaultdict(int)
    team_patch_first: dict[tuple[str, str], pd.Timestamp] = {}
    team_patch_champs: dict[tuple[str, str], set[str]] = defaultdict(set)
    # Trailing overall winrate (last 200 games for stability)
    team_recent_results: dict[str, list[int]] = defaultdict(list)
    # Per-team patch sequence (ordered) for trend feature
    team_patch_order: dict[str, list[str]] = defaultdict(list)
    team_patch_seen: dict[str, set[str]] = defaultdict(set)

    # Sort games + series chronologically
    games = games.sort_values("date").reset_index(drop=True)
    series = series.sort_values("date").reset_index(drop=True)

    # We need to look up state AT each series's date. Approach: build
    # a per-game stream, advance state strictly before each series's date.
    # Pre-extract game-team rows: (date, gameid, teamid, patch, result, picks)
    game_rows = []
    for _, g in games.iterrows():
        gp = str(g.get("patch") or "")
        picks_blue = []  # we don't have these from the cleaned series; pull from raw later
        # Cleaned schema has starters_blue/starters_red but those are player IDs,
        # not champions. We approximate champ pool via picks recorded in oe_games_clean
        # — but build_base_dataframe didn't preserve those. We'll fall back to
        # # of games per patch as a champion-pool proxy (count games rather than
        # distinct champions). Future improvement: re-add picks to oe_games_clean.
        game_rows.append({
            "date": g["date"],
            "blue_teamid": str(g["blue_teamid"]),
            "blue_result": int(g["blue_result"]),
            "red_teamid": str(g["red_teamid"]),
            "red_result": int(g["red_result"]),
            "patch": gp,
        })

    # Pre-load champion picks from raw OE (one query, then per-gameid lookup)
    log("  loading champion picks from raw OE...")
    oe_raw = pd.read_parquet(DATA / "oe_games.parquet")
    team_pick_rows = oe_raw[oe_raw["position"] == "team"][
        ["gameid", "teamid", "pick1", "pick2", "pick3", "pick4", "pick5"]
    ].copy()
    team_pick_rows["teamid"] = team_pick_rows["teamid"].astype(str)
    team_pick_rows["gameid"] = team_pick_rows["gameid"].astype(str)
    picks_by_team_game: dict[tuple[str, str], list[str]] = {}
    for _, r in team_pick_rows.iterrows():
        picks = [str(r.get(f"pick{i}") or "") for i in range(1, 6)]
        picks = [p for p in picks if p and p != "nan"]
        picks_by_team_game[(str(r["gameid"]), str(r["teamid"]))] = picks
    log(f"  loaded {len(picks_by_team_game):,} (game, team) pick lists")

    # Streamed walk-forward
    g_idx = 0
    games["gameid"] = games["gameid"].astype(str)
    rows = []
    for _, sr in series.iterrows():
        d = sr["date"]
        # Advance state to include all games strictly before d
        while g_idx < len(games) and games.iloc[g_idx]["date"] < d:
            g = games.iloc[g_idx]
            gp = str(g.get("patch") or "")
            gid = str(g["gameid"])
            for side in ("blue", "red"):
                tid = str(g[f"{side}_teamid"])
                res = int(g[f"{side}_result"])
                team_recent_results[tid].append(res)
                if len(team_recent_results[tid]) > 200:
                    team_recent_results[tid].pop(0)
                if gp:
                    key = (tid, gp)
                    team_patch_games[key] += 1
                    team_patch_wins[key] += res
                    if key not in team_patch_first:
                        team_patch_first[key] = g["date"]
                    # Add champions
                    picks = picks_by_team_game.get((gid, tid), [])
                    team_patch_champs[key].update(picks)
                    if gp not in team_patch_seen[tid]:
                        team_patch_order[tid].append(gp)
                        team_patch_seen[tid].add(gp)
            g_idx += 1

        # Read state for this series's two teams
        out = {"series_id": sr["series_id"]}
        cur_patch = str(sr.get("patch") or "")
        for side in ("a", "b"):
            tid = str(sr[f"team_{side}_id"])
            key = (tid, cur_patch)
            games_pp = team_patch_games[key]
            wins_pp = team_patch_wins[key]
            wr_pp = (wins_pp / games_pp) if games_pp > 0 else np.nan
            # Trailing overall winrate
            overall_results = team_recent_results[tid]
            wr_overall = (np.mean(overall_results)
                           if overall_results else 0.5)
            wr_delta = (wr_pp - wr_overall) if not np.isnan(wr_pp) else np.nan
            pool = len(team_patch_champs[key])
            days_active = ((d - team_patch_first[key]).total_seconds() / 86400.0
                           if key in team_patch_first else 0.0)
            # Recent trend: winrate on (current ∪ prev patch) − winrate on
            # 2-patches-back. Requires team_patch_order.
            order = team_patch_order[tid]
            trend = np.nan
            if cur_patch in order:
                idx = order.index(cur_patch)
                cur_prev = []
                if idx >= 0:
                    cur_prev.append(order[idx])
                if idx - 1 >= 0:
                    cur_prev.append(order[idx - 1])
                back2 = order[idx - 2] if idx - 2 >= 0 else None
                cur_w = sum(team_patch_wins[(tid, p)] for p in cur_prev)
                cur_g = sum(team_patch_games[(tid, p)] for p in cur_prev)
                back_w = (team_patch_wins[(tid, back2)] if back2 else 0)
                back_g = (team_patch_games[(tid, back2)] if back2 else 0)
                if cur_g >= 3 and back_g >= 3:
                    trend = (cur_w / cur_g) - (back_w / back_g)
            out[f"pf_winrate_{side}"] = wr_pp
            out[f"pf_n_games_{side}"] = int(games_pp)
            out[f"pf_winrate_delta_{side}"] = wr_delta
            out[f"pf_champ_pool_{side}"] = int(pool)
            out[f"pf_days_active_{side}"] = float(days_active)
            out[f"pf_recent_trend_{side}"] = trend
        # Diffs
        for k in ("winrate", "n_games", "winrate_delta",
                   "champ_pool", "days_active", "recent_trend"):
            a = out[f"pf_{k}_a"]; b = out[f"pf_{k}_b"]
            if pd.notna(a) and pd.notna(b):
                out[f"pf_{k}_diff"] = a - b
            else:
                out[f"pf_{k}_diff"] = np.nan
        rows.append(out)

    feat = pd.DataFrame(rows)
    out_path = DATA / "patch_features.parquet"
    feat.to_parquet(out_path, index=False)
    log(f"wrote {out_path.name}  shape={feat.shape}")

    # Sanity
    most_recent = feat.merge(series[["series_id", "date", "league",
                                       "team_a_name", "team_b_name", "patch"]],
                              on="series_id").sort_values("date").tail(3)
    for _, r in most_recent.iterrows():
        log(f"  {r.date.date()} {r.league} patch={r.patch} "
            f"{r.team_a_name} vs {r.team_b_name}: "
            f"wr_diff={r.get('pf_winrate_diff'):+.2f}  "
            f"n_diff={r.get('pf_n_games_diff'):+d}  "
            f"pool_diff={r.get('pf_champ_pool_diff'):+d}")

    log("=== build_patch_features DONE ===")
    return 0


if __name__ == "__main__":
    sys.exit(main())
