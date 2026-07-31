#!/usr/bin/env python3
"""A3 features: Glicko-2 staleness proxy + cross-region historical prior.

Glicko-2 staleness proxy: Glicko's RD (rating deviation) grows during
inactivity. Implementing full Glicko-2 is heavy; the simplest faithful
proxy is per-player days-since-last-game. After roster moves or off-
seasons, this grows, capturing "uncertain rating".

Features per series:
  - player_staleness_avg_a / _b   — mean days-since-last-game across 5 starters
  - player_staleness_max_a / _b   — max days-since-last-game (worst staleness)
  - player_form_l20_a / _b        — mean per-starter L20-game winrate
  - region_prior_a / _b           — for international matches: historical
                                    winrate of team's region vs opponent's
                                    region at past international events
                                    (0 if same region or no history)

Run:
    python3 lol/scripts/build_glicko_region_features.py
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
LOG_PATH = DATA / "build_glicko_region.log"

INTL_LEAGUES = {"MSI", "WLDs", "Worlds", "WCS", "First Stand", "FS", "EWC"}

# Map team_id to its "home" region (most-frequent league across history).
# Built dynamically from data.


def log(msg: str) -> None:
    line = f"{datetime.now(timezone.utc).isoformat(timespec='seconds')} {msg}"
    print(line, flush=True)
    with LOG_PATH.open("a") as f:
        f.write(line + "\n")


def build_features(series: pd.DataFrame, games: pd.DataFrame) -> pd.DataFrame:
    games = games.sort_values("date").reset_index(drop=True)
    series = series.sort_values("date").reset_index(drop=True)

    # Per-player last-game-date + L20 game results
    player_last_game: dict[str, pd.Timestamp] = {}
    player_recent: dict[str, list[int]] = defaultdict(list)

    # Per-team region map (most-frequent domestic league)
    team_league_counts: dict[str, dict[str, int]] = defaultdict(lambda: defaultdict(int))

    # Cross-region historical winrate at intl events
    # region_h2h[(reg_a, reg_b)] = (wins_a, total)
    region_h2h: dict[tuple[str, str], list[int]] = defaultdict(lambda: [0, 0])

    rows = []
    g_idx = 0
    for _, sr in series.iterrows():
        d = sr["date"]
        cur_league = sr["league"]
        # Advance state to include all games strictly before d
        while g_idx < len(games) and games.iloc[g_idx]["date"] < d:
            g = games.iloc[g_idx]
            blue_starters = g["blue_starters"]
            red_starters = g["red_starters"]
            blue_tid = str(g["blue_teamid"])
            red_tid = str(g["red_teamid"])
            blue_won = int(g["blue_result"]) == 1
            blue_league = g["league"]
            red_league = g["league"]  # same game = same league

            # Update per-player records
            for p in blue_starters:
                player_last_game[str(p)] = g["date"]
                player_recent[str(p)].append(1 if blue_won else 0)
                if len(player_recent[str(p)]) > 20:
                    player_recent[str(p)].pop(0)
            for p in red_starters:
                player_last_game[str(p)] = g["date"]
                player_recent[str(p)].append(0 if blue_won else 1)
                if len(player_recent[str(p)]) > 20:
                    player_recent[str(p)].pop(0)

            # Update team-region counts (count games per non-intl league)
            if blue_league not in INTL_LEAGUES:
                team_league_counts[blue_tid][blue_league] += 1
                team_league_counts[red_tid][red_league] += 1

            # If intl match: figure out the two teams' regions, update h2h
            if blue_league in INTL_LEAGUES:
                blue_reg = max(team_league_counts[blue_tid].items(),
                                key=lambda x: x[1], default=("?", 0))[0]
                red_reg = max(team_league_counts[red_tid].items(),
                               key=lambda x: x[1], default=("?", 0))[0]
                if blue_reg != "?" and red_reg != "?" and blue_reg != red_reg:
                    if blue_won:
                        region_h2h[(blue_reg, red_reg)][0] += 1
                        region_h2h[(red_reg, blue_reg)][1] += 1
                    else:
                        region_h2h[(red_reg, blue_reg)][0] += 1
                        region_h2h[(blue_reg, red_reg)][1] += 1
                    region_h2h[(blue_reg, red_reg)][1] += 1
                    region_h2h[(red_reg, blue_reg)][1] += 1
            g_idx += 1

        out = {"series_id": sr["series_id"]}
        for side in ("a", "b"):
            starters = sr[f"starters_{side}"]
            tid = str(sr[f"team_{side}_id"])
            # Staleness
            days = []
            forms = []
            for p in starters:
                pl = player_last_game.get(str(p))
                if pl is not None:
                    days.append((d - pl).total_seconds() / 86400.0)
                else:
                    days.append(180.0)  # large default for never-seen
                pr = player_recent.get(str(p), [])
                if pr:
                    forms.append(float(np.mean(pr)))
                else:
                    forms.append(0.5)
            out[f"player_staleness_avg_{side}"] = float(np.mean(days))
            out[f"player_staleness_max_{side}"] = float(max(days))
            out[f"player_form_l20_{side}"] = float(np.mean(forms))

        # Region prior for international matches
        if cur_league in INTL_LEAGUES:
            tid_a = str(sr["team_a_id"])
            tid_b = str(sr["team_b_id"])
            reg_a = max(team_league_counts[tid_a].items(),
                         key=lambda x: x[1], default=("?", 0))[0]
            reg_b = max(team_league_counts[tid_b].items(),
                         key=lambda x: x[1], default=("?", 0))[0]
            if reg_a != "?" and reg_b != "?" and reg_a != reg_b:
                w_a, tot_a = region_h2h[(reg_a, reg_b)]
                w_b, tot_b = region_h2h[(reg_b, reg_a)]
                if tot_a >= 5:
                    out["region_prior_a"] = w_a / tot_a
                    out["region_prior_b"] = w_b / tot_b
                else:
                    out["region_prior_a"] = 0.5
                    out["region_prior_b"] = 0.5
            else:
                out["region_prior_a"] = 0.5
                out["region_prior_b"] = 0.5
        else:
            out["region_prior_a"] = 0.5
            out["region_prior_b"] = 0.5

        # Diffs
        for k in ("player_staleness_avg", "player_staleness_max",
                   "player_form_l20", "region_prior"):
            out[f"{k}_diff"] = out[f"{k}_a"] - out[f"{k}_b"]
        rows.append(out)

    return pd.DataFrame(rows)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    args = ap.parse_args()

    log("=== build_glicko_region_features START ===")
    series = pd.read_parquet(DATA / "series.parquet")
    games = pd.read_parquet(DATA / "oe_games_clean.parquet")
    series["date"] = pd.to_datetime(series["date"])
    games["date"] = pd.to_datetime(games["date"])
    log(f"loaded series={len(series):,} games={len(games):,}")

    feat = build_features(series, games)
    out = DATA / "glicko_region_features.parquet"
    feat.to_parquet(out, index=False)
    log(f"wrote {out.name} shape={feat.shape}")

    # Sanity printout
    s_recent = feat.merge(
        series[["series_id", "date", "league", "team_a_name", "team_b_name"]],
        on="series_id").sort_values("date").tail(5)
    for _, r in s_recent.iterrows():
        log(f"  {r.date.date()} {r.league} {r.team_a_name} vs {r.team_b_name}: "
            f"stale_avg=({r.get('player_staleness_avg_a'):.1f},"
            f"{r.get('player_staleness_avg_b'):.1f}) "
            f"form_l20=({r.get('player_form_l20_a'):.2f},"
            f"{r.get('player_form_l20_b'):.2f}) "
            f"region_prior_diff={r.get('region_prior_diff'):+.2f}")

    log("=== build_glicko_region_features DONE ===")
    return 0


if __name__ == "__main__":
    sys.exit(main())
