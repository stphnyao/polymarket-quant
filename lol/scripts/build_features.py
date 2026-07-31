#!/usr/bin/env python3
"""Build all v0 derived features in a single walk-forward pass.

Reads:  data/historical/series.parquet, oe_games_clean.parquet
Writes: data/historical/features.parquet (one row per series_id with
        all engineered features joined; ready to merge to series_elo)

Features (per framework §7):
  7.3 Roster stability:
    - roster_change_count_a, _b   (# starter changes vs prior series)
    - roster_avg_games_together_a, _b (mean games with current lineup)
  7.5 Recent form:
    - series_winrate_l10_a, _b
    - game_winrate_l30_a, _b
  7.6 H2H (same-roster-qualified):
    - h2h_a_series_winrate, h2h_recent_a_series_winrate
  7.7 Fatigue:
    - days_since_last_a, _b
    - games_last_7d_a, _b
    - games_diff_last_7d (a - b)
  7.8 International history:
    - intl_appearances_l2y_a, _b
  7.1 Patch age:
    - patch_age_days  (days since this patch's first appearance in OE)

All features walk-forward strictly: feature value at series S uses
only data with date < S.date.

Run:
    python3 lol/scripts/build_features.py
"""

from __future__ import annotations

import argparse
import sys
from collections import defaultdict, Counter
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data" / "historical"
LOG_PATH = DATA / "build_features.log"

INTL_LEAGUES = {"MSI", "WLDs", "Worlds", "WCS", "First Stand", "FS", "EWC"}


def log(msg: str) -> None:
    line = f"{datetime.now(timezone.utc).isoformat(timespec='seconds')} {msg}"
    print(line, flush=True)
    with LOG_PATH.open("a") as f:
        f.write(line + "\n")


def build_roster_features(series: pd.DataFrame) -> pd.DataFrame:
    """Per series, per team:
      - roster_change_count: # of starters different from team's most-recent prior series
      - roster_avg_games_together: mean games with the current lineup, trailing 30 series
    """
    s = series.sort_values("date").reset_index(drop=True)
    # Per-team history: list of (date, starters_set) tuples
    team_hist: dict[str, list[tuple[pd.Timestamp, frozenset[str]]]] = defaultdict(list)
    # Per-(team, lineup_set) running count of games-played-together
    lineup_count: dict[tuple[str, frozenset[str]], int] = defaultdict(int)

    rows = []
    for _, r in s.iterrows():
        out = {"series_id": r["series_id"]}
        for side in ("a", "b"):
            tid = r[f"team_{side}_id"]
            starters = frozenset(r[f"starters_{side}"])
            hist = team_hist[tid]
            if hist:
                prev_date, prev_starters = hist[-1]
                changes = len(starters - prev_starters)
            else:
                changes = 5  # first observed series — treat as fully new
            # Walk back at most 30 entries for "games together with this lineup"
            recent = hist[-30:]
            if recent:
                games_together = np.mean(
                    [len(s_prev & starters) for _, s_prev in recent]
                )
            else:
                games_together = 0.0
            out[f"roster_change_count_{side}"] = int(changes)
            out[f"roster_avg_games_together_{side}"] = float(games_together)
        # Append AFTER computing (walk-forward)
        for side in ("a", "b"):
            tid = r[f"team_{side}_id"]
            starters = frozenset(r[f"starters_{side}"])
            team_hist[tid].append((r["date"], starters))
        rows.append(out)
    return pd.DataFrame(rows)


def build_form_features(games: pd.DataFrame, series: pd.DataFrame) -> pd.DataFrame:
    """series_winrate_l10 and game_winrate_l30 per team, per series.

    series-level: looks at team's last 10 series outcomes prior to S
    game-level: looks at team's last 30 *games* prior to S
    """
    # Build per-team series outcome history (chronological)
    s = series.sort_values("date").reset_index(drop=True)
    series_outcomes: dict[str, list[int]] = defaultdict(list)  # 1=win, 0=loss
    game_outcomes: dict[str, list[int]] = defaultdict(list)

    # Pre-process games for fast per-team lookup
    g = games.sort_values("date").reset_index(drop=True)
    game_team_outcomes: list[tuple[str, str, int]] = []  # (date_str, teamid, result)
    for _, row in g.iterrows():
        d = row["date"]
        game_team_outcomes.append((d, row["blue_teamid"], int(row["blue_result"])))
        game_team_outcomes.append((d, row["red_teamid"], int(row["red_result"])))
    # Sort once, then group-stream
    game_team_outcomes.sort(key=lambda x: x[0])

    # Maintain a pointer into game_team_outcomes; for each series, advance
    # pointer up to (but not including) series.date, then read per-team trailing 30.
    g_idx = 0
    per_team_game_results: dict[str, list[int]] = defaultdict(list)

    rows = []
    for _, r in s.iterrows():
        d = r["date"]
        # Advance game pointer
        while g_idx < len(game_team_outcomes) and game_team_outcomes[g_idx][0] < d:
            _, tid, res = game_team_outcomes[g_idx]
            per_team_game_results[tid].append(res)
            g_idx += 1
        out = {"series_id": r["series_id"]}
        for side in ("a", "b"):
            tid = r[f"team_{side}_id"]
            so = series_outcomes[tid]
            go = per_team_game_results[tid]
            out[f"series_winrate_l10_{side}"] = (
                float(np.mean(so[-10:])) if len(so) >= 1 else 0.5
            )
            out[f"game_winrate_l30_{side}"] = (
                float(np.mean(go[-30:])) if len(go) >= 1 else 0.5
            )
            out[f"series_count_{side}"] = int(len(so))
        # Append AFTER reading
        won_a = int(r["won_by_team_a"])
        series_outcomes[r["team_a_id"]].append(won_a)
        series_outcomes[r["team_b_id"]].append(1 - won_a)
        rows.append(out)
    return pd.DataFrame(rows)


def build_h2h_features(series: pd.DataFrame) -> pd.DataFrame:
    """Same-roster-qualified H2H series win rate.

    Match a prior series for H2H only if both teams shared ≥4 of 5
    starters with their current rosters.
    """
    s = series.sort_values("date").reset_index(drop=True)
    # Per-pair history: list of (date, starters_a, starters_b, won_by_a)
    pair_hist: dict[tuple[str, str], list[tuple]] = defaultdict(list)

    rows = []
    for _, r in s.iterrows():
        pair = (r["team_a_id"], r["team_b_id"])
        hist = pair_hist[pair]
        cur_a = set(r["starters_a"])
        cur_b = set(r["starters_b"])
        # Filter to same-roster priors
        qualified = []
        for h_date, h_sa, h_sb, h_won in hist:
            if len(cur_a & h_sa) >= 4 and len(cur_b & h_sb) >= 4:
                qualified.append(h_won)
        if qualified:
            wr_all = float(np.mean(qualified))
            wr_recent = float(np.mean(qualified[-4:]))
        else:
            wr_all = 0.5
            wr_recent = 0.5
        rows.append({
            "series_id": r["series_id"],
            "h2h_a_winrate": wr_all,
            "h2h_recent_a_winrate": wr_recent,
            "h2h_n_priors": int(len(qualified)),
        })
        # Append AFTER
        pair_hist[pair].append((r["date"], cur_a, cur_b, int(r["won_by_team_a"])))
    return pd.DataFrame(rows)


def build_fatigue_features(games: pd.DataFrame, series: pd.DataFrame) -> pd.DataFrame:
    """days_since_last + games_last_7d per team."""
    s = series.sort_values("date").reset_index(drop=True)
    g = games.sort_values("date").reset_index(drop=True)
    # Per-team chronological game timestamps
    team_game_ts: dict[str, list[pd.Timestamp]] = defaultdict(list)
    flat = []
    for _, row in g.iterrows():
        flat.append((row["date"], row["blue_teamid"]))
        flat.append((row["date"], row["red_teamid"]))
    flat.sort(key=lambda x: x[0])

    g_idx = 0
    rows = []
    for _, r in s.iterrows():
        d = r["date"]
        while g_idx < len(flat) and flat[g_idx][0] < d:
            ts, tid = flat[g_idx]
            team_game_ts[tid].append(ts)
            g_idx += 1
        out = {"series_id": r["series_id"]}
        for side in ("a", "b"):
            tid = r[f"team_{side}_id"]
            ts_list = team_game_ts[tid]
            if ts_list:
                last_ts = ts_list[-1]
                days_since = float((d - last_ts).total_seconds() / 86400.0)
                cutoff = d - pd.Timedelta(days=7)
                games_7d = sum(1 for t in ts_list if t >= cutoff)
            else:
                days_since = 365.0
                games_7d = 0
            out[f"days_since_last_{side}"] = min(days_since, 365.0)
            out[f"games_last_7d_{side}"] = int(games_7d)
        out["games_diff_last_7d"] = (out["games_last_7d_a"]
                                      - out["games_last_7d_b"])
        rows.append(out)
    return pd.DataFrame(rows)


def build_intl_history(series: pd.DataFrame) -> pd.DataFrame:
    """# international appearances (Worlds/MSI/First Stand/EWC) in last 2 years."""
    s = series.sort_values("date").reset_index(drop=True)
    team_intl: dict[str, list[pd.Timestamp]] = defaultdict(list)

    rows = []
    for _, r in s.iterrows():
        d = r["date"]
        cutoff = d - pd.Timedelta(days=730)
        out = {"series_id": r["series_id"]}
        for side in ("a", "b"):
            tid = r[f"team_{side}_id"]
            count = sum(1 for t in team_intl[tid] if t >= cutoff)
            out[f"intl_appearances_l2y_{side}"] = int(count)
        # Append AFTER if this series is international
        if r["league"] in INTL_LEAGUES:
            team_intl[r["team_a_id"]].append(d)
            team_intl[r["team_b_id"]].append(d)
        rows.append(out)
    return pd.DataFrame(rows)


def build_patch_age(series: pd.DataFrame) -> pd.DataFrame:
    """Days since this patch's first appearance in OE data."""
    s = series.sort_values("date").reset_index(drop=True)
    patch_first_seen: dict[str, pd.Timestamp] = {}
    rows = []
    for _, r in s.iterrows():
        p = r["patch"]
        if p and p != "" and p not in patch_first_seen:
            patch_first_seen[p] = r["date"]
        if p and p in patch_first_seen:
            age = float((r["date"] - patch_first_seen[p]).total_seconds() / 86400.0)
        else:
            age = 0.0
        rows.append({"series_id": r["series_id"],
                      "patch_age_days": max(0.0, age)})
    return pd.DataFrame(rows)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    args = ap.parse_args()

    log("=== build_features START ===")
    series = pd.read_parquet(DATA / "series.parquet")
    games = pd.read_parquet(DATA / "oe_games_clean.parquet")
    series["date"] = pd.to_datetime(series["date"])
    games["date"] = pd.to_datetime(games["date"])
    log(f"loaded {len(series):,} series, {len(games):,} games")

    log("building roster stability...")
    roster = build_roster_features(series)
    log("building rolling form...")
    form = build_form_features(games, series)
    log("building H2H...")
    h2h = build_h2h_features(series)
    log("building fatigue...")
    fatigue = build_fatigue_features(games, series)
    log("building international history...")
    intl = build_intl_history(series)
    log("building patch age...")
    patch = build_patch_age(series)

    out = (series[["series_id"]]
           .merge(roster, on="series_id", how="left")
           .merge(form, on="series_id", how="left")
           .merge(h2h, on="series_id", how="left")
           .merge(fatigue, on="series_id", how="left")
           .merge(intl, on="series_id", how="left")
           .merge(patch, on="series_id", how="left"))
    path = DATA / "features.parquet"
    out.to_parquet(path, index=False)
    log(f"wrote {path.name} ({out.shape[0]} rows × {out.shape[1]} cols)")

    # Sanity printout
    log(f"feature columns: {list(out.columns)}")
    log("=== build_features DONE ===")
    return 0


if __name__ == "__main__":
    sys.exit(main())
