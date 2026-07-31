#!/usr/bin/env python3
"""Build rolling-form features per (match, player_slot).

Reads sc2/data/historical/base.parquet and produces form.parquet keyed
on match_id. For each player slot (p1, p2) we compute point-in-time
form features that USE ONLY MATCHES BEFORE THIS MATCH'S DATE. No
lookahead: a feature for match M dated 2026-05-10 sees only that
player's matches dated < 2026-05-10.

Per-slot features (suffixed _p1 / _p2):
  matches_l30, matches_l90      — count in trailing window
  wins_l30,    wins_l90         — wins in trailing window
  winrate_l30, winrate_l90      — wins / matches (NaN if no matches)
  matchup_matches_l90           — count vs SAME race as opponent in this match
  matchup_wins_l90              — wins vs that race
  matchup_winrate_l90           — NaN if no matches in window
  days_since_last_match         — calendar days since previous match
  current_streak                — signed integer (+N wins, -N losses)
  career_matches                — total prior matches in dataset
  career_winrate                — win rate over all prior matches

The implementation walks each player's match history in chronological
order using a single pass with deque-based rolling counters. O(N) per
player, where N = #matches for that player.
"""
from __future__ import annotations

import sys
from collections import deque
from datetime import datetime, timezone, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data" / "historical"
SRC = DATA / "base.parquet"
OUT = DATA / "form.parquet"
LOG_PATH = DATA / "build_form.log"

W30 = pd.Timedelta(days=30)
W90 = pd.Timedelta(days=90)


def log(msg: str) -> None:
    line = f"{datetime.now(timezone.utc).isoformat(timespec='seconds')} {msg}"
    print(line, flush=True)
    with LOG_PATH.open("a") as f:
        f.write(line + "\n")


def _explode_to_player_rows(base: pd.DataFrame) -> pd.DataFrame:
    """Long form: one row per (match_id, player_id). 'self_won' is
    whether THIS player won; 'opp_race' is the opponent's race in this
    match (NOT main-race). 'is_p1' flags which slot the player occupied."""
    p1 = base[["match_id", "date", "p1_id", "p2_race", "won_by_p1"]].copy()
    p1 = p1.rename(columns={
        "p1_id": "player_id",
        "p2_race": "opp_race",
    })
    p1["self_won"] = p1.pop("won_by_p1")
    p1["is_p1"] = 1

    p2 = base[["match_id", "date", "p2_id", "p1_race", "won_by_p1"]].copy()
    p2 = p2.rename(columns={
        "p2_id": "player_id",
        "p1_race": "opp_race",
    })
    p2["self_won"] = 1 - p2.pop("won_by_p1")
    p2["is_p1"] = 0

    out = pd.concat([p1, p2], ignore_index=True)
    out = out.sort_values(["player_id", "date", "match_id"],
                                kind="mergesort").reset_index(drop=True)
    return out


def _compute_player_form(g: pd.DataFrame) -> pd.DataFrame:
    """For one player's sorted match stream, append rolling-form columns.
    g must be sorted (date asc, match_id asc). Returns a NEW dataframe
    with the same index + appended columns."""
    n = len(g)
    dates = g["date"].values
    wins = g["self_won"].values
    opps = g["opp_race"].values

    # Trailing windows held as deques of (date_ns, win_bit, opp_race)
    w30: deque = deque()
    w90: deque = deque()
    w90_matchup: dict[str, deque] = {}
    # Outputs
    out_matches_l30 = np.zeros(n, dtype=np.int32)
    out_wins_l30 = np.zeros(n, dtype=np.int32)
    out_matches_l90 = np.zeros(n, dtype=np.int32)
    out_wins_l90 = np.zeros(n, dtype=np.int32)
    out_matches_mu_l90 = np.zeros(n, dtype=np.int32)
    out_wins_mu_l90 = np.zeros(n, dtype=np.int32)
    out_days_since = np.full(n, np.nan, dtype=np.float64)
    out_streak = np.zeros(n, dtype=np.int32)
    out_career_n = np.zeros(n, dtype=np.int32)
    out_career_w = np.zeros(n, dtype=np.int32)

    last_match_date = None
    streak = 0  # running streak BEFORE the current match
    career_n = 0
    career_w = 0
    NS_30 = int(W30.total_seconds() * 1e9)
    NS_90 = int(W90.total_seconds() * 1e9)

    for i in range(n):
        d_ns = int(pd.Timestamp(dates[i]).value)
        # Evict expired entries (strictly older than the window)
        cutoff30 = d_ns - NS_30
        cutoff90 = d_ns - NS_90
        while w30 and w30[0][0] <= cutoff30:
            w30.popleft()
        while w90 and w90[0][0] <= cutoff90:
            w90.popleft()
        for race, dq in w90_matchup.items():
            while dq and dq[0][0] <= cutoff90:
                dq.popleft()

        # READ the window state — these are the features for this row.
        out_matches_l30[i] = len(w30)
        out_wins_l30[i] = sum(1 for _, w in w30 if w)
        out_matches_l90[i] = len(w90)
        out_wins_l90[i] = sum(1 for _, w in w90 if w)
        mu = opps[i]
        mu_dq = w90_matchup.get(mu)
        if mu_dq:
            out_matches_mu_l90[i] = len(mu_dq)
            out_wins_mu_l90[i] = sum(1 for _, w in mu_dq if w)

        if last_match_date is not None:
            out_days_since[i] = (d_ns - last_match_date) / 1e9 / 86400
        out_streak[i] = streak
        out_career_n[i] = career_n
        out_career_w[i] = career_w

        # NOW UPDATE state to reflect THIS match (used by next iteration)
        won = bool(wins[i])
        w30.append((d_ns, won))
        w90.append((d_ns, won))
        w90_matchup.setdefault(mu, deque()).append((d_ns, won))
        last_match_date = d_ns
        if won:
            streak = streak + 1 if streak >= 0 else 1
            career_w += 1
        else:
            streak = streak - 1 if streak <= 0 else -1
        career_n += 1

    out = g.copy()
    out["matches_l30"] = out_matches_l30
    out["wins_l30"] = out_wins_l30
    out["matches_l90"] = out_matches_l90
    out["wins_l90"] = out_wins_l90
    out["matchup_matches_l90"] = out_matches_mu_l90
    out["matchup_wins_l90"] = out_wins_mu_l90
    out["days_since_last_match"] = out_days_since
    out["current_streak"] = out_streak
    out["career_matches"] = out_career_n
    out["career_wins"] = out_career_w
    return out


def build() -> pd.DataFrame:
    log(f"loading {SRC.name}")
    base = pd.read_parquet(SRC)
    log(f"  loaded {len(base):,} base rows")

    long_df = _explode_to_player_rows(base)
    log(f"  exploded to {len(long_df):,} (match, player) rows "
        f"across {long_df.player_id.nunique():,} unique players")

    # Group by player and walk each in chronological order.
    pieces = []
    n_players = long_df.player_id.nunique()
    for i, (_, g) in enumerate(long_df.groupby("player_id", sort=False)):
        pieces.append(_compute_player_form(g))
        if (i + 1) % 1000 == 0:
            log(f"  processed {i+1:,}/{n_players:,} players")
    log(f"  processed {n_players:,}/{n_players:,} players")
    long_with_form = pd.concat(pieces, ignore_index=True)

    # Derived ratios
    def _safe_ratio(num: pd.Series, denom: pd.Series) -> pd.Series:
        return np.where(denom > 0, num / denom.replace(0, np.nan), np.nan)
    long_with_form["winrate_l30"] = _safe_ratio(
        long_with_form.wins_l30, long_with_form.matches_l30)
    long_with_form["winrate_l90"] = _safe_ratio(
        long_with_form.wins_l90, long_with_form.matches_l90)
    long_with_form["matchup_winrate_l90"] = _safe_ratio(
        long_with_form.matchup_wins_l90, long_with_form.matchup_matches_l90)
    long_with_form["career_winrate"] = _safe_ratio(
        long_with_form.career_wins, long_with_form.career_matches)

    # Pivot to wide: one row per match_id with p1/p2 suffixed cols.
    feat_cols = ["matches_l30", "wins_l30", "winrate_l30",
                  "matches_l90", "wins_l90", "winrate_l90",
                  "matchup_matches_l90", "matchup_wins_l90",
                  "matchup_winrate_l90",
                  "days_since_last_match", "current_streak",
                  "career_matches", "career_wins", "career_winrate"]
    p1_df = (long_with_form[long_with_form.is_p1 == 1]
                  [["match_id"] + feat_cols]
                  .rename(columns={c: f"{c}_p1" for c in feat_cols}))
    p2_df = (long_with_form[long_with_form.is_p1 == 0]
                  [["match_id"] + feat_cols]
                  .rename(columns={c: f"{c}_p2" for c in feat_cols}))
    out = p1_df.merge(p2_df, on="match_id", how="outer", validate="1:1")
    out = out.sort_values("match_id").reset_index(drop=True)
    return out


def main() -> int:
    log("=== build_form START ===")
    df = build()
    df.to_parquet(OUT, index=False)
    log(f"  wrote {OUT.name}: {len(df):,} rows, {len(df.columns)} cols")
    # Sanity checks
    log(f"  winrate_l90_p1 non-null: "
        f"{df.winrate_l90_p1.notna().sum():,} ({100*df.winrate_l90_p1.notna().mean():.1f}%)")
    log(f"  matchup_winrate_l90_p1 non-null: "
        f"{df.matchup_winrate_l90_p1.notna().sum():,}")
    log(f"  mean career_matches_p1: {df.career_matches_p1.mean():.1f}")
    log(f"  mean career_matches_p2: {df.career_matches_p2.mean():.1f}")
    log("=== build_form DONE ===")
    return 0


if __name__ == "__main__":
    sys.exit(main())
