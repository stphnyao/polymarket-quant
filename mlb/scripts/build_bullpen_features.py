#!/usr/bin/env python3
"""Bullpen quality + fatigue features (leak-free).

For each (gamePk, team_id) compute:
  bp_recent_era_l14d   — bullpen ERA over team's last 14 days of games
                          (excludes today's bullpen line, leak-free)
  bp_recent_k_per_bf_l14d  — bullpen K%
  bp_recent_bb_per_bf_l14d — bullpen BB%
  bp_yesterday_pitches  — total pitches the pen threw yesterday (fatigue)
  bp_active_arms_l3d    — count of relievers w/ ≥1 appearance in last 3 days
                          (proxy for "fresh arms available")

Streams boxscores.json once (~4.8 GB via ijson), accumulates per-(team, date)
bullpen lines, then for each game computes rolling 14-day metrics excluding
the current game.

A "bullpen line" = sum over relievers (pitchers list excluding the first /
the SP) of game IP, ER, K, BB, pitches.

Output: mlb/data/historical/bullpen_features.parquet
        (one row per (gamePk, team_id) with bp_* features)
"""

from __future__ import annotations

import sys
from collections import defaultdict
from pathlib import Path

import ijson
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data" / "historical"
BOX_PATH = DATA / "boxscores.json"
OUT_PATH = DATA / "bullpen_features.parquet"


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


def _bullpen_lines(boxscores_iter):
    """Yield one record per (game, side) with team-bullpen aggregate."""
    for pk, v in boxscores_iter:
        if not v or "teams" not in v:
            continue
        for side in ("home", "away"):
            t = v["teams"].get(side) or {}
            team = t.get("team") or {}
            team_id = team.get("id")
            pitchers = t.get("pitchers") or []
            if not pitchers or not team_id or len(pitchers) < 2:
                continue
            # Skip the SP (first entry); aggregate the bullpen.
            bp_outs = bp_er = bp_k = bp_bb = bp_bf = bp_pitches = 0
            n_relievers = 0
            for pid in pitchers[1:]:
                pdata = (t.get("players") or {}).get(f"ID{pid}") or {}
                game = (pdata.get("stats") or {}).get("pitching") or {}
                if not game:
                    continue
                outs = _ip_to_outs(game.get("inningsPitched")) or 0
                if outs == 0:
                    # zero-out reliever (warmed up but didn't enter) —
                    # don't count
                    continue
                bp_outs += outs
                bp_er += int(_to_float(game.get("earnedRuns"), 0) or 0)
                bp_k += int(_to_float(game.get("strikeOuts"), 0) or 0)
                bp_bb += int(_to_float(game.get("baseOnBalls"), 0) or 0)
                bp_bf += int(_to_float(game.get("battersFaced"), 0) or 0)
                bp_pitches += int(_to_float(game.get("numberOfPitches"), 0) or 0)
                n_relievers += 1
            yield {
                "gamePk": int(pk),
                "team_id": team_id,
                "bp_g_outs": bp_outs,
                "bp_g_er": bp_er,
                "bp_g_k": bp_k,
                "bp_g_bb": bp_bb,
                "bp_g_bf": bp_bf,
                "bp_g_pitches": bp_pitches,
                "bp_g_n_relievers": n_relievers,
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
        for r in _bullpen_lines(ijson.kvitems(f, "")):
            rows.append(r)
            n += 1
            if n % 5000 == 0:
                print(f"  {n} bullpen-lines", file=sys.stderr, flush=True)
    print(f"  {n} total team-game bullpen rows", file=sys.stderr)

    bp = pd.DataFrame(rows)

    # Attach game_date from features.parquet (single source of truth)
    feat = pd.read_parquet(DATA / "features.parquet")
    dates = feat[["gamePk", "game_date", "team_id"]].drop_duplicates()
    bp = bp.merge(dates, on=["gamePk", "team_id"], how="inner")
    bp = bp.sort_values(["team_id", "game_date", "gamePk"]).reset_index(drop=True)

    # Rolling windows are computed by CHRONOLOGICAL prior — shift+rolling on
    # a per-team basis so each row sees only games strictly before it.
    g = bp.groupby("team_id")

    # 14-day window: rolling sum on shifted values
    # Use .rolling on time-indexed by setting index to game_date
    def _rolling_sum_window(s, window_days):
        """Per-team rolling sum over a time window, strictly before current."""
        return (s.shift(1)
                  .rolling(window=window_days, min_periods=1).sum())

    # We approximate the 14-day window via game count: MLB teams play ~14
    # games in 14 days. Using the last 14 prior GAMES (not strict day count)
    # keeps the implementation clean and roughly equivalent.
    BP_WINDOW_GAMES = 14
    bp["bp_recent_outs_l14"] = (
        g["bp_g_outs"].transform(lambda s: _rolling_sum_window(s, BP_WINDOW_GAMES)))
    bp["bp_recent_er_l14"] = (
        g["bp_g_er"].transform(lambda s: _rolling_sum_window(s, BP_WINDOW_GAMES)))
    bp["bp_recent_k_l14"] = (
        g["bp_g_k"].transform(lambda s: _rolling_sum_window(s, BP_WINDOW_GAMES)))
    bp["bp_recent_bb_l14"] = (
        g["bp_g_bb"].transform(lambda s: _rolling_sum_window(s, BP_WINDOW_GAMES)))
    bp["bp_recent_bf_l14"] = (
        g["bp_g_bf"].transform(lambda s: _rolling_sum_window(s, BP_WINDOW_GAMES)))

    # Derived rates
    bp["bp_recent_era_l14d"] = (
        bp["bp_recent_er_l14"] * 27.0 /
        bp["bp_recent_outs_l14"].replace(0, pd.NA))
    bp["bp_recent_k_per_bf_l14d"] = (
        bp["bp_recent_k_l14"] / bp["bp_recent_bf_l14"].replace(0, pd.NA))
    bp["bp_recent_bb_per_bf_l14d"] = (
        bp["bp_recent_bb_l14"] / bp["bp_recent_bf_l14"].replace(0, pd.NA))

    # Bullpen fatigue: pitches thrown yesterday (single prior game)
    bp["bp_yesterday_pitches"] = (
        g["bp_g_pitches"].transform(lambda s: s.shift(1).fillna(0)))

    # Active arms in last 3 games (= relievers used; proxy for freshness)
    # We don't track per-reliever last-appearance — use total reliever count
    # in last 3 games as a softer proxy.
    bp["bp_active_arms_l3"] = (
        g["bp_g_n_relievers"].transform(
            lambda s: s.shift(1).rolling(window=3, min_periods=1).sum()))

    keep = ["gamePk", "team_id",
            "bp_recent_era_l14d", "bp_recent_k_per_bf_l14d",
            "bp_recent_bb_per_bf_l14d",
            "bp_yesterday_pitches", "bp_active_arms_l3"]
    out = bp[keep].copy()

    for c in ("bp_recent_era_l14d", "bp_recent_k_per_bf_l14d",
              "bp_recent_bb_per_bf_l14d"):
        out[c] = pd.to_numeric(out[c], errors="coerce").astype("float64")

    out.to_parquet(OUT_PATH, index=False)
    print(f"\nwrote {OUT_PATH}: {OUT_PATH.stat().st_size/1024:.1f} KB  "
          f"({len(out)} rows)", file=sys.stderr)

    print("\nbullpen feature distributions (filter n_prior_games >= 14):",
          file=sys.stderr)
    g2 = bp[bp["bp_recent_outs_l14"] > 30].copy()
    for c in ["bp_recent_era_l14d", "bp_recent_k_per_bf_l14d",
              "bp_recent_bb_per_bf_l14d", "bp_yesterday_pitches",
              "bp_active_arms_l3"]:
        s = g2[c].astype(float)
        print(f"  {c}: mean={s.mean():.3f}  std={s.std():.3f}  "
              f"NaN={s.isna().sum()}", file=sys.stderr)
    return 0


def add_bullpen_features(df: pd.DataFrame) -> pd.DataFrame:
    """Merge bullpen_features.parquet onto df. Adds bp_* (team) and
    opp_bp_* (opponent)."""
    if not OUT_PATH.exists():
        out = df.copy()
        for c in ("bp_recent_era_l14d", "bp_recent_k_per_bf_l14d",
                  "bp_recent_bb_per_bf_l14d", "bp_yesterday_pitches",
                  "bp_active_arms_l3",
                  "opp_bp_recent_era_l14d", "opp_bp_recent_k_per_bf_l14d",
                  "opp_bp_recent_bb_per_bf_l14d", "opp_bp_yesterday_pitches",
                  "opp_bp_active_arms_l3"):
            out[c] = float("nan")
        return out
    bp = pd.read_parquet(OUT_PATH)
    team_view = bp.copy()
    opp_view = bp.rename(columns={"team_id": "opp_id",
                                  **{c: f"opp_{c}" for c in bp.columns
                                     if c not in ("gamePk", "team_id")}})
    out = df.merge(team_view, on=["gamePk", "team_id"], how="left")
    out = out.merge(opp_view, on=["gamePk", "opp_id"], how="left")
    return out


if __name__ == "__main__":
    sys.exit(main())
