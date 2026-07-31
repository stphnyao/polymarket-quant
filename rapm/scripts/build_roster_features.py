#!/usr/bin/env python3
"""Roster-continuity + roster-strength-change features (A.5 + A.7).

For each (team, season) compute a minute-weighted player vector. Then per
team-season pair compute:

    roster_continuity         = cosine_similarity(curr_vec, prev_vec)
                                  → 0 (full turnover) ... 1 (same roster)
    roster_strength_change    = Σ(min × RAPM)_curr − Σ(min × RAPM)_prev
                                  → +ve if roster upgrade, −ve if downgrade

Conditions trust on `prev_net_rating`: when continuity is low, prev_NR is
stale and the model should down-weight it. Strength_change captures whether
the roster turnover was an upgrade or downgrade.

Inputs:
    data/historical/plog_cache.parquet   (per-player game-level minutes)
    data/historical/scoreboards.json     (for season → date mapping)
    data/historical/rapm_<sy>_<sy+1>.parquet  (per-season RAPM, for strength)

Output:
    data/historical/roster_features.parquet
        columns: season, team_abbr,
                 roster_continuity, roster_strength_change

The output is keyed by (season, team_abbr) and merged into df by
add_roster_features(). Each game-row in season `sy` for team T gets the
(sy, T) row's continuity (vs sy-1) and strength_change (vs sy-1).
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data" / "historical"
OUT = DATA / "roster_features.parquet"


def _season_year(d) -> int:
    return d.year if d.month >= 10 else d.year - 1


def _team_minute_vectors() -> dict[tuple[int, str], dict[str, float]]:
    """Per (season, team) → {player_id: total_minutes_in_season}."""
    plog = pd.read_parquet(DATA / "plog_cache.parquet",
                           columns=["pid", "team", "date", "min", "dnp"])
    plog = plog[~plog["dnp"]]
    plog["date"] = pd.to_datetime(plog["date"])
    plog["season"] = plog["date"].apply(lambda t: _season_year(t.date()))
    out: dict[tuple[int, str], dict[str, float]] = {}
    for (sy, team), grp in plog.groupby(["season", "team"]):
        out[(sy, team)] = grp.groupby("pid")["min"].sum().to_dict()
    return out


def _cosine(a: dict[str, float], b: dict[str, float]) -> float:
    if not a or not b:
        return 0.0
    keys = set(a) | set(b)
    av = np.array([a.get(k, 0.0) for k in keys])
    bv = np.array([b.get(k, 0.0) for k in keys])
    den = np.linalg.norm(av) * np.linalg.norm(bv)
    return float(av @ bv / den) if den > 0 else 0.0


def _load_rapm(sy: int) -> dict[str, float]:
    """rapm_<sy>_<sy+1>.parquet → {player_id: rapm}."""
    next_two = str((sy + 1) % 100).zfill(2)
    path = DATA / f"rapm_{sy}_{next_two}.parquet"
    if not path.exists():
        return {}
    df = pd.read_parquet(path)
    return dict(zip(df["player_id"].astype(str), df["rapm"]))


def main() -> int:
    print("loading plog → minute vectors per (season, team) ...", file=sys.stderr)
    vectors = _team_minute_vectors()
    print(f"  {len(vectors)} (season, team) pairs", file=sys.stderr)

    rows = []
    seasons_seen = sorted({sy for sy, _ in vectors.keys()})
    for sy in seasons_seen:
        if sy - 1 not in seasons_seen:
            continue  # need a prior season
        rapm_prior = _load_rapm(sy)  # rapm_sy_sy+1 was built from <sy stints
        teams = sorted({t for sy_, t in vectors.keys() if sy_ == sy})
        for team in teams:
            curr = vectors.get((sy, team), {})
            prev = vectors.get((sy - 1, team), {})
            if not curr or not prev:
                continue
            continuity = _cosine(curr, prev)
            # Strength change: minute-weighted RAPM (using the rapm vintage
            # built from games BEFORE season sy — i.e. prior-season-only,
            # which is the leak-free "common reference frame" for both
            # rosters)
            def weighted_sum(vec: dict[str, float]) -> float:
                return sum(rapm_prior.get(pid, 0.0) * mins
                           for pid, mins in vec.items())
            strength_change = weighted_sum(curr) - weighted_sum(prev)
            rows.append({
                "season": sy,
                "team_abbr": team,
                "roster_continuity": continuity,
                "roster_strength_change": strength_change,
                "n_curr_players": len(curr),
                "n_prev_players": len(prev),
            })

    out_df = pd.DataFrame(rows)
    out_df.to_parquet(OUT, index=False)
    print(f"\nwrote {OUT}: {OUT.stat().st_size/1024:.1f} KB  "
          f"({len(out_df)} (season, team) rows)", file=sys.stderr)
    if len(out_df):
        print(f"\ncontinuity stats:  mean={out_df['roster_continuity'].mean():.3f}  "
              f"median={out_df['roster_continuity'].median():.3f}  "
              f"std={out_df['roster_continuity'].std():.3f}", file=sys.stderr)
        print(f"strength_change:   mean={out_df['roster_strength_change'].mean():+.1f}  "
              f"std={out_df['roster_strength_change'].std():.1f}",
              file=sys.stderr)
    return 0


def add_roster_features(df: pd.DataFrame) -> pd.DataFrame:
    """Merge roster_features by (season, team_abbr) → adds 4 new columns:
       roster_continuity, roster_strength_change,
       opp_roster_continuity, opp_roster_strength_change.
    Defaults to 0/0 when missing."""
    sc = OUT
    if not sc.exists():
        df = df.copy()
        for c in ("roster_continuity", "roster_strength_change",
                  "opp_roster_continuity", "opp_roster_strength_change"):
            df[c] = 0.0
        return df
    rf = pd.read_parquet(sc)
    cont = dict(zip(zip(rf["season"], rf["team_abbr"]),
                    rf["roster_continuity"]))
    strg = dict(zip(zip(rf["season"], rf["team_abbr"]),
                    rf["roster_strength_change"]))

    df = df.copy()
    df["_row_season"] = pd.to_datetime(df["game_date"]).apply(
        lambda t: _season_year(t.date()))
    df["roster_continuity"] = df.apply(
        lambda r: cont.get((int(r["_row_season"]), r["team_abbr"]), 0.0), axis=1)
    df["roster_strength_change"] = df.apply(
        lambda r: strg.get((int(r["_row_season"]), r["team_abbr"]), 0.0), axis=1)
    df["opp_roster_continuity"] = df.apply(
        lambda r: cont.get((int(r["_row_season"]), r["opp_abbr"]), 0.0), axis=1)
    df["opp_roster_strength_change"] = df.apply(
        lambda r: strg.get((int(r["_row_season"]), r["opp_abbr"]), 0.0), axis=1)
    df = df.drop(columns=["_row_season"])
    return df


if __name__ == "__main__":
    sys.exit(main())
