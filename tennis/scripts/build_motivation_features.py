#!/usr/bin/env python3
"""Build motivation/stakes features: 'points being defended' at this
tournament from prior years.

For each canonical match, for each player, look up the best round they
reached at the SAME tournament (matched by tourney_name + tour) in any
PRIOR calendar year. Convert (round, tourney_level) → ATP/WTA ranking
points using the standard tables. That's the points the player is
"defending" this year — when their 52-week rolling rank already counts
those points, losing early HERE drops their rank.

Why this matters (per project_tennis_diagnostics.md analysis):
  - Veterans whose ranking is propped up by one good week last year
    are structurally riskier than their current rank suggests. The market
    knows this; our rating-driven model doesn't see it.
  - "Defending" a 500-pt week without recent form to match it is the
    classic Krejcikova-at-Hobart, Mannarino-at-Auckland pattern from
    the worst-error analysis.

Output: data/historical/motivation_features.parquet with columns
  match_id, tour
  points_def_p1, points_def_p2          raw points being defended
  points_def_diff                        p1 - p2 (positive = p1 has more pressure)
  played_last_year_p1, played_last_year_p2  binary did-they-play-prior-year

Walk-forward / leak-free by construction: for a match on date D, we
look up the player's best round at THIS tournament in years strictly
before D.year.
"""

from __future__ import annotations

import argparse
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data" / "historical"
OUT_PATH = DATA / "motivation_features.parquet"

# Approximate ATP / WTA ranking points per round.
# Round ordinal: BR (bronze) treated as QF-equivalent here. RR (round-robin)
# treated as R32-equivalent for points purposes.
# Values are deliberately rough — the model just needs relative magnitudes.
POINTS_ATP = {
    "G":  {"W": 2000, "F": 1200, "SF": 720, "QF": 360, "R16": 180,
            "R32": 90,   "R64": 45,  "R128": 10, "BR": 360, "RR": 90},
    "M":  {"W": 1000, "F": 600,  "SF": 360, "QF": 180, "R16": 90,
            "R32": 45,   "R64": 25,  "R128": 10, "BR": 180, "RR": 45},
    "A":  {"W": 250,  "F": 150,  "SF": 90,  "QF": 45,  "R16": 20,
            "R32": 10,   "R64": 5,   "R128": 1,  "BR": 45,  "RR": 10},
    "F":  {"W": 1500, "F": 1000, "SF": 600, "QF": 0,   "RR": 200},
    "D":  {"W": 250,  "F": 0,    "SF": 0,   "QF": 0,   "RR": 50,
            "R16": 0, "R32": 0},
    "O":  {"W": 750,  "F": 600,  "SF": 450, "QF": 250, "R16": 100,
            "R32": 25,   "R64": 10,  "R128": 0, "BR": 340},
}
# WTA point distribution (slightly different from ATP; close enough)
POINTS_WTA = {
    "G":  {"W": 2000, "F": 1300, "SF": 780, "QF": 430, "R16": 240,
            "R32": 130,  "R64": 70,  "R128": 10},
    "PM": {"W": 1000, "F": 650,  "SF": 390, "QF": 215, "R16": 120,
            "R32": 65,   "R64": 35,  "R128": 10},
    "P":  {"W": 470,  "F": 305,  "SF": 185, "QF": 100, "R16": 55,
            "R32": 30,   "R64": 1},
    "I":  {"W": 280,  "F": 180,  "SF": 110, "QF": 60,  "R16": 30,
            "R32": 1,    "R64": 1},
    "F":  {"W": 1500, "F": 1000, "SF": 750, "QF": 0,   "RR": 125},
    "D":  {"W": 240,  "F": 0,    "SF": 0,   "QF": 0,   "RR": 60,
            "R16": 0, "R32": 0},
    "O":  {"W": 685,  "F": 525,  "SF": 415, "QF": 215, "R16": 120,
            "R32": 30,   "R64": 5,   "R128": 0},
    "W":  {"W": 100,  "F": 50,   "SF": 30,  "QF": 15,  "R16": 5,
            "R32": 1, "R64": 1},
}

# Round-rank for "best round reached" (higher = deeper into draw)
ROUND_RANK = {
    "W": 100, "F": 90, "SF": 80, "BR": 75, "QF": 70,
    "R16": 60, "R32": 50, "RR": 45, "R64": 40, "R128": 30,
}


def _points_for(tour: str, level: str, round_: str) -> int:
    table = POINTS_ATP if tour == "atp" else POINTS_WTA
    return table.get(level, {}).get(round_, 0)


def build() -> pd.DataFrame:
    matches = pd.read_parquet(DATA / "matches.parquet")
    matches = matches.sort_values(
        ["tour", "match_date", "tourney_id", "match_num"],
        kind="mergesort",
    ).reset_index(drop=True)

    # ---- Step 1: build per-(tour, year, tourney_name, player) "best round" ----
    # For each tournament-year, each player has at most one "deepest round"
    # they reached, which is the round LATER than which they did not play.
    # In Sackmann: the LOSER of round R played until round R (got eliminated
    # there). The WINNER of round R played at least one more round.
    # So a player's "deepest round" = highest-rank round they appear in.

    print("collecting per-(tour, year, tournament, player) deepest round…",
            file=sys.stderr)
    deepest: dict[tuple[str, int, str, int], tuple[str, int]] = {}

    for r in matches.itertuples(index=False):
        year = r.match_date.year
        tour = r.tour
        tn = r.tourney_name
        lvl = r.tourney_level
        rnd = r["round"] if isinstance(r, dict) else getattr(r, "round")  # tuple alias
        rk = ROUND_RANK.get(rnd, 0)
        # The WINNER of this round played AT LEAST one more round; the LOSER
        # got eliminated here. Their deepest round so far is at LEAST rk
        # for the loser, rk+1 (next round) potentially for the winner if
        # they played one. To be precise, for each (player) we collect the
        # ROUND they LOST AT, EXCEPT if they won the final (in which case
        # their deepest = 'W').
        # Simpler: a player's "best round" is the max-rank round in which
        # they appear at this tournament-year. The loser of the final has
        # 'F' as best (their highest), the winner has 'W'.
        # WINNER of this match: appears in (rnd, lvl, tn, year). But also,
        # advancing means they'll appear in a higher round later. Let's
        # just take the max over all appearances.
        for pid in (r.p1_id, r.p2_id):
            key = (tour, year, tn, int(pid))
            current = deepest.get(key)
            if current is None or rk > current[1]:
                deepest[key] = (rnd, rk)
        # Also: the winner of the FINAL doesn't appear in any later match.
        # If the round here is "F" and (p1 won, won_by_p1=1), then p1's best
        # is "W" (champion), not "F". Same for p2 with won_by_p1=0.
        if rnd == "F":
            winner_id = int(r.p1_id) if r.won_by_p1 == 1 else int(r.p2_id)
            key = (tour, year, tn, winner_id)
            current = deepest.get(key)
            w_rank = ROUND_RANK["W"]
            if current is None or w_rank > current[1]:
                deepest[key] = ("W", w_rank)

    print(f"  {len(deepest)} (tour, year, tournament, player) entries",
            file=sys.stderr)

    # ---- Step 2: also retain the tourney_level per (tour, year, tn) ----
    # Used to compute points for each player's deepest round.
    levels: dict[tuple[str, int, str], str] = {}
    for r in matches.itertuples(index=False):
        key = (r.tour, r.match_date.year, r.tourney_name)
        if key not in levels:
            levels[key] = r.tourney_level

    # ---- Step 3: for each match, look up each player's MOST RECENT prior year ----
    # at this tournament_name. Get points from (year, level, deepest_round).
    print("computing per-match points-defending…", file=sys.stderr)
    n = len(matches)
    cols = {
        "match_id": matches["match_id"].to_numpy(),
        "tour": matches["tour"].to_numpy(),
        "points_def_p1": np.zeros(n, dtype="float32"),
        "points_def_p2": np.zeros(n, dtype="float32"),
        "played_last_year_p1": np.zeros(n, dtype="int8"),
        "played_last_year_p2": np.zeros(n, dtype="int8"),
    }

    # Index deepest by (tour, tn, player) → sorted list of (year, deepest_rnd, rk)
    by_player_tourney: dict[tuple[str, str, int], list] = defaultdict(list)
    for (tour, yr, tn, pid), (rnd, rk) in deepest.items():
        by_player_tourney[(tour, tn, pid)].append((yr, rnd, rk))
    for k in by_player_tourney:
        by_player_tourney[k].sort()  # ascending by year

    for i, r in enumerate(matches.itertuples(index=False)):
        this_year = r.match_date.year
        for who, pid in (("p1", int(r.p1_id)), ("p2", int(r.p2_id))):
            timeline = by_player_tourney.get((r.tour, r.tourney_name, pid), [])
            # Look up the player's MOST RECENT entry in a STRICTLY prior year
            prior = None
            for yr, rnd, rk in timeline:
                if yr < this_year:
                    prior = (yr, rnd, rk)
                else:
                    break
            if prior is None:
                continue
            yr, rnd, _ = prior
            level = levels.get((r.tour, yr, r.tourney_name))
            if level is None:
                continue
            pts = _points_for(r.tour, level, rnd)
            cols[f"points_def_{who}"][i] = pts
            cols[f"played_last_year_{who}"][i] = 1

    out = pd.DataFrame(cols)
    out["points_def_diff"] = out["points_def_p1"] - out["points_def_p2"]
    return out


def main() -> int:
    argparse.ArgumentParser(description=__doc__).parse_args()
    print("building motivation features…", file=sys.stderr)
    df = build()
    df.to_parquet(OUT_PATH, index=False)
    print(f"wrote {OUT_PATH}: {len(df)} rows", file=sys.stderr)
    print(f"  rate played_last_year (p1): {df.played_last_year_p1.mean():.3f}",
            file=sys.stderr)
    print(f"  rate played_last_year (p2): {df.played_last_year_p2.mean():.3f}",
            file=sys.stderr)
    print(f"  mean points_def_p1 (when >0): "
            f"{df.loc[df.points_def_p1 > 0, 'points_def_p1'].mean():.1f}",
            file=sys.stderr)
    print(f"  max points_def_p1: {df.points_def_p1.max():.0f}",
            file=sys.stderr)
    print(f"  pct rows with high defending (≥360 pts, ATP/WTA QF+ at Slam/M): "
            f"{((df.points_def_p1 >= 360) | (df.points_def_p2 >= 360)).mean():.3f}",
            file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
