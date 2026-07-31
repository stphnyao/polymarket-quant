#!/usr/bin/env python3
"""Per-match head-to-head features (walk-forward, leak-free).

Inputs:
  data/historical/matches.parquet

Output:
  data/historical/h2h.parquet
    match_id, tour
    h2h_n_total          career meetings BEFORE this match
    h2h_p1_wins          how many p1 has won
    h2h_p1_winrate       career H2H winrate of p1 (NaN if no prior)
    h2h_p1_winrate_l5    last-5 meetings winrate (decays stylistic shifts)
    h2h_n_surf           career meetings ON THIS SURFACE before this match
    h2h_p1_winrate_surf  p1's H2H winrate restricted to this surface
                            (NaN if no prior on this surface)

The h2h_*_surf columns were added 2026-05-13. Empirical OOS profiling
showed the model gets +0.0101 lift in the h2h_n_total=3-5 stratum but
treats Hard/Clay/Grass H2H interchangeably. A clay-specialist vs hard-
specialist matchup has very different priors than the all-surface
average suggests.

H2H is keyed on the unordered pair {p1_id, p2_id}, so the same record is
shared regardless of who's listed as p1 in the canonical ordering.
"""

from __future__ import annotations

import argparse
import sys
from collections import defaultdict, deque
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data" / "historical"
MATCHES_PATH = DATA / "matches.parquet"
OUT_PATH = DATA / "h2h.parquet"

RECENT_WINDOW = 5


def build() -> pd.DataFrame:
    matches = pd.read_parquet(MATCHES_PATH)
    matches = matches.sort_values(
        ["tour", "match_date", "tourney_id", "match_num"],
        kind="mergesort",
    ).reset_index(drop=True)

    # Per-pair state. Pair key always sorted (low_id, high_id). Since p1
    # is canonical-sorted, p1_id < p2_id always, so the key is (p1_id, p2_id).
    # Store (low_id_won) booleans in chronological order.
    h2h: dict[tuple[str, int, int], deque] = defaultdict(lambda: deque())
    h2h_recent: dict[tuple[str, int, int], deque] = defaultdict(
        lambda: deque(maxlen=RECENT_WINDOW))
    # Surface-keyed history. Key = (tour, p1_id, p2_id, surface) →
    # deque of (p1_won?) booleans on THAT surface only.
    h2h_surf: dict[tuple[str, int, int, str], deque] = defaultdict(
        lambda: deque())

    n = len(matches)
    tour_arr = matches["tour"].to_numpy()
    surf_arr = matches["surface"].to_numpy()
    p1 = matches["p1_id"].astype("int64").to_numpy()
    p2 = matches["p2_id"].astype("int64").to_numpy()
    y = matches["won_by_p1"].astype("int8").to_numpy()

    out = {
        "match_id": matches["match_id"].to_numpy(),
        "tour": tour_arr,
        "h2h_n_total": np.zeros(n, dtype="int16"),
        "h2h_p1_wins": np.zeros(n, dtype="int16"),
        "h2h_p1_winrate": np.full(n, np.nan, dtype="float32"),
        "h2h_p1_winrate_l5": np.full(n, np.nan, dtype="float32"),
        "h2h_n_surf": np.zeros(n, dtype="int16"),
        "h2h_p1_winrate_surf": np.full(n, np.nan, dtype="float32"),
    }

    for i in range(n):
        key = (tour_arr[i], int(p1[i]), int(p2[i]))
        skey = (tour_arr[i], int(p1[i]), int(p2[i]), str(surf_arr[i]))
        hist = h2h[key]
        recent = h2h_recent[key]
        hist_surf = h2h_surf[skey]

        # SNAPSHOT pre-match (all-surface)
        n_total = len(hist)
        if n_total:
            p1_wins = int(sum(hist))
            out["h2h_n_total"][i] = n_total
            out["h2h_p1_wins"][i] = p1_wins
            out["h2h_p1_winrate"][i] = p1_wins / n_total
        if len(recent):
            out["h2h_p1_winrate_l5"][i] = sum(recent) / len(recent)
        # SNAPSHOT pre-match (this surface only)
        n_surf = len(hist_surf)
        if n_surf:
            out["h2h_n_surf"][i] = n_surf
            out["h2h_p1_winrate_surf"][i] = sum(hist_surf) / n_surf

        # UPDATE
        hist.append(int(y[i]))
        recent.append(int(y[i]))
        hist_surf.append(int(y[i]))

    return pd.DataFrame(out)


def main() -> int:
    argparse.ArgumentParser(description=__doc__).parse_args()
    print("building per-match H2H…", file=sys.stderr)
    df = build()
    df.to_parquet(OUT_PATH, index=False)
    print(f"wrote {OUT_PATH}: {len(df)} rows", file=sys.stderr)
    print(f"  rows with prior H2H: {(df['h2h_n_total'] > 0).sum()} "
            f"({(df['h2h_n_total'] > 0).mean():.3f})", file=sys.stderr)
    print(f"  mean prior meetings (when >0): "
            f"{df.loc[df['h2h_n_total'] > 0, 'h2h_n_total'].mean():.2f}",
            file=sys.stderr)
    print(f"  rows with prior H2H on SAME surface: "
            f"{(df['h2h_n_surf'] > 0).sum()} "
            f"({(df['h2h_n_surf'] > 0).mean():.3f})", file=sys.stderr)
    print(f"  mean surface meetings (when >0): "
            f"{df.loc[df['h2h_n_surf'] > 0, 'h2h_n_surf'].mean():.2f}",
            file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
