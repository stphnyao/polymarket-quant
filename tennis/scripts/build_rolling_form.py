#!/usr/bin/env python3
"""Per-match rolling-form features (per-surface, walk-forward, leak-free).

Inputs:
  data/historical/matches.parquet

Output:
  data/historical/rolling_form.parquet
    one row per match_id with:
      surf_winrate_l5_p1,    surf_winrate_l5_p2     (added 2026-05-18)
      surf_winrate_l10_p1,   surf_winrate_l10_p2    (added 2026-05-18)
      surf_winrate_l20_p1,   surf_winrate_l20_p2
      surf_setwin_l20_p1,    surf_setwin_l20_p2
      overall_winrate_l5_p1, overall_winrate_l5_p2  (added 2026-05-18)
      overall_winrate_l10_p1,overall_winrate_l10_p2 (added 2026-05-18)
      overall_winrate_l20_p1,overall_winrate_l20_p2

For each player we walk their match history in order. The feature for a
given match uses the player's last N matches BEFORE this one (strictly prior).

L5 + L10 added 2026-05-18 to capture short-horizon form (a player winning
3 of their last 5 matches is a "hot week" signal that L20 dilutes to noise).
Article warning that prompted this: "Tirante just made R4 in Rome beating
Tommy Paul, Cobolli, Norrie" — 3 matches that move L5 by 0.6 but L20 by 0.15.

Set-win rate is computed from the parsed score column: for each completed
match in the window, fraction of total sets the player won. Captures
finer-grain form than match wins alone.
"""

from __future__ import annotations

import argparse
import re
import sys
from collections import deque, defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data" / "historical"
MATCHES_PATH = DATA / "matches.parquet"
OUT_PATH = DATA / "rolling_form.parquet"

WINDOW = 20


def _parse_score_sets(score: str) -> tuple[int, int]:
    """Return (sets_won_by_winner, sets_won_by_loser) from a Sackmann score.

    '6-4 6-3'        -> (2, 0)
    '6-4 3-6 7-5'    -> (2, 1)
    '6-4 3-6 RET'    -> (1, 1)  (partial set excluded)
    """
    if not isinstance(score, str):
        return (0, 0)
    w_sets = l_sets = 0
    for token in score.split():
        tok = token.upper()
        if tok in {"RET", "RETIRED", "W/O", "WO", "DEF", "ABN"}:
            break
        m = re.match(r"^(\d+)-(\d+)(?:\(\d+\))?$", token)
        if not m:
            continue
        a, b = int(m.group(1)), int(m.group(2))
        if a > b:
            w_sets += 1
        elif b > a:
            l_sets += 1
        # tied (rare; should be tiebreak which is captured by ()) — ignore
    return w_sets, l_sets


def build() -> pd.DataFrame:
    matches = pd.read_parquet(MATCHES_PATH)
    matches = matches.sort_values(
        ["tour", "match_date", "tourney_id", "match_num"],
        kind="mergesort",
    ).reset_index(drop=True)

    # Pre-compute sets-won-by-winner / loser per row
    score_arr = matches["score"].to_numpy()
    parsed = [_parse_score_sets(s) for s in score_arr]
    w_sets = np.array([p[0] for p in parsed], dtype="int16")
    l_sets = np.array([p[1] for p in parsed], dtype="int16")

    # State per (tour, player_id) — deques of (won_match, my_sets, opp_sets)
    # Two deques per player: overall + per-surface (we keep "overall" + one
    # surface key).
    overall_hist: dict[tuple[str, int], deque] = defaultdict(lambda: deque(maxlen=WINDOW))
    surf_hist: dict[tuple[str, int, str], deque] = defaultdict(lambda: deque(maxlen=WINDOW))

    n = len(matches)
    out = {
        "match_id": matches["match_id"].to_numpy(),
        "tour": matches["tour"].to_numpy(),
        "surf_winrate_l5_p1": np.full(n, np.nan, dtype="float32"),
        "surf_winrate_l5_p2": np.full(n, np.nan, dtype="float32"),
        "surf_winrate_l10_p1": np.full(n, np.nan, dtype="float32"),
        "surf_winrate_l10_p2": np.full(n, np.nan, dtype="float32"),
        "surf_winrate_l20_p1": np.full(n, np.nan, dtype="float32"),
        "surf_winrate_l20_p2": np.full(n, np.nan, dtype="float32"),
        "surf_setwin_l20_p1": np.full(n, np.nan, dtype="float32"),
        "surf_setwin_l20_p2": np.full(n, np.nan, dtype="float32"),
        "overall_winrate_l5_p1": np.full(n, np.nan, dtype="float32"),
        "overall_winrate_l5_p2": np.full(n, np.nan, dtype="float32"),
        "overall_winrate_l10_p1": np.full(n, np.nan, dtype="float32"),
        "overall_winrate_l10_p2": np.full(n, np.nan, dtype="float32"),
        "overall_winrate_l20_p1": np.full(n, np.nan, dtype="float32"),
        "overall_winrate_l20_p2": np.full(n, np.nan, dtype="float32"),
        "n_recent_surf_p1": np.zeros(n, dtype="int16"),
        "n_recent_surf_p2": np.zeros(n, dtype="int16"),
    }

    tour_arr = matches["tour"].to_numpy()
    surf_arr = matches["surface"].to_numpy()
    p1 = matches["p1_id"].astype("int64").to_numpy()
    p2 = matches["p2_id"].astype("int64").to_numpy()
    y = matches["won_by_p1"].astype("int8").to_numpy()

    def _summarize(hist: deque) -> tuple[float, float, int]:
        if not hist:
            return (np.nan, np.nan, 0)
        wins = sum(h[0] for h in hist)
        sets_won = sum(h[1] for h in hist)
        sets_total = sum(h[1] + h[2] for h in hist)
        winrate = wins / len(hist)
        setrate = sets_won / sets_total if sets_total else np.nan
        return (winrate, setrate, len(hist))

    def _winrate_lastk(hist: deque, k: int) -> float:
        """Winrate over the last k entries (NaN if fewer than k available)."""
        if len(hist) < k or k <= 0:
            return np.nan
        # deque slicing requires conversion — take the tail
        tail = list(hist)[-k:]
        return sum(h[0] for h in tail) / k

    for i in range(n):
        tour = tour_arr[i]
        surf = surf_arr[i]
        pid1, pid2 = int(p1[i]), int(p2[i])
        y_i = int(y[i])

        # SNAPSHOT pre-match
        oh1 = overall_hist[(tour, pid1)]
        oh2 = overall_hist[(tour, pid2)]
        sh1 = surf_hist[(tour, pid1, surf)]
        sh2 = surf_hist[(tour, pid2, surf)]

        ow1, _, _ = _summarize(oh1)
        ow2, _, _ = _summarize(oh2)
        sw1, ss1, n1 = _summarize(sh1)
        sw2, ss2, n2 = _summarize(sh2)

        out["overall_winrate_l20_p1"][i] = ow1
        out["overall_winrate_l20_p2"][i] = ow2
        out["surf_winrate_l20_p1"][i] = sw1
        out["surf_winrate_l20_p2"][i] = sw2
        out["surf_setwin_l20_p1"][i] = ss1
        out["surf_setwin_l20_p2"][i] = ss2
        out["n_recent_surf_p1"][i] = n1
        out["n_recent_surf_p2"][i] = n2

        # Short-horizon windows — L5 and L10. NaN if player has fewer
        # than k matches in their history. CatBoost handles NaN natively.
        out["overall_winrate_l5_p1"][i]  = _winrate_lastk(oh1, 5)
        out["overall_winrate_l5_p2"][i]  = _winrate_lastk(oh2, 5)
        out["overall_winrate_l10_p1"][i] = _winrate_lastk(oh1, 10)
        out["overall_winrate_l10_p2"][i] = _winrate_lastk(oh2, 10)
        out["surf_winrate_l5_p1"][i]     = _winrate_lastk(sh1, 5)
        out["surf_winrate_l5_p2"][i]     = _winrate_lastk(sh2, 5)
        out["surf_winrate_l10_p1"][i]    = _winrate_lastk(sh1, 10)
        out["surf_winrate_l10_p2"][i]    = _winrate_lastk(sh2, 10)

        # UPDATE — append this match's outcome from each player's perspective
        # In Sackmann order: w_sets is sets-won-by-winner, l_sets by loser.
        # For canonical (p1, p2): if y_i==1 (p1 won), p1 took w_sets, p2 took l_sets.
        if y_i == 1:
            p1_sets, p2_sets = w_sets[i], l_sets[i]
        else:
            p1_sets, p2_sets = l_sets[i], w_sets[i]
        overall_hist[(tour, pid1)].append((y_i, int(p1_sets), int(p2_sets)))
        overall_hist[(tour, pid2)].append((1 - y_i, int(p2_sets), int(p1_sets)))
        surf_hist[(tour, pid1, surf)].append((y_i, int(p1_sets), int(p2_sets)))
        surf_hist[(tour, pid2, surf)].append((1 - y_i, int(p2_sets), int(p1_sets)))

    return pd.DataFrame(out)


def main() -> int:
    argparse.ArgumentParser(description=__doc__).parse_args()
    print("building per-surface rolling form…", file=sys.stderr)
    df = build()
    df.to_parquet(OUT_PATH, index=False)
    print(f"wrote {OUT_PATH}: {len(df)} rows", file=sys.stderr)
    # Coverage sanity
    cov_surf = df["surf_winrate_l20_p1"].notna().mean()
    cov_over = df["overall_winrate_l20_p1"].notna().mean()
    print(f"  coverage surf_winrate L20: {cov_surf:.3f}", file=sys.stderr)
    print(f"  coverage overall_winrate L20: {cov_over:.3f}", file=sys.stderr)
    print(f"  mean surf_winrate (p1): {df['surf_winrate_l20_p1'].mean():.3f} (sanity ≈ 0.5)",
            file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
