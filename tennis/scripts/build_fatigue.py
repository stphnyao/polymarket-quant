#!/usr/bin/env python3
"""Per-match fatigue features (walk-forward, leak-free).

Inputs:
  data/historical/matches.parquet

Output:
  data/historical/fatigue.parquet
    match_id, tour
    days_since_last_p1, days_since_last_p2     (capped at 60; NaN if first match)
    mins_last_7d_p1,    mins_last_7d_p2        (sum of minutes on court last 7d)
    mins_last_14d_p1,   mins_last_14d_p2       (sum of minutes on court last 14d)
    matches_last_7d_p1, matches_last_7d_p2     (match counts last 7d)

`minutes` is from Sackmann and is missing for some older / lower-tier rows;
when missing we treat as 0 contribution to the rolling sum.

Walk-forward: snapshot BEFORE this match, then append this match's
(date, minutes) to each player's history. Same leak-free discipline as
build_elo.py / build_rolling_form.py.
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
OUT_PATH = DATA / "fatigue.parquet"

DAYS_CAP = 60  # cap days_since_last at this value (longer gaps treated equally)


def build() -> pd.DataFrame:
    matches = pd.read_parquet(MATCHES_PATH)
    matches = matches.sort_values(
        ["tour", "match_date", "tourney_id", "match_num"],
        kind="mergesort",
    ).reset_index(drop=True)

    # Player history: list of (date_int, minutes). Keep all (we'll truncate
    # by date when summing). Could optimize with a window, but list ops on
    # ~50K player-rows total are negligible.
    hist: dict[tuple[str, int], list[tuple[int, float]]] = defaultdict(list)

    n = len(matches)
    tour_arr = matches["tour"].to_numpy()
    p1 = matches["p1_id"].astype("int64").to_numpy()
    p2 = matches["p2_id"].astype("int64").to_numpy()
    # date as days since epoch for fast diffs. match_date storage may be
    # datetime64[us] or [ns]; .dt.days from a Timedelta works regardless.
    date_int = ((matches["match_date"] - pd.Timestamp("1970-01-01"))
                  .dt.days.to_numpy())
    mins = matches["minutes"].to_numpy()  # may have NaN

    out_arrays = {
        "match_id": matches["match_id"].to_numpy(),
        "tour": tour_arr,
        "days_since_last_p1": np.full(n, np.nan, dtype="float32"),
        "days_since_last_p2": np.full(n, np.nan, dtype="float32"),
        "mins_last_7d_p1": np.zeros(n, dtype="float32"),
        "mins_last_7d_p2": np.zeros(n, dtype="float32"),
        "mins_last_14d_p1": np.zeros(n, dtype="float32"),
        "mins_last_14d_p2": np.zeros(n, dtype="float32"),
        "matches_last_7d_p1": np.zeros(n, dtype="int16"),
        "matches_last_7d_p2": np.zeros(n, dtype="int16"),
    }

    def _summarize(player_key, today: int):
        h = hist[player_key]
        if not h:
            return (np.nan, 0.0, 0.0, 0, 0)
        last_date, _ = h[-1]
        days_since = today - last_date
        days_since_capped = min(days_since, DAYS_CAP)
        # Walk backwards collecting last-7d / last-14d
        m7 = m14 = 0.0
        cnt7 = 0
        for d, mn in reversed(h):
            delta = today - d
            if delta >= 14:
                break
            mn_safe = 0.0 if np.isnan(mn) else float(mn)
            m14 += mn_safe
            if delta < 7:
                m7 += mn_safe
                cnt7 += 1
        return (float(days_since_capped), m7, m14, cnt7, len(h))

    for i in range(n):
        today = int(date_int[i])
        k1 = (tour_arr[i], int(p1[i]))
        k2 = (tour_arr[i], int(p2[i]))

        d1, m7_1, m14_1, c7_1, _ = _summarize(k1, today)
        d2, m7_2, m14_2, c7_2, _ = _summarize(k2, today)

        out_arrays["days_since_last_p1"][i] = d1
        out_arrays["days_since_last_p2"][i] = d2
        out_arrays["mins_last_7d_p1"][i] = m7_1
        out_arrays["mins_last_7d_p2"][i] = m7_2
        out_arrays["mins_last_14d_p1"][i] = m14_1
        out_arrays["mins_last_14d_p2"][i] = m14_2
        out_arrays["matches_last_7d_p1"][i] = c7_1
        out_arrays["matches_last_7d_p2"][i] = c7_2

        # UPDATE
        hist[k1].append((today, float(mins[i]) if not np.isnan(mins[i]) else float("nan")))
        hist[k2].append((today, float(mins[i]) if not np.isnan(mins[i]) else float("nan")))

    return pd.DataFrame(out_arrays)


def main() -> int:
    argparse.ArgumentParser(description=__doc__).parse_args()
    print("building fatigue features…", file=sys.stderr)
    df = build()
    df.to_parquet(OUT_PATH, index=False)
    print(f"wrote {OUT_PATH}: {len(df)} rows", file=sys.stderr)
    print(f"  days_since_last_p1 (median): {df['days_since_last_p1'].median():.1f}",
            file=sys.stderr)
    print(f"  matches_last_7d_p1 (mean):   {df['matches_last_7d_p1'].mean():.2f}",
            file=sys.stderr)
    print(f"  mins_last_7d_p1 (mean):      {df['mins_last_7d_p1'].mean():.1f}",
            file=sys.stderr)
    print(f"  rows with prior match (p1):  {(df['days_since_last_p1'].notna()).sum()} "
            f"({df['days_since_last_p1'].notna().mean():.3f})", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
