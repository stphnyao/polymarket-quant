#!/usr/bin/env python3
"""Build head-to-head features per (match_id).

Reads sc2/data/historical/base.parquet and produces h2h.parquet keyed
on match_id. For each match we compute the cumulative head-to-head
history between the same two players BEFORE this match's date.

Output columns:
  h2h_total_matches      — career meetings prior to this match
  h2h_p1_wins            — wins by p1 in prior meetings
  h2h_p1_winrate         — h2h_p1_wins / h2h_total_matches (NaN if 0)
  h2h_recent_total       — meetings in last 365 days (rolling)
  h2h_recent_p1_wins     — p1 wins in those
  h2h_recent_p1_winrate  — NaN if no prior meetings in window
  h2h_last5_p1_wins      — p1's wins in the last 5 prior meetings
  h2h_last5_p1_winrate   — NaN if fewer than 1 prior meeting

Implementation: walk matches in chronological order, keep a dict
keyed on the sorted (lower_id, higher_id) pair. p1 is already the
lower-id player by base-dataframe canonicalization.
"""
from __future__ import annotations

import sys
from collections import defaultdict, deque
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data" / "historical"
SRC = DATA / "base.parquet"
OUT = DATA / "h2h.parquet"
LOG_PATH = DATA / "build_h2h.log"

WINDOW_DAYS = 365


def log(msg: str) -> None:
    line = f"{datetime.now(timezone.utc).isoformat(timespec='seconds')} {msg}"
    print(line, flush=True)
    with LOG_PATH.open("a") as f:
        f.write(line + "\n")


def build() -> pd.DataFrame:
    log(f"loading {SRC.name}")
    base = pd.read_parquet(SRC)
    base = base.sort_values(["date", "match_id"], kind="mergesort"
                                ).reset_index(drop=True)
    log(f"  loaded {len(base):,} base rows")

    # Per-pair history. Key is (p1_id, p2_id) with p1_id < p2_id by canonical
    # base ordering. Value: total counters + recent-window deque + last-5 deque.
    class Pair:
        __slots__ = ("total", "p1_wins", "recent", "last5")
        def __init__(self):
            self.total = 0
            self.p1_wins = 0
            self.recent: deque = deque()   # (date_ns, p1_won)
            self.last5: deque = deque(maxlen=5)  # (p1_won,)

    pairs: dict[tuple[int, int], Pair] = defaultdict(Pair)
    WINDOW_NS = WINDOW_DAYS * 86400 * int(1e9)

    n = len(base)
    out_total = np.zeros(n, dtype=np.int32)
    out_p1_wins = np.zeros(n, dtype=np.int32)
    out_recent_total = np.zeros(n, dtype=np.int32)
    out_recent_p1_wins = np.zeros(n, dtype=np.int32)
    out_last5_p1_wins = np.zeros(n, dtype=np.int32)
    out_last5_total = np.zeros(n, dtype=np.int32)

    p1_ids = base["p1_id"].values
    p2_ids = base["p2_id"].values
    dates = base["date"].values
    p1_won_arr = base["won_by_p1"].values
    match_ids = base["match_id"].values

    for i in range(n):
        key = (int(p1_ids[i]), int(p2_ids[i]))  # already sorted ascending
        d_ns = int(pd.Timestamp(dates[i]).value)
        pr = pairs[key]

        # Evict from rolling window
        cutoff = d_ns - WINDOW_NS
        while pr.recent and pr.recent[0][0] <= cutoff:
            pr.recent.popleft()

        # READ — features for this row
        out_total[i] = pr.total
        out_p1_wins[i] = pr.p1_wins
        out_recent_total[i] = len(pr.recent)
        out_recent_p1_wins[i] = sum(1 for _, w in pr.recent if w)
        out_last5_total[i] = len(pr.last5)
        out_last5_p1_wins[i] = sum(1 for w in pr.last5 if w)

        # UPDATE — fold THIS match into the ledger for future rows
        won = bool(p1_won_arr[i])
        pr.total += 1
        if won:
            pr.p1_wins += 1
        pr.recent.append((d_ns, won))
        pr.last5.append(won)

    df = pd.DataFrame({
        "match_id": match_ids,
        "h2h_total_matches": out_total,
        "h2h_p1_wins": out_p1_wins,
        "h2h_recent_total": out_recent_total,
        "h2h_recent_p1_wins": out_recent_p1_wins,
        "h2h_last5_total": out_last5_total,
        "h2h_last5_p1_wins": out_last5_p1_wins,
    })
    df["h2h_p1_winrate"] = np.where(
        df.h2h_total_matches > 0,
        df.h2h_p1_wins / df.h2h_total_matches.replace(0, np.nan), np.nan)
    df["h2h_recent_p1_winrate"] = np.where(
        df.h2h_recent_total > 0,
        df.h2h_recent_p1_wins / df.h2h_recent_total.replace(0, np.nan), np.nan)
    df["h2h_last5_p1_winrate"] = np.where(
        df.h2h_last5_total > 0,
        df.h2h_last5_p1_wins / df.h2h_last5_total.replace(0, np.nan), np.nan)
    return df


def main() -> int:
    log("=== build_h2h START ===")
    df = build()
    df.to_parquet(OUT, index=False)
    log(f"  wrote {OUT.name}: {len(df):,} rows, {len(df.columns)} cols")
    log(f"  matches with any prior h2h: "
        f"{int((df.h2h_total_matches > 0).sum()):,} "
        f"({100 * (df.h2h_total_matches > 0).mean():.1f}%)")
    log(f"  mean prior meetings (when >0): "
        f"{df.loc[df.h2h_total_matches > 0, 'h2h_total_matches'].mean():.2f}")
    log(f"  max h2h_total_matches: {df.h2h_total_matches.max()}")
    log("=== build_h2h DONE ===")
    return 0


if __name__ == "__main__":
    sys.exit(main())
