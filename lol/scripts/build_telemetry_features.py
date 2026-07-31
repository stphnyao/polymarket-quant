#!/usr/bin/env python3
"""Trailing-30-game per-team telemetry rolling features.

OE has 100+ game-telemetry columns per `position='team'` row. v0/v1
used none of them. This script adds per-team trailing-30-game means
of 14 key telemetry signals, emitted as both raw (team_a / team_b)
and differential (a − b) features.

Hypothesis (per v3 readout): market prices playstyle / objective-
control patterns that our pure-result features (Elo, winrate, h2h)
can't see. Adding these should close the LCK/LPL/Worlds gap if the
hypothesis is right.

All features are STRICT walk-forward: at time of series S, only games
with date < S.date contribute to S's feature values.

Outputs:
    data/historical/telemetry_features.parquet (one row per series_id)

Run:
    python3 lol/scripts/build_telemetry_features.py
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
LOG_PATH = DATA / "build_telemetry.log"

# Columns to roll, with cast type
TELEMETRY_COLS = {
    # Early game (gold/xp delta @ 15)
    "golddiffat15": "float",
    "xpdiffat15": "float",
    # Objective control (binary first-X flags)
    "firstblood": "float",  # 0/1
    "firstdragon": "float",
    "firstbaron": "float",
    "firsttower": "float",
    # Resource accumulation (per-game counts)
    "dragons": "float",
    "barons": "float",
    "towers": "float",
    # Game intensity
    "ckpm": "float",  # combined kpm
    "dpm": "float",   # damage / min
    # Vision
    "wcpm": "float",
    # Gold-spent-percentage-difference (gspd) — strong winning indicator
    "gspd": "float",
    # Game length (early-game vs scaling teams)
    "gamelength": "float",
}

ROLL_N = 30  # Last 30 GAMES per team


def log(msg: str) -> None:
    line = f"{datetime.now(timezone.utc).isoformat(timespec='seconds')} {msg}"
    print(line, flush=True)
    with LOG_PATH.open("a") as f:
        f.write(line + "\n")


def collect_team_game_rows(oe_raw: pd.DataFrame) -> pd.DataFrame:
    """Filter to position='team' rows and coerce telemetry columns."""
    t = oe_raw[oe_raw["position"] == "team"].copy()
    t["date"] = pd.to_datetime(t["date"], errors="coerce")
    t = t.dropna(subset=["date", "gameid", "teamid"])
    # Cast telemetry columns
    for col, _ in TELEMETRY_COLS.items():
        if col not in t.columns:
            log(f"  WARN: column {col!r} not in OE; adding as NaN")
            t[col] = np.nan
        t[col] = pd.to_numeric(t[col], errors="coerce")
    return t


def roll_per_team(team_rows: pd.DataFrame, series: pd.DataFrame) -> pd.DataFrame:
    """For each series_id, output trailing-N-game mean per team
    (canonical ordering team_a/team_b)."""
    # Build per-team chronological history
    team_history: dict[str, list[tuple[pd.Timestamp, dict[str, float]]]] = defaultdict(list)
    tr = team_rows.sort_values("date").reset_index(drop=True)
    for _, row in tr.iterrows():
        vals = {col: row[col] for col in TELEMETRY_COLS}
        team_history[str(row["teamid"])].append((row["date"], vals))

    rows = []
    s = series.sort_values("date").reset_index(drop=True)
    # Per-team pointer for efficient walk-forward
    ptr: dict[str, int] = defaultdict(int)

    for _, sr in s.iterrows():
        out = {"series_id": sr["series_id"]}
        d = sr["date"]
        for side in ("a", "b"):
            tid = str(sr[f"team_{side}_id"])
            hist = team_history.get(tid, [])
            # Walk pointer forward strictly before d (this game's date excluded)
            while ptr[tid] < len(hist) and hist[ptr[tid]][0] < d:
                ptr[tid] += 1
            # Last N before pointer
            window = hist[max(0, ptr[tid] - ROLL_N):ptr[tid]]
            for col in TELEMETRY_COLS:
                vals = [w[1][col] for w in window if pd.notna(w[1][col])]
                out[f"tlm_{col}_{side}"] = float(np.mean(vals)) if vals else np.nan
        # Rewind pointers (we sorted globally, so the pointer state from
        # one series is wrong for the next if dates can repeat — safer
        # to walk forward, which we do above).
        rows.append(out)

    out_df = pd.DataFrame(rows)
    # Add diff features
    for col in TELEMETRY_COLS:
        a = f"tlm_{col}_a"; b = f"tlm_{col}_b"
        out_df[f"tlm_{col}_diff"] = out_df[a] - out_df[b]
    return out_df


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    args = ap.parse_args()

    log("=== build_telemetry_features START ===")
    oe = pd.read_parquet(DATA / "oe_games.parquet")
    series = pd.read_parquet(DATA / "series.parquet")
    series["date"] = pd.to_datetime(series["date"])
    log(f"loaded oe={len(oe):,} rows  series={len(series):,}")

    log("collecting team-game telemetry rows...")
    tg = collect_team_game_rows(oe)
    log(f"  team-game rows: {len(tg):,}")

    log("rolling per-team trailing-30...")
    feat = roll_per_team(tg, series)
    n_filled = (feat[[c for c in feat.columns if c != "series_id"]]
                .notna().any(axis=1).sum())
    log(f"  series with at least one telemetry value: {n_filled:,}/{len(feat):,}")

    out = DATA / "telemetry_features.parquet"
    feat.to_parquet(out, index=False)
    log(f"wrote {out.name} ({feat.shape[0]} rows × {feat.shape[1]} cols)")

    # Sanity: sample of feature values for a recent series
    most_recent = feat.merge(series[["series_id", "date", "league",
                                       "team_a_name", "team_b_name"]],
                              on="series_id")
    most_recent = most_recent.sort_values("date").tail(3)
    log(f"sample recent series telemetry diffs:")
    for _, r in most_recent.iterrows():
        log(f"  {r.date.date()} {r.league} {r.team_a_name} vs {r.team_b_name}: "
            f"golddiff15={r.get('tlm_golddiffat15_diff'):+.0f}  "
            f"dragons_diff={r.get('tlm_dragons_diff'):+.2f}  "
            f"dpm_diff={r.get('tlm_dpm_diff'):+.1f}")

    log("=== build_telemetry_features DONE ===")
    return 0


if __name__ == "__main__":
    sys.exit(main())
