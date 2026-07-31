"""Physically remove SUPERSEDED/duplicate rows from each sport's paper_trades.csv.

Backs up to *.bak.<ts> first.
"""
from __future__ import annotations

import argparse
import datetime as dt
import shutil
from pathlib import Path
import pandas as pd


SPORTS = [
    ("mlb",    "/opt/paper-mlb/data/paper_trades.csv"),
    ("nba",    "/opt/paper-rapm/data/paper_trades.csv"),
    ("wnba",   "/opt/paper-wnba/data/paper_trades.csv"),
    ("tennis", "/opt/paper-tennis/data/paper_trades.csv"),
    ("lol",    "/opt/paper-lol/data/paper_trades.csv"),
]


def purge_rows(df: pd.DataFrame, sport: str) -> tuple[pd.DataFrame, int]:
    """Return (df_filtered, n_removed)."""
    n_before = len(df)
    if sport in ("mlb", "nba", "tennis"):
        if "outcome" in df.columns:
            df = df[df["outcome"].fillna("").astype(str) != "SUPERSEDED"]
    elif sport == "wnba":
        if "decision" in df.columns:
            df = df[df["decision"].fillna("").astype(str) != "SUPERSEDED"]
    elif sport == "lol":
        # LoL: bet=0 means EITHER PASS-original OR superseded duplicate.
        # Disambiguate by (slug, side): if non-null side AND any other row with
        # same (slug, side) and bet=1 exists, we're a dup → drop.
        # Equivalent: keep earliest bet=1 per (slug, side); drop other bet=0 with non-null side
        # that share a (slug, side) with a bet=1 row.
        if {"slug", "side", "bet"}.issubset(df.columns):
            bets = df[df["bet"].fillna(0).astype(int) == 1]
            # canonical = earliest bet=1 per (slug, side)
            canon = bets.sort_values("decision_at_utc").groupby(
                ["slug", "side"]).head(1)
            canon_idx = set(canon.index.tolist())
            # rows to drop: bet=0 with non-null side, where (slug, side) has a canon row
            canon_keys = set(zip(canon["slug"], canon["side"]))
            mask_drop = (
                (df["bet"].fillna(0).astype(int) == 0)
                & df["side"].notna()
                & df.apply(lambda r: (r["slug"], r["side"]) in canon_keys, axis=1)
            )
            df = df[~mask_drop]
    return df, n_before - len(df)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--apply", action="store_true")
    args = ap.parse_args()
    ts = dt.datetime.utcnow().strftime("%Y%m%dT%H%M%S")
    for sport, csv_path in SPORTS:
        p = Path(csv_path)
        if not p.exists():
            print(f"  {sport:6} → no csv at {csv_path}, skipping")
            continue
        df = pd.read_csv(p)
        df_out, removed = purge_rows(df, sport)
        print(f"  {sport:6} rows {len(df)} → {len(df_out)}  removed={removed}")
        if args.apply and removed:
            backup = p.with_suffix(p.suffix + f".bak.purge.{ts}")
            shutil.copy2(p, backup)
            df_out.to_csv(p, index=False)
            print(f"      backed up to {backup.name}, wrote {len(df_out)} rows")


if __name__ == "__main__":
    main()
