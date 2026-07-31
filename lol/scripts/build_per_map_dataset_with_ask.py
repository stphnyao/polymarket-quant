#!/usr/bin/env python3
"""Augment per_map_dataset_pergame with realistic-fill columns derived
from Predexon orderbook snapshots.

For each row, look up the orderbook snapshot 5 min before the OE per-game
tip and extract:
    best_ask_a    — lowest ask price for team_a's token (what we'd PAY)
    best_bid_a    — highest bid for team_a (what we'd SELL into)
    ask_size_a    — depth at best_ask_a (max contracts at that price)
    mid_a         — (best_ask_a + best_bid_a) / 2 — realistic "fair" price
    spread_a      — best_ask_a − best_bid_a
    fill_a_kelly_$1 — effective fill price for a $1 Kelly bet, walking
                       the book up if best_ask depth < $1

This lets us replace the last-trade snapshot we've been using (which
inflates Δρ²) with a true fill estimate.

Output:
    data/historical/per_map_dataset_ask.parquet
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data" / "historical"


def best_ask_bid(snapshot: dict) -> tuple[float | None, float | None,
                                              float | None, float | None]:
    """Return (best_ask, ask_size, best_bid, bid_size) from one snapshot.

    Predexon snapshot.asks is a list of {price, size}. The "best" ask is
    the LOWEST price (cheapest sell offer = best for buyer). Best bid is
    the HIGHEST price.
    """
    asks = snapshot.get("asks") or []
    bids = snapshot.get("bids") or []
    # Filter to non-extreme prices (Polymarket allows 0.01 / 0.99 as
    # outermost limit orders that don't reflect tradeable price)
    valid_asks = [a for a in asks
                  if 0.01 < float(a.get("price", 0)) < 0.99]
    valid_bids = [b for b in bids
                  if 0.01 < float(b.get("price", 0)) < 0.99]
    if not valid_asks or not valid_bids:
        return None, None, None, None
    best_ask = min(valid_asks, key=lambda a: float(a["price"]))
    best_bid = max(valid_bids, key=lambda b: float(b["price"]))
    return (float(best_ask["price"]), float(best_ask["size"]),
            float(best_bid["price"]), float(best_bid["size"]))


def effective_fill(asks: list, target_usd: float = 1.0) -> float | None:
    """Walk the ask book and compute effective fill price for a $1 buy.

    `asks` = list of {price, size}. We buy contracts cheapest-first until
    we've spent `target_usd`. Effective fill = total_cost / total_contracts.
    Returns None if we can't fill (book too thin).
    """
    asks_sorted = sorted([a for a in asks
                            if 0.01 < float(a.get("price", 0)) < 0.99],
                          key=lambda a: float(a["price"]))
    if not asks_sorted:
        return None
    cost = 0.0
    contracts = 0.0
    for a in asks_sorted:
        p = float(a["price"])
        s = float(a["size"])
        remaining = target_usd - cost
        if remaining <= 0:
            break
        max_contracts_here = remaining / p
        take = min(s, max_contracts_here)
        cost += take * p
        contracts += take
        if cost >= target_usd * 0.999:
            break
    if contracts <= 0 or cost < target_usd * 0.5:
        # Couldn't even fill half — book too thin
        return None
    return cost / contracts


def main() -> int:
    pm = pd.read_parquet(DATA / "per_map_dataset_pergame.parquet")
    events = json.loads((DATA / "per_map_events.json").read_text())
    obs = json.loads((DATA / "per_map_orderbooks_predexon.json").read_text())
    print(f"per_map_dataset_pergame: {len(pm):,} rows", file=sys.stderr)
    print(f"orderbook cache:        {len(obs):,} (token,ts) entries",
          file=sys.stderr)

    rows = []
    n_no_event = n_no_snap = n_thin_book = 0
    for _, r in pm.iterrows():
        slug = r["slug"]; midx = int(r["map_idx"])
        ev = events.get(f"{slug}@map={midx}")
        if not ev:
            n_no_event += 1
            continue
        tokens = (ev.get("market") or {}).get("clobTokenIds") or []
        if len(tokens) != 2:
            n_no_event += 1
            continue
        oe_ts = int(pd.Timestamp(r["date"]).timestamp())
        target_ms = (oe_ts - 300) * 1000  # 5min pre-tip

        # team0_pm ↔ team_a: rebuild from existing p_t0_pm comparison
        t0_is_a = abs(float(r["p_t0_pm"]) - float(r["p_a_pm"])) < 1e-6
        tok_a = tokens[0] if t0_is_a else tokens[1]
        tok_b = tokens[1] if t0_is_a else tokens[0]

        def latest_at(token, target_ms):
            snaps = obs.get(f"{token}@{oe_ts}", [])
            best = None
            for s in snaps:
                if s.get("timestamp") and s["timestamp"] <= target_ms:
                    best = s
            return best

        snap_a = latest_at(tok_a, target_ms)
        snap_b = latest_at(tok_b, target_ms)
        if snap_a is None and snap_b is None:
            n_no_snap += 1
            continue

        if snap_a:
            ba_a, sa_a, bb_a, sb_a = best_ask_bid(snap_a)
            fill_a = effective_fill(snap_a.get("asks") or [], 1.0)
        else:
            ba_a = sa_a = bb_a = sb_a = fill_a = None
        if snap_b:
            ba_b, sa_b, bb_b, sb_b = best_ask_bid(snap_b)
            fill_b = effective_fill(snap_b.get("asks") or [], 1.0)
        else:
            ba_b = sa_b = bb_b = sb_b = fill_b = None

        if (ba_a is None and ba_b is None):
            n_thin_book += 1
            continue

        rows.append({
            **{c: r[c] for c in pm.columns},
            "best_ask_a":  ba_a,
            "ask_size_a":  sa_a,
            "best_bid_a":  bb_a,
            "bid_size_a":  sb_a,
            "mid_a":       ((ba_a + bb_a) / 2.0) if ba_a and bb_a else None,
            "spread_a":    (ba_a - bb_a) if ba_a and bb_a else None,
            "fill_a_1usd": fill_a,
            "best_ask_b":  ba_b,
            "best_bid_b":  bb_b,
            "fill_b_1usd": fill_b,
        })

    out = pd.DataFrame(rows)
    print(f"\nResults:", file=sys.stderr)
    print(f"  rows with valid orderbook snapshot: {len(out):,}",
          file=sys.stderr)
    print(f"  skipped — no event:                 {n_no_event:,}",
          file=sys.stderr)
    print(f"  skipped — no snapshot in cache:     {n_no_snap:,}",
          file=sys.stderr)
    print(f"  skipped — book too thin:            {n_thin_book:,}",
          file=sys.stderr)

    if len(out):
        # Compare best_ask_a to the last-trade-based p_a_pm
        valid = out.dropna(subset=["best_ask_a"])
        delta_a = valid["best_ask_a"] - valid["p_a_pm"]
        spread = valid["spread_a"]
        print(f"\n  ASK price vs last-trade p_a_pm (team_a):",
              file=sys.stderr)
        print(f"    mean(best_ask − p_a_pm): {delta_a.mean():+.4f}",
              file=sys.stderr)
        print(f"    median:                  {delta_a.median():+.4f}",
              file=sys.stderr)
        print(f"  Spread distribution:", file=sys.stderr)
        print(f"    median spread: {spread.median():.4f}", file=sys.stderr)
        print(f"    p25-p75:       {spread.quantile(0.25):.4f} - "
              f"{spread.quantile(0.75):.4f}", file=sys.stderr)
        print(f"    p95:           {spread.quantile(0.95):.4f}",
              file=sys.stderr)
        # $1 Kelly walk
        valid_kelly = out.dropna(subset=["fill_a_1usd"])
        if len(valid_kelly):
            print(f"\n  $1-Kelly effective fill vs best_ask (team_a):",
                  file=sys.stderr)
            slip = valid_kelly["fill_a_1usd"] - valid_kelly["best_ask_a"]
            print(f"    median slippage above best_ask: {slip.median():+.5f}",
                  file=sys.stderr)
            print(f"    mean   slippage above best_ask: {slip.mean():+.5f}",
                  file=sys.stderr)
            print(f"    rows where $1 walks 2+ levels:  "
                  f"{int((slip > 0).sum())} / {len(valid_kelly)}",
                  file=sys.stderr)

    out_path = DATA / "per_map_dataset_ask.parquet"
    out.to_parquet(out_path)
    print(f"\nwrote {out_path}  ({len(out):,} rows)", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
