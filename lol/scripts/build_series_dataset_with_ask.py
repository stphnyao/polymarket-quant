#!/usr/bin/env python3
"""Augment series-winner dataset with realistic-fill columns from Predexon
orderbook snapshots. Mirrors build_per_map_dataset_with_ask.py but for
series-winner markets.

For each series-winner market that joined to an OE series:
    best_ask_a, ask_size_a     — best ask + depth for team_a (what we PAY)
    best_bid_a, bid_size_a     — best bid + depth (what we'd SELL into)
    mid_a                      — (ask + bid) / 2, the realistic "fair" price
    spread_a                   — ask − bid
    fill_a_1usd                — effective fill price walking $1 up the book
    last_trade_a               — the existing last-trade snapshot for comparison

Output: data/historical/series_dataset_with_ask.parquet
"""
from __future__ import annotations

import json
import math
import sys
from datetime import datetime
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from benter_seasonal_eval import (  # noqa: E402
    load_pm, join_pm_to_series, normalize_team, is_sister_team,
)

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data" / "historical"


def _to_dt(s: str) -> datetime:
    s = str(s).strip()
    if " " in s and "T" not in s:
        s = s.replace(" ", "T", 1)
    s = s.replace("Z", "+00:00")
    if s.endswith("+00"):
        s = s + ":00"
    return datetime.fromisoformat(s)


def best_ask_bid(snapshot: dict) -> tuple:
    """(best_ask_price, ask_size, best_bid_price, bid_size). Filters out
    the 0.01 / 0.99 placeholder levels that aren't tradeable."""
    asks = snapshot.get("asks") or []
    bids = snapshot.get("bids") or []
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


def effective_fill(asks: list, target_usd: float = 1.0):
    """Walk asks cheapest-first to spend target_usd. Return effective price."""
    valid = sorted([a for a in asks if 0.01 < float(a.get("price", 0)) < 0.99],
                    key=lambda a: float(a["price"]))
    if not valid:
        return None
    cost = 0.0; contracts = 0.0
    for a in valid:
        p = float(a["price"]); s = float(a["size"])
        remaining = target_usd - cost
        if remaining <= 0:
            break
        take = min(s, remaining / p)
        cost += take * p; contracts += take
        if cost >= target_usd * 0.999:
            break
    if contracts <= 0 or cost < target_usd * 0.5:
        return None
    return cost / contracts


def main() -> int:
    print("loading inputs", file=sys.stderr)
    gamma = json.loads((DATA / "gamma_events.json").read_text())
    series_elo = pd.read_parquet(DATA / "series_elo.parquet")
    series_elo["date_only"] = pd.to_datetime(series_elo["date"]).dt.date
    feature_matrix = pd.read_parquet(DATA / "feature_matrix.parquet")
    obs = json.loads((DATA / "series_orderbooks_predexon.json").read_text())
    pm = load_pm()
    joined = join_pm_to_series(pm, series_elo).drop_duplicates(
        subset=["series_id"])

    print(f"  gamma events:           {len(gamma):,}", file=sys.stderr)
    print(f"  pm rows (after filter): {len(pm):,}", file=sys.stderr)
    print(f"  PM → OE joined:         {len(joined):,}", file=sys.stderr)
    print(f"  series_orderbooks cache:{len(obs):,} entries", file=sys.stderr)

    # Build mapping: series_id → (slug, oe_ts, tokens_in_order)
    series_to_tokens = {}
    for slug, ev in gamma.items():
        m = ev.get("market") or {}
        outs = m.get("outcomes") or []
        if len(outs) != 2: continue
        if is_sister_team(outs[0]) or is_sister_team(outs[1]): continue
        tokens = m.get("clobTokenIds") or []
        if len(tokens) != 2: continue
        gst = m.get("gameStartTime")
        if not gst: continue
        try:
            gst_dt = _to_dt(gst)
        except Exception:
            continue
        # Re-do the match to find series_id
        a_pm = normalize_team(outs[0])
        b_pm = normalize_team(outs[1])
        pair = tuple(sorted((a_pm, b_pm)))
        for delta in (0, 1, -1):
            d = (pd.Timestamp(gst_dt) + pd.Timedelta(days=delta)).date()
            sub = series_elo[
                (series_elo["date_only"] == d)
                & (series_elo.apply(
                    lambda r: tuple(sorted((
                        normalize_team(r["team_a_name"]),
                        normalize_team(r["team_b_name"])))) == pair, axis=1))
            ]
            if len(sub):
                sid = sub.iloc[0]["series_id"]
                oe_ts = int(pd.Timestamp(sub.iloc[0]["date"]).timestamp())
                # token order in `outs` matches token order — determine which is team_a
                a_name_norm_series = normalize_team(sub.iloc[0]["team_a_name"])
                token_a_pm_is_team_a = (a_pm == a_name_norm_series)
                tok_a = tokens[0] if token_a_pm_is_team_a else tokens[1]
                tok_b = tokens[1] if token_a_pm_is_team_a else tokens[0]
                series_to_tokens[sid] = (slug, oe_ts, tok_a, tok_b)
                break

    print(f"  series with token mapping: {len(series_to_tokens):,}",
          file=sys.stderr)

    # Now for each joined PM row, look up orderbook + augment
    rows = []
    n_no_token = n_no_snap = 0
    for _, r in joined.iterrows():
        sid = r["series_id"]
        info = series_to_tokens.get(sid)
        if not info:
            n_no_token += 1
            continue
        slug, oe_ts, tok_a, tok_b = info
        target_ms = (oe_ts - 300) * 1000

        def latest_at(token):
            snaps = obs.get(f"{token}@{oe_ts}", [])
            best = None
            for s in snaps:
                if s.get("timestamp") and s["timestamp"] <= target_ms:
                    best = s
            return best

        snap_a = latest_at(tok_a)
        snap_b = latest_at(tok_b)
        if not snap_a and not snap_b:
            n_no_snap += 1
            continue

        ba_a, sa_a, bb_a, sb_a, fill_a = None, None, None, None, None
        ba_b, sa_b, bb_b, sb_b, fill_b = None, None, None, None, None
        if snap_a:
            ba_a, sa_a, bb_a, sb_a = best_ask_bid(snap_a)
            fill_a = effective_fill(snap_a.get("asks") or [], 1.0)
        if snap_b:
            ba_b, sa_b, bb_b, sb_b = best_ask_bid(snap_b)
            fill_b = effective_fill(snap_b.get("asks") or [], 1.0)
        if ba_a is None and ba_b is None:
            n_no_snap += 1
            continue

        # Join to feature matrix for context (date, league)
        fm_row = feature_matrix[feature_matrix["series_id"] == sid]
        date_val = fm_row.iloc[0]["date"] if len(fm_row) else None
        league = fm_row.iloc[0]["league"] if len(fm_row) else "?"

        rows.append({
            "series_id": sid,
            "slug": slug,
            "date": date_val,
            "league": league,
            "p_a_pm": float(r["p_a_pm"]),       # legacy last-trade
            "best_ask_a": ba_a, "ask_size_a": sa_a,
            "best_bid_a": bb_a, "bid_size_a": sb_a,
            "mid_a": ((ba_a + bb_a) / 2.0) if ba_a and bb_a else None,
            "spread_a": (ba_a - bb_a) if ba_a and bb_a else None,
            "fill_a_1usd": fill_a,
            "best_ask_b": ba_b, "best_bid_b": bb_b, "fill_b_1usd": fill_b,
        })

    out = pd.DataFrame(rows)
    print(f"\nResults:", file=sys.stderr)
    print(f"  rows with valid orderbook:  {len(out):,}", file=sys.stderr)
    print(f"  skipped — no token map:     {n_no_token:,}", file=sys.stderr)
    print(f"  skipped — no snapshot:      {n_no_snap:,}", file=sys.stderr)

    if len(out):
        v = out.dropna(subset=["best_ask_a"])
        delta = v["best_ask_a"] - v["p_a_pm"]
        spread = v["spread_a"]
        print(f"\n  BEST_ASK vs last-trade p_a_pm:", file=sys.stderr)
        print(f"    mean(ask − last_trade): {delta.mean():+.4f}",
              file=sys.stderr)
        print(f"    median:                 {delta.median():+.4f}",
              file=sys.stderr)
        print(f"  Spread distribution:", file=sys.stderr)
        print(f"    median: {spread.median():.4f}", file=sys.stderr)
        print(f"    p25-p75: {spread.quantile(0.25):.4f} - "
              f"{spread.quantile(0.75):.4f}", file=sys.stderr)
        print(f"    p95:    {spread.quantile(0.95):.4f}", file=sys.stderr)

    out_path = DATA / "series_dataset_with_ask.parquet"
    out.to_parquet(out_path)
    print(f"\nwrote {out_path}  ({len(out):,} rows)", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
