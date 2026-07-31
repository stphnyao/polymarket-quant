#!/usr/bin/env python3
"""Fetch historical orderbook snapshots from Predexon for every per-map
market we have in per_map_dataset.parquet. Predexon's
/v2/polymarket/orderbooks endpoint returns full bid/ask ladders at
each book change — captures what last-trade-only PM /prices-history
can't see (true ask price + depth → realistic fill estimate).

Coverage observed on a 20-market sample: 19/20 markets covered, 100%
of snapshots dense at mid-book. Free tier: 1 req/s, 1000 req/mo. We need
181 markets × 2 tokens = 362 calls per full backfill; well under the cap.

Output:
    data/historical/per_map_orderbooks_predexon.json
        — key = "{token_id}@{oe_ts_unix}" (mirrors per_map_prices_pergame.json
          structure for a drop-in replacement). Value = list of snapshots,
          each {ts_ms, asks: [{price,size},...], bids: [{price,size},...],
                tickSize, hash, market}.

Auth: needs PREDEXON_API_KEY env var. Free tier API key from
dashboard.predexon.com — no credit card.

Re-run: idempotent. Skips (token, oe_ts) pairs already in the cache.
"""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

import pandas as pd
import requests

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data" / "historical"

PREDEXON_URL = "https://api.predexon.com/v2/polymarket/orderbooks"
WINDOW_MIN = 65
RATE_LIMIT_SLEEP = 1.05  # free tier = 1 req/s; small buffer


def _load(p: Path) -> dict:
    if not p.exists():
        return {}
    try:
        return json.loads(p.read_text())
    except Exception:
        return {}


def _save(p: Path, obj: dict) -> None:
    tmp = p.with_suffix(p.suffix + ".tmp")
    tmp.write_text(json.dumps(obj))
    tmp.replace(p)


def main() -> int:
    api_key = os.environ.get("PREDEXON_API_KEY")
    if not api_key:
        print("ERROR: set PREDEXON_API_KEY env var", file=sys.stderr)
        return 1

    pm = pd.read_parquet(DATA / "per_map_dataset.parquet")
    events = json.loads((DATA / "per_map_events.json").read_text())
    cache_path = DATA / "per_map_orderbooks_predexon.json"
    cache = _load(cache_path)
    print(f"  per_map_dataset:  {len(pm):,} matched rows", file=sys.stderr)
    print(f"  existing cache:   {len(cache):,} (token,ts) entries",
          file=sys.stderr)

    # Build job list: (token, oe_ts) pairs not in cache
    jobs = []
    for _, r in pm.iterrows():
        slug = r["slug"]; midx = int(r["map_idx"])
        ev = events.get(f"{slug}@map={midx}")
        if not ev:
            continue
        tokens = (ev.get("market") or {}).get("clobTokenIds") or []
        if len(tokens) != 2:
            continue
        oe_ts = int(pd.Timestamp(r["date"]).timestamp())
        for tid in tokens:
            key = f"{tid}@{oe_ts}"
            if key not in cache:
                jobs.append((str(tid), oe_ts, slug, midx))

    todo = sorted(set(jobs))
    print(f"\n  new fetches needed: {len(todo):,} "
          f"(~{len(todo) * RATE_LIMIT_SLEEP / 60:.1f} min at 1 req/s)",
          file=sys.stderr)
    if not todo:
        print("  nothing to fetch", file=sys.stderr)
        return 0

    sess = requests.Session()
    n_ok = n_empty = n_err = 0
    for i, (tid, oe_ts, slug, midx) in enumerate(todo, 1):
        start_ms = (oe_ts - WINDOW_MIN * 60) * 1000
        end_ms = (oe_ts + 60) * 1000
        try:
            r = sess.get(PREDEXON_URL,
                headers={"x-api-key": api_key},
                params={"token_id": tid, "start_time": start_ms,
                         "end_time": end_ms, "limit": 200},
                timeout=20)
            if not r.ok:
                print(f"    HTTP {r.status_code} for {slug} g{midx}: "
                      f"{r.text[:80]}", file=sys.stderr)
                n_err += 1
                cache[f"{tid}@{oe_ts}"] = []
            else:
                snaps = r.json().get("snapshots", [])
                cache[f"{tid}@{oe_ts}"] = snaps
                if snaps:
                    n_ok += 1
                else:
                    n_empty += 1
        except Exception as exc:
            print(f"    ERR {slug} g{midx}: {exc}", file=sys.stderr)
            n_err += 1
            cache[f"{tid}@{oe_ts}"] = []
        if i % 25 == 0:
            _save(cache_path, cache)
            print(f"    {i}/{len(todo)}  ok={n_ok} empty={n_empty} err={n_err}",
                  file=sys.stderr)
        time.sleep(RATE_LIMIT_SLEEP)

    _save(cache_path, cache)
    print(f"\ndone: {n_ok} with snapshots, {n_empty} empty, {n_err} errors",
          file=sys.stderr)
    print(f"wrote {cache_path}  ({len(cache):,} total entries)",
          file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
