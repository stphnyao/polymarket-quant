#!/usr/bin/env python3
"""Re-fetch CLOB price history for per-map markets, anchored to the OE
per-game start date instead of PM's series gameStartTime.

Why: every per-map market on PM (Game 1 / Game 2 / ... winner) shares the
SAME gameStartTime — the series tip time, not the per-map game tip. The
existing per_map_prices.json was keyed by that series tip, so the pre-tip
snapshot for Game 2's market was taken BEFORE Game 1 even started. That
let score-state features (games_won_a_before, score_state_diff, etc.) leak
+0.19 Δρ² of phantom edge in the per-game model.

Fix: for each per-map market that matched an OE per-game outcome (in
per_map_dataset.parquet), fetch CLOB /prices-history around the actual
OE per-game date, write to a NEW cache file keyed by the OE date.

The original per_map_prices.json stays untouched as an audit trail of
what we got under the leaky anchor.

Output:
    data/historical/per_map_prices_pergame.json
        — same shape as per_map_prices.json, key = "{token_id}@{oe_date_unix}"

Re-run after each backfill of per_map_dataset.parquet.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import pandas as pd
import requests

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data" / "historical"

CLOB = "https://clob.polymarket.com"
UA = {"User-Agent": "polymarket-more-research/0.1 (research)"}
TIMEOUT = 20
WINDOW_MIN = 65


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
    pm_join = pd.read_parquet(DATA / "per_map_dataset.parquet")
    pm_events = json.loads((DATA / "per_map_events.json").read_text())
    cache_path = DATA / "per_map_prices_pergame.json"
    cache = _load(cache_path)
    print(f"loaded per_map_dataset:        {len(pm_join):,} rows",
          file=sys.stderr)
    print(f"loaded per_map_events:         {len(pm_events):,} entries",
          file=sys.stderr)
    print(f"existing per-game price cache: {len(cache):,} entries",
          file=sys.stderr)

    # For each matched row we need: (token0, token1, OE per-game date).
    # The OE date is `pm_join.date`; tokens come from per_map_events via
    # the (slug, map_idx) composite key.
    jobs: list[tuple[str, int, str, int]] = []   # (token, ts_unix, slug, map_idx)
    skipped = {"no_event": 0, "bad_tokens": 0, "bad_date": 0}
    for _, r in pm_join.iterrows():
        slug = r["slug"]
        midx = int(r["map_idx"])
        ev_key = f"{slug}@map={midx}"
        ev = pm_events.get(ev_key)
        if not ev:
            skipped["no_event"] += 1
            continue
        tokens = (ev.get("market") or {}).get("clobTokenIds") or []
        if len(tokens) != 2:
            skipped["bad_tokens"] += 1
            continue
        try:
            oe_ts = int(pd.Timestamp(r["date"]).timestamp())
        except Exception:
            skipped["bad_date"] += 1
            continue
        for tid in tokens:
            cache_key = f"{tid}@{oe_ts}"
            if cache_key in cache:
                continue
            jobs.append((str(tid), oe_ts, slug, midx))

    todo = sorted(set(jobs))
    print(f"\nnew (token, oe_date) pairs to fetch: {len(todo):,}",
          file=sys.stderr)
    print(f"skipped: {skipped}", file=sys.stderr)

    sess = requests.Session()
    n_with_pts = 0
    n_empty = 0
    for i, (tid, ts, slug, midx) in enumerate(todo, 1):
        try:
            r = sess.get(
                f"{CLOB}/prices-history",
                params={"market": tid,
                          "startTs": ts - WINDOW_MIN * 60,
                          "endTs":   ts + 60,
                          "fidelity": 1},
                headers=UA, timeout=TIMEOUT,
            )
            history = r.json().get("history", []) if r.ok else []
        except Exception as exc:
            print(f"  clob fail {tid[:12]}@{ts} ({slug} g{midx}): {exc}",
                  file=sys.stderr)
            history = []
        cache[f"{tid}@{ts}"] = history
        if history:
            n_with_pts += 1
        else:
            n_empty += 1
        if i % 100 == 0:
            _save(cache_path, cache)
            print(f"  fetched {i}/{len(todo)} "
                  f"({n_with_pts} with data, {n_empty} empty)",
                  file=sys.stderr)

    _save(cache_path, cache)
    print(f"\nwrote {cache_path}  ({len(cache):,} total entries)",
          file=sys.stderr)
    print(f"  in this run: {n_with_pts} with data, {n_empty} empty",
          file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
