#!/usr/bin/env python3
"""Fetch historical orderbook snapshots from Predexon for SERIES-WINNER
markets (mirrors fetch_predexon_orderbooks.py but for the series-winner
pipeline, not per-map).

For each PM series-winner event we have in gamma_events.json:
  - Look up its two clobTokenIds (one per outcome)
  - Match to OE series.parquet by date + normalized team names
  - Use OE series-tip date as the anchor (series gameStartTime is correct
    for series-winner markets — they don't have per-map ambiguity)
  - Fetch CLOB orderbook history in a ±65 min window around the tip
  - Cache to data/historical/series_orderbooks_predexon.json

Coverage: ~600 tokens (300 series × 2). Within Predexon's 1000-call/month
free-tier budget. Takes ~10 min at 1 req/s.

Output: data/historical/series_orderbooks_predexon.json
        key = "{token_id}@{tip_ts_unix}"

Auth: PREDEXON_API_KEY env var.
"""
from __future__ import annotations

import json
import os
import sys
import time
import argparse
from datetime import datetime
from pathlib import Path

import pandas as pd
import requests

sys.path.insert(0, str(Path(__file__).resolve().parent))
from benter_seasonal_eval import normalize_team, is_sister_team  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data" / "historical"

PREDEXON_URL = "https://api.predexon.com/v2/polymarket/orderbooks"
WINDOW_MIN = 65
RATE_LIMIT_SLEEP = 1.05  # free tier 1 req/s + small buffer


def _to_dt(s: str) -> datetime:
    s = str(s).strip()
    if " " in s and "T" not in s:
        s = s.replace(" ", "T", 1)
    s = s.replace("Z", "+00:00")
    if s.endswith("+00"):
        s = s + ":00"
    return datetime.fromisoformat(s)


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
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--start-date", default=None,
                    help="Only fetch OE-matched series on/after YYYY-MM-DD.")
    ap.add_argument("--end-date", default=None,
                    help="Only fetch OE-matched series before YYYY-MM-DD.")
    ap.add_argument("--max-jobs", type=int, default=None,
                    help="Cap number of token fetches after date filtering.")
    args = ap.parse_args()

    api_key = os.environ.get("PREDEXON_API_KEY")
    if not api_key:
        print("ERROR: set PREDEXON_API_KEY env var", file=sys.stderr)
        return 1
    start_ts = pd.Timestamp(args.start_date) if args.start_date else None
    end_ts = pd.Timestamp(args.end_date) if args.end_date else None

    # Load PM events + OE series → identify series-winner markets we care about
    gamma = json.loads((DATA / "gamma_events.json").read_text())
    series_elo = pd.read_parquet(DATA / "series_elo.parquet")
    series_elo["date_only"] = pd.to_datetime(series_elo["date"]).dt.date

    # Build (date, normalized-pair) → series_id index for OE
    pair_idx: dict = {}
    for _, row in series_elo.iterrows():
        a = normalize_team(row.get("team_a_name", "")) if isinstance(row.get("team_a_name"), str) else ""
        b = normalize_team(row.get("team_b_name", "")) if isinstance(row.get("team_b_name"), str) else ""
        if not a or not b:
            continue
        pair = tuple(sorted((a, b)))
        pair_idx.setdefault((row["date_only"], pair), []).append(row["series_id"])

    # Walk PM events: match to OE, build (token, oe_ts) jobs
    cache_path = DATA / "series_orderbooks_predexon.json"
    cache = _load(cache_path)
    print(f"  PM events in cache:    {len(gamma):,}", file=sys.stderr)
    print(f"  existing book cache:   {len(cache):,} (token, ts) entries",
          file=sys.stderr)

    jobs = []
    n_skipped = {"bad_outcomes": 0, "no_gst": 0, "bad_tokens": 0,
                  "no_oe_match": 0, "sister_team": 0}
    for slug, ev in gamma.items():
        m = ev.get("market") or {}
        outs = m.get("outcomes") or []
        if len(outs) != 2:
            n_skipped["bad_outcomes"] += 1
            continue
        if is_sister_team(outs[0]) or is_sister_team(outs[1]):
            n_skipped["sister_team"] += 1
            continue
        gst = m.get("gameStartTime")
        if not gst:
            n_skipped["no_gst"] += 1
            continue
        try:
            gst_dt = _to_dt(gst)
        except Exception:
            n_skipped["no_gst"] += 1
            continue
        tokens = m.get("clobTokenIds") or []
        if len(tokens) != 2:
            n_skipped["bad_tokens"] += 1
            continue

        # Find the OE series this matches
        pair = tuple(sorted((normalize_team(outs[0]),
                              normalize_team(outs[1]))))
        matched_sid = None
        tip_dt = pd.Timestamp(gst_dt)
        for delta in (0, 1, -1):
            d = (tip_dt + pd.Timedelta(days=delta)).date()
            sids = pair_idx.get((d, pair), [])
            if sids:
                matched_sid = sids[-1]
                # use OE's actual series date as the anchor (more accurate
                # than PM's gameStartTime which can drift hours)
                oe_row = series_elo[series_elo["series_id"] == matched_sid].iloc[0]
                oe_date = pd.Timestamp(oe_row["date"])
                if start_ts is not None and oe_date < start_ts:
                    matched_sid = None
                    break
                if end_ts is not None and oe_date >= end_ts:
                    matched_sid = None
                    break
                oe_ts = int(pd.Timestamp(oe_row["date"]).timestamp())
                break
        if matched_sid is None:
            n_skipped["no_oe_match"] += 1
            continue

        for tid in tokens:
            cache_key = f"{tid}@{oe_ts}"
            if cache_key not in cache:
                jobs.append((str(tid), oe_ts, slug))

    todo = sorted(set(jobs), key=lambda x: (x[1], x[2]))
    if args.max_jobs is not None:
        todo = todo[:args.max_jobs]
    print(f"\n  events skipped: {n_skipped}", file=sys.stderr)
    print(f"  new fetches needed: {len(todo):,} "
          f"(~{len(todo) * RATE_LIMIT_SLEEP / 60:.1f} min at 1 req/s)",
          file=sys.stderr)
    if not todo:
        print("  nothing to fetch", file=sys.stderr)
        return 0

    sess = requests.Session()
    n_ok = n_empty = n_err = 0
    for i, (tid, oe_ts, slug) in enumerate(todo, 1):
        start_ms = (oe_ts - WINDOW_MIN * 60) * 1000
        end_ms = (oe_ts + 60) * 1000
        try:
            r = sess.get(PREDEXON_URL,
                headers={"x-api-key": api_key},
                params={"token_id": tid, "start_time": start_ms,
                         "end_time": end_ms, "limit": 200},
                timeout=20)
            if not r.ok:
                print(f"    HTTP {r.status_code} for {slug}: "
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
            print(f"    ERR {slug}: {exc}", file=sys.stderr)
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
