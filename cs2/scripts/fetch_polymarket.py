#!/usr/bin/env python3
"""Fetch Polymarket CS2 match-winner events and pre-tip price history.

This is a research fetcher for the PM-listed CS2 universe. It intentionally
does not depend on external CS data sources.

Outputs:
  cs2/data/historical/gamma_events.json
  cs2/data/historical/pm_prices.json

Run:
  python3 cs2/scripts/fetch_polymarket.py --phase 3
  python3 cs2/scripts/fetch_polymarket.py --phase 4 --since 2025-09-01 --until 2026-03-01
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import requests

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data" / "historical"
DATA.mkdir(parents=True, exist_ok=True)
LOG_PATH = DATA / "fetch_pm.log"

GAMMA = "https://gamma-api.polymarket.com"
CLOB = "https://clob.polymarket.com"
TAGS = ("counter-strike-2", "counter-strike", "csgo")
UA = {"User-Agent": "polymarket-more-research/0.1 (cs2-research)"}
TIMEOUT = 20
PAGE_SIZE = 100

REJECT_MARKERS = (
    "map winner",
    "game1", "game2", "game3", "game4", "game5",
    "map handicap",
    "handicap",
    "total maps",
    "map total",
    "round total",
    "o/u",
    "winner",  # tournament outrights; exact match markets are caught by slug
    "awards",
    "operation",
    "map pool",
    "cache",
)


def log(msg: str) -> None:
    line = f"{datetime.now(timezone.utc).isoformat(timespec='seconds')} {msg}"
    print(line, flush=True)
    with LOG_PATH.open("a") as f:
        f.write(line + "\n")


def load_json(path: Path) -> dict[str, Any]:
    if path.exists():
        return json.loads(path.read_text())
    return {}


def save_json(path: Path, obj: dict[str, Any]) -> None:
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj))
    tmp.replace(path)


def parse_jsonish(value: Any) -> Any:
    if isinstance(value, str):
        try:
            return json.loads(value)
        except Exception:
            return value
    return value


def to_unix(value: str) -> int:
    s = str(value).strip().replace("Z", "+00:00")
    if " " in s and "T" not in s:
        s = s.replace(" ", "T", 1)
    if s.endswith("+00"):
        s += ":00"
    dt = datetime.fromisoformat(s)
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return int(dt.astimezone(timezone.utc).timestamp())


def event_is_match_like(ev: dict[str, Any]) -> bool:
    title = ev.get("title") or ""
    slug = ev.get("slug") or ""
    blob = f"{title} {slug}".lower()
    return bool(re.search(r"\bvs\.?\b", title, re.I) or "-vs-" in slug) and "counter" in blob or slug.startswith("cs2-")


def is_match_winner_market(ev: dict[str, Any], m: dict[str, Any]) -> bool:
    ev_slug = (ev.get("slug") or "").lower()
    slug = (m.get("slug") or "").lower()
    question = (m.get("question") or "").lower()
    if slug != ev_slug:
        return False
    outcomes = parse_jsonish(m.get("outcomes"))
    if not isinstance(outcomes, list) or len(outcomes) != 2:
        return False
    if not m.get("gameStartTime"):
        return False
    blob = f"{slug} {question}"
    # Exact event-slug equality is the main selector. These markers catch rare
    # malformed events where a derivative market reused the parent slug.
    derivative_markers = tuple(x for x in REJECT_MARKERS if x != "winner")
    return not any(marker in blob for marker in derivative_markers)


def extract_match_market(ev: dict[str, Any]) -> dict[str, Any] | None:
    for m in ev.get("markets") or []:
        if is_match_winner_market(ev, m):
            return m
    return None


def normalize_event(ev: dict[str, Any], market: dict[str, Any], tag_slug: str) -> dict[str, Any]:
    return {
        "id": ev.get("id"),
        "slug": ev.get("slug"),
        "title": ev.get("title"),
        "tag_slug": tag_slug,
        "startDate": ev.get("startDate"),
        "endDate": ev.get("endDate"),
        "closed": bool(ev.get("closed")),
        "active": bool(ev.get("active")),
        "volume": ev.get("volume"),
        "liquidity": ev.get("liquidity"),
        "market": {
            "id": market.get("id"),
            "slug": market.get("slug"),
            "question": market.get("question"),
            "outcomes": parse_jsonish(market.get("outcomes")),
            "clobTokenIds": parse_jsonish(market.get("clobTokenIds")),
            "gameStartTime": market.get("gameStartTime"),
            "conditionId": market.get("conditionId"),
            "volumeNum": market.get("volumeNum"),
            "outcomePrices": parse_jsonish(market.get("outcomePrices")),
            "umaResolutionStatus": market.get("umaResolutionStatus"),
            "closed": bool(market.get("closed")),
            "active": bool(market.get("active")),
        },
    }


def phase3(max_pages: int = 100) -> dict[str, Any]:
    path = DATA / "gamma_events.json"
    cache = load_json(path)
    sess = requests.Session()
    total_seen = 0
    total_match = 0
    total_new = 0

    for tag in TAGS:
        for page in range(max_pages):
            offset = page * PAGE_SIZE
            r = sess.get(
                f"{GAMMA}/events",
                # Page newest-first. Gamma's default order is oldest-first
                # and it refuses offsets past ~2100, so ascending paging can
                # never reach recently created events: phase3 kept reporting
                # new=0 while the dataset silently froze at 2026-06-03.
                params={"tag_slug": tag, "limit": PAGE_SIZE, "offset": offset,
                        "order": "startDate", "ascending": "false"},
                headers=UA,
                timeout=TIMEOUT,
            )
            # Gamma caps how deep you may page: past its ceiling it answers
            # 422 rather than an empty list. Treat that as the end of this
            # tag's results — raising instead aborted the whole refresh at
            # offset=2100, which is why the CS2 dataset stopped updating on
            # 2026-06-03 and the live model went permanently unavailable
            # once the 60-day calibration window slid past the data.
            if r.status_code == 422:
                break
            r.raise_for_status()
            batch = r.json()
            if isinstance(batch, dict):
                batch = batch.get("events") or batch.get("data") or []
            if not batch:
                break

            total_seen += len(batch)
            for ev in batch:
                if not event_is_match_like(ev):
                    continue
                market = extract_match_market(ev)
                if not market:
                    continue
                slug = ev.get("slug")
                if not slug:
                    continue
                if slug not in cache:
                    total_new += 1
                cache[slug] = normalize_event(ev, market, tag)
                total_match += 1

            if page % 5 == 0:
                save_json(path, cache)
                log(f"phase3 tag={tag} page={page} seen={total_seen} matched={total_match} new={total_new}")
            if len(batch) < PAGE_SIZE:
                break
            time.sleep(0.05)

    save_json(path, cache)
    log(f"phase3 done: cached={len(cache)} matched={total_match} new={total_new}")
    return cache


def parse_date_bound(value: str | None) -> datetime | None:
    if not value:
        return None
    dt = datetime.fromisoformat(value.replace("Z", "+00:00"))
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


def event_time(ev: dict[str, Any]) -> datetime | None:
    gst = (ev.get("market") or {}).get("gameStartTime") or ev.get("endDate")
    if not gst:
        return None
    try:
        return datetime.fromtimestamp(to_unix(gst), tz=timezone.utc)
    except Exception:
        return None


def fetch_price_history(token: str, gst: int, window_min: int) -> list[dict[str, Any]]:
    try:
        r = requests.get(
            f"{CLOB}/prices-history",
            params={
                "market": token,
                "startTs": gst - window_min * 60,
                "endTs": gst + 60,
                "fidelity": 1,
            },
            headers=UA,
            timeout=TIMEOUT,
        )
        return r.json().get("history", []) if r.ok else []
    except Exception:
        return []


def phase4(
    *,
    since: str | None,
    until: str | None,
    window_min: int,
    max_events: int | None,
    workers: int,
) -> dict[str, Any]:
    events = load_json(DATA / "gamma_events.json")
    path = DATA / "pm_prices.json"
    cache = load_json(path)
    lo = parse_date_bound(since)
    hi = parse_date_bound(until)

    jobs: list[tuple[str, int, str]] = []
    selected_events = 0
    for slug, ev in sorted(events.items(), key=lambda item: event_time(item[1]) or datetime.min.replace(tzinfo=timezone.utc)):
        dt = event_time(ev)
        if not dt:
            continue
        if lo and dt < lo:
            continue
        if hi and dt >= hi:
            continue
        m = ev.get("market") or {}
        tokens = m.get("clobTokenIds") or []
        gst = m.get("gameStartTime")
        if not gst or not tokens:
            continue
        gst_unix = to_unix(gst)
        missing = []
        for token in [str(t) for t in tokens[:2]]:
            key = f"{token}@{gst_unix}"
            if key not in cache:
                missing.append((token, gst_unix, slug))
        if missing:
            jobs.extend(missing)
            selected_events += 1
        if max_events and selected_events >= max_events:
            break

    log(f"phase4 new_jobs={len(jobs)} cached_pairs={len(cache)} since={since} until={until}")
    workers = max(1, min(int(workers), 32))
    done = 0
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futs = {
            pool.submit(fetch_price_history, token, gst, window_min): (token, gst, slug)
            for token, gst, slug in jobs
        }
        for fut in as_completed(futs):
            token, gst, slug = futs[fut]
            key = f"{token}@{gst}"
            try:
                cache[key] = fut.result()
            except Exception as exc:
                log(f"  clob fail slug={slug} token={token[:12]}: {exc}")
                cache[key] = []
            done += 1
            if done % 100 == 0:
                save_json(path, cache)
                log(f"  phase4 {done}/{len(jobs)}")

    save_json(path, cache)
    nonempty = sum(1 for v in cache.values() if v)
    log(f"phase4 done: cached_pairs={len(cache)} nonempty={nonempty}")
    return cache


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--phase", choices=("all", "3", "4"), default="all")
    ap.add_argument("--since", help="Only fetch prices for matches at/after YYYY-MM-DD")
    ap.add_argument("--until", help="Only fetch prices for matches before YYYY-MM-DD")
    ap.add_argument("--window-min", type=int, default=65)
    ap.add_argument("--max-events", type=int)
    ap.add_argument("--workers", type=int, default=12)
    args = ap.parse_args()

    log(f"=== cs2 fetch_polymarket START phase={args.phase} ===")
    if args.phase in ("all", "3"):
        phase3()
    if args.phase in ("all", "4"):
        phase4(
            since=args.since,
            until=args.until,
            window_min=args.window_min,
            max_events=args.max_events,
            workers=args.workers,
        )
    log("=== cs2 fetch_polymarket DONE ===")
    return 0


if __name__ == "__main__":
    sys.exit(main())
