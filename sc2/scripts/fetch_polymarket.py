#!/usr/bin/env python3
"""Idempotently fetch Polymarket StarCraft 2 events + per-token price history.

Ported from tennis/scripts/fetch_polymarket.py. SC2 events are tagged
`starcraft-2` on Polymarket; each event corresponds to a single
BO5 / BO7 series and contains many markets (match winner, completed-
match, first-set winner, set totals, match totals, etc.). We only
care about the **match-winner** market.

A match-winner market is detected via:
  - Event tag includes 'starcraft-2'
  - Slug starts with 'sc2-'
  - At least one market has exactly 2 outcomes, both non-{Yes,No,Over,
    Under, Tie, Draw}, AND the question/slug does NOT include any of:
    'first set', 'set winner', 'completed match', 'set handicap',
    'match total', 'first set total', 'set totals', 'match o/u'
  - That market has a `gameStartTime`

Phases:
  3. Gamma events  -> data/historical/gamma_events.json
  4. CLOB prices   -> data/historical/pm_prices.json
                     (65-min pre-tip price history per token)

Run:
    python3 sc2/scripts/fetch_polymarket.py
    python3 sc2/scripts/fetch_polymarket.py --phase 3
    python3 sc2/scripts/fetch_polymarket.py --phase 4 --window-min 90
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import requests

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data" / "historical"
DATA.mkdir(parents=True, exist_ok=True)
LOG_PATH = DATA / "fetch_pm.log"

GAMMA = "https://gamma-api.polymarket.com"
CLOB = "https://clob.polymarket.com"
TAG = "starcraft-2"

UA = {"User-Agent": "polymarket-more-research/0.1 (sc2-research)"}
TIMEOUT = 20

PAGE_SIZE = 100   # gamma API silently caps responses at 100 even when you
                    # ask for more. Using 100 makes pagination correct;
                    # higher values silently lose events between pages.
                    # (Caught 2026-05-17 — we'd been getting only the first
                    # 100 of 241 closed SC2 events for weeks.)

NON_PLAYER_OUTCOMES = {
    "yes", "no", "over", "under", "tie", "draw",
}
NON_MATCH_WINNER_MARKERS = (
    "first set winner", "set 1 winner", "completed match",
    "set handicap", "match o/u", "match total",
    "first set total", "set totals",
    "first map winner", "first map total",
)


def log(msg: str) -> None:
    line = f"{datetime.now(timezone.utc).isoformat(timespec='seconds')} {msg}"
    print(line, flush=True)
    with LOG_PATH.open("a") as f:
        f.write(line + "\n")


def load_cache(path: Path) -> dict:
    if path.exists():
        try:
            return json.loads(path.read_text())
        except Exception as exc:
            log(f"WARN: couldn't load {path.name}: {exc}; starting fresh")
    return {}


def save_cache(path: Path, cache: dict) -> None:
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(cache))
    tmp.replace(path)


def _parse_outcomes(m: dict) -> list[str]:
    raw = m.get("outcomes")
    if isinstance(raw, str):
        try:
            raw = json.loads(raw)
        except Exception:
            return []
    return raw if isinstance(raw, list) else []


def _is_match_winner_market(m: dict) -> bool:
    """Tighter rejection — see feedback_tennis_wrong_market_bug
    (2026-05-22). The exact-match outcome check used to miss
    'Over 2.5' / 'Under 2.5' / numeric-handicap outcomes."""
    outs = _parse_outcomes(m)
    if len(outs) != 2:
        return False
    for o in outs:
        os_ = str(o).strip().lower()
        if os_ in NON_PLAYER_OUTCOMES:
            return False
        if os_.startswith("over ") or os_.startswith("under "):
            return False
        if os_.lstrip("-+").replace(".", "", 1).isdigit():
            return False
    q = (m.get("question") or "").lower()
    slug = (m.get("slug") or "").lower()
    EXTRA_REJECT = (
        "total sets", "total games", "total maps",
        "match o/u", "match total", "o/u",
        "tie-break", "tiebreak",
    )
    for marker in list(NON_MATCH_WINNER_MARKERS) + list(EXTRA_REJECT):
        if marker in q or marker.replace(" ", "-") in slug:
            return False
    return True


def _extract_match_winner_market(ev: dict) -> dict | None:
    # Prefer market whose slug exactly matches the event slug (the standard
    # for SC2 match-winner markets, e.g. event=sc2-clem-lambo-2026-02-01
    # has match-winner market slug=sc2-clem-lambo-2026-02-01).
    ev_slug = (ev.get("slug") or "").lower()
    markets = ev.get("markets") or []
    for m in markets:
        if (m.get("slug") or "").lower() == ev_slug and _is_match_winner_market(m):
            return m
    # Fall back to the first match-winner-shaped market
    for m in markets:
        if _is_match_winner_market(m):
            return m
    return None


def _event_is_sc2(ev: dict) -> bool:
    tags = [t.get("slug") for t in (ev.get("tags") or [])]
    if TAG in tags:
        return True
    slug = (ev.get("slug") or "").lower()
    return slug.startswith("sc2-")


def phase3_gamma(closed: bool, max_pages: int = 200) -> dict:
    """Paginate tag_slug=starcraft-2 events, filter to match-winner, cache."""
    path = DATA / "gamma_events.json"
    cache = load_cache(path)

    sess = requests.Session()
    n_new = 0
    n_match = 0
    offset = 0
    for page in range(max_pages):
        try:
            r = sess.get(
                f"{GAMMA}/events",
                params={"tag_slug": TAG, "closed": str(closed).lower(),
                          "limit": PAGE_SIZE, "offset": offset,
                          "order": "startDate", "ascending": "false"},
                headers=UA, timeout=TIMEOUT,
            )
            r.raise_for_status()
            batch = r.json()
        except Exception as exc:
            log(f"  gamma fetch failed page={page} offset={offset}: {exc}")
            time.sleep(2)
            continue

        if not isinstance(batch, list) or not batch:
            log(f"  gamma pagination done at offset={offset} (empty page)")
            break

        for ev in batch:
            if not _event_is_sc2(ev):
                continue
            m = _extract_match_winner_market(ev)
            if not m:
                continue
            slug = ev.get("slug")
            if not slug:
                continue
            entry = {
                "slug": slug,
                "title": ev.get("title"),
                "startDate": ev.get("startDate"),
                "endDate": ev.get("endDate"),
                "tags": [t.get("slug") for t in (ev.get("tags") or [])],
                "closed": bool(ev.get("closed")),
                "market": {
                    "slug": m.get("slug"),
                    "question": m.get("question"),
                    "outcomes": _parse_outcomes(m),
                    "clobTokenIds": (json.loads(m.get("clobTokenIds") or "[]")
                                       if isinstance(m.get("clobTokenIds"), str)
                                       else (m.get("clobTokenIds") or [])),
                    "gameStartTime": m.get("gameStartTime"),
                    "conditionId": m.get("conditionId"),
                    "volumeNum": m.get("volumeNum"),
                    "lastTradePrice": m.get("lastTradePrice"),
                    "bestAsk": m.get("bestAsk"),
                    "outcomePrices": (json.loads(m.get("outcomePrices") or "[]")
                                       if isinstance(m.get("outcomePrices"), str)
                                       else (m.get("outcomePrices") or [])),
                    "umaResolutionStatus": m.get("umaResolutionStatus"),
                },
            }
            if slug not in cache:
                n_new += 1
            cache[slug] = entry
            n_match += 1

        offset += PAGE_SIZE
        if page % 5 == 0:
            save_cache(path, cache)
            log(f"  gamma closed={closed} page={page} offset={offset} "
                f"match_events={n_match} new={n_new}")
        time.sleep(0.05)

    save_cache(path, cache)
    log(f"phase 3 done (closed={closed}): {n_match} matched / {n_new} new / "
        f"{len(cache)} total cached")
    return cache


def _to_unix(s: str) -> int:
    """Accept '2025-08-10 16:30:00+00' or ISO with Z; return Unix seconds UTC."""
    s = str(s).strip()
    if " " in s and "T" not in s:
        s = s.replace(" ", "T", 1)
    s = s.replace("Z", "+00:00")
    if s.endswith("+00"):
        s = s + ":00"
    dt = datetime.fromisoformat(s)
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return int(dt.astimezone(timezone.utc).timestamp())


def phase4_pm_prices(gamma_events: dict, *, window_min: int = 65) -> dict:
    """For each event, fetch CLOB /prices-history for both clobTokenIds.
    Cache keyed by `{token_id}@{gameStartTime_unix}`."""
    path = DATA / "pm_prices.json"
    cache = load_cache(path)

    jobs: list[tuple[str, int]] = []
    for slug, ev in gamma_events.items():
        m = ev.get("market") or {}
        gst = m.get("gameStartTime")
        tokens = m.get("clobTokenIds") or []
        if not gst or not tokens:
            continue
        try:
            gst_unix = int(_to_unix(gst))
        except Exception:
            continue
        for tid in tokens:
            key = f"{tid}@{gst_unix}"
            if key not in cache:
                jobs.append((str(tid), gst_unix))

    todo = sorted(set(jobs))
    log(f"phase 4 (clob prices): {len(todo)} new (token, tip) pairs / "
        f"{len(cache) + len(todo)} total")

    sess = requests.Session()
    for i, (tid, gst) in enumerate(todo, 1):
        try:
            r = sess.get(
                f"{CLOB}/prices-history",
                params={"market": tid,
                          "startTs": gst - window_min * 60,
                          "endTs":   gst + 60,
                          "fidelity": 1},
                headers=UA, timeout=TIMEOUT,
            )
            cache[f"{tid}@{gst}"] = r.json().get("history", []) if r.ok else []
        except Exception as exc:
            log(f"  clob fail {tid[:16]}@{gst}: {exc}")
            cache[f"{tid}@{gst}"] = []
        if i % 100 == 0:
            save_cache(path, cache)
            log(f"  clob {i}/{len(todo)}")
        time.sleep(0.05)
    save_cache(path, cache)
    nonempty = sum(1 for v in cache.values() if v)
    log(f"phase 4 done: {len(cache)} pairs cached, {nonempty} have price points")
    return cache


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--phase", default="all", choices=("all", "3", "4"))
    ap.add_argument("--skip-closed", action="store_true",
                    help="Skip the closed-events pass; only fetch active")
    ap.add_argument("--window-min", type=int, default=65,
                    help="Pre-tip CLOB price-history window in minutes")
    args = ap.parse_args()

    log(f"=== fetch_polymarket START phase={args.phase} ===")

    if args.phase in ("all", "3"):
        if not args.skip_closed:
            phase3_gamma(closed=True)
        phase3_gamma(closed=False)

    if args.phase in ("all", "4"):
        gm = load_cache(DATA / "gamma_events.json")
        phase4_pm_prices(gm, window_min=args.window_min)

    log("=== fetch_polymarket DONE ===")
    return 0


if __name__ == "__main__":
    sys.exit(main())
