#!/usr/bin/env python3
"""Idempotently fetch Polymarket tennis events + per-token price history.

Mirrors mlb/scripts/fetch_polymarket.py but uses **discovery** rather than
deterministic slug construction. Tennis Polymarket slugs are irregular
(player-name abbreviations vary; the schema also changed mid-2025 from
`atp-cincinnati-tien-vs-rublev` → `atp-khachan-prizmic-2026-05-11`),
so we paginate gamma's `tag_slug=tennis` listing and structurally filter
to match-winner events.

Phases:
  3. Gamma events  -> data/historical/gamma_events.json
                     (keyed by event slug; tag_slug=tennis, paginated
                      across closed=true/false; structurally filtered
                      to match-winner events — 2-outcome market where
                      outcomes are player names, not Yes/No or Over/Under)
  4. CLOB prices   -> data/historical/pm_prices.json
                     (60-min pre-match price history per token, keyed
                      by `{token_id}@{gameStartTime_unix}`)

A "match-winner event" is detected via:
  - Tag includes 'tennis' AND ('atp' or 'wta')
  - At least one market has exactly 2 outcomes, both non-{Yes,No,Over,Under}
  - That market has a `gameStartTime`

Run:
    python3 tennis/scripts/fetch_polymarket.py
    python3 tennis/scripts/fetch_polymarket.py --phase 3
    python3 tennis/scripts/fetch_polymarket.py --phase 4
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

UA = {"User-Agent": "polymarket-more-research/0.1 (research)"}
TIMEOUT = 20

PAGE_SIZE = 100   # gamma silently caps at 100 even when limit>100;
                    # paginating in 500-steps skips 80% of pages.
                    # See feedback_pm_pagination_cap.md (2026-05-17).

# Outcome tokens that flag a market as NOT match-winner.
NON_PLAYER_OUTCOMES = {
    "yes", "no", "over", "under", "tie", "draw",
}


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
    """Return True only for the moneyline (match-winner) market.

    Multi-pronged rejection. Original outcome-list check only caught
    exact tokens like "over"/"under"/"yes"/"no" — Total Sets uses
    outcomes "Over 2.5"/"Under 2.5" which slipped through and caused
    5 of 7 live tennis trades on 2026-05-22 to bet the wrong market
    (see feedback_tennis_wrong_market_bug). This rejects on:
      - outcome starts with "over "/"under "
      - outcome is pure numeric / signed-decimal (handicap lines)
      - question contains any over/under or prop marker
    """
    outs = _parse_outcomes(m)
    if len(outs) != 2:
        return False
    for o in outs:
        os = str(o).strip().lower()
        # Exact-match tokens
        if os in NON_PLAYER_OUTCOMES:
            return False
        # Over/Under prefix — "Over 2.5", "Under 21.5 Games"
        if os.startswith("over ") or os.startswith("under "):
            return False
        # Pure numeric (handicap lines like "-1.5", "+1.5")
        if os.lstrip("-+").replace(".", "", 1).isdigit():
            return False
    q = (m.get("question") or "").lower()
    REJECT_MARKERS = (
        # Set-specific props
        "set 1 winner", "set winner", "first set winner",
        "set handicap", "first set total", "set totals",
        # Over/under props — catches "Total Sets O/U 2.5",
        # "Total Games O/U 21.5", "Match O/U", any "X O/U Y"
        "total sets", "total games", "match o/u", "match total",
        "o/u",
        # Other props
        "completed match", "tie-break", "tiebreak",
        "first to break", "anytime",
    )
    for marker in REJECT_MARKERS:
        if marker in q:
            return False
    return True


def _extract_match_winner_market(ev: dict) -> dict | None:
    for m in (ev.get("markets") or []):
        if _is_match_winner_market(m):
            return m
    return None


def _event_is_tennis(ev: dict) -> bool:
    tags = [t.get("slug") for t in (ev.get("tags") or [])]
    return "tennis" in tags


def _classify_tour(ev: dict) -> str | None:
    """Tour from slug prefix (atp/wta listings include slugs like
    `atp-nava-hurkacz-2026-04-30` and `wta-kostyuk-potapov-2026-04-30`).
    Older non-per-match events (outrights, e.g., `french-open-mens-singles`)
    return None and are skipped."""
    slug = (ev.get("slug") or "").lower()
    if slug.startswith("atp-"):
        return "atp"
    if slug.startswith("wta-"):
        return "wta"
    # Listings tagged with explicit atp/wta tag (rare, but exist)
    tags = [t.get("slug") for t in (ev.get("tags") or [])]
    if "atp" in tags:
        return "atp"
    if "wta" in tags:
        return "wta"
    return None


def phase3_gamma(closed: bool, max_pages: int = 200) -> dict:
    """Paginate tag_slug=tennis events, filter to match-winner, cache."""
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
                params={"tag_slug": "tennis", "closed": str(closed).lower(),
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
            if not _event_is_tennis(ev):
                continue
            tour = _classify_tour(ev)
            if tour is None:
                continue  # outright tourney-winner or non-per-match event
            m = _extract_match_winner_market(ev)
            if not m:
                continue
            slug = ev.get("slug")
            if not slug:
                continue
            entry = {
                "tour": tour,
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
                    "clobTokenIds": json.loads(m.get("clobTokenIds") or "[]")
                                     if isinstance(m.get("clobTokenIds"), str)
                                     else (m.get("clobTokenIds") or []),
                    "gameStartTime": m.get("gameStartTime"),
                    "conditionId": m.get("conditionId"),
                    "volumeNum": m.get("volumeNum"),
                    "lastTradePrice": m.get("lastTradePrice"),
                    "bestAsk": m.get("bestAsk"),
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


def _to_unix(s: str) -> int:
    """Accept '2025-08-10 16:30:00+00' or ISO with Z; return Unix seconds UTC."""
    s = str(s).strip()
    # Normalize the gamma '2025-08-10 16:30:00+00' format
    if " " in s and "T" not in s:
        s = s.replace(" ", "T", 1)
    s = s.replace("Z", "+00:00")
    # Handle '+00' without minutes
    if s.endswith("+00"):
        s = s + ":00"
    dt = datetime.fromisoformat(s)
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return int(dt.astimezone(timezone.utc).timestamp())


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--phase", default="all", choices=("all", "3", "4"))
    ap.add_argument("--skip-closed", action="store_true",
                    help="Skip the closed-events pass; only fetch active")
    args = ap.parse_args()

    log(f"=== fetch_polymarket START phase={args.phase} ===")

    if args.phase in ("all", "3"):
        if not args.skip_closed:
            phase3_gamma(closed=True)
        phase3_gamma(closed=False)

    if args.phase in ("all", "4"):
        gm = load_cache(DATA / "gamma_events.json")
        phase4_pm_prices(gm)

    log("=== fetch_polymarket DONE ===")
    return 0


if __name__ == "__main__":
    sys.exit(main())
