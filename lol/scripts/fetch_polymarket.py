#!/usr/bin/env python3
"""Idempotently fetch Polymarket LoL events + per-token price history.

Ported from tennis/scripts/fetch_polymarket.py. Single tag_slug
(`league-of-legends`) instead of per-tour discovery. No tour
classification needed (single unified model across leagues).

Phases:
  3. Gamma events  -> data/historical/gamma_events.json
                     (keyed by event slug; tag_slug=league-of-legends,
                      paginated across closed=true/false; structurally
                      filtered to match-winner events — 2-outcome market
                      with team names, not Yes/No / region winner /
                      MVP / roster-change props.)
  4. CLOB prices   -> data/historical/pm_prices.json
                     (60-min pre-series price history per token, keyed
                      by `{token_id}@{gameStartTime_unix}`)

Optional (per-map expansion, added 2026-05-17 for v9+ research):
  3m. Gamma per-map -> data/historical/per_map_events.json
                       Keyed by `{event_slug}@map={N}`; same shape as
                       gamma_events.json but with extra `map_idx` field.
                       Captures "Game N Winner" markets that the
                       series-winner pipeline deliberately filters out.
  4m. CLOB per-map  -> data/historical/per_map_prices.json
                       Same format as pm_prices.json, separate cache.

The series-winner pipeline (gamma_events.json + pm_prices.json) is
unchanged — production model keeps working. Per-map data accumulates
in parallel files so research scripts can opt-in.

Run:
    python3 lol/scripts/fetch_polymarket.py
    python3 lol/scripts/fetch_polymarket.py --phase 3
    python3 lol/scripts/fetch_polymarket.py --phase 4
    python3 lol/scripts/fetch_polymarket.py --per-map           # 3m + 4m
    python3 lol/scripts/fetch_polymarket.py --phase 3m
    python3 lol/scripts/fetch_polymarket.py --phase 4m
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

# Outcome tokens that flag a market as NOT a per-series match-winner.
NON_PLAYER_OUTCOMES = {
    "yes", "no", "over", "under", "tie", "draw", "odd", "even",
}

# Question substrings that disqualify a market from being the series-winner.
# Markets with these are per-game / prop / totals / handicap markets that
# share the same event as the series-winner market.
SUB_MARKET_MARKERS = (
    "map 1 winner", "map 2 winner", "map 3 winner", "map 4 winner", "map 5 winner",
    "game 1 winner", "game 2 winner", "game 3 winner", "game 4 winner", "game 5 winner",
    "first map winner", "map handicap", "match handicap", "game handicap",
    "first blood", "first tower", "first dragon", "first baron",
    "total kills", "total maps", "match o/u", "match total",
    "series total", "series:", "most kills", "most towers", "most inhibitors",
    "to win 3-0", "to win 2-0", "to advance",
    "winning region", "season winner", "to qualify", "to make",
    "odd/even", "odd or even",
)

# Question substrings that POSITIVELY identify a series-winner market.
SERIES_WINNER_MARKERS = (
    "match winner", "series winner", "to win the series", "to win the match",
)

# Slug substrings that flag an event as a non-series-level outright
# (region winner / season winner / MSI/Worlds region / player props).
OUTRIGHT_SLUG_MARKERS = (
    "season-winner", "winning-region", "mvp", "roster-change",
    "make-a-roster-change", "to-get-signed", "will-",  # prop catch-all
    "shave-his-head",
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
    'Over 2.5' / numeric-handicap outcomes."""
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
    EXTRA_REJECT = (
        "total maps", "total games", "map handicap",
        "match o/u", "match total", "o/u",
        "first blood", "first to",
    )
    for marker in list(SUB_MARKET_MARKERS) + list(EXTRA_REJECT):
        if marker in q:
            return False
    return True


def _is_clearly_series_winner(m: dict) -> bool:
    """A stricter version: requires a positive series-winner phrase."""
    if not _is_match_winner_market(m):
        return False
    q = (m.get("question") or "").lower()
    return any(marker in q for marker in SERIES_WINNER_MARKERS)


def _extract_match_winner_market(ev: dict) -> dict | None:
    """Prefer markets that explicitly say 'match winner' / 'series winner'.
    If none, fall back to any market that passes the negative filter
    (handles events whose only market is the implicit series-winner)."""
    markets = ev.get("markets") or []
    # Strict pass first
    for m in markets:
        if _is_clearly_series_winner(m):
            return m
    # Lax pass: 2-outcome non-prop market. But only if there's exactly
    # one such market — otherwise it's ambiguous which of several
    # sub-markets is the series.
    laxes = [m for m in markets if _is_match_winner_market(m)]
    if len(laxes) == 1:
        return laxes[0]
    return None


def _event_is_lol_series(ev: dict) -> bool:
    """LoL-tagged AND a per-series event (not outright/prop)."""
    tags = [t.get("slug") for t in (ev.get("tags") or [])]
    if "league-of-legends" not in tags and "lol" not in tags:
        return False
    slug = (ev.get("slug") or "").lower()
    if not slug.startswith("lol-"):
        # Some LoL outrights tagged correctly but don't follow lol-{team}-{team}-{date} pattern.
        return False
    for marker in OUTRIGHT_SLUG_MARKERS:
        if marker in slug:
            return False
    return True


def phase3_gamma(closed: bool, max_pages: int = 200) -> dict:
    """Paginate tag_slug=league-of-legends, filter to match-winner, cache."""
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
                params={"tag_slug": "league-of-legends",
                          "closed": str(closed).lower(),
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
            if not _event_is_lol_series(ev):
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


import re as _re

# Per-map market question shape: "LoL: <team A> vs <team B> - Game N Winner"
# (also "Map N Winner" variant). Captures N as the map_idx.
_PER_MAP_RE = _re.compile(
    r"\b(?:game|map)\s+([1-5])\s+winner\b", _re.IGNORECASE
)


def _classify_market_map_idx(m: dict) -> int | None:
    """Return 1-5 if this market is a per-map winner, else None.

    Requires the 2-team-name outcome shape we already use for series. The
    is_match_winner_market filter is reused so totals / handicaps / 'first
    blood' props are excluded — only the per-map winner stays."""
    outs = _parse_outcomes(m)
    if len(outs) != 2:
        return None
    if any(str(o).strip().lower() in NON_PLAYER_OUTCOMES for o in outs):
        return None
    q = m.get("question") or ""
    match = _PER_MAP_RE.search(q)
    if not match:
        return None
    try:
        n = int(match.group(1))
    except (TypeError, ValueError):
        return None
    if not 1 <= n <= 5:
        return None
    return n


def _extract_per_map_markets(ev: dict) -> list[tuple[int, dict]]:
    """Return [(map_idx, market_dict), ...] for every per-map market on
    this event. An event typically carries (series winner) + (game 1) +
    (game 2) + maybe (game 3 / 4 / 5) markets; we extract only the
    per-map ones here (series winner stays in phase 3)."""
    out = []
    for m in (ev.get("markets") or []):
        idx = _classify_market_map_idx(m)
        if idx is not None:
            out.append((idx, m))
    return out


def phase3m_per_map(closed: bool, max_pages: int = 200) -> dict:
    """Paginate tag_slug=league-of-legends, extract per-map markets, cache.

    Output key: f"{event_slug}@map={N}" so one event can contribute up to
    5 entries (game 1..5 winners). Each entry mirrors the gamma_events
    schema with an extra `map_idx` field. Cache file is separate from
    gamma_events.json so the series-winner pipeline stays untouched."""
    path = DATA / "per_map_events.json"
    cache = load_cache(path)

    sess = requests.Session()
    n_new = 0
    n_match = 0
    offset = 0
    for page in range(max_pages):
        try:
            r = sess.get(
                f"{GAMMA}/events",
                params={"tag_slug": "league-of-legends",
                          "closed": str(closed).lower(),
                          "limit": PAGE_SIZE, "offset": offset,
                          "order": "startDate", "ascending": "false"},
                headers=UA, timeout=TIMEOUT,
            )
            r.raise_for_status()
            batch = r.json()
        except Exception as exc:
            log(f"  per-map gamma fetch failed page={page} offset={offset}: {exc}")
            time.sleep(2)
            continue

        if not isinstance(batch, list) or not batch:
            log(f"  per-map gamma pagination done at offset={offset}")
            break

        for ev in batch:
            if not _event_is_lol_series(ev):
                continue
            slug = ev.get("slug")
            if not slug:
                continue
            per_map = _extract_per_map_markets(ev)
            for map_idx, m in per_map:
                key = f"{slug}@map={map_idx}"
                entry = {
                    "slug": slug,
                    "map_idx": map_idx,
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
                if key not in cache:
                    n_new += 1
                cache[key] = entry
                n_match += 1

        offset += PAGE_SIZE
        if page % 5 == 0:
            save_cache(path, cache)
            log(f"  per-map closed={closed} page={page} offset={offset} "
                f"matched={n_match} new={n_new}")
        time.sleep(0.05)

    save_cache(path, cache)
    log(f"phase 3m done (closed={closed}): {n_match} matched / {n_new} new / "
        f"{len(cache)} total per-map cached")
    return cache


def phase4m_per_map_prices(per_map_events: dict, *,
                              window_min: int = 65) -> dict:
    """For each per-map market, fetch CLOB /prices-history for both tokens.

    Cache file: data/historical/per_map_prices.json. Key format mirrors
    pm_prices.json: f"{token_id}@{gameStartTime_unix}". Same window/fidelity
    as phase4 — but only for tokens that the per-map cache references, so
    we don't accidentally fetch series-winner tokens twice."""
    path = DATA / "per_map_prices.json"
    cache = load_cache(path)

    jobs: list[tuple[str, int]] = []
    for key, ev in per_map_events.items():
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
            cache_key = f"{tid}@{gst_unix}"
            if cache_key not in cache:
                jobs.append((str(tid), gst_unix))

    todo = sorted(set(jobs))
    log(f"phase 4m (per-map clob prices): {len(todo)} new (token, tip) "
        f"pairs / {len(cache) + len(todo)} total")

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
            log(f"  per-map clob fail {tid[:16]}@{gst}: {exc}")
            cache[f"{tid}@{gst}"] = []
        if i % 100 == 0:
            save_cache(path, cache)
            log(f"  per-map clob {i}/{len(todo)}")

    save_cache(path, cache)
    log(f"phase 4m done: {len(cache)} total per-map price entries")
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


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--phase", default="all",
                    choices=("all", "3", "4", "3m", "4m"),
                    help="3+4 = series winner. 3m+4m = per-map markets.")
    ap.add_argument("--skip-closed", action="store_true",
                    help="Skip the closed-events pass; only fetch active")
    ap.add_argument("--per-map", action="store_true",
                    help="Run 3m + 4m (per-map ingestion only)")
    args = ap.parse_args()

    log(f"=== fetch_polymarket START phase={args.phase} "
        f"per_map={args.per_map} ===")

    # Series-winner pipeline (existing)
    if args.phase in ("all", "3") and not args.per_map:
        if not args.skip_closed:
            phase3_gamma(closed=True)
        phase3_gamma(closed=False)

    if args.phase in ("all", "4") and not args.per_map:
        gm = load_cache(DATA / "gamma_events.json")
        phase4_pm_prices(gm)

    # Per-map pipeline (new, 2026-05-17; opt-in)
    if args.per_map or args.phase == "3m":
        if not args.skip_closed:
            phase3m_per_map(closed=True)
        phase3m_per_map(closed=False)

    if args.per_map or args.phase == "4m":
        pm = load_cache(DATA / "per_map_events.json")
        phase4m_per_map_prices(pm)

    log("=== fetch_polymarket DONE ===")
    return 0


if __name__ == "__main__":
    sys.exit(main())
