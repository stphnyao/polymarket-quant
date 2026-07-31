"""Lookup Polymarket event slug + image URL for primary-channel BET embeds.

gamma_events.json is keyed by event slug (e.g. `mlb-sf-lad-2026-05-12`).
Each entry has top-level `slug` + `image` + `icon` fields. We derive
the expected slug from {sport, away_abbr, home_abbr, game_date} and
fall back to scanning the cache by team-abbr + date when the canonical
slug isn't present (some events have date variants like -doubleheader).

Cache staleness: predict_today runs at pretip (~22:00 UTC) and bets the
NEXT day's games, but gamma_events.json is rebuilt by the daily refresh
(~16:00 UTC) — so next-day game markets are routinely absent from the
cache at embed time. When the cache misses we therefore fall back to a
live gamma-api lookup of the derived slug. Both paths fail silently
(return {}) — the embed gracefully degrades to no URL/image.
"""
from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path

try:
    import requests  # type: ignore
except Exception:  # pragma: no cover - requests is always present in prod
    requests = None  # type: ignore

GAMMA_API = "https://gamma-api.polymarket.com"
_UA = {"User-Agent": "paper-trade-embed/1.0"}
_LIVE_TIMEOUT = 5


def _expected_slug(sport: str, away_abbr: str, home_abbr: str,
                      game_date: str) -> str:
    """Canonical Polymarket event slug format."""
    return (f"{sport.lower()}-{away_abbr.lower()}-"
              f"{home_abbr.lower()}-{game_date}")


@lru_cache(maxsize=4)
def _load_cache(path_str: str) -> dict:
    p = Path(path_str)
    if not p.exists():
        return {}
    try:
        return json.loads(p.read_text())
    except Exception:
        return {}


@lru_cache(maxsize=256)
def _live_lookup(slug: str) -> tuple[str, str | None] | None:
    """Hit the gamma-api directly for an exact event slug. Cached per slug
    so a slate's repeated calls don't re-hit the API. Returns (slug,
    image_url) or None on any miss/error."""
    if requests is None:
        return None
    try:
        r = requests.get(f"{GAMMA_API}/events", params={"slug": slug},
                            headers=_UA, timeout=_LIVE_TIMEOUT)
        if not r.ok:
            return None
        j = r.json()
        if isinstance(j, list) and j:
            ev = j[0]
            return (ev.get("slug") or slug,
                      ev.get("image") or ev.get("icon") or None)
    except Exception:
        pass
    return None


def lookup_event(*, sport: str, away_abbr: str, home_abbr: str,
                  game_date: str, gamma_path: str) -> dict:
    """Return {slug, image_url} or {} if not found.

    Resolution order:
      1. exact slug in gamma_events.json cache
      2. abbr+date scan of the cache (doubleheaders / slug drift)
      3. live gamma-api lookup of the derived slug (cache-staleness fix)

    `game_date` is ISO YYYY-MM-DD (Polymarket's slug convention).
    `gamma_path` is the absolute path to that sport's gamma_events.json.
    """
    slug = _expected_slug(sport, away_abbr, home_abbr, game_date)
    cache = _load_cache(gamma_path)

    ev = cache.get(slug) if cache else None
    # Fallback: scan for any slug matching both abbrs on the same date
    # (handles doubleheaders, makeups, slug formatting drift)
    if ev is None and cache:
        away_lc, home_lc = away_abbr.lower(), home_abbr.lower()
        for k, v in cache.items():
            if (v is not None
                    and game_date in k
                    and away_lc in k
                    and home_lc in k):
                ev = v
                slug = k
                break

    if ev is not None:
        return {
            "slug": ev.get("slug") or slug,
            "image_url": ev.get("image") or ev.get("icon") or None,
        }

    # Cache miss → live gamma-api lookup of the canonical slug. This is the
    # common path at pretip time (next-day markets not yet in the cache).
    live = _live_lookup(slug)
    if live is not None:
        return {"slug": live[0], "image_url": live[1]}

    return {}


def clear_cache() -> None:
    """Drop the LRUs so a fresh gamma_events.json / API state gets picked up."""
    _load_cache.cache_clear()
    _live_lookup.cache_clear()
