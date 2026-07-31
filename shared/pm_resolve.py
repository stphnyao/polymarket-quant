"""Authoritative Polymarket settlement resolution.

Single source of truth for "did this bet win?", shared by every sport.

Why this exists
---------------
Sports that settled from third-party result databases (Aligulac for SC2,
league feeds for LoL) disagreed with Polymarket's own resolution on 18% and
6% of markets respectively. Polymarket resolution is what actually pays, so
it is what the ledger must record.

Resolution is keyed on the **CLOB token id**, not on the event slug or on
player names. One event slug routinely contains several markets — match
winner, Map 1, Map 2, Games Total O/U, Map Handicap — and several of them
carry the same two outcome names with different results. Matching on names
alone silently reads the wrong market.

Usage
-----
    from pm_resolve import resolve_token, ResolutionUnavailable

    won = resolve_token(token_id, slug="sc2-cure-clem-2026-05-27")
    if won is None:
        ...  # not resolved yet — leave the row pending
"""

from __future__ import annotations

import json
import os
import threading
import time
from typing import Any

import requests

GAMMA_EVENTS = "https://gamma-api.polymarket.com/events"
GAMMA_MARKETS = "https://gamma-api.polymarket.com/markets"

# The Gamma API returns 403 to default Python user-agents (urllib's in
# particular). Always send a real one — without it every lookup fails and the
# caller silently falls back to a less reliable source.
HEADERS = {
    "User-Agent": "Mozilla/5.0 (compatible; paper-trade-settler/1.0)",
    "Accept": "application/json",
}

TIMEOUT = 20
RETRIES = 4
RESOLVED_PRICE = 0.99

CACHE_PATH = os.environ.get(
    "PM_RESOLVE_CACHE", "/opt/shared/data/pm_resolution_cache.json")

_lock = threading.Lock()
_cache: dict[str, Any] | None = None


class ResolutionUnavailable(Exception):
    """Raised only by resolve_token_strict when a market has not resolved."""


# --------------------------------------------------------------------------
# cache
# --------------------------------------------------------------------------

def _load_cache() -> dict:
    global _cache
    if _cache is None:
        try:
            with open(CACHE_PATH) as fh:
                _cache = json.load(fh)
        except Exception:
            _cache = {}
    return _cache


def save_cache() -> None:
    """Persist resolved verdicts. Only settled markets are cached — an
    unresolved market must be re-checked on the next run."""
    with _lock:
        cache = _load_cache()
        try:
            os.makedirs(os.path.dirname(CACHE_PATH), exist_ok=True)
            tmp = CACHE_PATH + ".tmp"
            with open(tmp, "w") as fh:
                json.dump(cache, fh)
            os.replace(tmp, CACHE_PATH)
        except Exception:
            pass


# --------------------------------------------------------------------------
# http
# --------------------------------------------------------------------------

def _get(url: str, params: dict) -> Any | None:
    last = None
    for attempt in range(RETRIES):
        try:
            r = requests.get(url, params=params, headers=HEADERS,
                             timeout=TIMEOUT)
            if r.status_code == 429:
                time.sleep(1.5 * (attempt + 1))
                continue
            if not r.ok:
                last = f"HTTP {r.status_code}"
                time.sleep(0.4 * (attempt + 1))
                continue
            return r.json()
        except Exception as exc:  # network flake, JSON error
            last = f"{type(exc).__name__}: {exc}"
            time.sleep(0.6 * (attempt + 1))
    return None


def _as_list(value) -> list:
    if isinstance(value, list):
        return value
    if isinstance(value, str):
        try:
            parsed = json.loads(value)
            return parsed if isinstance(parsed, list) else []
        except Exception:
            return []
    return []


# --------------------------------------------------------------------------
# core
# --------------------------------------------------------------------------

def _verdict_from_market(market: dict, token_id: str) -> bool | None:
    """True/False if `token_id` won/lost this market, None if unresolved."""
    tokens = [str(t) for t in _as_list(market.get("clobTokenIds"))]
    prices = _as_list(market.get("outcomePrices"))
    if not tokens or len(tokens) != len(prices):
        return None
    if str(token_id) not in tokens:
        return None

    try:
        numeric = [float(p) for p in prices]
    except (TypeError, ValueError):
        return None

    # A resolved binary market pays exactly one side. Anything else (still
    # trading, or a 50-50 void) is not a settlement.
    if max(numeric) < RESOLVED_PRICE:
        return None

    idx = tokens.index(str(token_id))
    return numeric[idx] >= RESOLVED_PRICE


def _markets_for_slug(slug: str) -> list[dict]:
    for closed in ("true", "false"):
        data = _get(GAMMA_EVENTS, {"slug": slug, "closed": closed})
        if isinstance(data, list) and data:
            markets = data[0].get("markets") or []
            if markets:
                return markets
    return []


def match_winner_market(slug: str) -> dict | None:
    """The market that settles the match itself.

    An event carries many markets — per-map winners, totals, handicaps,
    "both teams slay baron". They frequently share the same two outcome
    names as the match-winner market but resolve differently, so picking
    the first market, or any market matching on names, reads the wrong
    result. The match-winner market is the one whose own slug equals the
    event slug; every derivative market carries a suffix.
    """
    for market in _markets_for_slug(slug):
        if str(market.get("slug") or "") == str(slug):
            return market
    return None


def resolve_token(token_id: str, slug: str | None = None,
                  use_cache: bool = True) -> bool | None:
    """Did `token_id` win?

    Returns True (won), False (lost), or None (not resolved / unknown).
    None is never an error to swallow — it means "leave this bet pending".
    """
    if not token_id:
        return None
    key = str(token_id)

    if use_cache:
        cached = _load_cache().get(key)
        if cached is not None:
            return bool(cached)

    verdict = None

    # Preferred path: the event's markets, matched on token id.
    if slug:
        for market in _markets_for_slug(slug):
            verdict = _verdict_from_market(market, key)
            if verdict is not None:
                break

    # Fallback: look the market up by token directly. Useful for ledgers that
    # record a token but no slug.
    if verdict is None:
        data = _get(GAMMA_MARKETS, {"clob_token_ids": key})
        if isinstance(data, list):
            for market in data:
                verdict = _verdict_from_market(market, key)
                if verdict is not None:
                    break

    if verdict is not None and use_cache:
        with _lock:
            _load_cache()[key] = bool(verdict)

    return verdict


def resolve_token_strict(token_id: str, slug: str | None = None) -> bool:
    verdict = resolve_token(token_id, slug)
    if verdict is None:
        raise ResolutionUnavailable(f"token {token_id} (slug={slug})")
    return verdict


def _norm(value) -> str:
    return "".join(c.lower() for c in str(value) if c.isalnum())


def resolve_by_names(slug: str, bet_name: str,
                     opponent_name: str) -> bool | None:
    """Fallback for ledgers that record no token id.

    Reads *only* the match-winner market, so per-map and handicap markets
    carrying the same team names can never be mistaken for the match result.
    """
    if not slug or not bet_name or not opponent_name:
        return None

    market = match_winner_market(slug)
    if market is None:
        return None

    outcomes = _as_list(market.get("outcomes"))
    prices = _as_list(market.get("outcomePrices"))
    if len(outcomes) != 2 or len(prices) != 2:
        return None

    bet_n, opp_n = _norm(bet_name), _norm(opponent_name)
    got = {_norm(o) for o in outcomes}
    if got != {bet_n, opp_n} or bet_n == opp_n:
        return None

    try:
        numeric = [float(p) for p in prices]
    except (TypeError, ValueError):
        return None
    if max(numeric) < RESOLVED_PRICE:
        return None

    idx = 0 if _norm(outcomes[0]) == bet_n else 1
    return numeric[idx] >= RESOLVED_PRICE


def mlb_slug(away_abbr: str, home_abbr: str, game_date: str) -> str:
    """Polymarket MLB event slug: mlb-{away}-{home}-{YYYY-MM-DD}."""
    return f"mlb-{str(away_abbr).lower()}-{str(home_abbr).lower()}-{str(game_date)[:10]}"


def resolve_by_outcome_index(slug: str, index: int) -> bool | None:
    """Did outcome `index` of the match-winner market win?

    For team-sport slugs of the form `{sport}-{away}-{home}-{date}` the market
    outcomes are ordered to match the slug, so index 0 is the away side and
    index 1 the home side. That ordering was validated across 60 MLB events
    with zero conflicts.

    Prefer this over `token_id` for MLB: the ledger's token column is
    inconsistent — it records the opposite side's token on a substantial
    fraction of rows.
    """
    if index not in (0, 1):
        return None
    market = match_winner_market(slug)
    if market is None:
        return None
    prices = _as_list(market.get("outcomePrices"))
    if len(prices) != 2:
        return None
    try:
        numeric = [float(p) for p in prices]
    except (TypeError, ValueError):
        return None
    if max(numeric) < RESOLVED_PRICE:
        return None
    return numeric[index] >= RESOLVED_PRICE


CLOB_PRICES_HISTORY = "https://clob.polymarket.com/prices-history"


def token_for_index(slug: str, index: int) -> str | None:
    """CLOB token id for outcome `index` of the match-winner market."""
    market = match_winner_market(slug)
    if market is None:
        return None
    tokens = [str(t) for t in _as_list(market.get("clobTokenIds"))]
    return tokens[index] if 0 <= index < len(tokens) else None


def token_for_name(slug: str, name: str) -> str | None:
    """CLOB token id for the outcome called `name` in the match-winner market.

    Use this rather than a ledger's own token column — MLB's `token_id` and
    tennis's `bet_token_id` are both unreliable.
    """
    market = match_winner_market(slug)
    if market is None:
        return None
    outcomes = _as_list(market.get("outcomes"))
    tokens = [str(t) for t in _as_list(market.get("clobTokenIds"))]
    if len(outcomes) != len(tokens):
        return None
    target = _norm(name)
    for i, outcome in enumerate(outcomes):
        if _norm(outcome) == target:
            return tokens[i]
    return None


def match_start_ts(slug: str) -> int | None:
    """Scheduled start of the match, from the market's `gameStartTime`.

    This is the correct cutoff for a closing line. Do not substitute an
    end-of-day timestamp: for evening fixtures that lands mid-game, and
    in-game prices drift toward the eventual winner, which would inflate
    measured CLV in exactly the flattering direction.
    """
    market = match_winner_market(slug)
    if market is None:
        return None
    raw = market.get("gameStartTime") or market.get("startDate")
    if not raw:
        return None
    text = str(raw).strip().replace(" ", "T", 1)
    if text.endswith("+00"):
        text = text[:-3] + "+00:00"
    text = text.replace("Z", "+00:00")
    try:
        from datetime import datetime, timezone
        dt = datetime.fromisoformat(text)
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return int(dt.timestamp())
    except ValueError:
        return None


def closing_price(token_id: str, before_ts: int,
                  window_hours: int = 12) -> float | None:
    """Last traded price for `token_id` at or before `before_ts` (unix seconds).

    This is the real closing line. It must come from the market, not from the
    ledger's own last snapshot row — deriving "closing" from the bet row makes
    CLV identically zero, which is what the MLB ledger did on 801 of 949 rows.

    Returns None rather than guessing when the market has no ticks in the
    window; a missing closing line is not a zero CLV.
    """
    if not token_id or not before_ts:
        return None
    data = _get(CLOB_PRICES_HISTORY, {
        "market": str(token_id),
        "startTs": int(before_ts) - window_hours * 3600,
        "endTs": int(before_ts),
        "fidelity": 1,
    })
    if not isinstance(data, dict):
        return None
    points = data.get("history") or []
    prior = [p for p in points
             if isinstance(p, dict) and p.get("t") and p["t"] <= before_ts]
    if not prior:
        return None
    try:
        return float(max(prior, key=lambda p: p["t"])["p"])
    except (TypeError, ValueError, KeyError):
        return None


def pnl_for(stake: float, fill: float, won: bool) -> float:
    """Binary-market PnL. Buying `stake` at `fill` yields stake/fill shares."""
    if fill is None or fill <= 0:
        raise ValueError(f"invalid fill price: {fill}")
    return stake * (1.0 / fill - 1.0) if won else -stake
