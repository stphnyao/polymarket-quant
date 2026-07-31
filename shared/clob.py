"""Polymarket CLOB orderbook helpers — shared across all sports.

Replaces ~6 duplicate `fetch_orderbook()` / `best_ask()` implementations
in each sport's predict_today.py. Every sport calls these at decision
time to (a) read the actual ask price for their bet side and
(b) measure how much depth is available before slippage.

The CLOB endpoint is `clob.polymarket.com/book?token_id=<...>` and
returns `{bids: [{price, size}], asks: [{price, size}]}` (lists may be
unsorted). All prices are 0–1 (dollars per share that pays $1 on YES).
"""
from __future__ import annotations

import requests

CLOB_BASE = "https://clob.polymarket.com"
DEFAULT_UA = {"User-Agent": "polymarket-more-research/0.1 (predict)"}
DEFAULT_TIMEOUT = 15


def fetch_orderbook(token_id: str,
                      base_url: str = CLOB_BASE,
                      timeout: int = DEFAULT_TIMEOUT,
                      ua: dict | None = None) -> dict | None:
    """Return `{bids, asks}` for one CLOB token, or None on any failure.

    Failures are deliberately silent — caller can check for None and
    treat as "skip this event"."""
    try:
        r = requests.get(f"{base_url}/book", params={"token_id": token_id},
                            headers=ua or DEFAULT_UA, timeout=timeout)
        if not r.ok:
            return None
        b = r.json()
        return {"bids": b.get("bids", []), "asks": b.get("asks", [])}
    except Exception:
        return None


def best_ask(book: dict, depth_budget_cents: int = 3
                ) -> tuple[float, float] | None:
    """Return (best_ask_price, depth_in_usd_within_budget) for the given
    orderbook, or None if no asks at all.

    `depth_budget_cents`: how far above the best ask we're willing to
    pay. We sum the USD-equivalent of all ask levels within this band,
    which is the realistic depth before our order eats into worse fills.

    Example: best ask = 0.78, depth_budget_cents=3 → counts all asks
    with price ≤ 0.81. Each level's USD = price × shares.
    """
    asks = book.get("asks", [])
    if not asks:
        return None
    asks_sorted = sorted(asks, key=lambda a: float(a.get("price", 1.0)))
    best = float(asks_sorted[0].get("price", 1.0))
    cutoff = best + depth_budget_cents / 100
    depth_usd = 0.0
    for a in asks_sorted:
        ap = float(a.get("price", 1.0))
        if ap > cutoff:
            break
        depth_usd += float(a.get("size", 0.0)) * ap
    return best, depth_usd
