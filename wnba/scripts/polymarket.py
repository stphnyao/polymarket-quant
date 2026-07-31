"""Polymarket Data API + Gamma API clients, scoped to the bits we need to
research a single user.

Endpoints touched:

- ``GET /positions?user=<addr>``    — current open positions, mark-to-market
- ``GET /value?user=<addr>``        — total portfolio value snapshot
- ``GET /trades?user=<addr>``       — paginated fills (paginated by ``before``
  cursor — ``offset`` past ~3500 returns 400)
- ``GET https://gamma-api.polymarket.com/markets/<id>`` — market metadata

The Polymarket profile page (``polymarket.com/@<handle>``) embeds the
``proxyWallet`` in the rendered HTML; ``resolve_username`` scrapes that
since there is no documented public endpoint for handle → wallet.
"""

from __future__ import annotations

import re
import time
from typing import Any, Iterator

import requests

GAMMA_BASE = "https://gamma-api.polymarket.com"
DATA_API_BASE = "https://data-api.polymarket.com"
PROFILE_BASE = "https://polymarket.com"

DEFAULT_TIMEOUT = 30
DEFAULT_PAGE_SIZE = 500
USER_AGENT = "polymarket-more-research/0.1 (research)"


def _get(url: str, params: dict[str, Any] | None = None, retries: int = 3) -> Any:
    last_exc: Exception | None = None
    for attempt in range(retries):
        try:
            resp = requests.get(
                url,
                params=params,
                timeout=DEFAULT_TIMEOUT,
                headers={"User-Agent": USER_AGENT},
            )
            resp.raise_for_status()
            return resp.json()
        except requests.RequestException as exc:
            last_exc = exc
            time.sleep(2 ** attempt)
    raise RuntimeError(f"GET {url} failed after {retries} attempts: {last_exc}")


# ---------------------------------------------------------------------------
# Username → wallet
# ---------------------------------------------------------------------------

_PROXY_WALLET_RE = re.compile(r'"proxyWallet":"(0x[a-fA-F0-9]{40})"')


def resolve_username(handle: str) -> str:
    """Scrape the profile page for the user's proxy wallet address.

    ``handle`` is the part after the ``@``. The profile page returns 200 even
    for handles that don't exist, so we additionally require a wallet match.
    """
    handle = handle.lstrip("@")
    resp = requests.get(
        f"{PROFILE_BASE}/@{handle}",
        timeout=DEFAULT_TIMEOUT,
        headers={"User-Agent": USER_AGENT},
    )
    resp.raise_for_status()
    match = _PROXY_WALLET_RE.search(resp.text)
    if not match:
        raise ValueError(f"could not find proxyWallet for handle @{handle}")
    return match.group(1).lower()


# ---------------------------------------------------------------------------
# Data API — positions & value
# ---------------------------------------------------------------------------


def list_positions(user: str, *, limit: int = DEFAULT_PAGE_SIZE) -> list[dict[str, Any]]:
    """All open positions for a wallet, paginated until exhaustion."""
    rows: list[dict[str, Any]] = []
    offset = 0
    while True:
        batch = _get(
            f"{DATA_API_BASE}/positions",
            params={"user": user, "limit": limit, "offset": offset},
        )
        if not isinstance(batch, list) or not batch:
            return rows
        rows.extend(batch)
        if len(batch) < limit:
            return rows
        offset += limit


def get_user_value(user: str) -> float | None:
    """Total mark-to-market portfolio value for a wallet, USD."""
    data = _get(f"{DATA_API_BASE}/value", params={"user": user})
    if isinstance(data, list) and data:
        try:
            return float(data[0].get("value"))
        except (TypeError, ValueError):
            return None
    return None


# ---------------------------------------------------------------------------
# Data API — trades
# ---------------------------------------------------------------------------


def iter_trades(
    *,
    user: str | None = None,
    market: str | None = None,
    page_size: int = DEFAULT_PAGE_SIZE,
    max_trades: int | None = None,
) -> Iterator[dict[str, Any]]:
    """Iterate every trade matching the filters.

    Pagination strategy:

    - For ``user``-scoped queries the ``before`` cursor on /trades is broken
      (it returns the same first page), but plain ``offset`` paginates fine
      up to ~few-thousand records. We use offset.
    - For ``market``-scoped queries on hot markets ``offset`` past ~3500
      starts erroring, so we cursor on ``before=<oldest_ts>`` instead.

    Trades are deduplicated by ``transactionHash`` regardless.
    """
    seen: set[Any] = set()
    yielded = 0

    if user is not None and market is None:
        # Offset pagination
        offset = 0
        while True:
            params: dict[str, Any] = {"limit": page_size, "offset": offset, "user": user}
            batch = _get(f"{DATA_API_BASE}/trades", params=params)
            if not isinstance(batch, list) or not batch:
                return
            for trade in batch:
                key = trade.get("transactionHash") or trade.get("id")
                if key in seen:
                    continue
                seen.add(key)
                yield trade
                yielded += 1
                if max_trades is not None and yielded >= max_trades:
                    return
            if len(batch) < page_size:
                return
            offset += page_size
        return

    # Market-scoped (or user+market) — fall back to before-cursor.
    before: int | None = None
    no_progress_streak = 0
    while True:
        params: dict[str, Any] = {"limit": page_size}
        if user is not None:
            params["user"] = user
        if market is not None:
            params["market"] = market
        if before is not None:
            params["before"] = before

        batch = _get(f"{DATA_API_BASE}/trades", params=params)
        if not isinstance(batch, list) or not batch:
            return

        oldest_ts: int | None = None
        new_count = 0
        for trade in batch:
            key = trade.get("transactionHash") or trade.get("id") or (
                trade.get("timestamp"),
                trade.get("proxyWallet"),
                trade.get("asset"),
                trade.get("side"),
                trade.get("price"),
                trade.get("size"),
            )
            if key in seen:
                continue
            seen.add(key)
            new_count += 1
            yield trade
            yielded += 1

            ts_raw = trade.get("timestamp")
            if ts_raw is not None:
                try:
                    ts_int = int(ts_raw)
                    if oldest_ts is None or ts_int < oldest_ts:
                        oldest_ts = ts_int
                except (TypeError, ValueError):
                    pass

            if max_trades is not None and yielded >= max_trades:
                return

        if len(batch) < page_size:
            return
        if oldest_ts is None:
            return
        if new_count == 0:
            no_progress_streak += 1
            if no_progress_streak >= 2:
                return
        else:
            no_progress_streak = 0
        before = oldest_ts


# ---------------------------------------------------------------------------
# Gamma — market metadata
# ---------------------------------------------------------------------------


def get_market_by_condition_id(condition_id: str) -> dict[str, Any] | None:
    """Look up a single market by its on-chain condition id."""
    results = _get(
        f"{GAMMA_BASE}/markets",
        params={"condition_ids": condition_id, "limit": 1},
    )
    if isinstance(results, list) and results:
        return results[0]
    return None


def get_event_by_slug(slug: str) -> dict[str, Any] | None:
    """Fetch one event (with all its markets) by its url slug."""
    results = _get(f"{GAMMA_BASE}/events", params={"slug": slug})
    if isinstance(results, list) and results:
        return results[0]
    return None


CLOB_BASE = "https://clob.polymarket.com"


def get_price_history(
    token_id: str,
    *,
    start_ts: int | None = None,
    end_ts: int | None = None,
    fidelity: int = 1,
    interval: str | None = None,
) -> list[dict[str, Any]]:
    """Historical price points for one outcome token.

    ``token_id`` is the ``asset`` field from a Data API trade row (a numeric
    string, not a hex condition id). Returns a list of ``{"t": int, "p": float}``
    where ``t`` is unix seconds and ``p`` is the on-chain mid.

    Either supply ``start_ts`` + ``end_ts`` (recommended for snapshot use), or
    pass ``interval="max"`` for the full series.
    """
    params: dict[str, Any] = {"market": token_id, "fidelity": fidelity}
    if interval is not None:
        params["interval"] = interval
    if start_ts is not None:
        params["startTs"] = start_ts
    if end_ts is not None:
        params["endTs"] = end_ts
    data = _get(f"{CLOB_BASE}/prices-history", params=params)
    if isinstance(data, dict):
        return data.get("history", []) or []
    return []
