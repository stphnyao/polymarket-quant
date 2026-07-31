#!/usr/bin/env python3
"""Polymarket crypto-ladder orderbook collector.

Discovers active `{asset}-above-{strike}-on-{date}` and similar ladder markets
via the Gamma API, then snapshots the YES-side CLOB orderbook every poll.

Paired with deribit_collector.py — their joined output feeds basis_engine.py.
Zero capital at risk — read-only REST.
"""
import csv
import json
import os
import re
import signal
import time
from datetime import datetime, timezone
from urllib.request import Request, urlopen
from urllib.error import URLError, HTTPError

# ── Config ──
GAMMA_MARKETS = "https://gamma-api.polymarket.com/markets"
CLOB_BOOK = "https://clob.polymarket.com/book"
OUTPUT_DIR = "/opt/polymarket-weather/ladder_arb"
OUTPUT_FILE = os.path.join(OUTPUT_DIR, "pm_ladder_book.csv")
UNIVERSE_FILE = os.path.join(OUTPUT_DIR, "pm_ladder_universe.json")

POLL_SEC = 60                    # orderbook snapshot cadence
DISCOVERY_SEC = 30 * 60          # universe refresh cadence
REQUEST_TIMEOUT = 10
BOOK_DEPTH_PCT = 0.01            # measure depth within 1 cent of top of book
GAMMA_PAGE_SIZE = 500
MAX_DTE_DAYS = 14
ASSETS = ("bitcoin", "ethereum", "solana", "xrp", "dogecoin")

# Slug patterns we care about (strike-based "ladder" markets, not momentum U/D)
LADDER_PATTERNS = [
    re.compile(r"^(?P<asset>bitcoin|ethereum|solana|xrp|dogecoin|btc|eth|sol|doge)-above-(?P<strike>\d+(?:\.\d+)?)(?P<unit>k|m)?-on-(?P<date>[a-z0-9\-]+)$"),
    re.compile(r"^(?P<asset>bitcoin|ethereum|solana|xrp|dogecoin|btc|eth|sol|doge)-below-(?P<strike>\d+(?:\.\d+)?)(?P<unit>k|m)?-on-(?P<date>[a-z0-9\-]+)$"),
    re.compile(r"^will-(?P<asset>bitcoin|ethereum|solana|xrp|dogecoin)-reach-(?P<strike>\d+(?:\.\d+)?)(?P<unit>k|m)?-on-(?P<date>[a-z0-9\-]+)$"),
    re.compile(r"^will-(?P<asset>bitcoin|ethereum|solana|xrp|dogecoin)-dip-to-(?P<strike>\d+(?:\.\d+)?)(?P<unit>k|m)?-(?:in|by|on)-(?P<date>[a-z0-9\-]+)$"),
]

CSV_COLUMNS = [
    "ts_ms", "slug", "asset", "strike_usd", "side_is_above", "expiry_utc",
    "yes_token_id", "best_bid", "best_ask", "mid", "spread",
    "bid_depth_usd_1c", "ask_depth_usd_1c",
    "bid_levels", "ask_levels", "last_trade", "volume_num", "liquidity_num",
]

_shutdown = False


def now_iso():
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def http_json(url, timeout=REQUEST_TIMEOUT):
    req = Request(url, headers={"User-Agent": "ladder-arb-research/0.1"})
    with urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read())


def parse_strike(raw, unit):
    val = float(raw)
    if unit == "k":
        val *= 1_000
    elif unit == "m":
        val *= 1_000_000
    return val


def parse_ladder(slug):
    """Extract (asset, strike_usd, side_is_above) from a slug we recognize. Returns None otherwise."""
    if not slug:
        return None
    for pat in LADDER_PATTERNS:
        m = pat.match(slug)
        if not m:
            continue
        asset_raw = m.group("asset")
        asset = {"btc": "BTC", "bitcoin": "BTC",
                 "eth": "ETH", "ethereum": "ETH",
                 "sol": "SOL", "solana": "SOL",
                 "xrp": "XRP",
                 "doge": "DOGE", "dogecoin": "DOGE"}.get(asset_raw)
        if asset is None:
            continue
        strike = parse_strike(m.group("strike"), (m.group("unit") or "").lower())
        side_is_above = "below" not in pat.pattern and "dip" not in pat.pattern
        return asset, strike, side_is_above
    return None


def parse_expiry(market):
    """Return expiry epoch_ms from Gamma market record (prefer endDate, fallback end_date)."""
    raw = market.get("endDate") or market.get("end_date_iso") or market.get("endDateIso")
    if not raw:
        return None
    try:
        return int(datetime.fromisoformat(raw.replace("Z", "+00:00")).timestamp() * 1000)
    except ValueError:
        return None


def discover_universe():
    """Paginate Gamma until we've seen all active ladder markets. Returns list of dicts."""
    results = []
    offset = 0
    while True:
        url = (f"{GAMMA_MARKETS}?active=true&closed=false&limit={GAMMA_PAGE_SIZE}&offset={offset}"
               f"&order=volume24hr&ascending=false")
        try:
            page = http_json(url)
        except (URLError, HTTPError, TimeoutError, ValueError) as exc:
            print(f"[{now_iso()}] discovery page at offset={offset} failed: {exc}", flush=True)
            break
        if not isinstance(page, list) or not page:
            break
        for m in page:
            slug = m.get("slug", "")
            parsed = parse_ladder(slug)
            if parsed is None:
                continue
            asset, strike, side_is_above = parsed
            expiry = parse_expiry(m)
            if expiry is None:
                continue
            dte_days = (expiry - time.time() * 1000) / 86400000
            if dte_days < 0 or dte_days > MAX_DTE_DAYS:
                continue
            token_ids_raw = m.get("clobTokenIds")
            if isinstance(token_ids_raw, str):
                try:
                    token_ids = json.loads(token_ids_raw)
                except json.JSONDecodeError:
                    continue
            else:
                token_ids = token_ids_raw or []
            if not token_ids:
                continue
            # outcomes[0] is "Yes" for these markets — YES token is first.
            yes_token = str(token_ids[0])
            results.append({
                "slug": slug,
                "question": m.get("question"),
                "asset": asset,
                "strike_usd": strike,
                "side_is_above": side_is_above,
                "expiry_utc": expiry,
                "yes_token_id": yes_token,
                "volume_num": m.get("volumeNum"),
                "liquidity_num": m.get("liquidityNum"),
            })
        if len(page) < GAMMA_PAGE_SIZE:
            break
        offset += GAMMA_PAGE_SIZE
        if offset > 5000:  # safety cap
            break
    return results


def fetch_book(token_id):
    url = f"{CLOB_BOOK}?token_id={token_id}"
    return http_json(url)


def summarize_book(book):
    """Extract top-of-book + depth within 1 cent. Keeps one-sided books (flagged)
    so the research set can still see illiquid/certain strikes. Returns None only
    if both sides are empty or the book is crossed."""
    bids = book.get("bids") or []
    asks = book.get("asks") or []
    try:
        bid_prices = [(float(b["price"]), float(b["size"])) for b in bids]
        ask_prices = [(float(a["price"]), float(a["size"])) for a in asks]
    except (KeyError, ValueError, TypeError):
        return None
    if not bid_prices and not ask_prices:
        return None
    best_bid = max((p for p, _ in bid_prices), default=None)
    best_ask = min((p for p, _ in ask_prices), default=None)
    if best_bid is not None and best_ask is not None and best_ask <= best_bid:
        return None  # crossed/locked book — data glitch
    # Mid defined only when both sides exist; otherwise leave blank.
    mid = (best_bid + best_ask) / 2 if (best_bid is not None and best_ask is not None) else None
    spread = (best_ask - best_bid) if (best_bid is not None and best_ask is not None) else None
    bid_depth_usd = sum(p * s for p, s in bid_prices if best_bid is not None and best_bid - p <= BOOK_DEPTH_PCT + 1e-9)
    ask_depth_usd = sum(p * s for p, s in ask_prices if best_ask is not None and p - best_ask <= BOOK_DEPTH_PCT + 1e-9)
    return {
        "best_bid": best_bid, "best_ask": best_ask, "mid": mid, "spread": spread,
        "bid_depth_usd_1c": round(bid_depth_usd, 2),
        "ask_depth_usd_1c": round(ask_depth_usd, 2),
        "bid_levels": len(bid_prices), "ask_levels": len(ask_prices),
    }


def ensure_output_file():
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    if not os.path.exists(OUTPUT_FILE) or os.path.getsize(OUTPUT_FILE) == 0:
        with open(OUTPUT_FILE, "w", newline="") as f:
            csv.DictWriter(f, fieldnames=CSV_COLUMNS).writeheader()


def snapshot_universe(universe):
    """Write one snapshot row per market in universe. Returns count written."""
    ts_ms = int(time.time() * 1000)
    rows = []
    for m in universe:
        try:
            book = fetch_book(m["yes_token_id"])
        except (URLError, HTTPError, TimeoutError, ValueError, json.JSONDecodeError) as exc:
            print(f"[{now_iso()}] book fetch for {m['slug']} failed: {exc}", flush=True)
            continue
        summary = summarize_book(book)
        if summary is None:
            continue
        rows.append({
            "ts_ms": ts_ms,
            "slug": m["slug"],
            "asset": m["asset"],
            "strike_usd": m["strike_usd"],
            "side_is_above": int(m["side_is_above"]),
            "expiry_utc": m["expiry_utc"],
            "yes_token_id": m["yes_token_id"],
            **summary,
            "last_trade": book.get("last_trade_price"),
            "volume_num": m.get("volume_num"),
            "liquidity_num": m.get("liquidity_num"),
        })
    if rows:
        with open(OUTPUT_FILE, "a", newline="") as f:
            w = csv.DictWriter(f, fieldnames=CSV_COLUMNS)
            for r in rows:
                w.writerow(r)
    return len(rows)


def save_universe(universe):
    tmp = UNIVERSE_FILE + ".tmp"
    with open(tmp, "w") as f:
        json.dump({"refreshed_ts_ms": int(time.time() * 1000), "markets": universe}, f, indent=2)
    os.replace(tmp, UNIVERSE_FILE)


def handle_signal(signum, frame):
    global _shutdown
    _shutdown = True
    print(f"[{now_iso()}] received signal {signum}, shutting down", flush=True)


def main():
    signal.signal(signal.SIGTERM, handle_signal)
    signal.signal(signal.SIGINT, handle_signal)
    ensure_output_file()
    print(f"[{now_iso()}] pm_ladder_collector starting. poll={POLL_SEC}s discovery={DISCOVERY_SEC}s dte<={MAX_DTE_DAYS}d", flush=True)
    last_discovery = 0.0
    universe = []
    while not _shutdown:
        loop_started = time.time()
        if loop_started - last_discovery >= DISCOVERY_SEC or not universe:
            new_universe = discover_universe()
            if new_universe:
                universe = new_universe
                save_universe(universe)
                print(f"[{now_iso()}] universe refreshed: {len(universe)} active ladder markets", flush=True)
                for m in universe[:10]:
                    print(f"  - {m['slug']} ({m['asset']} >={m['strike_usd']:.0f}? above={m['side_is_above']})", flush=True)
            else:
                print(f"[{now_iso()}] discovery returned 0 markets; keeping prior universe ({len(universe)})", flush=True)
            last_discovery = loop_started
        try:
            n = snapshot_universe(universe)
            print(f"[{now_iso()}] snapshot: {n}/{len(universe)} markets booked", flush=True)
        except Exception as exc:  # noqa: BLE001
            print(f"[{now_iso()}] snapshot loop error: {exc}", flush=True)
        elapsed = time.time() - loop_started
        end_at = time.time() + max(0.0, POLL_SEC - elapsed)
        while not _shutdown and time.time() < end_at:
            time.sleep(min(1.0, end_at - time.time()))
    print(f"[{now_iso()}] stopped", flush=True)


if __name__ == "__main__":
    main()
