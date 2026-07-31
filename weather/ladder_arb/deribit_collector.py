#!/usr/bin/env python3
"""Deribit option-chain snapshot collector for BTC and ETH.

Polls the public `get_book_summary_by_currency` endpoint every 30s, keeps
only options expiring within 14 days, and appends each snapshot to CSV.

Runs under nohup / systemd on the VPS alongside the existing collectors.
Zero capital at risk — read-only public REST.
"""
import csv
import json
import os
import signal
import sys
import time
from datetime import datetime, timezone
from urllib.request import Request, urlopen
from urllib.error import URLError, HTTPError

# ── Config ──
BASE = "https://www.deribit.com/api/v2/public/get_book_summary_by_currency"
ASSETS = ("BTC", "ETH")
OUTPUT_DIR = "/opt/polymarket-weather/ladder_arb"
OUTPUT_FILE = os.path.join(OUTPUT_DIR, "deribit_chain.csv")
POLL_SEC = 30
MAX_DTE_DAYS = 14                 # only keep near-term expiries
REQUEST_TIMEOUT = 10              # seconds per HTTP call
BACKOFF_BASE = 2                  # exponential backoff on errors, seconds

CSV_COLUMNS = [
    "ts_ms", "asset", "instrument", "expiry_utc", "dte_days",
    "strike", "opt_type", "bid", "ask", "mid", "mark",
    "mark_iv", "underlying_price", "open_interest", "volume_24h",
]

_MONTHS = {"JAN": 1, "FEB": 2, "MAR": 3, "APR": 4, "MAY": 5, "JUN": 6,
           "JUL": 7, "AUG": 8, "SEP": 9, "OCT": 10, "NOV": 11, "DEC": 12}


def parse_instrument(name):
    """Parse 'BTC-29MAY26-61000-P' → (asset, expiry_utc_ms, strike, opt_type).

    Returns None if the name doesn't look like an option.
    """
    parts = name.split("-")
    if len(parts) != 4:
        return None
    asset, exp_str, strike_str, opt_type = parts
    if opt_type not in ("C", "P"):
        return None
    # Expiry like "29MAY26" → day=29, month=MAY, year=2026. Deribit uses 2-digit year.
    if len(exp_str) < 6 or len(exp_str) > 7:
        return None
    try:
        # Split numeric year off the back (2 digits)
        year = 2000 + int(exp_str[-2:])
        mon_str = exp_str[-5:-2]
        day = int(exp_str[:-5])
        month = _MONTHS[mon_str]
        expiry_dt = datetime(year, month, day, 8, 0, tzinfo=timezone.utc)  # Deribit expires 08:00 UTC
        return asset, int(expiry_dt.timestamp() * 1000), float(strike_str), opt_type
    except (ValueError, KeyError):
        return None


def fetch_chain(asset):
    """Fetch option chain summary for one asset. Returns list of records or raises."""
    url = f"{BASE}?currency={asset}&kind=option"
    req = Request(url, headers={"User-Agent": "ladder-arb-research/0.1"})
    with urlopen(req, timeout=REQUEST_TIMEOUT) as resp:
        body = resp.read()
    data = json.loads(body)
    result = data.get("result", [])
    if not isinstance(result, list):
        raise ValueError(f"unexpected shape: {type(result).__name__}")
    return result


def build_row(ts_ms, rec, now_ms):
    parsed = parse_instrument(rec.get("instrument_name", ""))
    if parsed is None:
        return None
    asset, expiry_ms, strike, opt_type = parsed
    dte_days = (expiry_ms - now_ms) / 1000.0 / 86400.0
    if dte_days < 0 or dte_days > MAX_DTE_DAYS:
        return None
    return {
        "ts_ms": ts_ms,
        "asset": asset,
        "instrument": rec.get("instrument_name"),
        "expiry_utc": expiry_ms,
        "dte_days": round(dte_days, 4),
        "strike": strike,
        "opt_type": opt_type,
        "bid": rec.get("bid_price"),
        "ask": rec.get("ask_price"),
        "mid": rec.get("mid_price"),
        "mark": rec.get("mark_price"),
        "mark_iv": rec.get("mark_iv"),
        "underlying_price": rec.get("underlying_price"),
        "open_interest": rec.get("open_interest"),
        "volume_24h": rec.get("volume"),
    }


def ensure_output_file():
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    if not os.path.exists(OUTPUT_FILE) or os.path.getsize(OUTPUT_FILE) == 0:
        with open(OUTPUT_FILE, "w", newline="") as f:
            csv.DictWriter(f, fieldnames=CSV_COLUMNS).writeheader()


def snapshot_once():
    """Fetch both assets, append all near-term rows. Returns count written."""
    now_ms = int(time.time() * 1000)
    rows = []
    for asset in ASSETS:
        try:
            chain = fetch_chain(asset)
        except (URLError, HTTPError, TimeoutError, ValueError, json.JSONDecodeError) as exc:
            print(f"[{now_iso()}] fetch {asset} failed: {exc}", flush=True)
            continue
        for rec in chain:
            row = build_row(now_ms, rec, now_ms)
            if row is not None:
                rows.append(row)
    if not rows:
        return 0
    with open(OUTPUT_FILE, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=CSV_COLUMNS)
        for r in rows:
            w.writerow(r)
    return len(rows)


def now_iso():
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


_shutdown = False
def _handle_signal(signum, frame):
    global _shutdown
    _shutdown = True
    print(f"[{now_iso()}] received signal {signum}, shutting down cleanly", flush=True)


def main():
    signal.signal(signal.SIGTERM, _handle_signal)
    signal.signal(signal.SIGINT, _handle_signal)
    ensure_output_file()
    print(f"[{now_iso()}] deribit_collector starting, output={OUTPUT_FILE} poll={POLL_SEC}s dte<={MAX_DTE_DAYS}d", flush=True)
    backoff = 0
    while not _shutdown:
        started = time.time()
        try:
            n = snapshot_once()
            print(f"[{now_iso()}] wrote {n} rows", flush=True)
            backoff = 0
        except Exception as exc:  # noqa: BLE001 - top-level safety net
            backoff = min(BACKOFF_BASE ** max(1, backoff), 300) if backoff else BACKOFF_BASE
            print(f"[{now_iso()}] snapshot error: {exc} (backoff {backoff}s)", flush=True)
            time.sleep(backoff)
            continue
        # Sleep the remainder of the poll interval, but wake up promptly on shutdown.
        elapsed = time.time() - started
        remaining = max(0.0, POLL_SEC - elapsed)
        end_at = time.time() + remaining
        while not _shutdown and time.time() < end_at:
            time.sleep(min(1.0, end_at - time.time()))
    print(f"[{now_iso()}] stopped", flush=True)


if __name__ == "__main__":
    main()
