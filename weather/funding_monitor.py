"""Cross-venue funding rate monitor.

Logs current funding rate for top perps across 5 venues every hour.
Builds a proprietary dataset of cross-venue funding spreads that's useful for:
  - Detecting funding arb opportunities
  - Identifying regime shifts (all-positive = bullish, all-negative = bearish)
  - Historical context for sizing future funding trades

Venues: Binance, Bybit, OKX, Hyperliquid, Deribit
Coins: BTC, ETH, SOL (expand later if valuable)

Schema (one row per venue×coin×hour):
  ts_utc, venue, coin, rate, interval_hours, annualized_rate,
  mark_price, index_price, next_funding_ts

Output: /opt/polymarket-weather/funding_monitor.csv
"""
import csv
import os
import time
from datetime import datetime, timezone

import requests

OUTPUT = "/opt/polymarket-weather/funding_monitor.csv"
COINS = ["BTC", "ETH", "SOL"]
POLL_INTERVAL_SEC = 3600  # once per hour

SCHEMA = ["ts_utc", "venue", "coin", "rate_per_period", "interval_hours",
          "annualized_rate", "mark_price", "index_price", "next_funding_ts"]


def ensure_header():
    if not os.path.exists(OUTPUT):
        with open(OUTPUT, "w", newline="") as f:
            csv.writer(f).writerow(SCHEMA)


def log_row(venue, coin, rate, interval_hours, mark, index, next_funding):
    if rate is None:
        return
    ann = rate * (365 * 24 / interval_hours)
    with open(OUTPUT, "a", newline="") as f:
        csv.writer(f).writerow([
            datetime.now(tz=timezone.utc).strftime("%Y-%m-%d %H:%M:%S"),
            venue, coin, f"{rate:.8f}", f"{interval_hours:.2f}", f"{ann:.6f}",
            mark if mark is not None else "",
            index if index is not None else "",
            next_funding if next_funding is not None else "",
        ])


def bybit_funding(coin):
    try:
        r = requests.get("https://api.bybit.com/v5/market/tickers",
                         params={"category": "linear", "symbol": f"{coin}USDT"},
                         timeout=10).json()
        if r.get("retCode") != 0:
            return None
        d = r["result"]["list"][0]
        # funding interval: fetch history to infer
        h = requests.get("https://api.bybit.com/v5/market/funding/history",
                         params={"category": "linear", "symbol": f"{coin}USDT", "limit": 2},
                         timeout=10).json()
        interval = 8
        if h.get("retCode") == 0 and len(h["result"]["list"]) >= 2:
            t1 = int(h["result"]["list"][0]["fundingRateTimestamp"])
            t2 = int(h["result"]["list"][1]["fundingRateTimestamp"])
            interval = abs(t1 - t2) / 1000 / 3600
        return {
            "rate": float(d["fundingRate"]),
            "interval_hours": interval,
            "mark": float(d.get("markPrice", 0)),
            "index": float(d.get("indexPrice", 0)),
            "next_funding": int(d["nextFundingTime"]) // 1000,
        }
    except Exception:
        return None


def binance_funding(coin):
    """Binance USDT-M perps. Funding interval varies by symbol, query info."""
    try:
        # Fetch premium index (has mark + index + next funding rate)
        r = requests.get("https://fapi.binance.com/fapi/v1/premiumIndex",
                         params={"symbol": f"{coin}USDT"}, timeout=10).json()
        rate = float(r.get("lastFundingRate", 0))
        mark = float(r.get("markPrice", 0))
        index = float(r.get("indexPrice", 0))
        next_funding = int(r.get("nextFundingTime", 0)) // 1000
        # Infer interval from funding history
        h = requests.get("https://fapi.binance.com/fapi/v1/fundingRate",
                         params={"symbol": f"{coin}USDT", "limit": 2}, timeout=10).json()
        interval = 8
        if len(h) >= 2:
            t1 = int(h[0]["fundingTime"])
            t2 = int(h[1]["fundingTime"])
            interval = abs(t2 - t1) / 1000 / 3600
        return {
            "rate": rate, "interval_hours": interval,
            "mark": mark, "index": index, "next_funding": next_funding,
        }
    except Exception:
        return None


def okx_funding(coin):
    """OKX: /public/funding-rate, symbol format BTC-USDT-SWAP."""
    try:
        inst = f"{coin}-USDT-SWAP"
        r = requests.get("https://www.okx.com/api/v5/public/funding-rate",
                         params={"instId": inst}, timeout=10).json()
        if r.get("code") != "0":
            return None
        d = r["data"][0]
        rate = float(d["fundingRate"])
        interval_ms = int(d["nextFundingTime"]) - int(d["fundingTime"])
        interval_hours = interval_ms / 1000 / 3600
        # mark price
        r2 = requests.get("https://www.okx.com/api/v5/public/mark-price",
                          params={"instType": "SWAP", "instId": inst},
                          timeout=10).json()
        mark = float(r2["data"][0]["markPx"]) if r2.get("code") == "0" else None
        return {
            "rate": rate, "interval_hours": interval_hours,
            "mark": mark, "index": None,
            "next_funding": int(d["nextFundingTime"]) // 1000,
        }
    except Exception:
        return None


def hyperliquid_funding(coin):
    """Hyperliquid: metaAndAssetCtxs returns funding (hourly)."""
    try:
        r = requests.post("https://api.hyperliquid.xyz/info",
                          json={"type": "metaAndAssetCtxs"}, timeout=10).json()
        universe = r[0]["universe"]
        ctxs = r[1]
        for i, u in enumerate(universe):
            if u["name"] == coin:
                c = ctxs[i]
                return {
                    "rate": float(c.get("funding", 0)),
                    "interval_hours": 1,
                    "mark": float(c["markPx"]) if c.get("markPx") else None,
                    "index": float(c["oraclePx"]) if c.get("oraclePx") else None,
                    "next_funding": None,
                }
        return None
    except Exception:
        return None


def deribit_funding(coin):
    """Deribit perpetuals: funding_8h on ticker."""
    try:
        sym = f"{coin}-PERPETUAL"
        r = requests.get("https://www.deribit.com/api/v2/public/ticker",
                         params={"instrument_name": sym}, timeout=10).json()
        if not r.get("result"):
            return None
        d = r["result"]
        # Deribit has "funding_8h" = realized funding over past 8h
        rate = float(d.get("funding_8h", 0))
        mark = float(d.get("mark_price", 0)) if d.get("mark_price") else None
        index = float(d.get("index_price", 0)) if d.get("index_price") else None
        return {
            "rate": rate, "interval_hours": 8,
            "mark": mark, "index": index, "next_funding": None,
        }
    except Exception:
        return None


VENUES = [
    ("bybit", bybit_funding),
    ("binance", binance_funding),
    ("okx", okx_funding),
    ("hyperliquid", hyperliquid_funding),
    ("deribit", deribit_funding),
]


def snapshot():
    now_str = datetime.now(tz=timezone.utc).strftime("%H:%M:%S")
    rows_written = 0
    for venue, fn in VENUES:
        for coin in COINS:
            try:
                data = fn(coin)
            except Exception as e:
                data = None
            if data is None:
                continue
            log_row(venue, coin, data["rate"], data["interval_hours"],
                    data.get("mark"), data.get("index"), data.get("next_funding"))
            rows_written += 1
    print(f"[{now_str}] snapshot: {rows_written} rows written", flush=True)
    return rows_written


def main():
    ensure_header()
    print(f"Funding monitor starting → {OUTPUT}  every {POLL_INTERVAL_SEC}s", flush=True)
    while True:
        try:
            snapshot()
        except Exception as e:
            print(f"ERR: {e}", flush=True)
        time.sleep(POLL_INTERVAL_SEC)


if __name__ == "__main__":
    main()
