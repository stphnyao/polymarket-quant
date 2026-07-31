"""Polymarket 5m book logger for SOL and XRP (alt-coin version).

Parallel to pm_book_logger.py which handles BTC. Polls CLOB /book for both tokens
of the current 5m market every 3s during the candle window. Writes bid/ask/mid
per token to separate CSVs for each asset.

Runs standalone, passive (no trades). Survives reboots via cron.
"""
import csv
import json
import os
import time
import requests
from datetime import datetime, timezone

GAMMA_BASE = "https://gamma-api.polymarket.com"
CLOB_BASE = "https://clob.polymarket.com"
POLL_INTERVAL = 3.0       # slightly slower than BTC logger to not spam API
CANDLE_SEC = 300
LOG_START_SECS = 0
LOG_END_SECS = 295

ASSETS = [
    ("sol", "sol-updown-5m", "/opt/polymarket-weather/sol_pm_book_log.csv"),
    ("xrp", "xrp-updown-5m", "/opt/polymarket-weather/xrp_pm_book_log.csv"),
]

SCHEMA = ["ts", "candle_ts", "secs",
          "up_bid", "up_ask", "up_mid", "up_bid_sz", "up_ask_sz",
          "down_bid", "down_ask", "down_mid", "down_bid_sz", "down_ask_sz",
          "slug"]


def log(msg):
    print(f"[{datetime.utcnow().strftime('%H:%M:%S')}] {msg}", flush=True)


def ensure_headers():
    for _, _, path in ASSETS:
        if not os.path.exists(path):
            with open(path, "w", newline="") as f:
                csv.writer(f).writerow(SCHEMA)


def get_active_market(slug_prefix):
    from dateutil import parser as dateparser
    now = int(time.time())
    cs = (now // CANDLE_SEC) * CANDLE_SEC
    for offset in [0, CANDLE_SEC]:
        ts = cs + offset
        slug = f"{slug_prefix}-{ts}"
        try:
            r = requests.get(f"{GAMMA_BASE}/events", params={"slug": slug}, timeout=3).json()
            if not r:
                continue
            event = r[0]
            title = event.get("title", "")
            m = event.get("markets", [{}])[0]
            tokens_raw = m.get("clobTokenIds", "[]")
            tokens = json.loads(tokens_raw) if isinstance(tokens_raw, str) else tokens_raw
            end_str = m.get("endDate", "")
            end_ts = int(dateparser.parse(end_str).timestamp()) if end_str else ts + CANDLE_SEC
            if len(tokens) < 2 or end_ts < now:
                continue
            return {
                "slug": title,
                "token_up": tokens[0],
                "token_down": tokens[1],
                "start_ts": ts,
                "end_ts": end_ts,
            }
        except Exception:
            continue
    return None


def fetch_book(token_id):
    try:
        r = requests.get(f"{CLOB_BASE}/book", params={"token_id": token_id}, timeout=3).json()
        bids = r.get("bids") or []
        asks = r.get("asks") or []
        best_bid = None; best_ask = None; bid_sz = None; ask_sz = None
        for b in bids:
            try:
                p = float(b.get("price", 0)); s = float(b.get("size", 0))
                if best_bid is None or p > best_bid:
                    best_bid = p; bid_sz = s
            except Exception:
                continue
        for a in asks:
            try:
                p = float(a.get("price", 0)); s = float(a.get("size", 0))
                if best_ask is None or p < best_ask:
                    best_ask = p; ask_sz = s
            except Exception:
                continue
        mid = (best_bid + best_ask) / 2 if (best_bid is not None and best_ask is not None) else None
        return {"bid": best_bid, "ask": best_ask, "mid": mid, "bid_sz": bid_sz, "ask_sz": ask_sz}
    except Exception:
        return None


def log_row(path, now, market, up, dn):
    row = [
        now, market["start_ts"], now - market["start_ts"],
        up.get("bid") if up else "", up.get("ask") if up else "", up.get("mid") if up else "",
        up.get("bid_sz") if up else "", up.get("ask_sz") if up else "",
        dn.get("bid") if dn else "", dn.get("ask") if dn else "", dn.get("mid") if dn else "",
        dn.get("bid_sz") if dn else "", dn.get("ask_sz") if dn else "",
        market["slug"],
    ]
    with open(path, "a", newline="") as f:
        csv.writer(f).writerow(row)


def main():
    ensure_headers()
    log(f"PM book logger (alts) starting. Tracking: {[a[0] for a in ASSETS]}")
    current = {a[0]: None for a in ASSETS}
    while True:
        try:
            now = int(time.time())
            for asset, slug_prefix, log_path in ASSETS:
                cur = current[asset]
                if cur is None or now >= cur["end_ts"]:
                    m = get_active_market(slug_prefix)
                    if m is None:
                        continue
                    if cur is None or m["start_ts"] != cur["start_ts"]:
                        log(f"[{asset.upper()}] new candle {datetime.fromtimestamp(m['start_ts'], tz=timezone.utc).strftime('%H:%M')}")
                    current[asset] = m
                    cur = m
                secs_in = now - cur["start_ts"]
                if secs_in < LOG_START_SECS or secs_in > LOG_END_SECS:
                    continue
                up_book = fetch_book(cur["token_up"])
                dn_book = fetch_book(cur["token_down"])
                if up_book or dn_book:
                    log_row(log_path, now, cur, up_book or {}, dn_book or {})
            time.sleep(POLL_INTERVAL)
        except KeyboardInterrupt:
            log("interrupted")
            break
        except Exception as e:
            log(f"err: {e}")
            time.sleep(5)


if __name__ == "__main__":
    main()
