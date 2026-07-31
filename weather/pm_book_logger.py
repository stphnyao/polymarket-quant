"""Polymarket 5m BTC up/down book logger.

Polls CLOB /book for both tokens of the current 5m BTC market every 2s during the
candle window. Writes bid/ask/mid per token to /opt/polymarket-weather/pm_book_log.csv.

Purpose: build a ground-truth dataset of how Polymarket's orderbook evolves within
a candle so we can measure fill-price degradation as a function of time and
signal strength. Needed to correctly answer "should we enter at T+60 vs T+85 vs
later" — analysis today could only guess at fill-price cost without this data.

Runs standalone. Does not trade. Safe to kill and restart.

Schema (CSV):
  ts, candle_ts, secs, up_bid, up_ask, up_mid, up_bid_sz, up_ask_sz,
  down_bid, down_ask, down_mid, down_bid_sz, down_ask_sz, slug
"""
import csv
import json
import os
import time
import requests
from datetime import datetime, timezone

GAMMA_BASE = "https://gamma-api.polymarket.com"
CLOB_BASE = "https://clob.polymarket.com"
LOG_PATH = "/opt/polymarket-weather/pm_book_log.csv"
POLL_INTERVAL = 2.0
CANDLE_SEC = 300
# Log from start of candle until 5s before close (295s into candle)
LOG_START_SECS = 0
LOG_END_SECS = 295

SCHEMA = ["ts", "candle_ts", "secs",
          "up_bid", "up_ask", "up_mid", "up_bid_sz", "up_ask_sz",
          "down_bid", "down_ask", "down_mid", "down_bid_sz", "down_ask_sz",
          "slug"]


def log(msg):
    print(f"[{datetime.utcnow().strftime('%H:%M:%S')}] {msg}", flush=True)


def ensure_header():
    if not os.path.exists(LOG_PATH):
        with open(LOG_PATH, "w", newline="") as f:
            csv.writer(f).writerow(SCHEMA)


def get_active_market():
    """Return dict with start_ts, end_ts, token_up, token_down, slug — or None."""
    from dateutil import parser as dateparser
    now = int(time.time())
    prefix = "btc-updown-5m"
    # Current candle start
    cs = (now // CANDLE_SEC) * CANDLE_SEC
    for offset in [0, CANDLE_SEC]:
        ts = cs + offset
        slug = f"{prefix}-{ts}"
        try:
            r = requests.get(f"{GAMMA_BASE}/events", params={"slug": slug}, timeout=3)
            events = r.json()
            if not events:
                continue
            event = events[0]
            title = event.get("title", "")
            mkts = event.get("markets", [])
            if isinstance(mkts, str):
                mkts = json.loads(mkts)
            if not mkts:
                continue
            m = mkts[0]
            tokens_raw = m.get("clobTokenIds", "[]")
            tokens = json.loads(tokens_raw) if isinstance(tokens_raw, str) else tokens_raw
            end_str = m.get("endDate", "")
            end_ts = int(dateparser.parse(end_str).timestamp()) if end_str else ts + CANDLE_SEC
            if len(tokens) < 2:
                continue
            # Only care about current/future markets
            if end_ts < now:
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
    """Return {bid, ask, mid, bid_sz, ask_sz} or None."""
    try:
        r = requests.get(f"{CLOB_BASE}/book", params={"token_id": token_id}, timeout=3)
        data = r.json()
        bids = data.get("bids") or []
        asks = data.get("asks") or []
        best_bid = None; best_ask = None; bid_sz = None; ask_sz = None
        # best bid = max price among bids; best ask = min price among asks
        for b in bids:
            try:
                p = float(b.get("price", 0)); s = float(b.get("size", 0))
                if best_bid is None or p > best_bid:
                    best_bid = p; bid_sz = s
            except (TypeError, ValueError):
                continue
        for a in asks:
            try:
                p = float(a.get("price", 0)); s = float(a.get("size", 0))
                if best_ask is None or p < best_ask:
                    best_ask = p; ask_sz = s
            except (TypeError, ValueError):
                continue
        mid = (best_bid + best_ask) / 2 if (best_bid is not None and best_ask is not None) else None
        return {"bid": best_bid, "ask": best_ask, "mid": mid, "bid_sz": bid_sz, "ask_sz": ask_sz}
    except Exception:
        return None


def log_row(now, market, up_book, down_book):
    row = [
        now,
        market["start_ts"],
        now - market["start_ts"],
        up_book.get("bid") if up_book else "",
        up_book.get("ask") if up_book else "",
        up_book.get("mid") if up_book else "",
        up_book.get("bid_sz") if up_book else "",
        up_book.get("ask_sz") if up_book else "",
        down_book.get("bid") if down_book else "",
        down_book.get("ask") if down_book else "",
        down_book.get("mid") if down_book else "",
        down_book.get("bid_sz") if down_book else "",
        down_book.get("ask_sz") if down_book else "",
        market["slug"],
    ]
    with open(LOG_PATH, "a", newline="") as f:
        csv.writer(f).writerow(row)


def main():
    ensure_header()
    log(f"PM book logger starting → {LOG_PATH}  poll={POLL_INTERVAL}s")
    current = None
    while True:
        try:
            now = int(time.time())
            if current is None or now >= current["end_ts"]:
                m = get_active_market()
                if m is None:
                    time.sleep(3)
                    continue
                if current is None or m["start_ts"] != current["start_ts"]:
                    log(f"Tracking candle {datetime.fromtimestamp(m['start_ts'], tz=timezone.utc).strftime('%m-%d %H:%M')} "
                        f"slug={m['slug'][:40]}")
                current = m
            secs_in = now - current["start_ts"]
            if secs_in < LOG_START_SECS or secs_in > LOG_END_SECS:
                time.sleep(POLL_INTERVAL)
                continue
            up_book = fetch_book(current["token_up"])
            down_book = fetch_book(current["token_down"])
            if up_book or down_book:
                log_row(now, current, up_book, down_book)
            time.sleep(POLL_INTERVAL)
        except KeyboardInterrupt:
            log("interrupted")
            break
        except Exception as e:
            log(f"err: {e}")
            time.sleep(5)


if __name__ == "__main__":
    main()
