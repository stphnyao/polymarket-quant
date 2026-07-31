"""Polymarket CLOB WebSocket book logger for BTC 5m markets.

Subscribes to both UP and DOWN tokens for the current/next 5m BTC market via the
CLOB WebSocket. Logs every book update (not polled) with millisecond timestamps.

Purpose: measure TRUE arbitrage opportunity rate on BTC. Our 2s polling catches
only arbs that persist ≥2s; a WebSocket sees every book state change.

Schema (CSV, one row per WS message):
  ts_ms, candle_ts, secs_in_candle, event_type, token_side,
  best_bid, best_ask, bid_sz, ask_sz, raw_data_hash

Separately tracks PAIR state (both sides together) and writes a pair_state CSV:
  ts_ms, candle_ts, secs, up_bid, up_ask, up_bid_sz, up_ask_sz,
  down_bid, down_ask, down_bid_sz, down_ask_sz,
  ask_sum, net_arb_bps, has_net_arb

Output:
  /opt/polymarket-weather/pm_book_ws_events.csv  — every WS message
  /opt/polymarket-weather/pm_book_ws_pairs.csv   — pair states after each update
"""
import csv
import json
import os
import threading
import time
from datetime import datetime, timezone

import requests
import websocket  # websocket-client

WS_URL = "wss://ws-subscriptions-clob.polymarket.com/ws/market"
GAMMA_BASE = "https://gamma-api.polymarket.com"
EVENTS_CSV = "/opt/polymarket-weather/pm_book_ws_events.csv"
PAIRS_CSV = "/opt/polymarket-weather/pm_book_ws_pairs.csv"
TRADES_CSV = "/opt/polymarket-weather/pm_ws_trades.csv"
CANDLE_SEC = 300


def log(msg):
    print(f"[{datetime.utcnow().strftime('%H:%M:%S.%f')[:-3]}] {msg}", flush=True)


def ensure_trades_header():
    if not os.path.exists(TRADES_CSV):
        with open(TRADES_CSV, "w", newline="") as f:
            csv.writer(f).writerow([
                "ts_ms", "candle_ts", "secs", "token_side",
                "price", "size", "aggressor_side"])


def ensure_headers():
    ensure_trades_header()
    if not os.path.exists(EVENTS_CSV):
        with open(EVENTS_CSV, "w", newline="") as f:
            csv.writer(f).writerow([
                "ts_ms", "candle_ts", "secs", "event_type", "token_side",
                "best_bid", "best_ask", "bid_sz", "ask_sz"
            ])
    if not os.path.exists(PAIRS_CSV):
        with open(PAIRS_CSV, "w", newline="") as f:
            csv.writer(f).writerow([
                "ts_ms", "candle_ts", "secs",
                "up_bid", "up_ask", "up_bid_sz", "up_ask_sz",
                "down_bid", "down_ask", "down_bid_sz", "down_ask_sz",
                "ask_sum", "net_arb_cents", "has_net_arb",
            ])


def get_active_market():
    """Return dict with start_ts, end_ts, token_up, token_down, slug."""
    from dateutil import parser as dateparser
    now = int(time.time())
    for offset in [0, CANDLE_SEC]:
        cs = ((now // CANDLE_SEC) * CANDLE_SEC) + offset
        slug = f"btc-updown-5m-{cs}"
        try:
            r = requests.get(f"{GAMMA_BASE}/events", params={"slug": slug}, timeout=5).json()
            if not r:
                continue
            m = r[0]["markets"][0]
            tokens_raw = m.get("clobTokenIds", "[]")
            tokens = json.loads(tokens_raw) if isinstance(tokens_raw, str) else tokens_raw
            end_str = m.get("endDate", "")
            end_ts = int(dateparser.parse(end_str).timestamp()) if end_str else cs + CANDLE_SEC
            if len(tokens) < 2 or end_ts < now:
                continue
            return {
                "slug": m.get("question", ""),
                "start_ts": cs,
                "end_ts": end_ts,
                "token_up": tokens[0],
                "token_down": tokens[1],
            }
        except Exception as e:
            log(f"market fetch err: {e}")
            continue
    return None


def fee_per_share(p):
    return 0.072 * min(p, 1 - p)


class BookState:
    """Holds the latest snapshot for UP and DOWN tokens of a single market."""
    def __init__(self, market):
        self.market = market
        self.up_side = market["token_up"]
        self.down_side = market["token_down"]
        self.up = {"bid": None, "ask": None, "bid_sz": None, "ask_sz": None}
        self.down = {"bid": None, "ask": None, "bid_sz": None, "ask_sz": None}
        self.lock = threading.Lock()

    def update_from_book(self, asset_id, bids, asks):
        """Process a 'book' message (full snapshot). bids/asks are lists of {price, size} dicts."""
        best_bid = None; best_ask = None; bid_sz = None; ask_sz = None
        for b in bids:
            try:
                p = float(b["price"]); s = float(b["size"])
                if best_bid is None or p > best_bid:
                    best_bid = p; bid_sz = s
            except Exception:
                continue
        for a in asks:
            try:
                p = float(a["price"]); s = float(a["size"])
                if best_ask is None or p < best_ask:
                    best_ask = p; ask_sz = s
            except Exception:
                continue
        side = "up" if asset_id == self.up_side else ("down" if asset_id == self.down_side else None)
        if side is None:
            return None
        state = self.up if side == "up" else self.down
        with self.lock:
            state["bid"] = best_bid
            state["ask"] = best_ask
            state["bid_sz"] = bid_sz
            state["ask_sz"] = ask_sz
        return side

    def snapshot_pair(self):
        with self.lock:
            return {"up": dict(self.up), "down": dict(self.down)}


def log_event(ts_ms, market, event_type, token_side, bid, ask, bid_sz, ask_sz):
    secs = (ts_ms // 1000) - market["start_ts"]
    with open(EVENTS_CSV, "a", newline="") as f:
        csv.writer(f).writerow([
            ts_ms, market["start_ts"], secs, event_type, token_side,
            bid if bid is not None else "",
            ask if ask is not None else "",
            bid_sz if bid_sz is not None else "",
            ask_sz if ask_sz is not None else "",
        ])


def log_pair(ts_ms, market, state):
    secs = (ts_ms // 1000) - market["start_ts"]
    up = state["up"]; dn = state["down"]
    if up["ask"] is None or dn["ask"] is None:
        return
    ask_sum = up["ask"] + dn["ask"]
    fees = fee_per_share(up["ask"]) + fee_per_share(dn["ask"])
    net = 1.0 - fees - ask_sum
    with open(PAIRS_CSV, "a", newline="") as f:
        csv.writer(f).writerow([
            ts_ms, market["start_ts"], secs,
            up["bid"] or "", up["ask"], up["bid_sz"] or "", up["ask_sz"] or "",
            dn["bid"] or "", dn["ask"], dn["bid_sz"] or "", dn["ask_sz"] or "",
            round(ask_sum, 4), round(net * 100, 2), int(net > 0),
        ])


def run_session(market):
    """Run one WS session for one market, until market ends."""
    state = BookState(market)

    def on_open(ws):
        # Subscribe to both assets
        sub = {"type": "Market", "assets_ids": [market["token_up"], market["token_down"]]}
        ws.send(json.dumps(sub))
        log(f"[{market['slug'][:40]}] WS open, subscribed to 2 tokens")

    def on_message(ws, msg):
        ts_ms = int(time.time() * 1000)
        try:
            data = json.loads(msg)
        except Exception:
            return
        if isinstance(data, list):
            items = data
        elif isinstance(data, dict):
            items = [data]
        else:
            return
        for item in items:
            try:
                evt = item.get("event_type", "")
                asset_id = item.get("asset_id", "")
                if evt == "book":
                    bids = item.get("bids", [])
                    asks = item.get("asks", [])
                    side = state.update_from_book(asset_id, bids, asks)
                    if side:
                        s = state.up if side == "up" else state.down
                        log_event(ts_ms, market, "book", side,
                                  s["bid"], s["ask"], s["bid_sz"], s["ask_sz"])
                        # After every book update, also log pair state
                        log_pair(ts_ms, market, state.snapshot_pair())
                elif evt == "price_change":
                    # Price change only provides the changes; we ignore those for now
                    # and rely on 'book' full snapshots for state
                    pass
                elif evt == "last_trade_price":
                    # Trade tape — needed for maker fill/adverse-selection research
                    try:
                        aid = item.get("asset_id")
                        t_side = ("up" if aid == market["token_up"]
                                  else "down" if aid == market["token_down"] else None)
                        if t_side is not None:
                            secs_t = (ts_ms / 1000.0) - market["start_ts"]
                            with open(TRADES_CSV, "a", newline="") as tf:
                                csv.writer(tf).writerow([
                                    ts_ms, market["start_ts"], round(secs_t, 1), t_side,
                                    item.get("price"), item.get("size"),
                                    item.get("side")])
                    except Exception as te:
                        log(f"trade log err: {te}")
            except Exception as e:
                log(f"msg process err: {e}")

    def on_error(ws, err):
        log(f"WS error: {err}")

    def on_close(ws, code, reason):
        log(f"WS closed: code={code} reason={reason}")

    ws = websocket.WebSocketApp(
        WS_URL,
        on_open=on_open, on_message=on_message,
        on_error=on_error, on_close=on_close,
    )
    # Run in a thread with a time budget (market end)
    t = threading.Thread(target=ws.run_forever, kwargs={"ping_interval": 20, "ping_timeout": 10}, daemon=True)
    t.start()
    # Stop when market ends
    while time.time() < market["end_ts"] + 5:
        time.sleep(1)
    ws.close()
    t.join(timeout=5)


def main():
    ensure_headers()
    log(f"PM WS book logger starting → {EVENTS_CSV}, {PAIRS_CSV}")
    while True:
        try:
            market = get_active_market()
            if not market:
                time.sleep(5)
                continue
            log(f"Session start: {market['slug'][:50]}  "
                f"window {datetime.fromtimestamp(market['start_ts'], tz=timezone.utc).strftime('%H:%M')}-"
                f"{datetime.fromtimestamp(market['end_ts'], tz=timezone.utc).strftime('%H:%M')}")
            run_session(market)
        except KeyboardInterrupt:
            log("interrupted")
            break
        except Exception as e:
            log(f"main loop err: {e}")
            time.sleep(5)


if __name__ == "__main__":
    main()
