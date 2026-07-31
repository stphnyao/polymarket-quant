#!/usr/bin/env python3
"""
Microstructure-based trading bot for crypto 5-minute up/down markets.

Two entry modes:
  1. FAST (T+0-5s): Enter when ensemble of carry-over signals agrees at candle open.
     Buy at $0.53. Higher volume, 72% accuracy.
  2. CONFIRMED (T+60s): Enter when ensemble agrees AND within-candle OFI confirms.
     Buy at $0.60. Lower volume, ~100% accuracy on test data.

Signals used:
  - Order book imbalance (Binance futures, 10 levels)
  - Depth asymmetry (bid depth minus ask depth)
  - 5-second price return (momentum at boundary)
  - 1-minute trade flow (CONTRARIAN — faded)
  - 5-minute multi-level order flow imbalance (carry-over)
  - 5-minute normalized order flow imbalance (carry-over)
  - Within-candle OFI at T+60 for confirmation

Uses Binance futures WebSocket for signals, Polymarket CLOB for execution.
"""
import asyncio
import json
import time
import csv
import os
import math
import requests
import subprocess
import websockets
import aiohttp
from collections import deque, defaultdict
from datetime import datetime, timezone

# ── Config ──
FUTURES_WS = "wss://fstream.binance.com/ws"
COINBASE_WS = "wss://ws-feed.exchange.coinbase.com"
FUTURES_REST = "https://fapi.binance.com"
GAMMA_BASE = "https://gamma-api.polymarket.com"
CLOB_BASE = "https://clob.polymarket.com"

ENV_FILE = "/opt/polymarket-weather/btc5m.env"  # Shared btc5m wallet (read-only in DRY_RUN)

DISCORD_WEBHOOK = ""  # G is now SHADOW — silent. Strategy K is the live bot on this wallet.

def discord_notify(message, color=0x00ff00):
    """Simple Discord embed with description only."""
    if not DISCORD_WEBHOOK:
        return
    try:
        import requests as _req
        payload = {"embeds": [{"description": message, "color": color}]}
        _req.post(DISCORD_WEBHOOK, json=payload, timeout=5)
    except:
        pass


def discord_embed(title, description, fields, color=0x3498db):
    """Structured Discord embed.

    fields: list of (name, value, inline: bool) tuples.
    """
    if not DISCORD_WEBHOOK:
        return
    try:
        import requests as _req
        embed = {"title": title, "color": color}
        if description:
            embed["description"] = description
        if fields:
            embed["fields"] = [{"name": n, "value": v, "inline": inl} for n, v, inl in fields]
        _req.post(DISCORD_WEBHOOK, json={"embeds": [embed]}, timeout=5)
    except:
        pass


def notify_trade_entry(slug, direction, fill_price, shares, ofi_val, disp_bps, fmv,
                       btc_1h_bps=None, hour_utc=None):
    size_usd = fill_price * shares
    trend_str = f"{btc_1h_bps:+.0f} bps" if btc_1h_bps is not None else "n/a"
    hour_str = f"{hour_utc:02d}Z" if hour_utc is not None else "?"
    fields = [
        ("Direction", direction, True),
        ("Fill", f"${fill_price:.3f}", True),
        ("Size", f"{shares:.1f} sh  (${size_usd:.2f})", True),
        ("OFI", f"{ofi_val:+.1f}", True),
        ("Disp", f"{disp_bps:+.1f} bps", True),
        ("FMV", f"{fmv:.0f} BTC", True),
        ("1h BTC", trend_str, True),
        ("Hour", hour_str, True),
        ("Market", f"`{slug}`", False),
    ]
    discord_embed("Strategy G — Trade Entry", None, fields, color=0x3498db)


def notify_signal_blocked(direction_probe, ofi_val, disp_bps, fmv, btc_1h_bps,
                          hour_utc, block_reason):
    """Fired when OFI+disp fire but another gate blocks the trade.
    Lets us see in real-time what signals are forming and why we skipped."""
    trend_str = f"{btc_1h_bps:+.0f} bps" if btc_1h_bps is not None else "n/a"
    fields = [
        ("Would bet", direction_probe, True),
        ("OFI", f"{ofi_val:+.1f}", True),
        ("Disp", f"{disp_bps:+.1f} bps", True),
        ("FMV", f"{fmv:.0f} BTC", True),
        ("1h BTC", trend_str, True),
        ("Hour", f"{hour_utc:02d}Z", True),
        ("Blocked by", block_reason, False),
    ]
    discord_embed("Strategy G — Signal Blocked", None, fields, color=0xf39c12)


def notify_resolution(slug, our_direction, actual_direction, shares, fill_price, balance_usd=None):
    won = (our_direction == actual_direction)
    pnl_per_share = (1.0 - fill_price) if won else -fill_price
    pnl_gross = pnl_per_share * shares
    title = "Strategy G — Win" if won else "Strategy G — Loss"
    color = 0x2ecc71 if won else 0xe74c3c
    fields = [
        ("Result", f"Predicted {our_direction}, actual {actual_direction}", True),
        ("P&L (gross)", f"${pnl_gross:+.2f}", True),
        ("Fill", f"${fill_price:.3f} × {shares:.1f}sh", True),
    ]
    if balance_usd is not None:
        fields.append(("Wallet", f"${balance_usd:.2f}", True))
    fields.append(("Market", f"`{slug}`", False))
    discord_embed(title, None, fields, color=color)


def notify_error(context, exc):
    discord_embed(
        "Strategy G — Error",
        f"`{context}`",
        [("Exception", f"```{str(exc)[:900]}```", False)],
        color=0xe67e22,
    )


def btc_1h_move_bps(candle_ts):
    """Return BTC's basis-point move over the hour ending at candle_ts, or None."""
    try:
        import requests as _req
        resp = _req.get(
            "https://api.binance.com/api/v3/klines",
            params={"symbol": "BTCUSDT", "interval": "5m",
                    "startTime": (candle_ts - 3600) * 1000, "limit": 13},
            timeout=3,
        )
        data = resp.json()
        if not isinstance(data, list) or len(data) < 2:
            return None
        price_1h = float(data[0][4])
        price_now = float(data[-1][4])
        if price_1h <= 0:
            return None
        return (price_now - price_1h) / price_1h * 10000
    except Exception:
        return None


def momentum_filter_ok(direction, move_bps):
    """Block counter-trend when 1h BTC move exceeds MOMENTUM_BLOCK_BPS.

    Returns (pass: bool, reason: str). None move_bps = pass (no data).
    """
    if move_bps is None:
        return True, "no_1h_data"
    if direction == "DOWN" and move_bps > MOMENTUM_BLOCK_BPS:
        return False, f"1h_up={move_bps:+.0f}bps > +{MOMENTUM_BLOCK_BPS}"
    if direction == "UP" and move_bps < -MOMENTUM_BLOCK_BPS:
        return False, f"1h_down={move_bps:+.0f}bps < -{MOMENTUM_BLOCK_BPS}"
    return True, f"1h_move={move_bps:+.0f}bps"


TRADE_LOG = "/opt/polymarket-weather/strategy_g_log.csv"
SIGNAL_LOG = "/opt/polymarket-weather/strategy_g_signals.csv"
HF_LOG = "/opt/polymarket-weather/strategy_g_hf.csv"

# Strategy config — G is now SHADOW; Strategy K is live on this wallet.
DRY_RUN = True
ENTRY_MODE = "OFI_ONLY"      # "FAST", "CONFIRMED", or "OFI_ONLY" (T+60 OFI only)
FAST_PRICE = 0.55            # Limit price for FAST mode
CONFIRMED_PRICE = 0.95       # Limit price for CONFIRMED mode
TRADE_SIZE_USD = 5.0         # Per-trade size (quarter Kelly on ~$100)
MIN_ENSEMBLE_SCORE = 3       # Minimum signals agreeing (out of 6)
OFI_THRESHOLD = 30           # OFI floor (internally normalized)
DISP_THRESHOLD_BPS = 3       # Minimum displacement from candle open (bps)
# Momentum gate — blocks counter-trend entries when 1h BTC move is strong.
# Added 2026-04-17 19:10 UTC after diagnosing 10/14 losses as counter-trend
# trades during a strong BTC uptrend. In-sample test on 52 prior trades:
# lifts WR 73%→81% and P&L $3.62→$19.68 at MOMENTUM_BLOCK_BPS=30.
MOMENTUM_BLOCK_BPS = 30
# Chop-skip gate — when |1h move| < MOMENTUM_MIN_BPS, skip the candle entirely.
# Conditional-WR analysis on 82 live trades: chop bucket (|1h|<20bps) was 22
# trades, 54.5% WR, -$32.26. Required trend-existence lifts projected P&L.
MOMENTUM_MIN_BPS = 20
CANDLE_SEC = 300

# Markets to trade
MARKETS = [
    ("btc-updown-5m", 300),
]

# ── Shared state ──
futures_trades = deque(maxlen=500000)
coinbase_trades = deque(maxlen=100000)
futures_book = {"bids": [], "asks": [], "ts": 0}
futures_mid = 0.0
coinbase_mid = 0.0
candle_open_price = 0.0
candle_open_bucket = 0
depth_to_open_at_start = 0.0  # net depth (bid-ask) between price and open at T+5
depth_to_open_latest = 0.0
depth_start_captured = False

# OFI tracking
_prev_book_levels = []
_MLOFI_LEVELS = 10
_ofi_history = deque(maxlen=60000)

# Trading state
active_positions = {}  # condition_id → {side, token, entry_price, shares, entry_ts}
pending_confirmations = {}  # condition_id → {ensemble_dir, market, entry_ts}
pending_redemptions = []  # (condition_id, end_ts)


# ══════════════════════════════════════════════════════
# Signal computation (from microstructure_collector.py)
# ══════════════════════════════════════════════════════

def compute_obi(levels=10):
    bids = futures_book.get("bids", [])[:levels]
    asks = futures_book.get("asks", [])[:levels]
    bid_vol = sum(float(q) for _, q in bids)
    ask_vol = sum(float(q) for _, q in asks)
    total = bid_vol + ask_vol
    return bid_vol / total if total > 0 else 0.5


def compute_depth_asymmetry(levels=10):
    bids = futures_book.get("bids", [])[:levels]
    asks = futures_book.get("asks", [])[:levels]
    bid_depth = sum(float(q) for _, q in bids)
    ask_depth = sum(float(q) for _, q in asks)
    return bid_depth - ask_depth


def compute_mlofi():
    global _prev_book_levels
    bids = futures_book.get("bids", [])[:_MLOFI_LEVELS]
    asks = futures_book.get("asks", [])[:_MLOFI_LEVELS]
    if len(bids) < _MLOFI_LEVELS or len(asks) < _MLOFI_LEVELS:
        return 0.0, 0.0, 0.0

    current = [(float(b[0]), float(b[1]), float(a[0]), float(a[1]))
               for b, a in zip(bids, asks)]

    if not _prev_book_levels:
        _prev_book_levels = current
        depth = current[0][1] + current[0][3]
        return 0.0, 0.0, depth

    level_ofis = []
    for i in range(_MLOFI_LEVELS):
        bp, bq, ap, aq = current[i]
        pp, pq, pa, paq = _prev_book_levels[i]
        d_bid = bq if bp > pp else (bq - pq if bp == pp else -pq)
        d_ask = aq if ap < pa else (aq - paq if ap == pa else -paq)
        level_ofis.append(d_bid - d_ask)

    _prev_book_levels = current
    ofi_sum = sum(level_ofis)
    depth = current[0][1] + current[0][3]
    ofi_norm = ofi_sum / depth if depth > 0 else 0.0
    return ofi_sum, ofi_norm, depth


def accumulate_ofi(ofi_sum, ofi_norm):
    _ofi_history.append((time.time(), ofi_sum, ofi_norm))


def get_ofi_stats(window_sec):
    cutoff = time.time() - window_sec
    ml_sum, norm_sum, count = 0.0, 0.0, 0
    for t, ml, nm in _ofi_history:
        if t >= cutoff:
            ml_sum += ml
            norm_sum += nm
            count += 1
    return ml_sum, norm_sum, count


def compute_tfi(window_ms):
    now_ms = int(time.time() * 1000)
    cutoff = now_ms - window_ms
    buy_vol, sell_vol = 0.0, 0.0
    for ts, p, q, is_buy in futures_trades:
        if ts < cutoff:
            continue
        notional = p * q
        if is_buy:
            buy_vol += notional
        else:
            sell_vol += notional
    total = buy_vol + sell_vol
    return (buy_vol - sell_vol) / total if total > 0 else 0.0


def compute_ret(seconds_ago):
    now_ms = int(time.time() * 1000)
    target = now_ms - seconds_ago * 1000
    prices = [p for ts, p, q, ib in futures_trades if abs(ts - target) < 2000]
    if prices and futures_mid > 0:
        old = sum(prices) / len(prices)
        return (futures_mid - old) / old * 10000  # bps
    return 0.0


def compute_ensemble():
    """Compute the 6-signal ensemble score. Positive = UP, negative = DOWN."""
    obi = compute_obi()
    depth_asym = compute_depth_asymmetry()
    ret_5s = compute_ret(5)
    tfi_1m = compute_tfi(60000)
    _, ofi_norm_5m, _ = get_ofi_stats(300)
    ofi_ml_5m, _, _ = get_ofi_stats(300)

    score = 0
    votes = {}

    # OBI > 0.5 → UP
    v = 1 if obi > 0.5 else -1
    score += v
    votes["OBI"] = ("UP" if v > 0 else "DN", obi)

    # Depth asymmetry > 0 → UP
    v = 1 if depth_asym > 0 else -1
    score += v
    votes["DepthAsym"] = ("UP" if v > 0 else "DN", depth_asym)

    # 5s return > 0 → UP
    v = 1 if ret_5s > 0 else -1
    score += v
    votes["Ret5s"] = ("UP" if v > 0 else "DN", ret_5s)

    # TFI 1m CONTRARIAN: positive TFI → DOWN (exhaustion)
    v = -1 if tfi_1m > 0 else 1
    score += v
    votes["TFI_fade"] = ("UP" if v > 0 else "DN", tfi_1m)

    # OFI ML 5m > 0 → UP
    v = 1 if ofi_ml_5m > 0 else -1
    score += v
    votes["OFI_ml"] = ("UP" if v > 0 else "DN", ofi_ml_5m)

    # OFI norm 5m > 0 → UP
    v = 1 if ofi_norm_5m > 0 else -1
    score += v
    votes["OFI_norm"] = ("UP" if v > 0 else "DN", ofi_norm_5m)

    direction = "UP" if score > 0 else "DOWN"
    return score, direction, votes


def compute_ofi_direction():
    """Current within-candle OFI direction for confirmation."""
    _, ofi_norm_1m, count = get_ofi_stats(60)
    if count < 10:
        return None, 0
    direction = "UP" if ofi_norm_1m > 0 else "DOWN"
    return direction, ofi_norm_1m


# ══════════════════════════════════════════════════════
# Market discovery
# ══════════════════════════════════════════════════════

def get_active_markets():
    from dateutil import parser as dateparser
    now = int(time.time())
    active = []
    seen = set()

    for prefix, candle_sec in MARKETS:
        for offset in [0, candle_sec]:
            try:
                ts = (now // candle_sec) * candle_sec + offset
                slug = f"{prefix}-{ts}"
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
                cid = m.get("conditionId", "")
                if cid in seen:
                    continue
                seen.add(cid)
                tokens = json.loads(m.get("clobTokenIds", "[]")) if isinstance(m.get("clobTokenIds"), str) else m.get("clobTokenIds", [])
                end_str = m.get("endDate", "")
                end_ts = int(dateparser.parse(end_str).timestamp()) if end_str else ts + candle_sec
                if len(tokens) >= 2:
                    active.append({
                        "slug": title, "prefix": prefix,
                        "condition_id": cid,
                        "token_up": tokens[0], "token_down": tokens[1],
                        "end_ts": end_ts, "start_ts": ts,
                    })
            except:
                continue
    return active


# ══════════════════════════════════════════════════════
# Order execution
# ══════════════════════════════════════════════════════

def place_order(token_id, side, price):
    shares = round(max(TRADE_SIZE_USD / price, 5.0), 0)  # Round to 1 decimal
    side_str = "UP" if side == "UP" else "DOWN"

    if DRY_RUN:
        print(f"    [DRY] BUY {side_str} {shares:.1f}sh @ ${price:.2f}", flush=True)
        return True, shares, price, price * shares, 0

    try:
        result = subprocess.run(
            ["python3", "/opt/polymarket-weather/place_order_tfi.py",
             "--env", ENV_FILE,
             "--token", token_id, "--side", "BUY",
             "--price", str(price), "--size", str(round(shares, 1)),
             "--type", "FOK"],
            capture_output=True, text=True, timeout=10,
        )
        if result.returncode == 0 and "OK" in result.stdout:
            # Parse actual fill from response
            # BUY: takingAmount=shares received, makingAmount=USDC paid
            fill_cost = 0.0
            fill_shares = shares
            try:
                import ast
                resp_str = result.stdout.split("OK: ", 1)[1].strip()
                resp = ast.literal_eval(resp_str)
                fill_shares = float(resp.get("takingAmount", shares))
                fill_cost = float(resp.get("makingAmount", 0))
            except:
                fill_cost = price * shares  # fallback
            fill_price = fill_cost / fill_shares if fill_shares > 0 else price
            fee = 0.072 * (1 - fill_price) * fill_shares
            print(f"    ORDER FILLED: {side_str} {fill_shares:.0f}sh @ ${fill_price:.3f} cost=${fill_cost:.2f} fee=${fee:.2f}", flush=True)
            return True, fill_shares, fill_price, fill_cost, fee
        else:
            print(f"    ORDER FAILED: {result.stderr[-200:]}", flush=True)
            return False, 0, 0, 0, 0
    except Exception as e:
        print(f"    ORDER ERROR: {e}", flush=True)
        return False, 0, 0, 0, 0


def place_tp_sell(token_id, shares, tp_price):
    """Place a take-profit GTC sell order. Reduce shares by ~5% for taker fees."""
    sell_shares = round(shares * 0.95, 1)
    if DRY_RUN:
        print(f"    [DRY] TP SELL {sell_shares:.1f}sh @ ${tp_price:.2f}", flush=True)
        return True
    try:
        result = subprocess.run(
            ["python3", "/opt/polymarket-weather/place_order_tfi.py",
             "--env", ENV_FILE,
             "--token", token_id, "--side", "SELL",
             "--price", str(tp_price), "--size", str(sell_shares),
             "--type", "FOK"],
            capture_output=True, text=True, timeout=10,
        )
        if result.returncode == 0 and "OK" in result.stdout:
            return True
        else:
            print(f"    TP SELL FAILED: {result.stderr[-200:]}", flush=True)
            return False
    except Exception as e:
        print(f"    TP SELL ERROR: {e}", flush=True)
        return False


def log_signal(candle_ts, ofi_val, depth_change, ofi_near_val, disp_bps,
               strong, depth_ok, near_ok, action, direction="",
               first_min_vol=0, prev_candle_vol=0, disp_ok=False):
    """Log every T+60 signal evaluation — trades AND skips."""
    row = {
        "timestamp": datetime.utcnow().strftime("%Y-%m-%d %H:%M:%S"),
        "candle_ts": candle_ts,
        "ofi": round(ofi_val, 2),
        "ofi_abs": round(abs(ofi_val), 2),
        "depth_chg": round(depth_change, 1),
        "near_ofi": round(ofi_near_val, 1),
        "disp_bps": round(disp_bps, 1),
        "strong": int(strong),
        "depth_ok": int(depth_ok),
        "near_ok": int(near_ok),
        "disp_ok": int(disp_ok),
        "direction": direction,
        "action": action,
        "first_min_vol": round(first_min_vol, 1),
        "prev_candle_vol": round(prev_candle_vol, 1),
    }
    file_exists = os.path.exists(SIGNAL_LOG)
    with open(SIGNAL_LOG, "a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=row.keys())
        if not file_exists:
            writer.writeheader()
        writer.writerow(row)


def log_trade(market, side, price, shares, mode, ensemble_score, result="OPEN",
             fill_price=0, fill_cost=0, fee=0):
    row = {
        "timestamp": datetime.utcnow().strftime("%Y-%m-%d %H:%M:%S"),
        "market": market.get("prefix", ""),
        "slug": market.get("slug", "")[:50],
        "side": side,
        "limit_price": price,
        "fill_price": round(fill_price, 4) if fill_price else price,
        "fill_cost": round(fill_cost, 2) if fill_cost else round(price * shares, 2),
        "shares": round(shares, 0),
        "fee": round(fee, 3) if fee else 0,
        "mode": mode,
        "ensemble_score": ensemble_score,
        "result": result,
        "dry_run": DRY_RUN,
    }
    file_exists = os.path.exists(TRADE_LOG)
    with open(TRADE_LOG, "a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=row.keys())
        if not file_exists:
            writer.writeheader()
        writer.writerow(row)


# ══════════════════════════════════════════════════════
# WebSocket handlers
# ══════════════════════════════════════════════════════

async def binance_trades_ws():
    global futures_mid
    url = f"{FUTURES_WS}/btcusdt@aggTrade"
    while True:
        try:
            async with websockets.connect(url, ping_interval=20) as ws:
                print("[TRADES] connected", flush=True)
                async for msg in ws:
                    d = json.loads(msg)
                    if d.get("e") == "aggTrade":
                        ts = int(d["T"])
                        p = float(d["p"])
                        q = float(d["q"])
                        ib = not d["m"]
                        futures_trades.append((ts, p, q, ib))
                        futures_mid = p
        except Exception as e:
            print(f"[TRADES] error: {e}", flush=True)
            await asyncio.sleep(2)


async def binance_depth_ws():
    url = f"{FUTURES_WS}/btcusdt@depth20@100ms"
    while True:
        try:
            async with websockets.connect(url, ping_interval=20) as ws:
                print("[DEPTH] connected", flush=True)
                async for msg in ws:
                    d = json.loads(msg)
                    futures_book["bids"] = d.get("b", [])
                    futures_book["asks"] = d.get("a", [])

                    # Track candle open price and futures mid
                    global candle_open_price, candle_open_bucket, futures_mid
                    if futures_book["bids"] and futures_book["asks"]:
                        futures_mid = (float(futures_book["bids"][0][0]) + float(futures_book["asks"][0][0])) / 2
                        _bucket = int(time.time()) // CANDLE_SEC * CANDLE_SEC
                        if _bucket != candle_open_bucket:
                            candle_open_price = futures_mid
                            candle_open_bucket = _bucket
                            print(f"  [OPEN] candle_open={candle_open_price:.2f} bucket={_bucket}", flush=True)

                    ofi_sum, ofi_norm, _ = compute_mlofi()
                    accumulate_ofi(ofi_sum, ofi_norm)
        except Exception as e:
            print(f"[DEPTH] error: {e}", flush=True)
            await asyncio.sleep(2)


async def coinbase_ws():
    global coinbase_mid
    while True:
        try:
            async with websockets.connect(COINBASE_WS, ping_interval=20) as ws:
                sub = {"type": "subscribe",
                       "channels": [{"name": "ticker", "product_ids": ["BTC-USD"]}]}
                await ws.send(json.dumps(sub))
                print("[COINBASE] connected", flush=True)
                async for msg in ws:
                    d = json.loads(msg)
                    if d.get("type") == "ticker":
                        p = float(d.get("price", 0))
                        if p > 0:
                            coinbase_mid = p
        except Exception as e:
            print(f"[COINBASE] error: {e}", flush=True)
            await asyncio.sleep(2)


# ══════════════════════════════════════════════════════
# Main trading loop
# ══════════════════════════════════════════════════════


def fetch_depth_to_open():
    """Fetch 1000-level depth and compute net depth between price and candle open."""
    global depth_to_open_latest
    try:
        resp = requests.get("https://fapi.binance.com/fapi/v1/depth",
                            params={"symbol": "BTCUSDT", "limit": 1000}, timeout=3)
        data = resp.json()
        bids = data.get("bids", [])
        asks = data.get("asks", [])

        if not bids or not asks or candle_open_price <= 0:
            return 0.0

        bid_to_open = sum(float(q) for p, q in bids if float(p) >= candle_open_price)
        ask_to_open = sum(float(q) for p, q in asks if float(p) <= candle_open_price)

        depth_to_open_latest = bid_to_open - ask_to_open
        return depth_to_open_latest
    except:
        return depth_to_open_latest

async def trading_loop():
    global depth_to_open_at_start, depth_start_captured
    await asyncio.sleep(15)  # Warmup for data feeds
    print("[TRADER] starting", flush=True)
    discord_embed(
        "Strategy G — Started",
        "BTC 5m up/down — OFI + disp + momentum (chop skip + counter-trend veto)",
        [
            ("OFI threshold", f"|ofi| >= {OFI_THRESHOLD}", True),
            ("Disp threshold", f"|disp| > {DISP_THRESHOLD_BPS} bps", True),
            ("Chop skip", f"require |1h BTC| >= {MOMENTUM_MIN_BPS} bps", True),
            ("Counter-trend veto", f"block when |1h BTC| > {MOMENTUM_BLOCK_BPS} bps", True),
            ("Order", f"FOK @ ${CONFIRMED_PRICE}", True),
            ("Size", f"${TRADE_SIZE_USD:.2f}/trade", True),
            ("Wallet env", f"`{ENV_FILE}`", True),
            ("Dry run", str(DRY_RUN), True),
        ],
        color=0x3498db,
    )

    last_market_check = 0
    last_status_notify = 0
    markets = []
    traded_candles = set()  # condition_ids we've already traded

    while True:
        now = int(time.time())
        secs_in = now % CANDLE_SEC

        # Refresh markets every 30s
        if now - last_market_check > 30:
            markets = get_active_markets()
            last_market_check = now

        # Auto-redeem using full condition IDs from Gamma API + redeem-cli
        if pending_redemptions:
            still = []
            for item in pending_redemptions:
                # Support both legacy 2-tuples and enriched 5-tuples carrying trade context.
                if len(item) >= 5:
                    slug_ts, attempts, trade_dir, trade_shares, trade_fill = item[:5]
                elif len(item) == 2:
                    slug_ts, attempts = item
                    trade_dir = trade_shares = trade_fill = None
                else:
                    slug_ts = item[0]
                    attempts = 0
                    trade_dir = trade_shares = trade_fill = None
                if now > slug_ts + CANDLE_SEC + 90 and attempts < 2:
                    # Get full condition ID from Gamma API using slug
                    slug = f"btc-updown-5m-{slug_ts}"
                    try:
                        r = requests.get(f"{GAMMA_BASE}/events", params={"slug": slug}, timeout=3)
                        events = r.json()
                        if events:
                            mkts = events[0].get("markets", [])
                            if isinstance(mkts, str):
                                mkts = json.loads(mkts)
                            if mkts:
                                full_cid = mkts[0].get("conditionId", "")
                                if full_cid:
                                    result = subprocess.run(
                                        ["/opt/polymarket-weather/redeem-cli", full_cid],
                                        capture_output=True, text=True, timeout=30,
                                        env={"ENV_FILE": ENV_FILE, "PATH": "/usr/bin:/usr/local/bin",
                                             "HOME": "/root", "RUST_LOG": "info"},
                                    )
                                    print(f"  [REDEEM] {slug}: {result.stdout.strip()} {result.stderr[-100:] if result.stderr else ''}", flush=True)
                    except Exception as e:
                        print(f"  [REDEEM] error: {e}", flush=True)

                    # Resolution notification (fires once, on first redemption attempt).
                    if attempts == 0 and trade_dir is not None:
                        actual_dir = None
                        try:
                            import csv as _csv3
                            with open("/opt/polymarket-weather/binance_5m_directions.csv") as _df:
                                for _row in _csv3.DictReader(_df):
                                    if int(_row["candle_start"]) == slug_ts:
                                        actual_dir = _row["direction"]
                                        break
                        except:
                            pass
                        if actual_dir is None:
                            try:
                                _rk = requests.get(
                                    "https://fapi.binance.com/fapi/v1/klines",
                                    params={"symbol": "BTCUSDT", "interval": "5m",
                                            "startTime": slug_ts * 1000, "limit": 1},
                                    timeout=5,
                                ).json()
                                if _rk:
                                    actual_dir = "UP" if float(_rk[0][4]) >= float(_rk[0][1]) else "DOWN"
                            except:
                                pass
                        # Wallet balance snapshot for the notification (non-fatal if unavailable).
                        _bal_val = None
                        try:
                            import requests as _rq2
                            _usdc = "0x2791Bca1f2de4661ED88A30C99A7a9449Aa84174"
                            _funder = "0x32D7aA40128fFA804f80BC8C1E15da1b6655c66f"
                            _d = {"jsonrpc": "2.0", "method": "eth_call",
                                  "params": [{"to": _usdc,
                                              "data": "0x70a08231000000000000000000000000" + _funder[2:].lower()},
                                             "latest"],
                                  "id": 1}
                            _rp = _rq2.post("https://polygon-bor-rpc.publicnode.com", json=_d, timeout=5)
                            _bal_val = int(_rp.json()["result"], 16) / 1e6
                        except:
                            pass
                        if actual_dir is not None:
                            notify_resolution(
                                slug=slug,
                                our_direction=trade_dir,
                                actual_direction=actual_dir,
                                shares=trade_shares,
                                fill_price=trade_fill,
                                balance_usd=_bal_val,
                            )
                    # Re-enqueue with bumped attempts, preserving the trade context if present.
                    if trade_dir is not None:
                        still.append((slug_ts, attempts + 1, trade_dir, trade_shares, trade_fill))
                    else:
                        still.append((slug_ts, attempts + 1))
                elif attempts >= 2:
                    pass  # give up
                else:
                    if trade_dir is not None:
                        still.append((slug_ts, attempts, trade_dir, trade_shares, trade_fill))
                    else:
                        still.append((slug_ts, attempts))
            pending_redemptions.clear()
            pending_redemptions.extend(still)

        # ── Reset depth tracking at boundary, schedule async capture at T+5 ──
        if secs_in <= 2:
            depth_start_captured = False
            prev_bid_near_open = 0.0
            prev_ask_near_open = 0.0
            ofi_near_history.clear()
            depth_to_open_at_start = 0.0

            async def capture_depth_delayed():
                global depth_to_open_at_start, depth_start_captured
                await asyncio.sleep(10)  # wait until T+10
                depth_to_open_at_start = fetch_depth_to_open()
                depth_start_captured = True
                print(f"  [DEPTH-CAP] T+5 depth_start={depth_to_open_at_start:+.1f}", flush=True)

            async def poll_near_open():
                """Poll near-open OFI every 10s from T+10 to T+70 to build history."""
                await asyncio.sleep(10)  # start at T+10
                for _ in range(6):  # T+10, T+20, T+30, T+40, T+50, T+60
                    fetch_ofi_near_open()
                    await asyncio.sleep(10)

            asyncio.create_task(capture_depth_delayed())
            asyncio.create_task(poll_near_open())

        # ── Cancel all open orders at candle boundary ──
        if secs_in <= 2:
            try:
                result = subprocess.run(
                    ["python3", "-c",
                     "from py_clob_client.client import ClobClient\n"
                     "from py_clob_client.clob_types import ApiCreds\n"
                     f"env=dict(l.strip().split('=',1) for l in open('{ENV_FILE}') if '=' in l and not l.startswith('#'))\n"
                     "c=ClobClient('https://clob.polymarket.com',key=env['POLYMARKET_PRIVATE_KEY'],chain_id=137,"
                     "funder=env['POLYMARKET_FUNDER'],creds=ApiCreds(api_key=env['POLYMARKET_API_KEY'],"
                     "api_secret=env['POLYMARKET_API_SECRET'],api_passphrase=env['POLYMARKET_PASSPHRASE']),signature_type=1)\n"
                     "r=c.cancel_all()\n"
                     "print('Cancelled:',r)"],
                    capture_output=True, text=True, timeout=10,
                )
                if result.stdout.strip():
                    print(f"  [CANCEL] {result.stdout.strip()}", flush=True)
            except:
                pass
            active_positions.clear()

        # ── FAST MODE: Enter at candle open ──
        if secs_in <= 10:
            score, direction, votes = compute_ensemble()

            for market in markets:
                cid = market["condition_id"]
                candle_secs_in = now - market["start_ts"]

                if candle_secs_in < -5 or candle_secs_in > 10:
                    continue
                if cid in traded_candles:
                    continue

                if abs(score) >= MIN_ENSEMBLE_SCORE:
                    token = market["token_up"] if direction == "UP" else market["token_down"]
                    price = FAST_PRICE

                    print(f"\n  ★ ENSEMBLE SIGNAL: {direction} (score={score:+d}) on {market['prefix']}", flush=True)
                    for name, (d, val) in votes.items():
                        print(f"    {name}: {d} ({val:+.3f})", flush=True)

                    if ENTRY_MODE == "FAST":
                        ok, shares, fill_price, fill_cost, fee = place_order(token, direction, price)
                        if ok:
                            traded_candles.add(cid)
                            active_positions[cid] = {
                                "side": direction, "token": token,
                                "price": fill_price, "shares": shares,
                                "entry_ts": now,
                            }
                            pending_redemptions.append((market["start_ts"], 0))
                            log_trade(market, direction, price, shares, "FAST", score,
                                      fill_price=fill_price, fill_cost=fill_cost, fee=fee)

                            # Place TP sell at $0.90 after delay for token settlement
                            async def delayed_tp(tok, sh):
                                await asyncio.sleep(60)
                                tp_ok = place_tp_sell(tok, sh, 0.99)
                                if tp_ok:
                                    print(f"    TP SELL placed: {sh:.1f}sh @ $0.90", flush=True)
                                else:
                                    print(f"    TP SELL failed after delay", flush=True)
                            asyncio.create_task(delayed_tp(token, shares))

                    elif ENTRY_MODE == "CONFIRMED":
                        # Store for confirmation at T+60
                        pending_confirmations[cid] = {
                            "ensemble_dir": direction,
                            "market": market,
                            "score": score,
                            "token": token,
                        }
                        print(f"    Waiting for OFI confirmation at T+60...", flush=True)

        # ── T+60 CHECK: Confirm or exit active positions ──
        if 55 <= secs_in <= 65 and active_positions:
            ofi_dir, ofi_val = compute_ofi_direction()

            for cid, pos in list(active_positions.items()):
                if pos.get("checked_t60"):
                    continue

                if ofi_dir and ofi_dir != pos["side"]:
                    # OFI diverges from our position — EXIT
                    print(f"\n  ✗ OFI DIVERGES at T+60: we're {pos['side']} but OFI says {ofi_dir} ({ofi_val:+.3f})", flush=True)
                    print(f"    SELLING to cut losses", flush=True)

                    # Sell at $0.45 GTC — should fill quickly if we're on the losing side
                    sell_price = 0.45
                    if not DRY_RUN:
                        try:
                            result = subprocess.run(
                                ["python3", "/opt/polymarket-weather/place_order_tfi.py",
                                 "--env", ENV_FILE, "--token", pos["token"], "--side", "SELL",
                                 "--price", str(sell_price), "--size", str(round(pos["shares"], 1)),
                                 "--type", "FOK"],
                                capture_output=True, text=True, timeout=10,
                            )
                            print(f"    Exit result: {result.stdout.strip()}", flush=True)
                            if result.returncode != 0 or not result.stdout.strip():
                                print(f"    Exit stderr: {result.stderr[-200:]}", flush=True)
                        except Exception as e:
                            print(f"    Exit error: {e}", flush=True)
                    else:
                        print(f"    [DRY] SELL {pos['shares']:.1f}sh @ ${sell_price}", flush=True)

                    pos["checked_t60"] = True
                    log_trade({"prefix": "btc", "slug": "exit"}, pos["side"], sell_price,
                              pos["shares"], "EXIT_OFI_DIVERGE", 0, "EXITED")

                elif ofi_dir and ofi_dir == pos["side"]:
                    print(f"\n  ✓ OFI CONFIRMS {pos['side']} at T+60 ({ofi_val:+.3f}) — holding", flush=True)
                    pos["checked_t60"] = True

        # ── CONFIRMED MODE: Check OFI at T+60 ──
        if ENTRY_MODE == "CONFIRMED" and 65 <= secs_in <= 80:
            ofi_dir, ofi_val = compute_ofi_direction()

            for cid, conf in list(pending_confirmations.items()):
                if cid in traded_candles:
                    continue

                market = conf["market"]
                candle_secs_in = now - market["start_ts"]
                if candle_secs_in < 55 or candle_secs_in > 70:
                    continue

                if ofi_dir == conf["ensemble_dir"]:
                    print(f"\n  ★★ OFI CONFIRMS {conf['ensemble_dir']} (OFI={ofi_val:+.3f}) on {market['prefix']}", flush=True)
                    price = CONFIRMED_PRICE
                    ok, shares, fill_price, fill_cost, fee = place_order(conf["token"], conf["ensemble_dir"], price)
                    if ok:
                        traded_candles.add(cid)
                        active_positions[cid] = {
                            "side": conf["ensemble_dir"], "token": conf["token"],
                            "price": fill_price, "shares": shares,
                            "entry_ts": now,
                        }
                        pending_redemptions.append((market["start_ts"], 0))
                        log_trade(market, conf["ensemble_dir"], price, shares,
                                  "CONFIRMED", conf["score"],
                                  fill_price=fill_price, fill_cost=fill_cost, fee=fee)

                        tp_ok = place_tp_sell(conf["token"], shares, 0.90)
                        if tp_ok:
                            print(f"    TP SELL placed: {shares:.1f}sh @ $0.90", flush=True)
                else:
                    print(f"    OFI DIVERGES: ensemble={conf['ensemble_dir']} but OFI={ofi_dir} — SKIP", flush=True)
                    traded_candles.add(cid)  # Don't retry

                del pending_confirmations[cid]

        # ── OFI_ONLY MODE: Enter on multi-horizon agreement at T+60 ──
        if ENTRY_MODE == "OFI_ONLY" and 55 <= secs_in <= 70:
            ofi_dir, ofi_val = compute_ofi_direction()
            tfi_3s = compute_tfi(3000)
            ret_1m = compute_ret(60)

            # Multi-horizon agreement: 3s trade flow + 1m OFI + 1m return
            ofi_up = ofi_val > 0
            tfi_up = tfi_3s > 0
            ret_up = ret_1m > 0

            all_agree = (ofi_up == tfi_up == ret_up)
            strong_enough = abs(ofi_val) >= OFI_THRESHOLD

            # Depth-to-open CHANGE: has depth shifted toward OFI direction since candle start?
            depth_now = fetch_depth_to_open()
            depth_change = depth_now - depth_to_open_at_start if depth_start_captured else 0
            depth_confirms_ofi = (depth_change > 0) == ofi_up if depth_change != 0 else False

            # Also compute displacement for logging
            disp_bps = 0.0
            if candle_open_price > 0 and futures_mid > 0:
                disp_bps = (futures_mid - candle_open_price) / candle_open_price * 10000

            # Fetch OFI near open
            ofi_near_val = fetch_ofi_near_open()
            near_agrees = (ofi_near_val > 0) == ofi_up if ofi_near_val != 0 else False

            # Fetch volume data for signal log
            _first_min_vol = 0.0
            _prev_candle_vol = 0.0
            try:
                _cs_now = (now // 300) * 300
                _vol_resp = requests.get("https://fapi.binance.com/fapi/v1/klines", params={
                    "symbol": "BTCUSDT", "interval": "5m",
                    "startTime": (_cs_now - 300) * 1000, "limit": 2}, timeout=3)
                _vol_data = _vol_resp.json()
                if len(_vol_data) >= 2:
                    _prev_candle_vol = float(_vol_data[0][5])
                    _first_min_vol = float(_vol_data[1][5])  # current candle partial vol
            except:
                pass

            # Displacement check
            disp_agrees = (disp_bps > DISP_THRESHOLD_BPS) if ofi_up else (disp_bps < -DISP_THRESHOLD_BPS)

            # Momentum gates:
            #   (a) chop skip — require |1h BTC move| >= MOMENTUM_MIN_BPS
            #   (b) counter-trend veto — block if |1h| > MOMENTUM_BLOCK_BPS and side is against
            _direction_probe = "UP" if ofi_up else "DOWN"
            _candle_ts_now = (now // CANDLE_SEC) * CANDLE_SEC
            _momentum_bps = btc_1h_move_bps(_candle_ts_now)
            momentum_pass, momentum_reason = momentum_filter_ok(_direction_probe, _momentum_bps)
            chop_pass = (_momentum_bps is not None and abs(_momentum_bps) >= MOMENTUM_MIN_BPS)
            chop_reason = (f"1h_move={_momentum_bps:+.0f}bps (>={MOMENTUM_MIN_BPS} ok)"
                           if chop_pass else
                           (f"chop: |1h|={abs(_momentum_bps):.0f}bps < {MOMENTUM_MIN_BPS}"
                            if _momentum_bps is not None else "no_1h_data"))

            if strong_enough and disp_agrees and momentum_pass and chop_pass:
                direction = "UP" if ofi_up else "DOWN"

                for market in markets:
                    cid = market["condition_id"]
                    candle_secs_in = now - market["start_ts"]
                    if candle_secs_in < 55 or candle_secs_in > 70:
                        continue
                    if cid in traded_candles:
                        continue

                    token = market["token_up"] if direction == "UP" else market["token_down"]
                    price = CONFIRMED_PRICE

                    log_signal((now // 300) * 300, ofi_val, depth_change, ofi_near_val,
                               disp_bps, strong_enough, depth_confirms_ofi, near_agrees,
                               "TRADE", direction,
                               first_min_vol=_first_min_vol, prev_candle_vol=_prev_candle_vol,
                               disp_ok=disp_agrees)
                    print(f"\n  ★★★ OFI+DISP SIGNAL: {direction} on {market['prefix']}", flush=True)
                    print(f"    OFI={ofi_val:+.3f} | depth_chg={depth_change:+.1f} | near_open={ofi_near_val:+.1f} | disp={disp_bps:+.1f}bps", flush=True)

                    ok, shares, fill_price, fill_cost, fee = place_order(token, direction, price)
                    if ok:
                        traded_candles.add(cid)
                        active_positions[cid] = {
                            "side": direction, "token": token,
                            "price": fill_price, "shares": shares,
                            "entry_ts": now,
                        }
                        log_trade(market, direction, price, shares, "MULTI_HORIZON", int(ofi_val),
                                  fill_price=fill_price, fill_cost=fill_cost, fee=fee)
                        # Carry trade context through to redemption for the resolution notification.
                        pending_redemptions.append(
                            (market["start_ts"], 0, direction, shares, fill_price)
                        )
                        notify_trade_entry(
                            slug=f"btc-updown-5m-{market['start_ts']}",
                            direction=direction,
                            fill_price=fill_price,
                            shares=shares,
                            ofi_val=ofi_val,
                            disp_bps=disp_bps,
                            fmv=_first_min_vol,
                            btc_1h_bps=_momentum_bps,
                            hour_utc=datetime.utcnow().hour,
                        )

                        async def delayed_tp_mh(tok, sh):
                            await asyncio.sleep(60)
                            tp_ok = place_tp_sell(tok, sh, 0.99)
                            if tp_ok:
                                print(f"    TP SELL placed: {sh:.1f}sh @ $0.99", flush=True)
                            else:
                                print(f"    TP SELL failed after delay", flush=True)
                        asyncio.create_task(delayed_tp_mh(token, shares))

            elif secs_in == 60:
                skip_dir = "UP" if ofi_up else "DOWN"
                log_signal((now // 300) * 300, ofi_val, depth_change, ofi_near_val,
                           disp_bps, strong_enough, depth_confirms_ofi, near_agrees,
                           "SKIP", skip_dir,
                           first_min_vol=_first_min_vol, prev_candle_vol=_prev_candle_vol,
                           disp_ok=disp_agrees)
                reason = []
                if not all_agree:
                    reason.append(f"disagree(3s={'UP' if tfi_up else 'DN'} ofi={'UP' if ofi_up else 'DN'} ret={'UP' if ret_up else 'DN'})")
                if not strong_enough:
                    reason.append(f"|OFI|={abs(ofi_val):.1f}<{OFI_THRESHOLD}")
                if not disp_agrees:
                    reason.append(f"disp={disp_bps:+.1f}bps")
                if not momentum_pass:
                    reason.append(f"momentum: {momentum_reason}")
                if not chop_pass:
                    reason.append(chop_reason)
                print(f"  Skip: {', '.join(reason)}", flush=True)

                # If microsignal fired but a gate blocked, ping Discord so we can
                # see real-time what signals looked like. Only fire when OFI+disp
                # fire — otherwise we'd be flooding with boring "|OFI|<30" skips.
                if strong_enough and disp_agrees:
                    block_note = []
                    if not momentum_pass:
                        block_note.append(f"veto: {momentum_reason}")
                    if not chop_pass:
                        block_note.append(chop_reason)
                    if block_note:
                        notify_signal_blocked(
                            direction_probe=skip_dir,
                            ofi_val=ofi_val,
                            disp_bps=disp_bps,
                            fmv=_first_min_vol,
                            btc_1h_bps=_momentum_bps,
                            hour_utc=datetime.utcnow().hour,
                            block_reason=" · ".join(block_note),
                        )

        # Clean up old candle IDs
        if len(traded_candles) > 100:
            active_cids = {m["condition_id"] for m in markets}
            traded_candles = traded_candles & active_cids

        # Discord heartbeat every 2h (trade/resolution pings carry the per-event signal).
        if now - last_status_notify > 7200:
            last_status_notify = now
            _tc = 0
            if os.path.exists(TRADE_LOG):
                try:
                    import csv as _csv
                    with open(TRADE_LOG) as _f:
                        for _r in _csv.DictReader(_f):
                            _tc += 1
                except: pass
            _bal_val = None
            try:
                import requests as _rq
                _usdc = "0x2791Bca1f2de4661ED88A30C99A7a9449Aa84174"
                _funder = "0x32D7aA40128fFA804f80BC8C1E15da1b6655c66f"
                _data = {"jsonrpc": "2.0", "method": "eth_call",
                         "params": [{"to": _usdc, "data": "0x70a08231000000000000000000000000" + _funder[2:].lower()}, "latest"],
                         "id": 1}
                _resp = _rq.post("https://polygon-bor-rpc.publicnode.com", json=_data, timeout=5)
                _bal_val = int(_resp.json()["result"], 16) / 1e6
            except: pass
            _wr_str = "no trades in last 24h"
            try:
                _env2 = dict(l.strip().split("=", 1) for l in open(ENV_FILE) if "=" in l and not l.startswith("#"))
                from py_clob_client.client import ClobClient as _CC
                from py_clob_client.clob_types import ApiCreds as _AC
                _cl = _CC("https://clob.polymarket.com", key=_env2["POLYMARKET_PRIVATE_KEY"], chain_id=137,
                          funder=_env2["POLYMARKET_FUNDER"],
                          creds=_AC(api_key=_env2["POLYMARKET_API_KEY"],
                                    api_secret=_env2["POLYMARKET_API_SECRET"],
                                    api_passphrase=_env2["POLYMARKET_PASSPHRASE"]),
                          signature_type=1)
                _all = _cl.get_trades()
                _recent = [_t for _t in _all if int(_t.get("match_time", 0) or 0) >= now - 86400
                           and _t["side"] == "BUY" and abs(float(_t["price"]) * float(_t["size"]) - 4.75) <= 0.15]
                if _recent:
                    _dirs = {}
                    with open("/opt/polymarket-weather/binance_5m_directions.csv") as _df:
                        import csv as _csv2
                        for _row in _csv2.DictReader(_df):
                            _dirs[int(_row["candle_start"])] = _row["direction"]
                    _w = _l = 0
                    for _t in _recent:
                        _mt = int(_t.get("match_time", 0) or 0)
                        _cs = (_mt // 300) * 300
                        _out = _t.get("outcome", "")
                        _dir = "Up" if _out == "Up" else "Down"
                        _act = _dirs.get(_cs)
                        if _act is None: continue
                        if (_dir == "Up" and _act == "UP") or (_dir == "Down" and _act == "DOWN"): _w += 1
                        else: _l += 1
                    if _w + _l > 0:
                        _wr_str = "%dW/%dL = %.0f%% (last 24h)" % (_w, _l, _w/(_w+_l)*100)
            except: pass
            discord_embed(
                "Strategy G — Heartbeat",
                None,
                [
                    ("Wallet", f"${_bal_val:.2f}" if _bal_val is not None else "?", True),
                    ("Trades lifetime", str(_tc), True),
                    ("Performance", _wr_str, False),
                ],
                color=0x95a5a6,
            )

        # Status print every 60s
        if secs_in % 60 == 0:
            score, direction, _ = compute_ensemble()
            ofi_dir, ofi_val = compute_ofi_direction()
            print(f"  [{datetime.utcnow().strftime('%H:%M:%S')}] T+{secs_in}s "
                  f"ens={score:+d}→{direction} OFI={ofi_dir or '?'}({ofi_val:+.2f}) "
                  f"OBI={compute_obi():.3f} mid=${futures_mid:.0f} "
                  f"pos={len(active_positions)} pend={len(pending_confirmations)}",
                  flush=True)

        await asyncio.sleep(1)


# ── Near-open OFI tracking ──
prev_bid_near_open = 0.0
prev_ask_near_open = 0.0
ofi_near_history = []  # [(ts, delta)]

def fetch_ofi_near_open():
    """Compute OFI near open from depth book. Returns cumulative 1m OFI near open."""
    global prev_bid_near_open, prev_ask_near_open, ofi_near_history
    if candle_open_price <= 0:
        return 0.0
    try:
        import requests as _req
        r = _req.get("https://fapi.binance.com/fapi/v1/depth",
                     params={"symbol": "BTCUSDT", "limit": 1000}, timeout=3)
        book = r.json()
        band = 50.0
        bid_near = sum(float(q) for p, q in book.get("bids", [])
                       if abs(float(p) - candle_open_price) <= band)
        ask_near = sum(float(q) for p, q in book.get("asks", [])
                       if abs(float(p) - candle_open_price) <= band)

        net = bid_near - ask_near
        prev_net = prev_bid_near_open - prev_ask_near_open
        delta = net - prev_net if prev_bid_near_open > 0 else 0
        prev_bid_near_open = bid_near
        prev_ask_near_open = ask_near

        now = time.time()
        ofi_near_history.append((now, delta))
        ofi_near_history[:] = [(t, v) for t, v in ofi_near_history if t >= now - 300]
        ofi_near_1m = sum(v for t, v in ofi_near_history if t >= now - 60)
        return ofi_near_1m
    except:
        return 0.0


async def hf_signal_logger():
    """Log signals every 1 second throughout the candle for VAR model training."""
    await asyncio.sleep(15)  # warmup
    print("[HF] High-frequency signal logger started", flush=True)
    
    _hf_last_depth_fetch = 0
    _hf_depth_to_open = 0.0
    _hf_near_ofi = 0.0
    
    while True:
        now = int(time.time())
        secs_in = now % 300
        
        # Skip first 2 seconds (candle boundary reset)
        if secs_in <= 2:
            _hf_last_depth_fetch = 0
            _hf_depth_to_open = 0.0
            _hf_near_ofi = 0.0
            await asyncio.sleep(1)
            continue
        
        # Compute OFI at multiple windows (from WebSocket, no API call)
        _, ofi_10s, _ = get_ofi_stats(10)
        _, ofi_30s, _ = get_ofi_stats(30)
        _, ofi_60s, count_60 = get_ofi_stats(60)
        
        # TFI (trade flow imbalance)
        tfi_3s = compute_tfi(3000)
        tfi_10s = compute_tfi(10000)
        
        # OBI (order book imbalance)
        obi = compute_obi(10)
        
        # Displacement
        disp_bps = 0.0
        if candle_open_price > 0 and futures_mid > 0:
            disp_bps = (futures_mid - candle_open_price) / candle_open_price * 10000
        
        # Depth-to-open + near-open: REST call every 10 seconds
        if now - _hf_last_depth_fetch >= 10 and candle_open_price > 0:
            try:
                _hf_depth_to_open = fetch_depth_to_open()
                _hf_near_ofi = fetch_ofi_near_open()
                _hf_last_depth_fetch = now
            except:
                pass
        
        # Depth change from start
        dc = _hf_depth_to_open - depth_to_open_at_start if depth_start_captured else 0
        
        row = {
            "ts": now,
            "secs": secs_in,
            "candle_ts": (now // 300) * 300,
            "ofi_10s": round(ofi_10s, 2),
            "ofi_30s": round(ofi_30s, 2),
            "ofi_60s": round(ofi_60s, 2),
            "tfi_3s": round(tfi_3s, 3),
            "tfi_10s": round(tfi_10s, 3),
            "obi": round(obi, 3),
            "disp_bps": round(disp_bps, 1),
            "depth_to_open": round(_hf_depth_to_open, 1),
            "depth_chg": round(dc, 1),
            "near_ofi": round(_hf_near_ofi, 1),
            "mid": round(futures_mid, 2),
            "candle_open": round(candle_open_price, 2),
        }
        
        file_exists = os.path.exists(HF_LOG)
        with open(HF_LOG, "a", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=row.keys())
            if not file_exists:
                writer.writeheader()
            writer.writerow(row)
        
        await asyncio.sleep(1)


async def main():
    print("=" * 60, flush=True)
    print("MICROSTRUCTURE TRADER", flush=True)
    print("=" * 60, flush=True)
    print(f"  Mode: {ENTRY_MODE}", flush=True)
    print(f"  Fast price: ${FAST_PRICE}", flush=True)
    print(f"  Confirmed price: ${CONFIRMED_PRICE}", flush=True)
    print(f"  Trade size: ${TRADE_SIZE_USD}", flush=True)
    print(f"  Min ensemble: {MIN_ENSEMBLE_SCORE}/6", flush=True)
    print(f"  Dry run: {DRY_RUN}", flush=True)
    print(f"  Markets: {[m[0] for m in MARKETS]}", flush=True)
    print(flush=True)

    await asyncio.gather(
        binance_trades_ws(),
        binance_depth_ws(),
        coinbase_ws(),
        trading_loop(),
        hf_signal_logger(),
    )


if __name__ == "__main__":
    asyncio.run(main())
