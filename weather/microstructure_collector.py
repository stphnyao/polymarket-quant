#!/usr/bin/env python3
"""
Microstructure feature collector for BTC 5-minute prediction.

Collects the theoretically grounded signal set:
  1. Order Book Imbalance (OBI) — Binance futures depth
  2. Signed order flow (futures TFI) — Binance futures aggTrades
  3. Cross-exchange lead-lag — Binance futures vs Coinbase spot
  4. Liquidation flow — Binance forceOrder
  5. VPIN (volume-synchronized probability of informed trading)
  6. Trade arrival rate acceleration
  7. Volume-price confirmation
  8. OI delta + funding rate (regime/crowding)

Logs features every 30 seconds (sub-candle resolution) for later analysis.
5-minute candle features computed at boundaries.

Run on VPS (Binance blocked locally).
"""
import asyncio
import json
import time
import csv
import os
import math
import websockets
import aiohttp
from collections import deque
from datetime import datetime, timezone

# ── Config ──
FUTURES_WS = "wss://fstream.binance.com/ws"
COINBASE_WS = "wss://ws-feed.exchange.coinbase.com"
FUTURES_REST = "https://fapi.binance.com"

TICK_LOG = "/opt/polymarket-weather/micro_ticks.csv"      # 30s resolution
DEPTH_LOG = "/opt/polymarket-weather/micro_depth.csv"
CLOB_BOOK_LOG = "/opt/polymarket-weather/micro_clob_book.csv"
CROSS_LOG = "/opt/polymarket-weather/micro_crosses.csv"
last_cross_side = None  # Track whether price is above or below candle open
GAMMA_BASE = "https://gamma-api.polymarket.com"
CLOB_BASE = "https://clob.polymarket.com"
DEPTH_REST_URL = "https://fapi.binance.com/fapi/v1/depth"
full_depth_book = {"bids": [], "asks": [], "ts": 0}
prev_bid_depth_near_open = 0.0
prev_ask_depth_near_open = 0.0
ofi_near_open_history = []  # [(ts, ofi_near_open_value)]
ofi_past_open_history = []  # [(ts, ofi_value)] for levels past the open
prev_bid_past_open = 0.0
prev_ask_past_open = 0.0
CANDLE_LOG = "/opt/polymarket-weather/micro_candles.csv"   # 5m resolution
BUCKET_SEC = 300

# ── Shared state ──
# Trade buffers (rolling 15 min)
futures_trades = deque(maxlen=500000)   # (ts_ms, price, qty, is_buy)
coinbase_trades = deque(maxlen=100000)  # (ts_ms, price, qty, is_buy)
liquidations = deque(maxlen=10000)      # (ts_ms, side, qty, price)

# Book state (updated every 100ms from WS)
futures_book = {"bids": [], "asks": [], "ts": 0}  # [(price, qty), ...]
coinbase_book = {"bids": [], "asks": [], "ts": 0}

# Price state
futures_mid = 0.0
coinbase_mid = 0.0
candle_open_cb = 0.0
prev_candle_open_cb = 0.0
candle_open_ts = 0

# REST state
oi_current = 0.0
oi_previous = 0.0
funding_rate = 0.0
ls_ratio = 1.0


# ── Feature computation ──

def compute_obi(book, levels=10):
    """Order book imbalance: bid_volume / (bid_volume + ask_volume) at top N levels."""
    bids = book.get("bids", [])[:levels]
    asks = book.get("asks", [])[:levels]
    bid_vol = sum(float(q) for _, q in bids)
    ask_vol = sum(float(q) for _, q in asks)
    total = bid_vol + ask_vol
    if total == 0:
        return 0.5
    return bid_vol / total


# ── Multi-Level OFI (Cont et al. 2014 + Xu et al. 2019) ──
# Track previous book state at each level for delta computation
_prev_book_levels = []  # [(bid_price, bid_qty, ask_price, ask_qty), ...] for each level
_MLOFI_LEVELS = 10

def compute_mlofi(book):
    """
    Multi-Level Order Flow Imbalance (Xu, Gould & Howison 2019).

    Computes OFI at each of the top N price levels independently.
    Returns: (ofi_l1, ofi_sum_10, ofi_depth_normalized, log_ofi, depth_at_best)

    Level-1 OFI follows Cont et al. (2014) exactly.
    Aggregated MLOFI sums across levels (simple sum — Ridge/PCA done at analysis time).
    Depth-normalized OFI divides by average depth at best bid+ask for stationarity.
    Log-OFI applies sign-preserving log transform per GOFI literature (85% R²).
    """
    global _prev_book_levels
    bids = book.get("bids", [])[:_MLOFI_LEVELS]
    asks = book.get("asks", [])[:_MLOFI_LEVELS]

    if len(bids) < _MLOFI_LEVELS or len(asks) < _MLOFI_LEVELS:
        return 0.0, 0.0, 0.0, 0.0, 0.0

    current_levels = []
    for i in range(_MLOFI_LEVELS):
        current_levels.append((
            float(bids[i][0]), float(bids[i][1]),
            float(asks[i][0]), float(asks[i][1]),
        ))

    if not _prev_book_levels:
        _prev_book_levels = current_levels
        return 0.0, 0.0, 0.0, 0.0, current_levels[0][1] + current_levels[0][3]

    # Compute OFI at each level
    level_ofis = []
    for i in range(_MLOFI_LEVELS):
        bp, bq, ap, aq = current_levels[i]
        pp, pq, pa, paq = _prev_book_levels[i]

        # Bid side
        if bp > pp:
            d_bid = bq
        elif bp == pp:
            d_bid = bq - pq
        else:
            d_bid = -pq

        # Ask side
        if ap < pa:
            d_ask = aq
        elif ap == pa:
            d_ask = aq - paq
        else:
            d_ask = -paq

        level_ofis.append(d_bid - d_ask)

    _prev_book_levels = current_levels

    ofi_l1 = level_ofis[0]
    ofi_sum = sum(level_ofis)

    # Depth at best bid + ask (for normalization)
    depth_best = current_levels[0][1] + current_levels[0][3]

    # Depth-normalized OFI (Cont et al. recommendation for stationarity)
    ofi_norm = ofi_sum / depth_best if depth_best > 0 else 0.0

    # Log-GOFI: sign-preserving log transform
    # log_ofi = sign(ofi) * log(1 + |ofi|)
    log_ofi = math.copysign(math.log1p(abs(ofi_sum)), ofi_sum) if ofi_sum != 0 else 0.0

    return ofi_l1, ofi_sum, ofi_norm, log_ofi, depth_best


# Accumulate OFI over time windows
_ofi_history = deque(maxlen=60000)  # ~100 min at 100ms updates (plenty for 5m windows)

def accumulate_ofi(ofi_l1, ofi_sum, ofi_norm):
    """Store OFI values with timestamp for windowed aggregation."""
    _ofi_history.append((time.time(), ofi_l1, ofi_sum, ofi_norm))

def get_ofi_stats(window_sec):
    """Aggregated OFI stats over last N seconds."""
    cutoff = time.time() - window_sec
    l1_sum = 0.0
    ml_sum = 0.0
    norm_sum = 0.0
    count = 0
    pos_count = 0
    abs_sum = 0.0
    for t, l1, ml, nm in _ofi_history:
        if t >= cutoff:
            l1_sum += l1
            ml_sum += ml
            norm_sum += nm
            abs_sum += abs(nm)
            count += 1
            if nm > 0:
                pos_count += 1
    return l1_sum, ml_sum, norm_sum, count

def get_ofi_ratio(window_sec):
    """OFI consistency ratio: fraction of ticks with positive OFI, and sum/abs_sum."""
    cutoff = time.time() - window_sec
    pos_count = 0
    neg_count = 0
    abs_sum = 0.0
    net_sum = 0.0
    for t, l1, ml, nm in _ofi_history:
        if t >= cutoff:
            if nm > 0:
                pos_count += 1
            elif nm < 0:
                neg_count += 1
            abs_sum += abs(nm)
            net_sum += nm
    total = pos_count + neg_count
    tick_ratio = pos_count / total if total > 0 else 0.5  # fraction of positive ticks
    consistency = net_sum / abs_sum if abs_sum > 0 else 0  # -1 to +1, how one-sided
    return tick_ratio, consistency, total


def compute_weighted_mid(book, levels=5):
    """Volume-weighted mid price vs simple mid."""
    bids = book.get("bids", [])[:levels]
    asks = book.get("asks", [])[:levels]
    if not bids or not asks:
        return 0, 0, 0

    best_bid = float(bids[0][0])
    best_ask = float(asks[0][0])
    simple_mid = (best_bid + best_ask) / 2

    bid_vol = sum(float(q) for _, q in bids)
    ask_vol = sum(float(q) for _, q in asks)

    if bid_vol + ask_vol == 0:
        return simple_mid, simple_mid, 0

    # Weighted mid: weighted toward the thicker side
    wmid = (best_bid * ask_vol + best_ask * bid_vol) / (bid_vol + ask_vol)
    displacement = (wmid - simple_mid) / simple_mid * 10000  # in bps

    return simple_mid, wmid, displacement


def compute_tfi(trades_buf, window_ms):
    """Trade flow imbalance over window."""
    now_ms = int(time.time() * 1000)
    cutoff = now_ms - window_ms

    buy_vol = 0.0
    sell_vol = 0.0
    for ts, p, q, is_buy in trades_buf:
        if ts < cutoff:
            continue
        notional = p * q
        if is_buy:
            buy_vol += notional
        else:
            sell_vol += notional

    total = buy_vol + sell_vol
    if total == 0:
        return 0.0, 0.0
    return (buy_vol - sell_vol) / total, total


def compute_vpin(trades_buf, bucket_volume, n_buckets=20):
    """
    Volume-synchronized probability of informed trading.
    Groups trades into fixed-volume buckets, measures buy/sell imbalance per bucket.
    """
    now_ms = int(time.time() * 1000)
    cutoff = now_ms - 900000  # last 15 min

    filtered = [(ts, p, q, ib) for ts, p, q, ib in trades_buf if ts >= cutoff]
    if not filtered:
        return 0.0

    # Build volume buckets
    buckets = []
    current_buy = 0.0
    current_sell = 0.0
    current_vol = 0.0

    for ts, p, q, ib in filtered:
        notional = p * q
        if ib:
            current_buy += notional
        else:
            current_sell += notional
        current_vol += notional

        if current_vol >= bucket_volume:
            buckets.append(abs(current_buy - current_sell) / current_vol)
            current_buy = 0.0
            current_sell = 0.0
            current_vol = 0.0

    if not buckets:
        return 0.0

    # VPIN = average absolute imbalance across buckets
    return sum(buckets[-n_buckets:]) / min(len(buckets), n_buckets)


def compute_trade_arrival_rate(trades_buf, window_ms=60000):
    """Trade count per second in window, and acceleration vs prior window."""
    now_ms = int(time.time() * 1000)

    count_current = sum(1 for ts, _, _, _ in trades_buf if ts >= now_ms - window_ms)
    count_prior = sum(1 for ts, _, _, _ in trades_buf
                      if now_ms - 2 * window_ms <= ts < now_ms - window_ms)

    rate_current = count_current / (window_ms / 1000)
    rate_prior = count_prior / (window_ms / 1000) if count_prior > 0 else rate_current

    acceleration = (rate_current - rate_prior) / rate_prior if rate_prior > 0 else 0

    return rate_current, acceleration


def compute_large_trade_imbalance(trades_buf, window_ms=300000, threshold=50000):
    """Net large trade imbalance (buy - sell) for trades > threshold USD."""
    now_ms = int(time.time() * 1000)
    cutoff = now_ms - window_ms

    large_buy = 0
    large_sell = 0
    for ts, p, q, ib in trades_buf:
        if ts < cutoff:
            continue
        if p * q > threshold:
            if ib:
                large_buy += 1
            else:
                large_sell += 1

    return large_buy - large_sell, large_buy, large_sell


def compute_cross_exchange_lag():
    """Price difference between Binance futures and Coinbase spot."""
    if futures_mid > 0 and coinbase_mid > 0:
        spread_bps = (futures_mid - coinbase_mid) / coinbase_mid * 10000
        return spread_bps
    return 0.0


def compute_net_liquidation(window_ms=300000):
    """Net liquidation pressure: short_liq_vol - long_liq_vol."""
    now_ms = int(time.time() * 1000)
    cutoff = now_ms - window_ms

    long_liq = 0.0  # SELL side = long liquidation
    short_liq = 0.0  # BUY side = short liquidation

    for ts, side, qty, price in liquidations:
        if ts < cutoff:
            continue
        vol = qty * price
        if side == "SELL":
            long_liq += vol
        else:
            short_liq += vol

    return short_liq - long_liq, long_liq, short_liq


def compute_book_slope(book, side="bid", levels=10):
    """Book depth slope — how quickly does depth thin out away from mid?
    Steep slope = depth concentrated at top (fragile).
    Flat slope = depth spread evenly (resilient)."""
    data = book.get("bids" if side == "bid" else "asks", [])[:levels]
    if len(data) < 3:
        return 0.0
    qtys = [float(q) for _, q in data]
    total = sum(qtys)
    if total == 0:
        return 0.0
    # Fraction of total depth in top 3 levels
    top3_frac = sum(qtys[:3]) / total
    return top3_frac


def compute_spread_and_depth(book):
    """Spread in bps + depth at multiple levels."""
    bids = book.get("bids", [])
    asks = book.get("asks", [])
    if not bids or not asks:
        return 0, 0, 0, 0

    best_bid = float(bids[0][0])
    best_ask = float(asks[0][0])
    mid = (best_bid + best_ask) / 2
    spread_bps = (best_ask - best_bid) / mid * 10000 if mid > 0 else 0

    # Depth within 0.01% of mid (tight), 0.05% (medium), 0.1% (wide)
    bid_depth_tight = sum(float(q) for p, q in bids if float(p) >= mid * 0.9999)
    ask_depth_tight = sum(float(q) for p, q in asks if float(p) <= mid * 1.0001)
    bid_depth_wide = sum(float(q) for p, q in bids[:10])
    ask_depth_wide = sum(float(q) for p, q in asks[:10])

    return spread_bps, bid_depth_tight, ask_depth_tight, bid_depth_wide - ask_depth_wide


def compute_momentum_features():
    """Multi-timeframe price momentum from futures trades."""
    now_ms = int(time.time() * 1000)

    def avg_price_in_window(start_ms, end_ms):
        prices = [p for ts, p, q, ib in futures_trades if start_ms <= ts <= end_ms]
        return sum(prices) / len(prices) if prices else 0

    p_now = futures_mid
    p_1s = avg_price_in_window(now_ms - 1500, now_ms - 500)
    p_3s = avg_price_in_window(now_ms - 3500, now_ms - 2500)
    p_5s = avg_price_in_window(now_ms - 5000, now_ms - 3000)
    p_15s = avg_price_in_window(now_ms - 15000, now_ms - 10000)
    p_30s = avg_price_in_window(now_ms - 30000, now_ms - 25000)
    p_1m = avg_price_in_window(now_ms - 60000, now_ms - 55000)
    p_5m = avg_price_in_window(now_ms - 300000, now_ms - 295000)
    p_15m = avg_price_in_window(now_ms - 900000, now_ms - 895000)

    def ret(p_old):
        return (p_now - p_old) / p_old * 10000 if p_old > 0 else 0  # bps

    return ret(p_1s), ret(p_3s), ret(p_5s), ret(p_15s), ret(p_30s), ret(p_1m), ret(p_5m), ret(p_15m)


def compute_trade_intensity():
    """Trade count and volume in very short windows (1s, 3s, 5s) for burst detection."""
    now_ms = int(time.time() * 1000)
    counts = {}
    volumes = {}
    buy_vols = {}

    for window_ms, label in [(1000, "1s"), (3000, "3s"), (5000, "5s"), (10000, "10s")]:
        cutoff = now_ms - window_ms
        c = 0
        v = 0.0
        bv = 0.0
        for ts, p, q, ib in futures_trades:
            if ts >= cutoff:
                c += 1
                notional = p * q
                v += notional
                if ib:
                    bv += notional
        counts[label] = c
        volumes[label] = v
        buy_vols[label] = bv

    # TFI at ultra-short windows
    tfi_3s = (2 * buy_vols["3s"] / volumes["3s"] - 1) if volumes["3s"] > 0 else 0
    tfi_5s = (2 * buy_vols["5s"] / volumes["5s"] - 1) if volumes["5s"] > 0 else 0
    tfi_10s = (2 * buy_vols["10s"] / volumes["10s"] - 1) if volumes["10s"] > 0 else 0

    return counts, volumes, tfi_3s, tfi_5s, tfi_10s


def compute_all_features():
    """Compute full feature vector."""
    # Order book
    fut_obi = compute_obi(futures_book, levels=10)
    _, _, fut_wmid_disp = compute_weighted_mid(futures_book, levels=5)

    # Multi-level OFI (Cont et al. 2014 + Xu et al. 2019)
    ofi_l1_now, ofi_ml_now, ofi_norm_now, ofi_log_now, depth_best = compute_mlofi(futures_book)

    # Windowed aggregations
    ofi_l1_30s, ofi_ml_30s, ofi_norm_30s, _ = get_ofi_stats(30)
    ofi_l1_1m, ofi_ml_1m, ofi_norm_1m, _ = get_ofi_stats(60)
    ofi_l1_5m, ofi_ml_5m, ofi_norm_5m, ofi_count_5m = get_ofi_stats(300)

    # Book structure
    bid_slope = compute_book_slope(futures_book, "bid", 10)
    ask_slope = compute_book_slope(futures_book, "ask", 10)
    spread_bps, bid_depth_tight, ask_depth_tight, depth_asym = compute_spread_and_depth(futures_book)

    # Multi-timeframe momentum (bps)
    ret_1s, ret_3s, ret_5s, ret_15s, ret_30s, ret_1m, ret_5m, ret_15m = compute_momentum_features()

    # Ultra-short trade intensity
    intensity_counts, intensity_vols, tfi_3s, tfi_5s, tfi_10s = compute_trade_intensity()

    # Trade flow
    fut_tfi_1m, fut_vol_1m = compute_tfi(futures_trades, 60000)
    fut_tfi_5m, fut_vol_5m = compute_tfi(futures_trades, 300000)
    spot_tfi_1m, spot_vol_1m = compute_tfi(coinbase_trades, 60000)

    # VPIN (bucket = $1M notional)
    vpin = compute_vpin(futures_trades, bucket_volume=1_000_000)

    # Trade arrival
    arrival_rate, arrival_accel = compute_trade_arrival_rate(futures_trades, 60000)

    # Large trades
    large_imb, large_buys, large_sells = compute_large_trade_imbalance(futures_trades)

    # Cross-exchange
    cross_spread_bps = compute_cross_exchange_lag()

    # Liquidations
    net_liq, long_liq, short_liq = compute_net_liquidation()

    # OI delta
    oi_delta = (oi_current - oi_previous) / oi_previous * 100 if oi_previous > 0 else 0

    # Candle state
    if candle_open_cb > 0 and coinbase_mid > 0:
        lead_pct = (coinbase_mid - candle_open_cb) / candle_open_cb * 100
    else:
        lead_pct = 0

    now = int(time.time())
    secs_in_candle = now % BUCKET_SEC

    return {
        "timestamp": datetime.utcnow().strftime("%Y-%m-%d %H:%M:%S"),
        "ts": now,
        "secs_in_candle": secs_in_candle,
        # Order book
        "fut_obi_10": round(fut_obi, 4),
        "fut_wmid_disp_bps": round(fut_wmid_disp, 2),
        "depth_best": round(depth_best, 3),
        # Book structure
        "bid_slope": round(bid_slope, 3),
        "ask_slope": round(ask_slope, 3),
        "spread_bps": round(spread_bps, 2),
        "depth_asym": round(depth_asym, 3),
        # Multi-timeframe momentum (bps)
        "ret_1s": round(ret_1s, 2),
        "ret_3s": round(ret_3s, 2),
        "ret_5s": round(ret_5s, 2),
        "ret_15s": round(ret_15s, 2),
        "ret_30s": round(ret_30s, 2),
        "ret_1m": round(ret_1m, 2),
        "ret_5m": round(ret_5m, 2),
        "ret_15m": round(ret_15m, 2),
        # Ultra-short trade intensity
        "trades_3s": intensity_counts.get("3s", 0),
        "trades_5s": intensity_counts.get("5s", 0),
        "trades_10s": intensity_counts.get("10s", 0),
        "vol_3s": round(intensity_vols.get("3s", 0), 0),
        "vol_5s": round(intensity_vols.get("5s", 0), 0),
        "tfi_3s": round(tfi_3s, 4),
        "tfi_5s": round(tfi_5s, 4),
        "tfi_10s": round(tfi_10s, 4),
        # L1 OFI (Cont et al.)
        "ofi_l1_30s": round(ofi_l1_30s, 3),
        "ofi_l1_1m": round(ofi_l1_1m, 3),
        "ofi_l1_5m": round(ofi_l1_5m, 3),
        # Multi-level OFI (Xu et al. — 10 levels summed)
        "ofi_ml_30s": round(ofi_ml_30s, 3),
        "ofi_ml_1m": round(ofi_ml_1m, 3),
        "ofi_ml_5m": round(ofi_ml_5m, 3),
        # Depth-normalized OFI (stationary version)
        "ofi_norm_1m": round(ofi_norm_1m, 4),
        "ofi_norm_5m": round(ofi_norm_5m, 4),
        # Log-GOFI (sign-preserving log, 85% R² per literature)
        "ofi_log_now": round(ofi_log_now, 4),
        # Trade flow
        "fut_tfi_1m": round(fut_tfi_1m, 4),
        "fut_tfi_5m": round(fut_tfi_5m, 4),
        "spot_tfi_1m": round(spot_tfi_1m, 4),
        "fut_vol_1m": round(fut_vol_1m, 0),
        "fut_vol_5m": round(fut_vol_5m, 0),
        # VPIN
        "vpin": round(vpin, 4),
        # Trade arrival
        "arrival_rate": round(arrival_rate, 2),
        "arrival_accel": round(arrival_accel, 4),
        # Large trades
        "large_imbalance": large_imb,
        # Cross-exchange
        "cross_spread_bps": round(cross_spread_bps, 2),
        # Liquidations
        "net_liq": round(net_liq, 0),
        # OI + funding
        "oi_delta_pct": round(oi_delta, 4),
        "funding_rate": funding_rate,
        "ls_ratio": ls_ratio,
        # Price state
        "futures_mid": round(futures_mid, 2),
        "coinbase_mid": round(coinbase_mid, 2),
        "candle_open": round(candle_open_cb, 2),
        "lead_pct": round(lead_pct, 4),
    }


# ── WebSocket handlers ──

async def binance_futures_trades_ws():
    """Binance futures aggTrades + forceOrder."""
    streams = "btcusdt@aggTrade/btcusdt@forceOrder"
    url = f"{FUTURES_WS}/{streams}"

    while True:
        try:
            async with websockets.connect(url, ping_interval=20) as ws:
                print("[BIN-TRADES] connected", flush=True)
                async for msg in ws:
                    data = json.loads(msg)
                    event = data.get("e", "")

                    if event == "aggTrade":
                        global futures_mid
                        ts = int(data["T"])
                        price = float(data["p"])
                        qty = float(data["q"])
                        is_buy = not data["m"]
                        futures_trades.append((ts, price, qty, is_buy))
                        futures_mid = price

                    elif event == "forceOrder":
                        o = data["o"]
                        ts = int(o["T"])
                        side = o["S"]
                        qty = float(o["q"])
                        price = float(o["p"])
                        liquidations.append((ts, side, qty, price))

        except Exception as e:
            print(f"[BIN-TRADES] error: {e}, reconnecting...", flush=True)
            await asyncio.sleep(1)


async def binance_depth_ws():
    """Binance futures depth (top 20 levels, 100ms updates)."""
    url = f"{FUTURES_WS}/btcusdt@depth20@100ms"

    while True:
        try:
            async with websockets.connect(url, ping_interval=20) as ws:
                print("[BIN-DEPTH] connected", flush=True)
                async for msg in ws:
                    data = json.loads(msg)
                    futures_book["bids"] = data.get("b", [])
                    futures_book["asks"] = data.get("a", [])
                    futures_book["ts"] = int(time.time() * 1000)

                    # Compute multi-level OFI on every depth update
                    ofi_l1, ofi_sum, ofi_norm, _, _ = compute_mlofi(futures_book)
                    accumulate_ofi(ofi_l1, ofi_sum, ofi_norm)

        except Exception as e:
            print(f"[BIN-DEPTH] error: {e}, reconnecting...", flush=True)
            await asyncio.sleep(1)


async def coinbase_ws():
    """Coinbase ticker + matches for spot price and trade flow."""
    while True:
        try:
            async with websockets.connect(COINBASE_WS, ping_interval=20) as ws:
                sub = {
                    "type": "subscribe",
                    "channels": [
                        {"name": "ticker", "product_ids": ["BTC-USD"]},
                        {"name": "matches", "product_ids": ["BTC-USD"]},
                    ],
                }
                await ws.send(json.dumps(sub))
                print("[COINBASE] connected", flush=True)

                async for msg in ws:
                    data = json.loads(msg)
                    global coinbase_mid, candle_open_cb, candle_open_ts

                    if data.get("type") == "ticker":
                        price = float(data.get("price", 0))
                        if price > 0:
                            coinbase_mid = price
                            # Update candle open at boundary
                            now = int(time.time())
                            bucket = (now // BUCKET_SEC) * BUCKET_SEC
                            if bucket != candle_open_ts:
                                prev_candle_open_cb = candle_open_cb
                                candle_open_cb = price
                                candle_open_ts = bucket

                    elif data.get("type") in ("match", "last_match"):
                        try:
                            ts = int(time.time() * 1000)
                            price = float(data["price"])
                            size = float(data["size"])
                            is_buy = data.get("side") == "sell"  # taker side
                            coinbase_trades.append((ts, price, size, is_buy))
                        except:
                            pass

        except Exception as e:
            print(f"[COINBASE] error: {e}, reconnecting...", flush=True)
            await asyncio.sleep(1)


async def poll_rest():
    """Poll Binance REST for OI, funding, L/S ratio every 60s."""
    global oi_current, oi_previous, funding_rate, ls_ratio

    async with aiohttp.ClientSession() as session:
        while True:
            try:
                async with session.get(f"{FUTURES_REST}/fapi/v1/openInterest",
                                      params={"symbol": "BTCUSDT"}) as r:
                    data = await r.json()
                    oi_previous = oi_current
                    oi_current = float(data.get("openInterest", 0))

                async with session.get(f"{FUTURES_REST}/fapi/v1/premiumIndex",
                                      params={"symbol": "BTCUSDT"}) as r:
                    data = await r.json()
                    funding_rate = float(data.get("lastFundingRate", 0))

                async with session.get(
                    f"{FUTURES_REST}/futures/data/topLongShortPositionRatio",
                    params={"symbol": "BTCUSDT", "period": "5m", "limit": 1}
                ) as r:
                    data = await r.json()
                    if data:
                        ls_ratio = float(data[0].get("longShortRatio", 1.0))

            except Exception as e:
                print(f"[REST] error: {e}", flush=True)

            await asyncio.sleep(60)


OPEN_LOG = "/opt/polymarket-weather/micro_open.csv"  # High-res first 30s of each candle

async def tick_logger():
    """Log features every 30 seconds (normal), every 2s for first 30s of candle."""
    await asyncio.sleep(10)  # warmup
    print("[TICK] starting adaptive-rate feature logging", flush=True)

    while True:
        now = int(time.time())
        secs_in = now % BUCKET_SEC

        features = compute_all_features()

        # ── Cross event detection ──
        global last_cross_side
        if candle_open_cb > 0 and coinbase_mid > 0:
            current_side = "ABOVE" if coinbase_mid >= candle_open_cb else "BELOW"
            if last_cross_side is not None and current_side != last_cross_side:
                cross_type = "CROSS_UP" if current_side == "ABOVE" else "CROSS_DOWN"
                disp = (coinbase_mid - candle_open_cb) / candle_open_cb * 10000
                cross_secs = int(time.time()) % BUCKET_SEC

                cross_row = {
                    "timestamp": time.strftime("%Y-%m-%d %H:%M:%S", time.gmtime()),
                    "ts": int(time.time()),
                    "secs_in_candle": cross_secs,
                    "event": cross_type,
                    "coinbase_mid": round(coinbase_mid, 2),
                    "candle_open": round(candle_open_cb, 2),
                    "disp_bps": round(disp, 2),
                    "futures_mid": round(futures_mid, 2) if futures_mid > 0 else 0,
                    "ofi_norm_1m": round(get_ofi_stats(60)[2], 3),
                    "ofi_ml_1m": round(get_ofi_stats(60)[1], 3),
                    "tfi_3s": features.get("tfi_3s", 0),
                }

                cross_exists = os.path.exists(CROSS_LOG)
                with open(CROSS_LOG, "a", newline="") as cf:
                    writer = csv.DictWriter(cf, fieldnames=cross_row.keys())
                    if not cross_exists:
                        writer.writeheader()
                    writer.writerow(cross_row)

                print(f"  *** {cross_type} at T+{cross_secs}s  mid=${coinbase_mid:.2f} open=${candle_open_cb:.2f} disp={disp:+.1f}bps", flush=True)

            last_cross_side = current_side

        # Reset cross tracking at candle boundary
        if secs_in <= 2:
            last_cross_side = None

        # Log to main tick file at 30s intervals (widened window to avoid drift misses)
        if secs_in % 30 < 5:
            file_exists = os.path.exists(TICK_LOG)
            with open(TICK_LOG, "a", newline="") as f:
                writer = csv.DictWriter(f, fieldnames=features.keys())
                if not file_exists:
                    writer.writeheader()
                writer.writerow(features)

        # High-frequency logging for LAST 30s + FIRST 30s of each candle (every 2s)
        # This captures the decision window: pre-candle flow + immediate execution
        if secs_in <= 30 or secs_in >= 240:
            file_exists = os.path.exists(OPEN_LOG)
            with open(OPEN_LOG, "a", newline="") as f:
                writer = csv.DictWriter(f, fieldnames=features.keys())
                if not file_exists:
                    writer.writeheader()
                writer.writerow(features)

        # Print summary
        rate = "2s*" if (secs_in <= 30 or secs_in >= 240) else "30s"
        print(f"  [{features['timestamp']}] ({rate}) T+{secs_in}s "
              f"OBI={features['fut_obi_10']:.3f} "
              f"OFIn={features['ofi_norm_1m']:+.3f} "
              f"TFI={features['fut_tfi_1m']:+.3f} "
              f"xSpr={features['cross_spread_bps']:+.1f}bp "
              f"CB=${features['coinbase_mid']:.0f} "
              f"lead={features['lead_pct']:+.3f}%",
              flush=True)

        # Sleep strategy: 1s during first/last 30s, target 30s marks otherwise
        # Key: wake up ~1s BEFORE each 30s mark to avoid missing the window
        if secs_in <= 30 or secs_in >= 240:
            await asyncio.sleep(1)
        else:
            candle_start = (now // BUCKET_SEC) * BUCKET_SEC
            endgame_start = candle_start + 240
            # Target: wake up 1s before next 30s mark
            next_30 = ((now // 30) + 1) * 30
            target = next_30 - 1  # 1s early to ensure we hit the window
            if now < endgame_start:
                wait = min(target, endgame_start) - now
            else:
                next_candle = candle_start + BUCKET_SEC
                wait = min(target, next_candle) - now
            await asyncio.sleep(max(wait, 1))


async def candle_logger():
    """Log 5-minute candle features at boundaries."""
    while True:
        now = int(time.time())
        next_boundary = ((now // BUCKET_SEC) + 1) * BUCKET_SEC
        wait = next_boundary - now + 3  # 3s after boundary
        await asyncio.sleep(wait)

        features = compute_all_features()

        # Add candle resolution (from previous candle)
        # Use prev_candle_open_cb: the open of the COMPLETED candle
        features["candle_direction"] = 1 if coinbase_mid >= prev_candle_open_cb else 0 if prev_candle_open_cb > 0 else -1

        file_exists = os.path.exists(CANDLE_LOG)
        with open(CANDLE_LOG, "a", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=features.keys())
            if not file_exists:
                writer.writeheader()
            writer.writerow(features)

        print(f"\n  === CANDLE BOUNDARY === dir={'UP' if features['candle_direction'] else 'DN'} "
              f"lead={features['lead_pct']:+.3f}%\n", flush=True)



async def full_depth_poller():
    """Poll full order book depth (1000 levels) every 5 seconds."""
    import aiohttp
    global full_depth_book
    print(f"[FULL-DEPTH] starting, logging to {DEPTH_LOG}", flush=True)

    async with aiohttp.ClientSession() as session:
        while True:
            try:
                now = int(time.time())
                secs_in = now % BUCKET_SEC

                # Only poll during interesting times: T+50 to T+70 (around signal time)
                # and T-10 to T+10 (candle boundary)
                in_signal_window = True  # Poll throughout entire candle
                at_boundary = False  # Covered by in_signal_window

                if in_signal_window or at_boundary:
                    async with session.get(
                        DEPTH_REST_URL,
                        params={"symbol": "BTCUSDT", "limit": 1000},
                        timeout=aiohttp.ClientTimeout(total=3)
                    ) as resp:
                        data = await resp.json()
                        bids = data.get("bids", [])
                        asks = data.get("asks", [])
                        full_depth_book = {"bids": bids, "asks": asks, "ts": now}

                        # Compute depth features relative to candle open
                        if candle_open_cb > 0 and bids and asks:
                            mid = (float(bids[0][0]) + float(asks[0][0])) / 2

                            # Total bid depth from mid down to candle open
                            bid_depth_to_open = 0.0
                            ask_depth_to_open = 0.0
                            total_bid_depth = 0.0
                            total_ask_depth = 0.0

                            for price_str, qty_str in bids:
                                p, q = float(price_str), float(qty_str)
                                total_bid_depth += q
                                if p >= candle_open_cb:
                                    bid_depth_to_open += q

                            for price_str, qty_str in asks:
                                p, q = float(price_str), float(qty_str)
                                total_ask_depth += q
                                if p <= candle_open_cb:
                                    ask_depth_to_open += q

                            disp_usd = mid - candle_open_cb
                            disp_bps = disp_usd / candle_open_cb * 10000 if candle_open_cb > 0 else 0

                            # === PAST-OPEN DEPTH (breach zone analysis) ===
                            # Depth in bands just past the candle open price
                            # "Past open" = further from current price, beyond the open
                            open_price = candle_open_cb
                            bid_past_5bps = 0.0   # bids within 5bps below open
                            bid_past_10bps = 0.0  # bids within 10bps below open
                            bid_past_20bps = 0.0  # bids within 20bps below open
                            ask_past_5bps = 0.0   # asks within 5bps above open
                            ask_past_10bps = 0.0  # asks within 10bps above open
                            ask_past_20bps = 0.0  # asks within 20bps above open

                            bps_5 = open_price * 0.0005   # ~$35 at $71k
                            bps_10 = open_price * 0.001    # ~$71
                            bps_20 = open_price * 0.002    # ~$142

                            for price_str, qty_str in bids:
                                p, q = float(price_str), float(qty_str)
                                if p < open_price:  # below open
                                    dist = open_price - p
                                    if dist <= bps_5: bid_past_5bps += q
                                    if dist <= bps_10: bid_past_10bps += q
                                    if dist <= bps_20: bid_past_20bps += q

                            for price_str, qty_str in asks:
                                p, q = float(price_str), float(qty_str)
                                if p > open_price:  # above open
                                    dist = p - open_price
                                    if dist <= bps_5: ask_past_5bps += q
                                    if dist <= bps_10: ask_past_10bps += q
                                    if dist <= bps_20: ask_past_20bps += q

                            # OFI past open: change in (bid_past - ask_past) at 10bps band
                            global prev_bid_past_open, prev_ask_past_open, ofi_past_open_history
                            net_past = bid_past_10bps - ask_past_10bps
                            prev_net_past = prev_bid_past_open - prev_ask_past_open
                            ofi_past = net_past - prev_net_past if prev_bid_past_open > 0 else 0
                            prev_bid_past_open = bid_past_10bps
                            prev_ask_past_open = ask_past_10bps
                            ofi_past_open_history.append((now, ofi_past))
                            ofi_past_open_history = [(t, v) for t, v in ofi_past_open_history if t >= now - 300]
                            ofi_past_30s = sum(v for t, v in ofi_past_open_history if t >= now - 30)
                            ofi_past_1m = sum(v for t, v in ofi_past_open_history if t >= now - 60)

                            # Compute depth NEAR the candle open (within )
                            band = 50.0
                            bid_near = sum(float(q) for p_str, q in bids if abs(float(p_str) - open_price) <= band)
                            ask_near = sum(float(q) for p_str, q in asks if abs(float(p_str) - open_price) <= band)

                            # OFI near open = change in (bid_near - ask_near)
                            global prev_bid_depth_near_open, prev_ask_depth_near_open, ofi_near_open_history
                            net_near = bid_near - ask_near
                            prev_net = prev_bid_depth_near_open - prev_ask_depth_near_open
                            ofi_near = net_near - prev_net if prev_bid_depth_near_open > 0 else 0
                            prev_bid_depth_near_open = bid_near
                            prev_ask_depth_near_open = ask_near
                            ofi_near_open_history.append((now, ofi_near))
                            ofi_near_open_history = [(t, v) for t, v in ofi_near_open_history if t >= now - 300]
                            ofi_near_30s = sum(v for t, v in ofi_near_open_history if t >= now - 30)
                            ofi_near_1m = sum(v for t, v in ofi_near_open_history if t >= now - 60)
                            bid_ask_ratio_near = bid_near / (bid_near + ask_near) if (bid_near + ask_near) > 0 else 0.5

                            # Log depth snapshot
                            row = {
                                "timestamp": time.strftime("%Y-%m-%d %H:%M:%S", time.gmtime(now)),
                                "ts": now,
                                "secs_in_candle": secs_in,
                                "mid": round(mid, 2),
                                "candle_open": round(candle_open_cb, 2),
                                "disp_bps": round(disp_bps, 2),
                                "bid_depth_to_open": round(bid_depth_to_open, 3),
                                "ask_depth_to_open": round(ask_depth_to_open, 3),
                                "total_bid_depth": round(total_bid_depth, 3),
                                "total_ask_depth": round(total_ask_depth, 3),
                                "bid_levels": len(bids),
                                "ask_levels": len(asks),
                                "depth_ratio_to_open": round(bid_depth_to_open / ask_depth_to_open if ask_depth_to_open > 0 else 0, 4),
                                "bid_near_open": round(bid_near, 3),
                                "ask_near_open": round(ask_near, 3),
                                "bid_ask_ratio_near": round(bid_ask_ratio_near, 4),
                                "ofi_near_open": round(ofi_near, 3),
                                "ofi_near_30s": round(ofi_near_30s, 3),
                                "ofi_near_1m": round(ofi_near_1m, 3),
                                "bid_past_5bps": round(bid_past_5bps, 3),
                                "ask_past_5bps": round(ask_past_5bps, 3),
                                "bid_past_10bps": round(bid_past_10bps, 3),
                                "ask_past_10bps": round(ask_past_10bps, 3),
                                "bid_past_20bps": round(bid_past_20bps, 3),
                                "ask_past_20bps": round(ask_past_20bps, 3),
                                "ofi_past_open": round(ofi_past, 3),
                                "ofi_past_30s": round(ofi_past_30s, 3),
                                "ofi_past_1m": round(ofi_past_1m, 3),
                                "microprice": 0,
                                "vamp_5": 0,
                                "vamp_10": 0,
                                "vamp_50": 0,
                                "vamp_100": 0,
                                "vamp_500": 0,
                                "imbalance_l1": 0,
                                "imbalance_l10": 0,
                                "imbalance_l100": 0,
                                "imbalance_l500": 0,
                            }

                            # Compute micro-price and VAMP from raw book
                            try:
                                bid_list = [(float(p), float(q)) for p, q in bids]
                                ask_list = [(float(p), float(q)) for p, q in asks]

                                if bid_list and ask_list:
                                    b0p, b0q = bid_list[0]
                                    a0p, a0q = ask_list[0]
                                    spread = a0p - b0p

                                    # Micro-price (Stoikov)
                                    if b0q + a0q > 0:
                                        imb = (b0q - a0q) / (b0q + a0q)
                                        row["microprice"] = round(mid + spread * imb, 2)
                                        row["imbalance_l1"] = round(imb, 4)

                                    # VAMP at different depths
                                    for levels, key in [(5,"vamp_5"),(10,"vamp_10"),(50,"vamp_50"),(100,"vamp_100"),(500,"vamp_500")]:
                                        bl = bid_list[:levels]
                                        al = ask_list[:levels]
                                        bq = sum(q for _,q in bl)
                                        aq = sum(q for _,q in al)
                                        if bq > 0 and aq > 0:
                                            bvwap = sum(p*q for p,q in bl) / bq
                                            avwap = sum(p*q for p,q in al) / aq
                                            row[key] = round((bvwap * aq + avwap * bq) / (bq + aq), 2)

                                    # Depth imbalance at different levels
                                    for levels, key in [(10,"imbalance_l10"),(100,"imbalance_l100"),(500,"imbalance_l500")]:
                                        bq = sum(q for _,q in bid_list[:levels])
                                        aq = sum(q for _,q in ask_list[:levels])
                                        if bq + aq > 0:
                                            row[key] = round((bq - aq) / (bq + aq), 4)
                            except:
                                pass

                            # === ACADEMIC RESEARCH SIGNALS ===
                            range_size = abs(mid - open_price) if open_price > 0 else 0

                            # 1. Bid/Ask slope (steepness of depth accumulation)
                            #    Steep slope = thin, volatile. Gentle slope = deep, stable.
                            def compute_slope(orders, levels=20):
                                if len(orders) < 2:
                                    return 0
                                subset = orders[:levels]
                                prices = [float(p) for p, q in subset]
                                cum_depth = []
                                running = 0
                                for p, q in subset:
                                    running += float(q)
                                    cum_depth.append(running)
                                if len(prices) < 2 or (max(prices) - min(prices)) == 0:
                                    return 0
                                return cum_depth[-1] / abs(prices[-1] - prices[0])

                            bid_slope_20 = compute_slope(bids, 20)
                            ask_slope_20 = compute_slope(asks, 20)
                            slope_ratio = bid_slope_20 / ask_slope_20 if ask_slope_20 > 0 else 1.0

                            # 2. Order persistence / cancellation proxy
                            #    Compare current depth to previous snapshot
                            #    High change = lots of cancellations/additions = flickering
                            #    Low change = stable orders = real barrier
                            prev_total = prev_bid_depth_near_open + prev_ask_depth_near_open
                            curr_total = bid_near + ask_near
                            if prev_total > 0:
                                depth_churn = abs(curr_total - prev_total) / prev_total
                            else:
                                depth_churn = 0

                            # 3. Strike-specific imbalance (depth within $10 of open)
                            tight_band = 10.0
                            bids_at_strike = sum(float(q) for p_str, q in bids
                                                if abs(float(p_str) - open_price) <= tight_band)
                            asks_at_strike = sum(float(q) for p_str, q in asks
                                                if abs(float(p_str) - open_price) <= tight_band)
                            strike_total = bids_at_strike + asks_at_strike
                            strike_imbalance = (bids_at_strike - asks_at_strike) / strike_total if strike_total > 0 else 0

                            # 4. Depth acceleration (compare last 2 snapshots of wall depth)
                            #    Uses ofi_near_open_history which tracks changes
                            recent_ofi = [v for t, v in ofi_near_open_history if t >= now - 10]
                            older_ofi = [v for t, v in ofi_near_open_history if now - 30 <= t < now - 10]
                            accel_recent = sum(recent_ofi) if recent_ofi else 0
                            accel_older = sum(older_ofi) if older_ofi else 0
                            depth_acceleration = accel_recent - accel_older

                            # 5. Multi-level OFI weighted by distance to open
                            #    Orders closer to open matter more
                            weighted_ofi = 0
                            if range_size > 5:
                                for p_str, q in bids:
                                    p = float(p_str)
                                    dist = abs(p - open_price)
                                    if dist < range_size:
                                        weight = 1.0 - (dist / range_size)
                                        weighted_ofi += float(q) * weight
                                for p_str, q in asks:
                                    p = float(p_str)
                                    dist = abs(p - open_price)
                                    if dist < range_size:
                                        weight = 1.0 - (dist / range_size)
                                        weighted_ofi -= float(q) * weight

                            # Add to row
                            row["bid_slope_20"] = round(bid_slope_20, 2)
                            row["ask_slope_20"] = round(ask_slope_20, 2)
                            row["slope_ratio"] = round(slope_ratio, 4)
                            row["depth_churn"] = round(depth_churn, 4)
                            row["strike_imb"] = round(strike_imbalance, 4)
                            row["bids_at_strike"] = round(bids_at_strike, 2)
                            row["asks_at_strike"] = round(asks_at_strike, 2)
                            row["depth_accel"] = round(depth_acceleration, 2)
                            row["weighted_ofi_open"] = round(weighted_ofi, 2)

                            # Book shape between price and open
                            range_size = abs(mid - open_price)
                            if range_size > 5:  # at least $5 gap
                                if mid < open_price:
                                    # Price below open: measure asks between price and open
                                    wall_orders = [(float(p), float(q)) for p, q in asks if float(p) <= open_price]
                                    side_label = "ask"
                                else:
                                    # Price above open: measure bids between open and price
                                    wall_orders = [(float(p), float(q)) for p, q in bids if float(p) >= open_price]
                                    side_label = "bid"

                                total_wall = sum(q for _, q in wall_orders)

                                # Quartile depth (0-25%, 25-50%, 50-75%, 75-100% of distance to open)
                                q1 = q2 = q3 = q4 = 0
                                for p, q in wall_orders:
                                    if mid < open_price:
                                        pct = (p - mid) / range_size
                                    else:
                                        pct = (mid - p) / range_size
                                    pct = max(0, min(1, pct))
                                    if pct < 0.25: q1 += q
                                    elif pct < 0.50: q2 += q
                                    elif pct < 0.75: q3 += q
                                    else: q4 += q

                                # Centroid (weighted avg distance as % of range)
                                if total_wall > 0:
                                    if mid < open_price:
                                        centroid = sum((p - mid) / range_size * q for p, q in wall_orders) / total_wall
                                    else:
                                        centroid = sum((mid - p) / range_size * q for p, q in wall_orders) / total_wall
                                else:
                                    centroid = 0.5

                                row["wall_q1"] = round(q1, 1)
                                row["wall_q2"] = round(q2, 1)
                                row["wall_q3"] = round(q3, 1)
                                row["wall_q4"] = round(q4, 1)
                                row["wall_total"] = round(total_wall, 1)
                                row["wall_centroid"] = round(centroid, 3)
                            else:
                                row["wall_q1"] = 0
                                row["wall_q2"] = 0
                                row["wall_q3"] = 0
                                row["wall_q4"] = 0
                                row["wall_total"] = 0
                                row["wall_centroid"] = 0.5

                            file_exists = os.path.exists(DEPTH_LOG)
                            with open(DEPTH_LOG, "a", newline="") as f:
                                writer = csv.DictWriter(f, fieldnames=row.keys())
                                if not file_exists:
                                    writer.writeheader()
                                writer.writerow(row)

                    # Reset near-open tracking at candle boundary
                    if secs_in <= 3:
                        prev_bid_depth_near_open = 0.0
                        prev_ask_depth_near_open = 0.0
                        ofi_near_open_history = []
                        prev_bid_past_open = 0.0
                        prev_ask_past_open = 0.0
                        ofi_past_open_history = []

                    await asyncio.sleep(5)  # 5s between polls throughout candle
                else:
                    await asyncio.sleep(5)  # same rate throughout

            except Exception as e:
                print(f"[FULL-DEPTH] error: {e}", flush=True)
                await asyncio.sleep(5)


async def clob_book_poller():
    """Poll Polymarket CLOB order book at T+55 to T+65 for fill rate analysis."""
    import aiohttp
    print(f"[CLOB-BOOK] starting, logging to {CLOB_BOOK_LOG}", flush=True)

    async with aiohttp.ClientSession() as session:
        last_slug = ""
        while True:
            try:
                now = int(time.time())
                secs_in = now % BUCKET_SEC

                # Only poll T+55 to T+65 (every 1 second during this window)
                if True:  # Poll CLOB throughout candle
                    # Find current BTC 5m market
                    candle_ts = (now // BUCKET_SEC) * BUCKET_SEC
                    slug = f"btc-updown-5m-{candle_ts}"

                    if slug != last_slug:
                        # New candle — fetch market tokens
                        try:
                            async with session.get(
                                f"{GAMMA_BASE}/events",
                                params={"slug": slug},
                                timeout=aiohttp.ClientTimeout(total=3)
                            ) as resp:
                                events = await resp.json()
                                if events:
                                    mkts = events[0].get("markets", [])
                                    if isinstance(mkts, str):
                                        mkts = json.loads(mkts)
                                    if mkts:
                                        tokens = mkts[0].get("clobTokenIds", "[]")
                                        if isinstance(tokens, str):
                                            tokens = json.loads(tokens)
                                        last_slug = slug
                                        last_tokens = tokens  # [up_token, down_token]
                                    else:
                                        await asyncio.sleep(1)
                                        continue
                                else:
                                    await asyncio.sleep(1)
                                    continue
                        except Exception as e:
                            print(f"[CLOB-BOOK] gamma error: {e}", flush=True)
                            await asyncio.sleep(1)
                            continue
                    else:
                        tokens = last_tokens

                    # Fetch order book for both UP and DOWN tokens
                    for i, (token_id, side_name) in enumerate(zip(tokens[:2], ["UP", "DOWN"])):
                        try:
                            async with session.get(
                                f"{CLOB_BASE}/book",
                                params={"token_id": token_id},
                                timeout=aiohttp.ClientTimeout(total=2)
                            ) as resp:
                                book = await resp.json()
                                bids = book.get("bids", [])
                                asks = book.get("asks", [])

                                best_bid = max(float(b["price"]) for b in bids) if bids else 0
                                best_ask = min(float(a["price"]) for a in asks) if asks else 0
                                bid_depth = sum(float(b.get("size", 0)) for b in bids[:10])
                                ask_depth = sum(float(a.get("size", 0)) for a in asks[:10])

                                # Depth at specific price levels
                                depth_at_55 = sum(float(a.get("size", 0)) for a in asks if float(a["price"]) <= 0.55)
                                depth_at_60 = sum(float(a.get("size", 0)) for a in asks if float(a["price"]) <= 0.60)
                                depth_at_65 = sum(float(a.get("size", 0)) for a in asks if float(a["price"]) <= 0.65)

                                row = {
                                    "timestamp": time.strftime("%Y-%m-%d %H:%M:%S", time.gmtime(now)),
                                    "ts": now,
                                    "secs_in_candle": secs_in,
                                    "slug": slug,
                                    "side": side_name,
                                    "best_bid": best_bid,
                                    "best_ask": best_ask,
                                    "spread": round(best_ask - best_bid, 4) if best_ask > 0 and best_bid > 0 else 0,
                                    "bid_depth_10": round(bid_depth, 1),
                                    "ask_depth_10": round(ask_depth, 1),
                                    "ask_depth_at_55": round(depth_at_55, 1),
                                    "ask_depth_at_60": round(depth_at_60, 1),
                                    "ask_depth_at_65": round(depth_at_65, 1),
                                    "bid_levels": len(bids),
                                    "ask_levels": len(asks),
                                    "coinbase_mid": round(coinbase_mid, 2),
                                    "candle_open": round(candle_open_cb, 2),
                                }

                                file_exists = os.path.exists(CLOB_BOOK_LOG)
                                with open(CLOB_BOOK_LOG, "a", newline="") as f:
                                    writer = csv.DictWriter(f, fieldnames=row.keys())
                                    if not file_exists:
                                        writer.writeheader()
                                    writer.writerow(row)

                        except Exception as e:
                            pass  # Don't spam errors for individual book fetches

                    # Also poll altcoin markets
                    for _alt_prefix in ["eth-updown-5m", "sol-updown-5m", "xrp-updown-5m"]:
                        _alt_slug = f"{_alt_prefix}-{candle_ts}"
                        try:
                            async with session.get(
                                f"{GAMMA_BASE}/events",
                                params={"slug": _alt_slug},
                                timeout=aiohttp.ClientTimeout(total=3)
                            ) as _resp:
                                _events = await _resp.json()
                                if _events:
                                    _mkts = _events[0].get("markets", [])
                                    if isinstance(_mkts, str):
                                        _mkts = json.loads(_mkts)
                                    if _mkts:
                                        _tokens = _mkts[0].get("clobTokenIds", "[]")
                                        if isinstance(_tokens, str):
                                            _tokens = json.loads(_tokens)
                                        for i, (_token_id, _side_name) in enumerate(zip(_tokens[:2], ["UP", "DOWN"])):
                                            try:
                                                async with session.get(
                                                    f"{CLOB_BASE}/book",
                                                    params={"token_id": _token_id},
                                                    timeout=aiohttp.ClientTimeout(total=2)
                                                ) as _bresp:
                                                    _book = await _bresp.json()
                                                    _bids = _book.get("bids", [])
                                                    _asks = _book.get("asks", [])
                                                    _best_bid = max(float(b["price"]) for b in _bids) if _bids else 0
                                                    _best_ask = min(float(a["price"]) for a in _asks) if _asks else 0
                                                    _row = {
                                                        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S", time.gmtime(now)),
                                                        "ts": now,
                                                        "secs_in_candle": secs_in,
                                                        "slug": _alt_slug,
                                                        "side": _side_name,
                                                        "best_bid": _best_bid,
                                                        "best_ask": _best_ask,
                                                        "spread": round(_best_ask - _best_bid, 4) if _best_ask > 0 and _best_bid > 0 else 0,
                                                        "bid_depth_10": 0,
                                                        "ask_depth_10": 0,
                                                        "ask_depth_at_55": 0,
                                                        "ask_depth_at_60": 0,
                                                        "ask_depth_at_65": 0,
                                                        "bid_levels": len(_bids),
                                                        "ask_levels": len(_asks),
                                                        "coinbase_mid": 0,
                                                        "candle_open": 0,
                                                    }
                                                    file_exists = os.path.exists(CLOB_BOOK_LOG)
                                                    with open(CLOB_BOOK_LOG, "a", newline="") as f:
                                                        writer = csv.DictWriter(f, fieldnames=_row.keys())
                                                        if not file_exists:
                                                            writer.writeheader()
                                                        writer.writerow(_row)
                                            except:
                                                pass
                        except:
                            pass

                    await asyncio.sleep(1)  # 1 second between polls during T+55-65
                else:
                    await asyncio.sleep(1)

            except Exception as e:
                print(f"[CLOB-BOOK] error: {e}", flush=True)
                await asyncio.sleep(5)

async def main():
    print("=" * 60, flush=True)
    print("MICROSTRUCTURE FEATURE COLLECTOR", flush=True)
    print("=" * 60, flush=True)
    print(f"Tick log:   {TICK_LOG} (30s)", flush=True)
    print(f"Candle log: {CANDLE_LOG} (5m)", flush=True)

    await asyncio.gather(
        binance_futures_trades_ws(),
        binance_depth_ws(),
        coinbase_ws(),
        poll_rest(),
        tick_logger(),
        candle_logger(),
        full_depth_poller(),
        clob_book_poller(),
    )


if __name__ == "__main__":
    asyncio.run(main())
