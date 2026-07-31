#!/usr/bin/env python3
"""Lightweight multi-symbol OFI + depth collector for ETH, SOL, XRP 5-minute markets."""
import asyncio, json, time, csv, os, math, requests
from collections import deque, defaultdict
import websockets
try:
    import aiohttp
except ImportError:
    aiohttp = None

FUTURES_WS = "wss://fstream.binance.com/ws"
FUTURES_REST = "https://fapi.binance.com"
BUCKET_SEC = 300
TICK_LOG = "/opt/polymarket-weather/multi_ticks.csv"
DEPTH_LOG = "/opt/polymarket-weather/multi_depth.csv"

SYMBOLS = {
    "ETHUSDT": {"prefix": "eth-updown-5m", "ws_name": "ethusdt"},
    "SOLUSDT": {"prefix": "sol-updown-5m", "ws_name": "solusdt"},
    "XRPUSDT": {"prefix": "xrp-updown-5m", "ws_name": "xrpusdt"},
}

# Per-symbol state
state = {}
for sym in SYMBOLS:
    state[sym] = {
        "book": {"bids": [], "asks": []},
        "mid": 0.0,
        "candle_open": 0.0,
        "candle_open_bucket": 0,
        "prev_levels": [],
        "ofi_history": deque(maxlen=60000),
        "trades": deque(maxlen=100000),
    }

MLOFI_LEVELS = 10


def compute_mlofi(sym):
    s = state[sym]
    bids = s["book"]["bids"][:MLOFI_LEVELS]
    asks = s["book"]["asks"][:MLOFI_LEVELS]
    if len(bids) < MLOFI_LEVELS or len(asks) < MLOFI_LEVELS:
        return 0.0, 0.0, 0.0

    current = [(float(b[0]), float(b[1]), float(a[0]), float(a[1]))
               for b, a in zip(bids, asks)]

    if not s["prev_levels"]:
        s["prev_levels"] = current
        return 0.0, 0.0, current[0][1] + current[0][3]

    level_ofis = []
    for i in range(MLOFI_LEVELS):
        bp, bq, ap, aq = current[i]
        pp, pq, pa, paq = s["prev_levels"][i]
        d_bid = bq if bp > pp else (bq - pq if bp == pp else -pq)
        d_ask = aq if ap < pa else (aq - paq if ap == pa else -paq)
        level_ofis.append(d_bid - d_ask)

    s["prev_levels"] = current
    ofi_sum = sum(level_ofis)
    depth = current[0][1] + current[0][3]
    ofi_norm = ofi_sum / depth if depth > 0 else 0.0
    return ofi_sum, ofi_norm, depth


def get_ofi_stats(sym, window_sec):
    cutoff = time.time() - window_sec
    ml_sum, norm_sum, count = 0.0, 0.0, 0
    pos = 0
    for t, ml, nm in state[sym]["ofi_history"]:
        if t >= cutoff:
            ml_sum += ml
            norm_sum += nm
            count += 1
            if nm > 0:
                pos += 1
    ratio = pos / count if count > 0 else 0.5
    return ml_sum, norm_sum, count, ratio


def compute_tfi(sym, window_ms):
    now_ms = int(time.time() * 1000)
    cutoff = now_ms - window_ms
    buy_vol, sell_vol = 0.0, 0.0
    for ts, p, q, is_buy in state[sym]["trades"]:
        if ts < cutoff:
            continue
        notional = p * q
        if is_buy:
            buy_vol += notional
        else:
            sell_vol += notional
    total = buy_vol + sell_vol
    return (buy_vol - sell_vol) / total if total > 0 else 0.0


async def multi_depth_ws():
    """Subscribe to depth for all symbols via combined stream."""
    streams = "/".join(f"{cfg['ws_name']}@depth20@100ms" for cfg in SYMBOLS.values())
    url = f"{FUTURES_WS}/{streams}"
    while True:
        try:
            async with websockets.connect(url, ping_interval=20) as ws:
                print("[MULTI-DEPTH] connected", flush=True)
                async for msg in ws:
                    data = json.loads(msg)
                    if "stream" in data:
                        stream = data["stream"]
                        d = data["data"]
                        for sym, cfg in SYMBOLS.items():
                            if cfg["ws_name"] in stream:
                                state[sym]["book"]["bids"] = d.get("b", [])
                                state[sym]["book"]["asks"] = d.get("a", [])

                                # Update mid and candle open
                                if state[sym]["book"]["bids"] and state[sym]["book"]["asks"]:
                                    mid = (float(state[sym]["book"]["bids"][0][0]) +
                                           float(state[sym]["book"]["asks"][0][0])) / 2
                                    state[sym]["mid"] = mid
                                    bucket = int(time.time()) // BUCKET_SEC * BUCKET_SEC
                                    if bucket != state[sym]["candle_open_bucket"]:
                                        state[sym]["candle_open"] = mid
                                        state[sym]["candle_open_bucket"] = bucket

                                ofi_sum, ofi_norm, _ = compute_mlofi(sym)
                                state[sym]["ofi_history"].append((time.time(), ofi_sum, ofi_norm))
                                break
        except Exception as e:
            print(f"[MULTI-DEPTH] error: {e}", flush=True)
            await asyncio.sleep(2)


async def multi_trades_ws():
    """Subscribe to aggTrade for all symbols."""
    streams = "/".join(f"{cfg['ws_name']}@aggTrade" for cfg in SYMBOLS.values())
    url = f"{FUTURES_WS}/{streams}"
    while True:
        try:
            async with websockets.connect(url, ping_interval=20) as ws:
                print("[MULTI-TRADES] connected", flush=True)
                async for msg in ws:
                    data = json.loads(msg)
                    if "stream" in data:
                        d = data["data"]
                        for sym, cfg in SYMBOLS.items():
                            if cfg["ws_name"] in data["stream"]:
                                ts = int(d.get("T", time.time() * 1000))
                                p = float(d.get("p", 0))
                                q = float(d.get("q", 0))
                                is_buy = not d.get("m", True)
                                state[sym]["trades"].append((ts, p, q, is_buy))
                                state[sym]["mid"] = p
                                break
        except Exception as e:
            print(f"[MULTI-TRADES] error: {e}", flush=True)
            await asyncio.sleep(2)


async def tick_logger():
    """Log OFI features every 30s (or 2s near boundaries)."""
    await asyncio.sleep(10)
    print("[MULTI-TICK] starting", flush=True)
    while True:
        now = int(time.time())
        secs_in = now % BUCKET_SEC
        near_boundary = secs_in <= 10 or secs_in >= 290
        near_signal = 25 <= secs_in <= 70

        if secs_in % 30 < 3 or (near_boundary and secs_in % 2 < 2) or (near_signal and secs_in % 5 < 3):
            for sym, cfg in SYMBOLS.items():
                s = state[sym]
                if s["mid"] <= 0 and state[sym]["book"]["bids"]:
                    # Try getting mid from book
                    if state[sym]["book"]["bids"] and state[sym]["book"]["asks"]:
                        s["mid"] = (float(state[sym]["book"]["bids"][0][0]) + float(state[sym]["book"]["asks"][0][0])) / 2
                if s["mid"] <= 0:
                    continue

                ml_30, norm_30, cnt_30, ratio_30 = get_ofi_stats(sym, 30)
                ml_1m, norm_1m, cnt_1m, ratio_1m = get_ofi_stats(sym, 60)
                tfi_3s = compute_tfi(sym, 3000)

                disp_bps = 0
                if s["candle_open"] > 0:
                    disp_bps = (s["mid"] - s["candle_open"]) / s["candle_open"] * 10000

                row = {
                    "timestamp": time.strftime("%Y-%m-%d %H:%M:%S", time.gmtime(now)),
                    "ts": now,
                    "symbol": sym,
                    "secs_in_candle": secs_in,
                    "mid": round(s["mid"], 4),
                    "candle_open": round(s["candle_open"], 4),
                    "disp_bps": round(disp_bps, 2),
                    "ofi_ml_30s": round(ml_30, 3),
                    "ofi_ml_1m": round(ml_1m, 3),
                    "ofi_norm_30s": round(norm_30, 3),
                    "ofi_norm_1m": round(norm_1m, 3),
                    "ofi_ratio_30s": round(ratio_30, 3),
                    "ofi_ratio_1m": round(ratio_1m, 3),
                    "tfi_3s": round(tfi_3s, 3),
                }

                file_exists = os.path.exists(TICK_LOG)
                with open(TICK_LOG, "a", newline="") as f:
                    writer = csv.DictWriter(f, fieldnames=row.keys())
                    if not file_exists:
                        writer.writeheader()
                    writer.writerow(row)

        await asyncio.sleep(1)


async def depth_poller():
    """Poll full 1000-level depth + compute VAMP for all symbols."""
    if not aiohttp:
        print("[MULTI-DEPTH-REST] aiohttp not available, skipping", flush=True)
        return

    await asyncio.sleep(15)
    print("[MULTI-DEPTH-REST] starting", flush=True)

    async with aiohttp.ClientSession() as session:
        while True:
            now = int(time.time())
            secs_in = now % BUCKET_SEC
            in_window = 25 <= secs_in <= 70 or secs_in <= 10 or secs_in >= 290

            if in_window:
                for sym, cfg in SYMBOLS.items():
                    try:
                        async with session.get(
                            f"{FUTURES_REST}/fapi/v1/depth",
                            params={"symbol": sym, "limit": 1000},
                            timeout=aiohttp.ClientTimeout(total=3)
                        ) as resp:
                            data = await resp.json()
                            bids = [(float(p), float(q)) for p, q in data.get("bids", [])]
                            asks = [(float(p), float(q)) for p, q in data.get("asks", [])]

                            if not bids or not asks:
                                continue

                            s = state[sym]
                            mid = (bids[0][0] + asks[0][0]) / 2
                            candle_open = s["candle_open"]
                            disp_bps = (mid - candle_open) / candle_open * 10000 if candle_open > 0 else 0
                            spread = asks[0][0] - bids[0][0]

                            # Micro-price
                            imb_l1 = (bids[0][1] - asks[0][1]) / (bids[0][1] + asks[0][1]) if (bids[0][1] + asks[0][1]) > 0 else 0
                            microprice = mid + spread * imb_l1

                            # VAMP at multiple depths
                            vamps = {}
                            for levels in [5, 10, 50, 100, 500]:
                                bl = bids[:levels]
                                al = asks[:levels]
                                bq = sum(q for _, q in bl)
                                aq = sum(q for _, q in al)
                                if bq > 0 and aq > 0:
                                    bvwap = sum(p * q for p, q in bl) / bq
                                    avwap = sum(p * q for p, q in al) / aq
                                    vamps[f"vamp_{levels}"] = round((bvwap * aq + avwap * bq) / (bq + aq), 4)

                            # Imbalances
                            total_bid = sum(q for _, q in bids)
                            total_ask = sum(q for _, q in asks)

                            row = {
                                "timestamp": time.strftime("%Y-%m-%d %H:%M:%S", time.gmtime(now)),
                                "ts": now,
                                "symbol": sym,
                                "secs_in_candle": secs_in,
                                "mid": round(mid, 4),
                                "candle_open": round(candle_open, 4),
                                "disp_bps": round(disp_bps, 2),
                                "microprice": round(microprice, 4),
                                "total_bid_depth": round(total_bid, 3),
                                "total_ask_depth": round(total_ask, 3),
                                "imbalance_l1": round(imb_l1, 4),
                            }
                            row.update(vamps)

                            file_exists = os.path.exists(DEPTH_LOG)
                            with open(DEPTH_LOG, "a", newline="") as f:
                                writer = csv.DictWriter(f, fieldnames=row.keys())
                                if not file_exists:
                                    writer.writeheader()
                                writer.writerow(row)

                    except Exception as e:
                        pass

                await asyncio.sleep(5)
            else:
                await asyncio.sleep(5)


async def main():
    print("=" * 60, flush=True)
    print("MULTI-SYMBOL COLLECTOR (ETH, SOL, XRP)", flush=True)
    print("=" * 60, flush=True)
    print(f"Symbols: {list(SYMBOLS.keys())}", flush=True)
    print(f"Tick log: {TICK_LOG}", flush=True)
    print(f"Depth log: {DEPTH_LOG}", flush=True)

    await asyncio.gather(
        multi_depth_ws(),
        multi_trades_ws(),
        tick_logger(),
        depth_poller(),
    )

if __name__ == "__main__":
    asyncio.run(main())
