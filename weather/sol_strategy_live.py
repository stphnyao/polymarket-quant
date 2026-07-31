#!/usr/bin/env python3
"""SOL 5-min live bot — Strategy C: OFI + depth-to-open + near-open OFI.
Entry: FOK @ $0.95, $5/trade, T+55..T+70. All three signals must agree."""
import os
import asyncio, json, time, csv, os, subprocess, requests, websockets
from collections import deque
from datetime import datetime, timezone

# ── Config ──
FUTURES_WS = "wss://fstream.binance.com/ws"
FUTURES_REST = "https://fapi.binance.com"
GAMMA_BASE = "https://gamma-api.polymarket.com"
ENV_FILE = "/opt/polymarket-weather/.env"
TRADE_LOG = "/opt/polymarket-weather/sol_live_log.csv"
DISCORD_WEBHOOK = os.environ.get("DISCORD_WEBHOOK", "")
DRY_RUN = False
CANDLE_SEC = 300
TRADE_SIZE_USD = 3.0     # smaller size than BTC (thinner edge)
ENTRY_PRICE = 0.95
OFI_THRESHOLD = 5       # |OFI| 5-30 is sweet spot for SOL (84-88% WR from dry run)
NEAR_OPEN_BAND_BPS = 7  # 7bps band, same as BTC (auto-scales with price)
SYMBOL = "SOLUSDT"
MARKET_PREFIX = "sol-updown-5m"

# ── State ──
futures_book = {"bids": [], "asks": []}
futures_mid = 0.0
candle_open_price = 0.0
candle_open_bucket = 0
depth_to_open_at_start = 0.0
depth_to_open_latest = 0.0
depth_start_captured = False
_prev_book_levels = []
_MLOFI_LEVELS = 10
_ofi_history = deque(maxlen=60000)
prev_bid_near_open = 0.0
prev_ask_near_open = 0.0
ofi_near_history = []
traded_candles = set()
pending_redemptions = []

def discord_notify(message, color=0x00ff00):
    try:
        requests.post(DISCORD_WEBHOOK, json={
            "embeds": [{"description": message, "color": color}]}, timeout=5)
    except Exception:
        pass

# ── OFI computation ──
def compute_mlofi():
    global _prev_book_levels
    bids = futures_book["bids"][:_MLOFI_LEVELS]
    asks = futures_book["asks"][:_MLOFI_LEVELS]
    if len(bids) < _MLOFI_LEVELS or len(asks) < _MLOFI_LEVELS:
        return 0.0, 0.0, 0.0
    current = [(float(b[0]), float(b[1]), float(a[0]), float(a[1]))
               for b, a in zip(bids, asks)]
    if not _prev_book_levels:
        _prev_book_levels = current
        return 0.0, 0.0, current[0][1] + current[0][3]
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
    return ofi_sum, ofi_sum / depth if depth > 0 else 0.0, depth

def get_ofi_stats(window_sec):
    cutoff = time.time() - window_sec
    ml_sum, norm_sum, count = 0.0, 0.0, 0
    for t, ml, nm in _ofi_history:
        if t >= cutoff:
            ml_sum += ml; norm_sum += nm; count += 1
    return ml_sum, norm_sum, count

# ── Depth-to-open (REST) ──
def fetch_depth_to_open():
    global depth_to_open_latest
    try:
        data = requests.get(f"{FUTURES_REST}/fapi/v1/depth",
                            params={"symbol": SYMBOL, "limit": 1000}, timeout=3).json()
        if not data.get("bids") or not data.get("asks") or candle_open_price <= 0:
            return 0.0
        bid_to = sum(float(q) for p, q in data["bids"] if float(p) >= candle_open_price)
        ask_to = sum(float(q) for p, q in data["asks"] if float(p) <= candle_open_price)
        depth_to_open_latest = bid_to - ask_to
        return depth_to_open_latest
    except Exception:
        return depth_to_open_latest

# ── Near-open OFI (REST, $0.50 band) ──
def fetch_ofi_near_open():
    global prev_bid_near_open, prev_ask_near_open, ofi_near_history
    if candle_open_price <= 0:
        return 0.0
    try:
        book = requests.get(f"{FUTURES_REST}/fapi/v1/depth",
                            params={"symbol": SYMBOL, "limit": 1000}, timeout=3).json()
        bid_near = sum(float(q) for p, q in book.get("bids", [])
                       if abs(float(p) - candle_open_price) <= candle_open_price * NEAR_OPEN_BAND_BPS / 10000)
        ask_near = sum(float(q) for p, q in book.get("asks", [])
                       if abs(float(p) - candle_open_price) <= candle_open_price * NEAR_OPEN_BAND_BPS / 10000)
        net = bid_near - ask_near
        prev_net = prev_bid_near_open - prev_ask_near_open
        delta = net - prev_net if prev_bid_near_open > 0 else 0
        prev_bid_near_open = bid_near
        prev_ask_near_open = ask_near
        now = time.time()
        ofi_near_history.append((now, delta))
        ofi_near_history[:] = [(t, v) for t, v in ofi_near_history if t >= now - 300]
        return sum(v for t, v in ofi_near_history if t >= now - 60)
    except Exception:
        return 0.0

# ── Market discovery ──
def get_active_markets():
    from dateutil import parser as dateparser
    now = int(time.time())
    active, seen = [], set()
    for offset in [0, CANDLE_SEC]:
        try:
            ts = (now // CANDLE_SEC) * CANDLE_SEC + offset
            slug = f"{MARKET_PREFIX}-{ts}"
            events = requests.get(f"{GAMMA_BASE}/events",
                                  params={"slug": slug}, timeout=3).json()
            if not events:
                continue
            mkts = events[0].get("markets", [])
            if isinstance(mkts, str):
                mkts = json.loads(mkts)
            if not mkts:
                continue
            m = mkts[0]
            cid = m.get("conditionId", "")
            if cid in seen:
                continue
            seen.add(cid)
            tokens = (json.loads(m.get("clobTokenIds", "[]"))
                      if isinstance(m.get("clobTokenIds"), str)
                      else m.get("clobTokenIds", []))
            end_str = m.get("endDate", "")
            end_ts = int(dateparser.parse(end_str).timestamp()) if end_str else ts + CANDLE_SEC
            if len(tokens) >= 2:
                active.append({"slug": events[0].get("title", ""), "prefix": MARKET_PREFIX,
                    "condition_id": cid, "token_up": tokens[0], "token_down": tokens[1],
                    "end_ts": end_ts, "start_ts": ts})
        except Exception:
            continue
    return active

# ── Order execution ──
def place_order(token_id, side, price):
    shares = round(max(TRADE_SIZE_USD / price, 3.0), 0)  # min 3 shares
    side_str = side
    if DRY_RUN:
        print(f"    [DRY] BUY {side_str} {shares:.0f}sh @ ${price:.2f}", flush=True)
        return True, shares, price, price * shares, 0
    try:
        result = subprocess.run(
            ["python3", "/opt/polymarket-weather/place_order_tfi.py",
             "--env", ENV_FILE, "--token", token_id, "--side", "BUY",
             "--price", str(price), "--size", str(round(shares, 1)), "--type", "FOK"],
            capture_output=True, text=True, timeout=10)
        if result.returncode == 0 and "OK" in result.stdout:
            fill_cost, fill_shares = 0.0, shares
            try:
                import ast
                resp = ast.literal_eval(result.stdout.split("OK: ", 1)[1].strip())
                fill_shares = float(resp.get("takingAmount", shares))
                fill_cost = float(resp.get("makingAmount", 0))
            except Exception:
                fill_cost = price * shares
            fill_price = fill_cost / fill_shares if fill_shares > 0 else price
            fee = 0.072 * (1 - fill_price) * fill_shares
            print(f"    FILLED: {side_str} {fill_shares:.0f}sh @ ${fill_price:.3f} "
                  f"cost=${fill_cost:.2f} fee=${fee:.2f}", flush=True)
            return True, fill_shares, fill_price, fill_cost, fee
        else:
            print(f"    ORDER FAILED: {result.stderr[-200:]}", flush=True)
            return False, 0, 0, 0, 0
    except Exception as e:
        print(f"    ORDER ERROR: {e}", flush=True)
        return False, 0, 0, 0, 0

def log_trade(market, side, price, shares, ofi_val, depth_chg, near_val,
              fill_price=0, fill_cost=0, fee=0):
    row = {"timestamp": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S"),
        "market": market.get("prefix", ""), "slug": market.get("slug", "")[:50],
        "side": side, "limit_price": price,
        "fill_price": round(fill_price, 4) if fill_price else price,
        "fill_cost": round(fill_cost, 2) if fill_cost else round(price * shares, 2),
        "shares": round(shares, 0), "fee": round(fee, 3) if fee else 0,
        "ofi_norm": round(ofi_val, 2), "depth_change": round(depth_chg, 1),
        "near_open_ofi": round(near_val, 1), "dry_run": DRY_RUN}
    exists = os.path.exists(TRADE_LOG)
    with open(TRADE_LOG, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=row.keys())
        if not exists:
            w.writeheader()
        w.writerow(row)

# ── WebSocket ──
async def binance_depth_ws():
    global futures_mid, candle_open_price, candle_open_bucket
    url = f"{FUTURES_WS}/solusdt@depth20@100ms"
    while True:
        try:
            async with websockets.connect(url, ping_interval=20) as ws:
                print("[DEPTH] connected", flush=True)
                async for msg in ws:
                    d = json.loads(msg)
                    futures_book["bids"] = d.get("b", [])
                    futures_book["asks"] = d.get("a", [])
                    if futures_book["bids"] and futures_book["asks"]:
                        futures_mid = (float(futures_book["bids"][0][0])
                                       + float(futures_book["asks"][0][0])) / 2
                        bucket = int(time.time()) // CANDLE_SEC * CANDLE_SEC
                        if bucket != candle_open_bucket:
                            candle_open_price = futures_mid
                            candle_open_bucket = bucket
                            print(f"  [OPEN] {candle_open_price:.4f} bucket={bucket}", flush=True)
                    ofi_sum, ofi_norm, _ = compute_mlofi()
                    _ofi_history.append((time.time(), ofi_sum, ofi_norm))
        except Exception as e:
            print(f"[DEPTH] error: {e}", flush=True)
            await asyncio.sleep(2)

# ── Redemption ──
def try_redeem(pending):
    now = int(time.time())
    still = []
    for item in pending:
        slug_ts, attempts = item if len(item) == 2 else (item[0], 0)
        if now > slug_ts + CANDLE_SEC + 90 and attempts < 2:
            slug = f"{MARKET_PREFIX}-{slug_ts}"
            try:
                events = requests.get(f"{GAMMA_BASE}/events",
                                      params={"slug": slug}, timeout=3).json()
                if events:
                    mkts = events[0].get("markets", [])
                    if isinstance(mkts, str):
                        mkts = json.loads(mkts)
                    if mkts:
                        cid = mkts[0].get("conditionId", "")
                        if cid:
                            r = subprocess.run(
                                ["/opt/polymarket-weather/redeem-cli", cid],
                                capture_output=True, text=True, timeout=30,
                                env={"ENV_FILE": ENV_FILE, "PATH": "/usr/bin:/usr/local/bin",
                                     "HOME": "/root", "RUST_LOG": "info"})
                            print(f"  [REDEEM] {slug}: {r.stdout.strip()} "
                                  f"{r.stderr[-100:] if r.stderr else ''}", flush=True)
            except Exception as e:
                print(f"  [REDEEM] error: {e}", flush=True)
            still.append((slug_ts, attempts + 1))
        elif attempts < 2:
            still.append((slug_ts, attempts))
    return still

def cancel_all_orders():
    try:
        r = subprocess.run(["python3", "-c",
            "from py_clob_client.client import ClobClient\n"
            "from py_clob_client.clob_types import ApiCreds\n"
            f"env=dict(l.strip().split('=',1) for l in open('{ENV_FILE}') "
            "if '=' in l and not l.startswith('#'))\n"
            "c=ClobClient('https://clob.polymarket.com',key=env['POLYMARKET_PRIVATE_KEY'],"
            "chain_id=137,funder=env['POLYMARKET_FUNDER'],"
            "creds=ApiCreds(api_key=env['POLYMARKET_API_KEY'],"
            "api_secret=env['POLYMARKET_API_SECRET'],"
            "api_passphrase=env['POLYMARKET_PASSPHRASE']),signature_type=1)\n"
            "r=c.cancel_all()\nprint('Cancelled:',r)"],
            capture_output=True, text=True, timeout=10)
        if r.stdout.strip():
            print(f"  [CANCEL] {r.stdout.strip()}", flush=True)
    except Exception:
        pass

# ── Trading loop ──
async def trading_loop():
    global depth_to_open_at_start, depth_start_captured
    global prev_bid_near_open, prev_ask_near_open, ofi_near_history
    global traded_candles, pending_redemptions

    await asyncio.sleep(15)
    print("[TRADER] starting", flush=True)
    discord_notify(f"**SOL Strategy D Started**\n"
                   f"OFI>={OFI_THRESHOLD} + depth + near + disp>3bps\n"
                   f"FOK ${ENTRY_PRICE} | ${TRADE_SIZE_USD}/trade | Wallet: weather",
                   color=0xe67e22)

    last_mkt_check, last_status, markets = 0, 0, []

    while True:
        now = int(time.time())
        secs_in = now % CANDLE_SEC

        if now - last_mkt_check > 30:
            markets = get_active_markets()
            last_mkt_check = now

        if pending_redemptions:
            pending_redemptions = try_redeem(pending_redemptions)

        # Reset at candle boundary
        if secs_in <= 2:
            depth_start_captured = False
            depth_to_open_at_start = 0.0
            prev_bid_near_open = 0.0
            prev_ask_near_open = 0.0
            ofi_near_history.clear()
            cancel_all_orders()

            async def _cap_depth():
                global depth_to_open_at_start, depth_start_captured
                await asyncio.sleep(10)
                depth_to_open_at_start = fetch_depth_to_open()
                depth_start_captured = True
                print(f"  [DEPTH-CAP] T+10 start={depth_to_open_at_start:+.1f}", flush=True)

            async def _poll_near():
                await asyncio.sleep(10)
                for _ in range(6):
                    fetch_ofi_near_open()
                    await asyncio.sleep(10)

            asyncio.create_task(_cap_depth())
            asyncio.create_task(_poll_near())

        # Entry window: T+55 to T+70
        if 55 <= secs_in <= 70:
            _, ofi_norm_1m, ofi_count = get_ofi_stats(60)
            if ofi_count < 10:
                await asyncio.sleep(1)
                continue

            ofi_up = ofi_norm_1m > 0
            strong = abs(ofi_norm_1m) >= OFI_THRESHOLD

            depth_now = fetch_depth_to_open()
            depth_chg = depth_now - depth_to_open_at_start if depth_start_captured else 0
            depth_ok = (depth_chg > 0) == ofi_up if depth_chg != 0 else False

            disp_bps = 0.0
            if candle_open_price > 0 and futures_mid > 0:
                disp_bps = (futures_mid - candle_open_price) / candle_open_price * 10000

            near_val = fetch_ofi_near_open()
            near_ok = (near_val > 0) == ofi_up if near_val != 0 else False

            if strong and depth_ok and near_ok:
                direction = "UP" if ofi_up else "DOWN"
                for market in markets:
                    cid = market["condition_id"]
                    cs = now - market["start_ts"]
                    if cs < 55 or cs > 70 or cid in traded_candles:
                        continue
                    token = market["token_up"] if direction == "UP" else market["token_down"]
                    print(f"\n  *** TRIPLE: {direction} on {market['prefix']}", flush=True)
                    print(f"    OFI={ofi_norm_1m:+.1f} depth={depth_chg:+.1f} disp={disp_bps:+.1f}bps "
                          f"near={near_val:+.1f}", flush=True)
                    ok, shares, fp, fc, fee = place_order(token, direction, ENTRY_PRICE)
                    if ok:
                        traded_candles.add(cid)
                        pending_redemptions.append((market["start_ts"], 0))
                        log_trade(market, direction, ENTRY_PRICE, shares,
                                  ofi_norm_1m, depth_chg, near_val,
                                  fill_price=fp, fill_cost=fc, fee=fee)
                        discord_notify(
                            f"**SOL {direction}** | OFI={ofi_norm_1m:+.1f} "
                            f"depth={depth_chg:+.1f} near={near_val:+.1f}\n"
                            f"Fill: {shares:.0f}sh @ ${fp:.3f} cost=${fc:.2f}",
                            color=0x2ecc71 if direction == "UP" else 0xe74c3c)

            elif secs_in == 60:
                reasons = []
                if not strong:
                    reasons.append(f"|OFI|={abs(ofi_norm_1m):.1f}<{OFI_THRESHOLD}")
                if not depth_ok:
                    reasons.append(f"depth({'UP' if ofi_up else 'DN'} chg={depth_chg:+.1f})")
                if not near_ok:
                    reasons.append(f"near={near_val:+.1f}")

                print(f"  Skip: {', '.join(reasons)}", flush=True)

        # Cleanup old candle IDs
        if len(traded_candles) > 100:
            traded_candles = traded_candles & {m["condition_id"] for m in markets}

        # Discord status every 30 min
        if now - last_status > 1800:
            last_status = now
            tc = 0
            if os.path.exists(TRADE_LOG):
                try:
                    with open(TRADE_LOG) as f:
                        tc = sum(1 for _ in csv.DictReader(f))
                except Exception:
                    pass
            bal = "?"
            try:
                usdc = "0x2791Bca1f2de4661ED88A30C99A7a9449Aa84174"
                funder = os.environ.get("POLYMARKET_FUNDER_ADDRESS", "0x0000000000000000000000000000000000000000")
                rpc = requests.post("https://polygon-bor-rpc.publicnode.com", json={
                    "jsonrpc": "2.0", "method": "eth_call",
                    "params": [{"to": usdc, "data": "0x70a08231000000000000000000000000"
                                + funder[2:].lower()}, "latest"], "id": 1}, timeout=5)
                bal = "$%.2f" % (int(rpc.json()["result"], 16) / 1e6)
            except Exception:
                pass
            # Get WR from trade log
            _wr_str = ""
            if tc > 0:
                try:
                    _dirs = {}
                    import requests as _rq2
                    _r2 = _rq2.get("https://fapi.binance.com/fapi/v1/klines", params={
                        "symbol": "SOLUSDT", "interval": "5m",
                        "startTime": (now - 86400) * 1000, "limit": 500}, timeout=5)
                    for _k in _r2.json():
                        _dirs[_k[0] // 1000] = "UP" if float(_k[4]) >= float(_k[1]) else "DOWN"
                    _w = _l = 0
                    with open(TRADE_LOG) as _tf:
                        for _tr in csv.DictReader(_tf):
                            _cs = int(_tr.get("candle_ts", 0))
                            _act = _dirs.get(_cs)
                            if _act and _tr.get("direction"):
                                if _tr["direction"] == _act: _w += 1
                                else: _l += 1
                    if _w + _l > 0:
                        _wr_str = f" | {_w}W/{_l}L={_w/(_w+_l)*100:.0f}%"
                except: pass
            discord_notify(f"**D (SOL)** | Bal: {bal}{_wr_str} | Trades: {tc}", color=0x95a5a6)

        if secs_in % 60 == 0:
            _, on, _ = get_ofi_stats(60)
            print(f"  [{datetime.now(timezone.utc).strftime('%H:%M:%S')}] T+{secs_in}s "
                  f"mid=${futures_mid:.4f} OFI={on:+.1f} redeem={len(pending_redemptions)}",
                  flush=True)

        await asyncio.sleep(1)

async def main():
    print("=" * 60, flush=True)
    print("SOL 5-MINUTE STRATEGY D (LIVE)", flush=True)
    print("=" * 60, flush=True)
    print(f"  OFI>={OFI_THRESHOLD} | band={NEAR_OPEN_BAND_BPS}bps | price=${ENTRY_PRICE} | "
          f"size=${TRADE_SIZE_USD} | dry={DRY_RUN}", flush=True)
    print(f"  Log: {TRADE_LOG}", flush=True)
    await asyncio.gather(binance_depth_ws(), trading_loop())

if __name__ == "__main__":
    asyncio.run(main())
