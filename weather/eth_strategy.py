#!/usr/bin/env python3
"""
ETH 5-minute trading bot — DRY RUN
Signals: displacement + book imbalance change + price velocity
Entry: logs what we WOULD buy at, tracks Polymarket bid/ask
"""
import asyncio, json, time, csv, os, requests
from collections import deque, defaultdict
import websockets

FUTURES_WS = "wss://fstream.binance.com/ws"
FUTURES_REST = "https://fapi.binance.com"
GAMMA_BASE = "https://gamma-api.polymarket.com"
CLOB_BASE = "https://clob.polymarket.com"
BUCKET_SEC = 300
TRADE_LOG = "/opt/polymarket-weather/eth_strategy_log.csv"
ENV_FILE = "/opt/polymarket-weather/.env"  # Weather wallet
TRADE_SIZE_USD = 5.0
DRY_RUN = False

# Signal thresholds
DISP_THRESHOLD_BPS = 3
BOOK_IMB_THRESHOLD = 0.02  # minimum change in book imbalance
VELOCITY_THRESHOLD_BPS = 1  # minimum price velocity

# State
futures_book = {"bids": [], "asks": []}
futures_mid = 0.0
candle_open_price = 0.0
candle_open_bucket = 0
early_book_imb = 0.0
early_captured = False
pending_redemptions = []

# OFI tracking
_prev_book_levels = []
_MLOFI_LEVELS = 10
_ofi_history = deque(maxlen=60000)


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
    ofi_norm = ofi_sum / depth if depth > 0 else 0.0
    return ofi_sum, ofi_norm, depth


def get_ofi_stats(window_sec):
    cutoff = time.time() - window_sec
    ml_sum, norm_sum, count = 0.0, 0.0, 0
    for t, ml, nm in _ofi_history:
        if t >= cutoff:
            ml_sum += ml
            norm_sum += nm
            count += 1
    return ml_sum, norm_sum, count


def get_book_imbalance():
    """Total bid vs ask depth from current book."""
    total_bid = sum(float(q) for _, q in futures_book["bids"][:100])
    total_ask = sum(float(q) for _, q in futures_book["asks"][:100])
    if total_bid + total_ask == 0:
        return 0
    return (total_bid - total_ask) / (total_bid + total_ask)


def get_polymarket_book(slug):
    """Fetch Polymarket CLOB book for this market."""
    try:
        r = requests.get(f"{GAMMA_BASE}/events", params={"slug": slug}, timeout=3)
        events = r.json()
        if not events:
            return None
        mkts = events[0].get("markets", [])
        if isinstance(mkts, str):
            mkts = json.loads(mkts)
        if not mkts:
            return None
        tokens = mkts[0].get("clobTokenIds", "[]")
        if isinstance(tokens, str):
            tokens = json.loads(tokens)

        result = {}
        for i, (token_id, side) in enumerate(zip(tokens[:2], ["UP", "DOWN"])):
            try:
                bresp = requests.get(f"{CLOB_BASE}/book",
                                     params={"token_id": token_id}, timeout=2)
                book = bresp.json()
                bids = book.get("bids", [])
                asks = book.get("asks", [])
                best_bid = max(float(b["price"]) for b in bids) if bids else 0
                best_ask = min(float(a["price"]) for a in asks) if asks else 0
                result[side] = {"bid": best_bid, "ask": best_ask,
                                "bid_levels": len(bids), "ask_levels": len(asks)}
            except:
                pass
        return result
    except:
        return None



def place_live_order(token_id, direction, price):
    """Place a live FOK order using the weather wallet."""
    import subprocess
    shares = round(max(TRADE_SIZE_USD / price, 5.0), 0)
    try:
        result = subprocess.run(
            ["python3", "/opt/polymarket-weather/place_order.py",
             "--token", token_id, "--side", "BUY",
             "--price", str(round(price, 2)), "--size", str(shares),
             "--type", "FOK"],
            capture_output=True, text=True, timeout=10,
        )
        if result.returncode == 0 and "OK" in result.stdout:
            print("    ORDER FILLED: %ssh @ $%.2f" % (shares, price), flush=True)
            return True, shares
        else:
            print("    ORDER FAILED: %s" % result.stderr[-200:], flush=True)
            return False, 0
    except Exception as e:
        print("    ORDER ERROR: %s" % e, flush=True)
        return False, 0

def log_trade(candle_ts, direction, signals, poly_prices):
    """Log signal and Polymarket prices."""
    row = {
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S", time.gmtime()),
        "candle_ts": candle_ts,
        "direction": direction,
        "displacement_bps": round(signals.get("disp_bps", 0), 2),
        "book_imb_change": round(signals.get("book_imb_change", 0), 4),
        "price_velocity_bps": round(signals.get("velocity_bps", 0), 2),
        "ofi_norm": round(signals.get("ofi_norm", 0), 2),
        "up_bid": poly_prices.get("UP", {}).get("bid", 0) if poly_prices else 0,
        "up_ask": poly_prices.get("UP", {}).get("ask", 0) if poly_prices else 0,
        "down_bid": poly_prices.get("DOWN", {}).get("bid", 0) if poly_prices else 0,
        "down_ask": poly_prices.get("DOWN", {}).get("ask", 0) if poly_prices else 0,
        "dry_run": DRY_RUN,
    }
    file_exists = os.path.exists(TRADE_LOG)
    with open(TRADE_LOG, "a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=row.keys())
        if not file_exists:
            writer.writeheader()
        writer.writerow(row)


async def depth_ws():
    global futures_mid, candle_open_price, candle_open_bucket
    url = f"{FUTURES_WS}/ethusdt@depth20@100ms"
    while True:
        try:
            async with websockets.connect(url, ping_interval=20) as ws:
                print("[DEPTH] connected", flush=True)
                async for msg in ws:
                    d = json.loads(msg)
                    futures_book["bids"] = d.get("b", [])
                    futures_book["asks"] = d.get("a", [])

                    if futures_book["bids"] and futures_book["asks"]:
                        futures_mid = (float(futures_book["bids"][0][0]) +
                                       float(futures_book["asks"][0][0])) / 2
                        bucket = int(time.time()) // BUCKET_SEC * BUCKET_SEC
                        if bucket != candle_open_bucket:
                            candle_open_price = futures_mid
                            candle_open_bucket = bucket

                    ofi_sum, ofi_norm, _ = compute_mlofi()
                    _ofi_history.append((time.time(), ofi_sum, ofi_norm))
        except Exception as e:
            print(f"[DEPTH] error: {e}", flush=True)
            await asyncio.sleep(2)


async def trading_loop():
    global early_book_imb, early_captured

    await asyncio.sleep(10)
    print("[TRADER] starting", flush=True)

    mid_30s_ago = 0.0
    last_signal_candle = 0

    while True:
        now = int(time.time())
        secs_in = now % BUCKET_SEC

        # Auto-redeem resolved positions
        if pending_redemptions and secs_in >= 290:
            still = []
            for item in pending_redemptions:
                slug_ts, attempts = item if len(item) == 2 else (item[0], 0)
                if now > slug_ts + BUCKET_SEC + 90 and attempts < 2:
                    slug = "eth-updown-5m-%d" % slug_ts
                    try:
                        r = requests.get("%s/events" % GAMMA_BASE, params={"slug": slug}, timeout=3)
                        events = r.json()
                        if events:
                            mkts = events[0].get("markets", [])
                            if isinstance(mkts, str):
                                mkts = json.loads(mkts)
                            if mkts:
                                full_cid = mkts[0].get("conditionId", "")
                                if full_cid:
                                    import subprocess as _sp2
                                    _rr = _sp2.run(
                                        ["/opt/polymarket-weather/redeem-cli", full_cid],
                                        capture_output=True, text=True, timeout=30,
                                        env={"ENV_FILE": "/opt/polymarket-weather/.env",
                                             "PATH": "/usr/bin:/usr/local/bin",
                                             "HOME": "/root", "RUST_LOG": "info"},
                                    )
                                    print("  [REDEEM] %s: %s" % (slug, _rr.stdout.strip()), flush=True)
                    except Exception as e:
                        print("  [REDEEM] error: %s" % e, flush=True)
                    still.append((slug_ts, attempts + 1))
                elif attempts >= 2:
                    pass
                else:
                    still.append((slug_ts, attempts))
            pending_redemptions.clear()
            pending_redemptions.extend(still)

        # Reset at candle boundary
        if secs_in <= 2:
            early_captured = False
            early_book_imb = 0.0

        # Capture early book imbalance at T+5
        if 3 <= secs_in <= 15 and not early_captured and futures_mid > 0:
            early_book_imb = get_book_imbalance()
            early_captured = True
            print(f"  [EARLY] T+{secs_in}s book_imb={early_book_imb:+.4f} open=${candle_open_price:.4f}", flush=True)

        # Save mid for velocity calculation
        if abs(secs_in - 30) <= 2:
            mid_30s_ago = futures_mid

        # Signal evaluation at T+55-70
        if 55 <= secs_in <= 70 and candle_open_price > 0:
            candle_ts = (now // BUCKET_SEC) * BUCKET_SEC

            # Skip if already signaled this candle
            if candle_ts == last_signal_candle:
                await asyncio.sleep(1)
                continue

            # Displacement
            disp_bps = (futures_mid - candle_open_price) / candle_open_price * 10000

            # Book imbalance change
            current_book_imb = get_book_imbalance()
            book_imb_change = current_book_imb - early_book_imb if early_captured else 0

            # Price velocity (last 30s)
            velocity_bps = 0
            if mid_30s_ago > 0:
                velocity_bps = (futures_mid - mid_30s_ago) / mid_30s_ago * 10000

            # OFI
            _, ofi_norm, _ = get_ofi_stats(60)

            # Direction signals
            disp_up = disp_bps > 0
            book_up = book_imb_change > 0
            velocity_up = velocity_bps > 0
            ofi_up = ofi_norm > 0

            # Signal strength checks
            disp_strong = abs(disp_bps) >= DISP_THRESHOLD_BPS
            book_strong = abs(book_imb_change) >= BOOK_IMB_THRESHOLD
            velocity_strong = abs(velocity_bps) >= VELOCITY_THRESHOLD_BPS

            # Agreement: displacement + at least one of (book_imb, velocity)
            confirmations = sum([
                disp_up == book_up and book_strong,
                disp_up == velocity_up and velocity_strong,
                disp_up == ofi_up and abs(ofi_norm) >= 10,
            ])

            signals = {
                "disp_bps": disp_bps,
                "book_imb_change": book_imb_change,
                "velocity_bps": velocity_bps,
                "ofi_norm": ofi_norm,
                "confirmations": confirmations,
            }

            # Fetch Polymarket prices
            slug = f"eth-updown-5m-{candle_ts}"
            poly_prices = get_polymarket_book(slug)

            if disp_strong and confirmations >= 1:
                direction = "UP" if disp_up else "DOWN"

                # Log what we see
                fav_ask = 0
                hedge_ask = 0
                spread = 0
                if poly_prices:
                    if direction == "UP" and "UP" in poly_prices:
                        fav_ask = poly_prices["UP"]["ask"]
                        hedge_ask = poly_prices["DOWN"]["ask"] if "DOWN" in poly_prices else 0
                    elif direction == "DOWN" and "DOWN" in poly_prices:
                        fav_ask = poly_prices["DOWN"]["ask"]
                        hedge_ask = poly_prices["UP"]["ask"] if "UP" in poly_prices else 0
                    spread = fav_ask - (poly_prices.get(direction, {}).get("bid", 0))

                print(f"\n  ★ ETH SIGNAL: {direction} on eth-updown-5m", flush=True)
                print(f"    disp={disp_bps:+.1f}bps  book_chg={book_imb_change:+.4f}  "
                      f"velocity={velocity_bps:+.1f}bps  ofi={ofi_norm:+.1f}  "
                      f"confirms={confirmations}", flush=True)
                print(f"    Polymarket: fav_ask=${fav_ask:.2f}  hedge_ask=${hedge_ask:.2f}  "
                      f"spread=${spread:.2f}", flush=True)

                if DRY_RUN:
                    print(f"    [DRY RUN] Would buy {direction} — logging only", flush=True)
                else:
                    # Execute live order
                    try:
                        _r = requests.get(f"{GAMMA_BASE}/events", params={"slug": slug}, timeout=3)
                        _events = _r.json()
                        if _events:
                            _mkts = _events[0].get("markets", [])
                            if isinstance(_mkts, str):
                                _mkts = json.loads(_mkts)
                            if _mkts:
                                _tokens = _mkts[0].get("clobTokenIds", "[]")
                                if isinstance(_tokens, str):
                                    _tokens = json.loads(_tokens)
                                _fav_token = _tokens[0] if direction == "UP" else _tokens[1]
                                _hedge_token = _tokens[1] if direction == "UP" else _tokens[0]

                                # FAK buy favorite at market
                                ok, filled_shares = place_live_order(_fav_token, direction, fav_ask)

                                if ok and filled_shares > 0:
                                    # GTC buy opposite side to lock in profit
                                    # Price: (1.00 - fav_ask) * 0.80 = aim for 80% of max hedge price
                                    hedge_max = round(1.00 - fav_ask, 2)
                                    hedge_price = round(0.20, 2)  # 20% profit margin if fills
                                    hedge_shares = 7

                                    if hedge_price >= 0.05:  # don't bid pennies
                                        import subprocess as _sp
                                        hedge_dir = "DOWN" if direction == "UP" else "UP"
                                        try:
                                            _hr = _sp.run(
                                                ["python3", "/opt/polymarket-weather/place_order.py",
                                                 "--token", _hedge_token, "--side", "BUY",
                                                 "--price", str(hedge_price), "--size", str(hedge_shares),
                                                 "--type", "GTC"],
                                                capture_output=True, text=True, timeout=10,
                                            )
                                            if _hr.returncode == 0 and "OK" in _hr.stdout:
                                                locked_cost = fav_ask + hedge_price
                                                locked_profit = 1.00 - locked_cost
                                                print("    HEDGE BID: %s %.0fsh @ $%.2f (lock-in profit $%.2f if fills)" % (
                                                    hedge_dir, hedge_shares, hedge_price, locked_profit), flush=True)
                                            else:
                                                print("    HEDGE FAILED: %s" % _hr.stderr[-150:], flush=True)
                                        except Exception as _he:
                                            print("    HEDGE ERROR: %s" % _he, flush=True)

                                    # Add to redemption queue
                                    pending_redemptions.append((candle_ts, 0))
                    except Exception as _e:
                        print(f"    EXECUTION ERROR: {_e}", flush=True)

                log_trade(candle_ts, direction, signals, poly_prices)
                last_signal_candle = candle_ts

            elif secs_in == 60:
                reasons = []
                if not disp_strong:
                    reasons.append(f"|disp|={abs(disp_bps):.1f}<{DISP_THRESHOLD_BPS}")
                if confirmations < 1:
                    reasons.append(f"confirms={confirmations}<1")
                print(f"  Skip: {', '.join(reasons)}  "
                      f"disp={disp_bps:+.1f}  book={book_imb_change:+.4f}  "
                      f"vel={velocity_bps:+.1f}  ofi={ofi_norm:+.1f}", flush=True)

        # Status print
        if secs_in % 60 == 0:
            _, ofi_norm, _ = get_ofi_stats(60)
            print(f"  [{time.strftime('%H:%M:%S', time.gmtime())}] T+{secs_in}s "
                  f"mid=${futures_mid:.4f} ofi={ofi_norm:+.1f}", flush=True)

        await asyncio.sleep(1)


async def main():
    print("=" * 60, flush=True)
    print("ETH 5-MINUTE STRATEGY (DRY RUN)", flush=True)
    print("=" * 60, flush=True)
    print(f"Signals: displacement>{DISP_THRESHOLD_BPS}bps + confirmations", flush=True)
    print(f"Log: {TRADE_LOG}", flush=True)
    print(f"Dry run: {DRY_RUN}", flush=True)

    await asyncio.gather(
        depth_ws(),
        trading_loop(),
    )

if __name__ == "__main__":
    asyncio.run(main())
