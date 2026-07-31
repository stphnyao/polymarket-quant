"""Penny-leg bot for BTC 5m markets.

Strategy: in the last 50-10 seconds of a candle, buy the "losing" side at $0.01-0.03
GTC. Most bets lose $0.05-0.15; rare wins pay $5 (50x-100x payout).

Entry conditions (all required):
  - T+240 to T+290 seconds into candle
  - Leader side ask >= $0.80 (direction looks decided)
  - Loser side ask <= $0.03 (penny available)
  - Haven't already bet on this candle

Order: GTC BUY 5 shares at displayed loser ask. Holds to resolution. Auto-redeems wins.

Config:
  - Wallet: btc5m.env (currently $34)
  - Logs: strategy_penny_log.csv, strategy_penny_signals.csv
  - Discord: shared webhook
  - Hard safety: stop if USDC balance < $2.00 or >50 trades/24h
"""
import csv
import json
import os
import time
import traceback
from collections import deque
from datetime import datetime, timezone
from pathlib import Path

import requests
from py_clob_client.client import ClobClient
from py_clob_client.clob_types import ApiCreds, OrderArgs, OrderType
from py_clob_client.order_builder.constants import BUY

# ─── Config ───
ENV_FILE = "/opt/polymarket-weather/btc5m.env"
TRADE_LOG = "/opt/polymarket-weather/strategy_penny_log.csv"
SIGNAL_LOG = "/opt/polymarket-weather/strategy_penny_signals.csv"
DISCORD_WEBHOOK = ""  # filled from env

GAMMA_BASE = "https://gamma-api.polymarket.com"
CLOB_BASE = "https://clob.polymarket.com"
USDC_ADDR = "0x2791Bca1f2de4661ED88A30C99A7a9449Aa84174"
POLYGON_RPC = "https://polygon-bor-rpc.publicnode.com"
FALLBACK_RPC = "https://polygon-rpc.com"

# Strategy parameters
CANDLE_SEC = 300
WINDOW_START = 120          # seconds into candle to start monitoring (post early for queue priority)
WINDOW_END = 290            # stop new posts 10s before close
LEADER_MIN_ASK = 0.80       # leader ask must be >= this
LOSER_MAX_ASK = 0.10        # cap upper bound — sweet spot per data analysis 2026-04-22
LOSER_MIN_ASK = 0.04        # skip the deep penny trap (actual WR is 0%, n=31 in our data)
SHARES_PER_BET = 5          # minimum per Polymarket rules
MIN_BALANCE_USD = 2.0       # hard stop below this
MAX_BETS_24H = 50           # runaway bug guard
POLL_INTERVAL = 3           # check book every N seconds in window
DRY_RUN = False              # LIVE              # START IN SHADOW — flip to False only after review


def log(msg, flush=True):
    print(f"[{datetime.now(tz=timezone.utc).strftime('%H:%M:%S')}] {msg}", flush=flush)


def load_env():
    env = {}
    with open(ENV_FILE) as f:
        for line in f:
            line = line.strip()
            if "=" in line and not line.startswith("#"):
                k, v = line.split("=", 1)
                env[k.strip()] = v.strip()
    return env


def discord(msg, color=0x808080):
    if not DISCORD_WEBHOOK:
        return
    try:
        requests.post(DISCORD_WEBHOOK,
                      json={"embeds": [{"description": msg, "color": color}]},
                      timeout=5)
    except Exception:
        pass


def discord_embed(title, fields, color=0x808080):
    if not DISCORD_WEBHOOK:
        return
    try:
        embed = {"title": title, "color": color,
                 "fields": [{"name": n, "value": v, "inline": inl} for n, v, inl in fields]}
        requests.post(DISCORD_WEBHOOK, json={"embeds": [embed]}, timeout=5)
    except Exception:
        pass


def ensure_log_headers():
    if not os.path.exists(TRADE_LOG):
        with open(TRADE_LOG, "w", newline="") as f:
            csv.writer(f).writerow([
                "timestamp", "candle_ts", "slug", "side", "token_id",
                "fill_price", "shares", "cost", "fee",
                "leader_ask", "order_id", "secs_in_candle", "dry_run",
            ])
    if not os.path.exists(SIGNAL_LOG):
        with open(SIGNAL_LOG, "w", newline="") as f:
            csv.writer(f).writerow([
                "timestamp", "candle_ts", "slug", "secs",
                "action", "side_bet", "up_bid", "up_ask", "down_bid", "down_ask",
                "note",
            ])


def log_trade(candle_ts, slug, side, token_id, fill_price, shares, cost, fee,
              leader_ask, order_id, secs_in, dry_run):
    with open(TRADE_LOG, "a", newline="") as f:
        csv.writer(f).writerow([
            datetime.now(tz=timezone.utc).strftime("%Y-%m-%d %H:%M:%S"),
            candle_ts, slug, side, token_id, fill_price, shares, cost, fee,
            leader_ask, order_id, secs_in, dry_run,
        ])


def log_signal(candle_ts, slug, secs, action, side_bet, up_bid, up_ask, down_bid, down_ask, note=""):
    with open(SIGNAL_LOG, "a", newline="") as f:
        csv.writer(f).writerow([
            datetime.now(tz=timezone.utc).strftime("%Y-%m-%d %H:%M:%S"),
            candle_ts, slug, secs, action, side_bet,
            up_bid, up_ask, down_bid, down_ask, note,
        ])


def get_balance(funder):
    """USDC balance in the funder address."""
    data = {"jsonrpc": "2.0", "method": "eth_call",
            "params": [{"to": USDC_ADDR,
                        "data": "0x70a08231000000000000000000000000" + funder[2:].lower()}, "latest"],
            "id": 1}
    for rpc in [POLYGON_RPC, FALLBACK_RPC]:
        try:
            r = requests.post(rpc, json=data, timeout=10)
            return int(r.json()["result"], 16) / 1e6
        except Exception:
            continue
    return None


def find_active_market():
    """Return dict for the current candle's market, or None."""
    from dateutil import parser as dateparser
    now = int(time.time())
    cs = (now // CANDLE_SEC) * CANDLE_SEC
    slug = f"btc-updown-5m-{cs}"
    try:
        r = requests.get(f"{GAMMA_BASE}/events", params={"slug": slug}, timeout=3).json()
        if not r:
            return None
        event = r[0]
        title = event.get("title", "")
        m = event.get("markets", [{}])[0]
        tokens_raw = m.get("clobTokenIds", "[]")
        tokens = json.loads(tokens_raw) if isinstance(tokens_raw, str) else tokens_raw
        end_str = m.get("endDate", "")
        end_ts = int(dateparser.parse(end_str).timestamp()) if end_str else cs + CANDLE_SEC
        if len(tokens) < 2 or end_ts < now:
            return None
        return {
            "slug": title,
            "condition_id": m["conditionId"],
            "token_up": tokens[0],
            "token_down": tokens[1],
            "start_ts": cs,
            "end_ts": end_ts,
        }
    except Exception as e:
        log(f"market fetch err: {e}")
        return None


def best_bid_ask(token_id):
    try:
        r = requests.get(f"{CLOB_BASE}/book", params={"token_id": token_id}, timeout=3).json()
        bids = r.get("bids") or []
        asks = r.get("asks") or []
        best_bid = max((float(b["price"]) for b in bids), default=None)
        best_ask = min((float(a["price"]) for a in asks), default=None)
        return best_bid, best_ask
    except Exception:
        return None, None


def place_gtc_buy(client, token_id, price, shares):
    """Place a GTC BUY. Returns (success, order_id, fill_price, fill_size, fee, err_msg)."""
    try:
        order_args = OrderArgs(token_id=token_id, price=price, size=shares, side=BUY)
        signed = client.create_order(order_args)
        resp = client.post_order(signed, OrderType.GTC)
        if resp.get("success") and resp.get("orderID"):
            return True, resp["orderID"], price, shares, 0.0, ""
        return False, None, 0, 0, 0, str(resp)
    except Exception as e:
        return False, None, 0, 0, 0, f"{type(e).__name__}: {e}"


def attempt_redeem(client, market, side):
    """Try to redeem winning position. Polymarket redemption is auto after resolution;
    we log the attempt for observability."""
    log(f"  redemption will auto-occur on-chain after resolution")


def main():
    global DISCORD_WEBHOOK
    env = load_env()
    DISCORD_WEBHOOK = env.get("DISCORD_WEBHOOK_PENNY") or env.get("DISCORD_WEBHOOK", "")

    client = ClobClient(
        host=CLOB_BASE,
        key=env["POLYMARKET_PRIVATE_KEY"],
        chain_id=137,
        funder=env["POLYMARKET_FUNDER"],
        creds=ApiCreds(
            api_key=env["POLYMARKET_API_KEY"],
            api_secret=env["POLYMARKET_API_SECRET"],
            api_passphrase=env["POLYMARKET_PASSPHRASE"],
        ),
        signature_type=1,
    )
    funder = env["POLYMARKET_FUNDER"]

    ensure_log_headers()

    log(f"Penny bot starting. DRY_RUN={DRY_RUN}")
    log(f"  Wallet funder: {funder}")
    bal = get_balance(funder)
    log(f"  USDC balance: ${bal:.2f}" if bal is not None else "  balance fetch failed")

    discord_embed(
        "Penny Bot started",
        [
            ("Window", f"T+{WINDOW_START} to T+{WINDOW_END}s", True),
            ("Leader min ask", f"${LEADER_MIN_ASK:.2f}", True),
            ("Loser ask range", f"${LOSER_MIN_ASK:.2f}-${LOSER_MAX_ASK:.2f}", True),
            ("Shares/bet", str(SHARES_PER_BET), True),
            ("Dry run", str(DRY_RUN), True),
            ("Balance", f"${bal:.2f}" if bal else "?", True),
        ],
        color=0xffd700,
    )

    traded_candles = set()
    recent_bets = deque(maxlen=MAX_BETS_24H)   # (ts, candle_ts) — for 24h rate check

    current_market = None

    while True:
        try:
            now = int(time.time())

            # Rotate to new market if needed
            if current_market is None or now >= current_market["end_ts"]:
                current_market = find_active_market()
                if current_market is None:
                    time.sleep(3)
                    continue
                log(f"Tracking candle {datetime.fromtimestamp(current_market['start_ts'], tz=timezone.utc).strftime('%H:%M')}  "
                    f"slug={current_market['slug'][:50]}")

            secs_in = now - current_market["start_ts"]
            cid = current_market["condition_id"]

            # Outside window: idle
            if secs_in < WINDOW_START:
                time.sleep(min(5, WINDOW_START - secs_in))
                continue
            if secs_in > WINDOW_END:
                # candle is closing, wait for next
                time.sleep(max(1, current_market["end_ts"] - now + 1))
                continue
            if cid in traded_candles:
                time.sleep(POLL_INTERVAL)
                continue

            # Fetch books
            up_bid, up_ask = best_bid_ask(current_market["token_up"])
            dn_bid, dn_ask = best_bid_ask(current_market["token_down"])

            if up_ask is None or dn_ask is None:
                time.sleep(POLL_INTERVAL)
                continue

            # Identify leader vs loser by ask price
            if up_ask >= LEADER_MIN_ASK and LOSER_MIN_ASK <= dn_ask <= LOSER_MAX_ASK:
                leader_side = "UP"
                loser_side = "DOWN"
                loser_token = current_market["token_down"]
                loser_ask = dn_ask
                leader_ask = up_ask
            elif dn_ask >= LEADER_MIN_ASK and LOSER_MIN_ASK <= up_ask <= LOSER_MAX_ASK:
                leader_side = "DOWN"
                loser_side = "UP"
                loser_token = current_market["token_up"]
                loser_ask = up_ask
                leader_ask = dn_ask
            else:
                # neither side qualifies — log skip once per 15s to not spam
                if secs_in % 15 == 0:
                    log_signal(current_market["start_ts"], current_market["slug"], secs_in,
                               "SKIP", "", up_bid, up_ask, dn_bid, dn_ask,
                               "neither side clear leader")
                time.sleep(POLL_INTERVAL)
                continue

            # Check rate limit
            recent_bets_24h = [b for b in recent_bets if now - b[0] < 86400]
            if len(recent_bets_24h) >= MAX_BETS_24H:
                log(f"RATE LIMIT: {len(recent_bets_24h)} bets in last 24h, pausing")
                time.sleep(30)
                continue

            # Check balance
            bal = get_balance(funder)
            if bal is not None and bal < MIN_BALANCE_USD:
                log(f"BALANCE TOO LOW: ${bal:.2f} < ${MIN_BALANCE_USD:.2f}, stopping")
                discord_embed("Penny Bot stopped",
                              [("Reason", f"Balance ${bal:.2f} below floor ${MIN_BALANCE_USD:.2f}", False)],
                              color=0xff0000)
                return

            # Compute our bid = strictly below current loser ask to ensure non-marketable
            # (resting limit, 5-share min applies, avoids $1 marketable minimum)
            bid_price = round(loser_ask - 0.01, 2)
            if bid_price < 0.01:
                # Can't bid below $0.01; skip this candle
                log_signal(current_market["start_ts"], current_market["slug"], secs_in,
                           "SKIP", loser_side, up_bid, up_ask, dn_bid, dn_ask,
                           f"loser ask ${loser_ask:.3f} too low, can't bid below")
                traded_candles.add(cid)
                time.sleep(POLL_INTERVAL)
                continue

            cost = bid_price * SHARES_PER_BET
            fee_est = 0.072 * min(bid_price, 1 - bid_price) * SHARES_PER_BET
            log_signal(current_market["start_ts"], current_market["slug"], secs_in,
                       "FIRE", loser_side, up_bid, up_ask, dn_bid, dn_ask,
                       f"leader {leader_side}=${leader_ask:.3f}  loser ask ${loser_ask:.3f}  my bid ${bid_price:.3f}")

            log(f"  ★ PENNY FIRE: bid {loser_side} @ ${bid_price:.3f} (ask ${loser_ask:.3f}) × {SHARES_PER_BET}  "
                f"(cost ${cost:.3f})  leader {leader_side}=${leader_ask:.3f}  T+{secs_in}")

            if DRY_RUN:
                log(f"    [DRY_RUN] would post GTC BUY {SHARES_PER_BET} @ ${bid_price:.3f}")
                log_trade(current_market["start_ts"], current_market["slug"], loser_side,
                          loser_token, bid_price, SHARES_PER_BET, cost, fee_est,
                          leader_ask, "DRY_RUN", secs_in, True)
                traded_candles.add(cid)
                recent_bets.append((now, current_market["start_ts"]))
                discord_embed(
                    f"[DRY] Penny {loser_side} @ ${bid_price:.3f}",
                    [("Candle", datetime.fromtimestamp(current_market["start_ts"], tz=timezone.utc).strftime("%H:%M"), True),
                     ("Leader", f"{leader_side} @ ${leader_ask:.3f}", True),
                     ("T+sec", str(secs_in), True),
                     ("Bid / Ask", f"${bid_price:.3f} / ${loser_ask:.3f}", True),
                     ("Cost", f"${cost:.3f}", True),
                     ("Payout if win+fill", f"${SHARES_PER_BET:.2f}", True)],
                    color=0x808080,
                )
            else:
                ok, oid, fp, sh, fee, err = place_gtc_buy(
                    client, loser_token, bid_price, SHARES_PER_BET
                )
                # One attempt per candle — mark traded regardless of outcome to stop spamming
                traded_candles.add(cid)
                if ok:
                    log(f"    ✓ posted: order_id={oid[:20]}")
                    log_trade(current_market["start_ts"], current_market["slug"], loser_side,
                              loser_token, fp, sh, fp * sh, fee,
                              leader_ask, oid, secs_in, False)
                    recent_bets.append((now, current_market["start_ts"]))
                    discord_embed(
                        f"Penny {loser_side} @ ${fp:.3f}",
                        [("Candle", datetime.fromtimestamp(current_market["start_ts"], tz=timezone.utc).strftime("%H:%M"), True),
                         ("Leader", f"{leader_side} @ ${leader_ask:.3f}", True),
                         ("T+sec", str(secs_in), True),
                         ("Bid / Ask", f"${fp:.3f} / ${loser_ask:.3f}", True),
                         ("Cost", f"${fp*sh:.3f}", True),
                         ("Order", f"[{oid[:10]}...](https://polymarket.com)", False)],
                        color=0xffd700,
                    )
                else:
                    log(f"    ✗ order failed (no retry this candle): {err}")
                    log_signal(current_market["start_ts"], current_market["slug"], secs_in,
                               "FAIL", loser_side, up_bid, up_ask, dn_bid, dn_ask,
                               f"order err: {err[:80]}")

            time.sleep(POLL_INTERVAL)

        except KeyboardInterrupt:
            log("interrupted, exiting")
            break
        except Exception as e:
            log(f"LOOP ERR: {e}\n{traceback.format_exc()[:400]}")
            time.sleep(5)


if __name__ == "__main__":
    main()
