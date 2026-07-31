import os
#!/usr/bin/env python3
"""
P&L Dashboard — uses actual CLOB fills, filters to Strategy G trades.
Run: python3 pnl_dashboard.py
"""
import csv, numpy as np, requests, time, os
from collections import defaultdict
from datetime import datetime
from scipy.stats import binomtest

DISCORD_WEBHOOK = os.environ.get("DISCORD_WEBHOOK", "")
BTC5M_ENV = "/opt/polymarket-weather/btc5m.env"
TRADE_LOG = "/opt/polymarket-weather/strategy_g_log.csv"
STARTING_BALANCE = 72.0     # Strategy G wallet running balance at switchover
FEE_RATE = 0.072            # Polymarket crypto taker fee
STRAT_START = 1776425159    # Strategy G first trade: 2026-04-16 23:25 UTC
STRAT_TRADE_SIZE = 4.75     # price * shares for $5 FOK @ $0.95 orders
STRAT_TOLERANCE = 0.15      # filter tolerance (matches any ~$4.75 cost trade)

def discord_notify(msg, color=0x3498db):
    try:
        requests.post(DISCORD_WEBHOOK, json={"embeds": [{"description": msg, "color": color}]}, timeout=5)
    except:
        pass


def discord_embed(title, fields, color=0x3498db, description=None):
    try:
        embed = {"title": title, "color": color}
        if description:
            embed["description"] = description
        if fields:
            embed["fields"] = [{"name": n, "value": v, "inline": inl} for n, v, inl in fields]
        requests.post(DISCORD_WEBHOOK, json={"embeds": [embed]}, timeout=5)
    except:
        pass

def get_wallet_balance():
    funder = None
    with open(BTC5M_ENV) as f:
        for line in f:
            if line.startswith("POLYMARKET_FUNDER="):
                funder = line.strip().split("=", 1)[1]
    if not funder:
        return None
    usdc = "0x2791Bca1f2de4661ED88A30C99A7a9449Aa84174"
    data = {"jsonrpc": "2.0", "method": "eth_call",
            "params": [{"to": usdc, "data": "0x70a08231000000000000000000000000" + funder[2:].lower()}, "latest"],
            "id": 1}
    for rpc in ["https://polygon-bor-rpc.publicnode.com", "https://rpc.ankr.com/polygon"]:
        try:
            r = requests.post(rpc, json=data, timeout=10)
            return int(r.json()["result"], 16) / 1e6
        except:
            continue
    return None

def load_directions():
    """Prefer Chainlink (Polymarket resolves on Chainlink). Fallback: Binance CSV then API.
    Returns (dirs_dict, source_label). Source is per-candle but we report the primary one."""
    dirs = {}
    source = "chainlink"
    chainlink_path = "/opt/polymarket-weather/chainlink_5m_directions.csv"
    if os.path.exists(chainlink_path):
        with open(chainlink_path) as f:
            for row in csv.DictReader(f):
                dirs[int(row["candle_start"])] = row["direction"]
    if not dirs:
        source = "binance"
        with open("/opt/polymarket-weather/binance_5m_directions.csv") as f:
            for row in csv.DictReader(f):
                dirs[int(row["candle_start"])] = row["direction"]
    # Backfill missing recent candles from Binance futures (never overwrites Chainlink labels)
    try:
        latest = max(dirs.keys()) if dirs else int(time.time()) - 7200
        resp = requests.get("https://fapi.binance.com/fapi/v1/klines", params={
            "symbol": "BTCUSDT", "interval": "5m",
            "startTime": (latest - 7200) * 1000, "limit": 500}, timeout=5)
        for k in resp.json():
            cs = k[0] // 1000
            if cs not in dirs:
                dirs[cs] = "UP" if float(k[4]) >= float(k[1]) else "DOWN"
    except Exception:
        pass
    return dirs, source

print("=" * 70)
print("P&L DASHBOARD — %s UTC" % datetime.utcnow().strftime("%Y-%m-%d %H:%M"))
print("=" * 70)

# Wallet balance
balance = get_wallet_balance()
if balance is not None:
    actual_pnl = balance - STARTING_BALANCE
    print("\nWallet: $%.2f (started ~$%.0f) -> ACTUAL P&L: $%+.2f" % (balance, STARTING_BALANCE, actual_pnl))
else:
    print("\nCould not get wallet balance")
    actual_pnl = None
    balance = 0

# Load directions (Chainlink preferred; Polymarket resolves on Chainlink)
dirs, dirs_source = load_directions()
print("\nGround truth: %s" % dirs_source.upper())

# Get CLOB trades
try:
    env = dict(l.strip().split("=", 1) for l in open(BTC5M_ENV) if "=" in l and not l.startswith("#"))
    from py_clob_client.client import ClobClient
    from py_clob_client.clob_types import ApiCreds
    c = ClobClient("https://clob.polymarket.com", key=env["POLYMARKET_PRIVATE_KEY"], chain_id=137,
                   funder=env["POLYMARKET_FUNDER"],
                   creds=ApiCreds(api_key=env["POLYMARKET_API_KEY"],
                                  api_secret=env["POLYMARKET_API_SECRET"],
                                  api_passphrase=env["POLYMARKET_PASSPHRASE"]),
                   signature_type=1)
    all_trades = c.get_trades()

    # Filter to Strategy G: buys since start, ~$4.75 cost
    all_buys = [t for t in all_trades if int(t.get("match_time", 0) or 0) >= STRAT_START and t["side"] == "BUY"]
    strat_g = [t for t in all_buys if abs(float(t["price"]) * float(t["size"]) - STRAT_TRADE_SIZE) <= STRAT_TOLERANCE]

    print("\nCLOB fills: %d total buys, %d Strategy G (cost ~$4.75)" % (len(all_buys), len(strat_g)))
    if len(all_buys) > len(strat_g):
        non_strat = len(all_buys) - len(strat_g)
        print("  (%d non-Strategy-G trades filtered out)" % non_strat)

    # Resolve trades
    results = []
    for t in strat_g:
        mt = int(t.get("match_time", 0) or 0)
        cs = (mt // 300) * 300
        outcome = t.get("outcome", "")
        direction = "Up" if outcome == "Up" else "Down"
        actual = dirs.get(cs)
        shares = float(t["size"])
        fill_price = float(t["price"])
        cost = fill_price * shares
        fee = FEE_RATE * (1 - fill_price) * shares

        if actual is None:
            continue

        correct = (direction == "Up" and actual == "UP") or (direction == "Down" and actual == "DOWN")

        if correct:
            pnl = shares * 1.0 - cost - fee  # redemption - cost - fee
        else:
            pnl = -(cost + fee)

        results.append({
            "correct": correct, "pnl": pnl, "price": fill_price,
            "shares": shares, "cost": cost, "fee": fee,
            "day": time.strftime("%Y-%m-%d", time.gmtime(mt)),
            "time": time.strftime("%H:%M", time.gmtime(mt)),
            "side": direction,
        })

    w = sum(1 for r in results if r["correct"])
    l = sum(1 for r in results if not r["correct"])
    n = w + l

    if n > 0:
        wr = w / n
        total_pnl = sum(r["pnl"] for r in results)
        total_cost = sum(r["cost"] for r in results)
        total_fees = sum(r["fee"] for r in results)
        avg_fill = np.mean([r["price"] for r in results])
        p = binomtest(w, n, 0.5, alternative="greater").pvalue

        print("\n--- PERFORMANCE ---")
        print("Resolved: %dW/%dL = %.1f%% WR (p=%.4f)" % (w, l, wr * 100, p))
        print("Avg fill: $%.3f | Total fees: $%.2f" % (avg_fill, total_fees))
        print("Computed PnL: $%+.2f ($%+.2f/trade)" % (total_pnl, total_pnl / n))
        if actual_pnl is not None:
            print("Wallet PnL:   $%+.2f (ground truth)" % actual_pnl)

        # Daily breakdown
        daily = defaultdict(lambda: {"w": 0, "l": 0, "pnl": 0})
        for r in results:
            d = daily[r["day"]]
            d["pnl"] += r["pnl"]
            if r["correct"]:
                d["w"] += 1
            else:
                d["l"] += 1

        print("\n--- DAILY ---")
        print("%-12s %4s %4s %5s %8s" % ("Date", "W", "L", "WR", "PnL"))
        print("-" * 38)
        for day in sorted(daily.keys()):
            d = daily[day]
            tot = d["w"] + d["l"]
            print("%-12s %4d %4d %4.0f%% $%+7.2f" % (
                day, d["w"], d["l"], d["w"] / tot * 100, d["pnl"]))

        # Fill price analysis
        print("\n--- BY ENTRY PRICE ---")
        print("%-12s %4s %4s %5s %8s %9s" % ("Entry", "W", "L", "WR", "PnL", "PnL/trade"))
        print("-" * 48)
        for lo, hi in [(0, 0.50), (0.50, 0.60), (0.60, 0.70), (0.70, 0.80), (0.80, 0.90), (0.90, 1.0)]:
            bucket = [r for r in results if lo <= r["price"] < hi]
            if not bucket:
                continue
            bw = sum(1 for r in bucket if r["correct"])
            bn = len(bucket)
            bpnl = sum(r["pnl"] for r in bucket)
            print("$%.2f-%.2f  %4d %4d %4.0f%% $%+7.2f $%+8.2f" % (
                lo, hi, bw, bn - bw, bw / bn * 100, bpnl, bpnl / bn))

        # Last 10 trades
        print("\n--- LAST 10 TRADES ---")
        for r in results[-10:]:
            wl = "W" if r["correct"] else "L"
            print("  %s %s %s %-4s %5.1fsh @ $%.2f -> $%+.2f" % (
                r["day"][5:], r["time"], wl, r["side"],
                r["shares"], r["price"], r["pnl"]))

        # Discord (embed with fields)
        if actual_pnl is not None:
            today_pnl = daily.get(datetime.utcnow().strftime("%Y-%m-%d"), {"pnl": 0.0, "w": 0, "l": 0})
            today_total = today_pnl["w"] + today_pnl["l"]
            fields = [
                ("Wallet", f"${balance:.2f}", True),
                ("Total P&L", f"${actual_pnl:+.2f}", True),
                ("Overall WR", f"{w}W / {l}L  ({wr*100:.0f}%)", True),
                ("Avg fill", f"${avg_fill:.3f}", True),
                ("Fees paid", f"${total_fees:.2f}", True),
                ("Computed P&L", f"${total_pnl:+.2f}  (${total_pnl/n:+.2f}/trade)", True),
            ]
            if today_total:
                fields.append((
                    "Today",
                    f"{today_pnl['w']}W / {today_pnl['l']}L  (${today_pnl['pnl']:+.2f})",
                    False,
                ))
            discord_embed(
                f"Strategy G — Daily P&L ({dirs_source.upper()} truth)",
                fields,
                color=0x2ecc71 if actual_pnl > 0 else 0xe74c3c,
            )

except Exception as e:
    print("\nError: %s" % e)
    import traceback
    traceback.print_exc()

# New format log check
if os.path.exists(TRADE_LOG):
    with open(TRADE_LOG) as f:
        new_trades = list(csv.DictReader(f))
    if new_trades and "fill_price" in new_trades[0]:
        print("\n--- NEW LOG FORMAT ---")
        print("Trades with fill data: %d" % len(new_trades))
        for t in new_trades[-5:]:
            print("  %s %-4s fill=$%s cost=$%s fee=$%s" % (
                t["timestamp"][:16], t["side"],
                t.get("fill_price", "?"), t.get("fill_cost", "?"), t.get("fee", "?")))
