import os
#!/usr/bin/env python3
"""
Rolling Threshold Optimizer
Runs daily (or every N trades), evaluates strategy variants on recent data,
picks the best configuration, and updates the bot.

Ranks by EDGE (WR - avg_ask) — the true profit margin after entry cost.

Usage: python3 rolling_optimizer.py [--dry-run]
"""
import csv, numpy as np, json, os, sys, time, requests
from collections import defaultdict
from datetime import datetime
from scipy.stats import binomtest

CONFIG_FILE = "/opt/polymarket-weather/optimizer_config.json"
BOT_FILE = "/opt/polymarket-weather/strategy_b_ofi30_disp.py"
LOG_FILE = "/opt/polymarket-weather/optimizer_log.csv"
DISCORD_WEBHOOK = os.environ.get("DISCORD_WEBHOOK", "")
DRY_RUN = "--dry-run" in sys.argv
WR_STRESS_DROP = 0.05  # stress test: what if WR drops 5%?


def discord_notify(msg, color=0x3498db):
    try:
        requests.post(DISCORD_WEBHOOK, json={"embeds": [{"description": msg, "color": color}]}, timeout=5)
    except:
        pass


def load_data():
    """Load all available signal + outcome data."""
    # Binance directions
    dirs = {}
    with open("/opt/polymarket-weather/binance_5m_directions.csv") as f:
        for row in csv.DictReader(f):
            dirs[int(row["candle_start"])] = row["direction"]

    # Try to update from Binance
    try:
        resp = requests.get("https://fapi.binance.com/fapi/v1/klines", params={
            "symbol": "BTCUSDT", "interval": "5m",
            "startTime": (max(dirs.keys()) - 3600) * 1000, "limit": 500}, timeout=5)
        for k in resp.json():
            dirs[k[0] // 1000] = "UP" if float(k[4]) >= float(k[1]) else "DOWN"
        with open("/opt/polymarket-weather/binance_5m_directions.csv", "w") as f:
            w = csv.writer(f)
            w.writerow(["candle_start", "open", "close", "direction"])
            for ts in sorted(dirs.keys()):
                w.writerow([ts, 0, 0, dirs[ts]])
    except:
        pass

    # OFI data
    ofi_map = {}
    for f_path in ["/opt/polymarket-weather/micro_ticks_old2.csv",
                   "/opt/polymarket-weather/micro_ticks.csv"]:
        try:
            with open(f_path) as f:
                for t in csv.DictReader(f):
                    secs = int(t["secs_in_candle"])
                    if 55 <= secs <= 80:
                        ts = int(t["ts"])
                        cs = ((ts - secs) // 300) * 300
                        ofi_map[cs] = float(t.get("ofi_norm_1m", 0))
        except:
            pass

    # Depth change data
    depth_files = ["/opt/polymarket-weather/micro_depth.csv",
                   "/opt/polymarket-weather/micro_depth_old.csv",
                   "/opt/polymarket-weather/micro_depth_old2.csv"]
    candle_depth = defaultdict(list)
    for f_path in depth_files:
        try:
            with open(f_path) as f:
                for r in csv.DictReader(f):
                    secs = int(r.get("secs_in_candle", 0))
                    ts = int(r["ts"])
                    cs = ((ts - secs) // 300) * 300
                    bid_to = float(r.get("bid_depth_to_open", 0))
                    ask_to = float(r.get("ask_depth_to_open", 0))
                    candle_depth[cs].append({"secs": secs, "net": bid_to - ask_to})
        except:
            pass

    # Compute depth changes for various time pairs
    depth_changes = {}
    for start_t in [5, 10, 15]:
        for end_t in [50, 55, 60, 70]:
            key = (start_t, end_t)
            depth_changes[key] = {}
            for cs, snaps in candle_depth.items():
                early = late = None
                for s in snaps:
                    if abs(s["secs"] - start_t) < 8 and early is None:
                        early = s
                    if abs(s["secs"] - end_t) < 8:
                        late = s
                if early and late:
                    depth_changes[key][cs] = late["net"] - early["net"]

    # CLOB prices
    clob_prices = defaultdict(dict)
    try:
        with open("/opt/polymarket-weather/micro_clob_book.csv") as f:
            for r in csv.DictReader(f):
                secs = int(r.get("secs_in_candle", 0))
                if 58 <= secs <= 72 and "btc" in r.get("slug", ""):
                    try:
                        cs = int(r["slug"].split("-")[-1])
                    except:
                        continue
                    side = r["side"]
                    clob_prices[cs][side] = {"bid": float(r["best_bid"]), "ask": float(r["best_ask"])}
    except:
        pass

    return dirs, ofi_map, depth_changes, clob_prices


def evaluate_strategy(dirs, ofi_map, depth_changes, clob_prices,
                      ofi_thresh, depth_pair, use_depth, window_candles=None):
    """Evaluate a strategy variant. Returns metrics dict with cost-aware metrics."""
    trades = []
    dc_map = depth_changes.get(depth_pair, {})

    candles = sorted(set(ofi_map.keys()) & set(dirs.keys()))
    if window_candles:
        candles = candles[-window_candles:]

    for cs in candles:
        ofi = ofi_map.get(cs, 0)
        if abs(ofi) < ofi_thresh:
            continue
        ofi_up = ofi > 0

        if use_depth:
            dc = dc_map.get(cs)
            if dc is None or dc == 0:
                continue
            if (dc > 0) != ofi_up:
                continue

        favorite = "UP" if ofi_up else "DOWN"
        actual = dirs[cs]
        correct = favorite == actual

        # Get CLOB price if available
        fav_ask = 0.70  # default estimate
        has_clob = cs in clob_prices and favorite in clob_prices[cs]
        if has_clob:
            fav_ask = clob_prices[cs][favorite]["ask"]
            if fav_ask <= 0.01 or fav_ask >= 0.99:
                fav_ask = 0.70
                has_clob = False

        # PnL in dollars for a $5 position
        trade_size = 5.0
        shares = trade_size / fav_ask if fav_ask > 0 else 0
        fee = 0.072 * (1 - fav_ask) * shares  # taker fee
        cost = trade_size + fee
        if correct:
            payout = shares * 1.0  # $1 per share on win
            pnl = payout - cost
        else:
            pnl = -cost  # lose everything + fee
        trades.append({"correct": correct, "pnl": pnl, "ask": fav_ask, "has_clob": has_clob,
                       "cost": cost, "fee": fee})

    if len(trades) < 15:
        return None

    wins = sum(1 for t in trades if t["correct"])
    n = len(trades)
    wr = wins / n
    avg_ask = np.mean([t["ask"] for t in trades])
    total_pnl = sum(t["pnl"] for t in trades)
    pnl_std = np.std([t["pnl"] for t in trades], ddof=1)
    sharpe = (total_pnl / n) / pnl_std if pnl_std > 0 else 0
    edge = wr - avg_ask
    total_fees = sum(t["fee"] for t in trades)
    p_val = binomtest(wins, n, 0.5, alternative="greater").pvalue
    clob_pct = sum(1 for t in trades if t["has_clob"]) / n * 100

    # Kelly fraction: f* = (p*b - q) / b where b = (1-ask)/ask
    b = (1 - avg_ask) / avg_ask if avg_ask > 0 else 0
    kelly = (wr * b - (1 - wr)) / b if b > 0 else 0
    kelly = max(kelly, 0)

    # Stress test: PnL/trade (in dollars) if WR drops by WR_STRESS_DROP
    stress_wr = wr - WR_STRESS_DROP
    avg_shares = 5.0 / avg_ask if avg_ask > 0 else 0
    avg_fee = 0.072 * (1 - avg_ask) * avg_shares
    avg_cost = 5.0 + avg_fee
    stress_pnl = stress_wr * (avg_shares - avg_cost) - (1 - stress_wr) * avg_cost

    return {
        "wr": wr, "n": n, "avg_ask": avg_ask,
        "pnl_per_trade": total_pnl / n, "sharpe": sharpe,
        "edge": edge, "p_val": p_val, "total_pnl": total_pnl,
        "kelly": kelly, "stress_pnl": stress_pnl, "clob_pct": clob_pct,
        "total_fees": total_fees,
    }


def find_best_config(dirs, ofi_map, depth_changes, clob_prices):
    """Test all strategy variants and return the best, ranked by edge."""
    variants = []

    for ofi_thresh in [10, 15, 20, 25, 30, 40, 50]:
        for depth_pair in [(5, 60), (10, 60), (10, 70), (15, 60), (15, 70)]:
            for use_depth in [True, False]:
                name = "OFI>=%d" % ofi_thresh
                if use_depth:
                    name += " + depth T+%d->T+%d" % depth_pair

                result = evaluate_strategy(
                    dirs, ofi_map, depth_changes, clob_prices,
                    ofi_thresh, depth_pair, use_depth)

                if result and result["n"] >= 15:
                    variants.append({
                        "name": name,
                        "ofi_thresh": ofi_thresh,
                        "depth_pair": depth_pair,
                        "use_depth": use_depth,
                        **result,
                    })

    if not variants:
        return None

    # Filter: only consider variants with positive stress PnL (robust to WR decay)
    robust = [v for v in variants if v["stress_pnl"] > 0]
    if robust:
        variants = robust

    # Rank by edge (WR - avg entry price) — true profit margin
    variants.sort(key=lambda v: v["edge"], reverse=True)

    return variants


def update_bot(best):
    """Update the bot's config file with new parameters."""
    with open(BOT_FILE) as f:
        content = f.read()

    # Update OFI threshold
    import re
    content = re.sub(r'OFI_THRESHOLD = \d+', 'OFI_THRESHOLD = %d' % best["ofi_thresh"], content)

    # Update depth timing
    st, et = best["depth_pair"]
    content = re.sub(r'await asyncio\.sleep\(\d+\)  # wait until T\+\d+',
                     'await asyncio.sleep(%d)  # wait until T+%d' % (st, st), content)
    content = re.sub(r'ENTRY_MODE == "OFI_ONLY" and \d+ <= secs_in <= \d+',
                     'ENTRY_MODE == "OFI_ONLY" and %d <= secs_in <= %d' % (et - 5, et + 10), content)

    with open(BOT_FILE, 'w') as f:
        f.write(content)


def log_optimization(variants, best):
    """Log optimization results with cost-aware metrics."""
    row = {
        "timestamp": datetime.utcnow().strftime("%Y-%m-%d %H:%M:%S"),
        "best_name": best["name"],
        "best_wr": round(best["wr"] * 100, 1),
        "best_n": best["n"],
        "best_avg_ask": round(best["avg_ask"], 3),
        "best_edge": round(best["edge"] * 100, 1),
        "best_sharpe": round(best["sharpe"], 3),
        "best_kelly": round(best["kelly"] * 100, 1),
        "best_stress_pnl": round(best["stress_pnl"], 4),
        "best_pnl": round(best["pnl_per_trade"], 4),
        "best_clob_pct": round(best["clob_pct"], 0),
        "variants_tested": len(variants),
    }
    file_exists = os.path.exists(LOG_FILE)
    with open(LOG_FILE, "a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=row.keys())
        if not file_exists:
            writer.writeheader()
        writer.writerow(row)


def main():
    print("=" * 60)
    print("ROLLING THRESHOLD OPTIMIZER (edge-ranked)")
    print("=" * 60)
    print("Time: %s UTC" % datetime.utcnow().strftime("%Y-%m-%d %H:%M"))
    print("Dry run: %s" % DRY_RUN)

    # Load data
    dirs, ofi_map, depth_changes, clob_prices = load_data()
    print("\nData: %d directions, %d OFI, %d CLOB prices" % (
        len(dirs), len(ofi_map), len(clob_prices)))

    # Find best config
    variants = find_best_config(dirs, ofi_map, depth_changes, clob_prices)

    if not variants:
        print("No valid variants found")
        return

    best = variants[0]

    # Show top 10 with full cost-aware metrics
    print("\nTop 10 by Edge (WR - avg entry price):")
    header = "%-35s %4s %5s %6s %7s %8s %7s %6s %8s" % (
        "Strategy", "n", "WR", "AvgAsk", "Edge", "PnL/trd", "Sharpe", "Kelly", "Stress")
    print(header)
    print("-" * len(header))
    for v in variants[:10]:
        print("%-35s %4d %4.0f%% $%.3f %+5.1f%% $%+.3f %6.3f %5.1f%% $%+.4f" % (
            v["name"], v["n"], v["wr"]*100, v["avg_ask"], v["edge"]*100,
            v["pnl_per_trade"], v["sharpe"], v["kelly"]*100, v["stress_pnl"]))

    # Best config summary
    print("\nBest: %s" % best["name"])
    print("  WR: %.1f%% | Avg ask: $%.3f | Edge: %+.1f%%" % (
        best["wr"]*100, best["avg_ask"], best["edge"]*100))
    print("  Sharpe: %.3f | Kelly: %.1f%% | Stress (WR-5%%): $%+.4f/trade" % (
        best["sharpe"], best["kelly"]*100, best["stress_pnl"]))
    print("  CLOB price coverage: %.0f%%" % best["clob_pct"])

    # Log
    log_optimization(variants, best)

    if DRY_RUN:
        print("\n[DRY RUN] Would update bot to: %s" % best["name"])
    else:
        # Check if config actually changed
        with open(BOT_FILE) as f:
            current = f.read()

        import re
        current_thresh = int(re.search(r'OFI_THRESHOLD = (\d+)', current).group(1))

        if current_thresh != best["ofi_thresh"]:
            print("\nUpdating bot: OFI threshold %d -> %d" % (current_thresh, best["ofi_thresh"]))
            update_bot(best)

            # Restart bot
            import subprocess, signal
            for line in subprocess.check_output(["ps", "aux"]).decode().split("\n"):
                if "strategy_b" in line and "grep" not in line:
                    pid = int(line.split()[1])
                    os.kill(pid, signal.SIGTERM)
            time.sleep(2)
            subprocess.Popen(["python3", "-u", BOT_FILE],
                stdout=open("/opt/polymarket-weather/strategy_b.log", "a"),
                stderr=subprocess.STDOUT)

            discord_notify(
                "**Optimizer Updated Bot**\n"
                "New config: %s\n"
                "WR: %.1f%% | Edge: %+.1f%% | Avg ask: $%.3f\n"
                "Kelly: %.1f%% | Stress: $%+.4f/trade" % (
                    best["name"], best["wr"]*100, best["edge"]*100,
                    best["avg_ask"], best["kelly"]*100, best["stress_pnl"]),
                color=0xf39c12)
            print("Bot restarted with new config")
        else:
            print("\nNo change needed — current config is already optimal")
            discord_notify(
                "**Optimizer Check**\n"
                "Current config optimal: %s\n"
                "WR: %.1f%% | Edge: %+.1f%% | Avg ask: $%.3f\n"
                "Kelly: %.1f%% | Stress: $%+.4f" % (
                    best["name"], best["wr"]*100, best["edge"]*100,
                    best["avg_ask"], best["kelly"]*100, best["stress_pnl"]),
                color=0x95a5a6)


if __name__ == "__main__":
    main()
