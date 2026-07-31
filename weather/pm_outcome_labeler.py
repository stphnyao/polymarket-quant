"""Pull Polymarket's actual market outcomes for BTC/SOL/XRP 5m candles.

This is the true ground truth — the value our trades resolve against.
Polymarket's Gamma API returns outcomePrices = ["1","0"] for UP-won, ["0","1"] for DOWN-won.

Loops through all candle timestamps found in signal logs, fetches outcome,
writes {asset}_5m_polymarket_outcomes.csv. Idempotent — if outcome already cached, skips.

Safe to run repeatedly; new resolved candles get added incrementally.
"""
import csv
import json
import os
import time
from datetime import datetime, timezone
from pathlib import Path

import requests

GAMMA_BASE = "https://gamma-api.polymarket.com"
CANDLE_SEC = 300

ASSETS = {
    "btc": {
        "slug_prefix": "btc-updown-5m",
        "output_csv": "/opt/polymarket-weather/btc_5m_polymarket_outcomes.csv",
        "signal_source": ["/opt/polymarket-weather/pm_book_log.csv", "/opt/polymarket-weather/strategy_g_hf.csv",
                         "/opt/polymarket-weather/strategy_c_hf.csv",
                         "/opt/polymarket-weather/strategy_k_hf.csv"],
    },
    "sol": {
        "slug_prefix": "sol-updown-5m",
        "output_csv": "/opt/polymarket-weather/sol_5m_polymarket_outcomes.csv",
        "signal_source": ["/opt/polymarket-weather/sol_strategy_log.csv"],
    },
    "xrp": {
        "slug_prefix": "xrp-updown-5m",
        "output_csv": "/opt/polymarket-weather/xrp_5m_polymarket_outcomes.csv",
        "signal_source": ["/opt/polymarket-weather/xrp_strategy_log.csv"],
    },
}


def load_cached(path):
    cache = {}
    if not os.path.exists(path):
        return cache
    with open(path) as f:
        for r in csv.DictReader(f):
            try:
                cs = int(r["candle_start"])
                cache[cs] = r
            except Exception:
                continue
    return cache


def extract_candle_starts(paths):
    cs_set = set()
    for path in paths:
        if not os.path.exists(path):
            continue
        with open(path) as f:
            header = f.readline().strip().split(",")
            # Try to find candle_ts column or derive from timestamp
            cs_col = None
            ts_col = None
            for i, h in enumerate(header):
                if h in ("candle_ts", "candle_start"):
                    cs_col = i
                if h == "timestamp":
                    ts_col = i
            for line in f:
                parts = line.strip().split(",")
                try:
                    if cs_col is not None and cs_col < len(parts):
                        cs = int(parts[cs_col])
                    elif ts_col is not None and ts_col < len(parts):
                        ts = datetime.strptime(parts[ts_col], "%Y-%m-%d %H:%M:%S").timestamp()
                        cs = int(ts // CANDLE_SEC * CANDLE_SEC)
                    else:
                        continue
                    cs_set.add(cs)
                except Exception:
                    continue
    return sorted(cs_set)


def fetch_outcome(slug):
    """Return dict with direction ('UP'/'DOWN'/None), closed, resolution_status."""
    try:
        r = requests.get(f"{GAMMA_BASE}/events", params={"slug": slug}, timeout=5)
        events = r.json()
        if not events:
            return None
        m = events[0]["markets"][0]
        closed = m.get("closed", False)
        status = m.get("umaResolutionStatus", "")
        op_raw = m.get("outcomePrices", "")
        if isinstance(op_raw, str):
            try:
                op = json.loads(op_raw)
            except Exception:
                op = []
        else:
            op = op_raw or []
        direction = None
        if closed and status == "resolved" and len(op) == 2:
            # outcomePrices is [up_price, down_price]. Winning side is "1", losing is "0".
            if op[0] == "1" and op[1] == "0":
                direction = "UP"
            elif op[0] == "0" and op[1] == "1":
                direction = "DOWN"
        return {
            "direction": direction,
            "closed": closed,
            "status": status,
            "outcome_prices": op,
        }
    except Exception:
        return None


def process_asset(asset, config):
    print(f"\n━━ {asset.upper()} ━━")
    cached = load_cached(config["output_csv"])
    candle_starts = extract_candle_starts(config["signal_source"])
    now = int(time.time())
    # Only process candles that have ended (+60s buffer for resolution)
    to_process = [cs for cs in candle_starts if cs + CANDLE_SEC + 60 < now and cs not in cached]
    print(f"  signals span {len(candle_starts)} candles")
    print(f"  cached outcomes: {len(cached)}")
    print(f"  new to fetch: {len(to_process)}")
    if not to_process:
        return

    header_needed = not os.path.exists(config["output_csv"])
    new_rows = 0
    f = open(config["output_csv"], "a", newline="")
    w = csv.writer(f)
    if header_needed:
        w.writerow(["candle_start", "slug", "direction", "closed", "status", "outcome_prices"])

    try:
        for i, cs in enumerate(to_process):
            slug = f"{config['slug_prefix']}-{cs}"
            res = fetch_outcome(slug)
            if res is None:
                continue
            w.writerow([cs, slug, res["direction"] or "", res["closed"],
                        res["status"], json.dumps(res["outcome_prices"])])
            new_rows += 1
            if new_rows % 100 == 0:
                print(f"  ...{new_rows} new outcomes fetched (oldest candle {datetime.fromtimestamp(cs, tz=timezone.utc).isoformat()})")
                f.flush()
            time.sleep(0.1)  # polite rate limiting
    finally:
        f.close()
    print(f"  new outcomes saved: {new_rows}")


def main():
    for asset, config in ASSETS.items():
        process_asset(asset, config)

    # Summary
    print()
    print("=" * 70)
    print("SUMMARY")
    print("=" * 70)
    for asset, config in ASSETS.items():
        cached = load_cached(config["output_csv"])
        resolved = [r for r in cached.values() if r.get("direction") in ("UP", "DOWN")]
        up = sum(1 for r in resolved if r["direction"] == "UP")
        down = len(resolved) - up
        print(f"  {asset.upper()}: {len(resolved)} resolved  ({up} UP / {down} DOWN)")


if __name__ == "__main__":
    main()
