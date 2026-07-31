"""Build Chainlink BTC/USD direction labels for every 5m candle in the trade window.

Writes /opt/polymarket-weather/chainlink_rounds.csv (raw round data, dedup'd, sorted)
and /opt/polymarket-weather/chainlink_5m_directions.csv (per-candle open/close/dir).

Incremental: if chainlink_rounds.csv exists, only fetches rounds newer than the last
stored round. Full refresh: delete chainlink_rounds.csv first.

Chainlink BTC/USD on Polygon: 0xc907E116054Ad103354f2D350FD2514433D57F6f
Resolution convention: Chainlink price most recently updated *before or at* candle_boundary.
"""
import csv
import os
import time
import requests
from datetime import datetime, timezone

POLYGON_RPC = "https://polygon-bor-rpc.publicnode.com"
FALLBACK_RPC = "https://polygon-rpc.com"
AGGREGATOR = "0xc907E116054Ad103354f2D350FD2514433D57F6f"
SEL_LATEST_ROUND = "0xfeaf968c"
SEL_GET_ROUND = "0x9a6fc8f5"

ROUNDS_CSV = "/opt/polymarket-weather/chainlink_rounds.csv"
DIRS_CSV = "/opt/polymarket-weather/chainlink_5m_directions.csv"


def rpc(method, params, rpc_url=POLYGON_RPC):
    try:
        r = requests.post(rpc_url, json={"jsonrpc": "2.0", "method": method, "params": params, "id": 1},
                          timeout=10)
        j = r.json()
        if "error" in j:
            return None
        return j.get("result")
    except Exception:
        return None


def call(data, to=AGGREGATOR):
    res = rpc("eth_call", [{"to": to, "data": data}, "latest"])
    if res is None:
        res = rpc("eth_call", [{"to": to, "data": data}, "latest"], rpc_url=FALLBACK_RPC)
    return res


def parse_round(hex_data):
    if not hex_data or len(hex_data) < 2 + 320:
        return None
    h = hex_data[2:]
    vals = [int(h[i*64:(i+1)*64], 16) for i in range(5)]
    answer = vals[1]
    if answer >= 2**255:
        answer -= 2**256
    return {
        "roundId": vals[0],
        "price": answer / 1e8,
        "startedAt": vals[2],
        "updatedAt": vals[3],
    }


def get_latest():
    return parse_round(call(SEL_LATEST_ROUND))


def get_round(rid, tries=3):
    for i in range(tries):
        selector = SEL_GET_ROUND
        round_hex = hex(rid)[2:].zfill(64)
        rd = parse_round(call(selector + round_hex))
        if rd is not None and rd['updatedAt'] != 0:
            return rd
        time.sleep(0.3 * (i + 1))
    return None


def load_existing_rounds():
    rounds = {}
    if not os.path.exists(ROUNDS_CSV):
        return rounds
    with open(ROUNDS_CSV) as f:
        for r in csv.DictReader(f):
            rid = int(r['roundId'])
            rounds[rid] = {
                'roundId': rid,
                'price': float(r['price']),
                'startedAt': int(r['startedAt']),
                'updatedAt': int(r['updatedAt']),
            }
    return rounds


def save_rounds(rounds_dict):
    sorted_rounds = sorted(rounds_dict.values(), key=lambda x: x['updatedAt'])
    with open(ROUNDS_CSV, 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['roundId', 'price', 'startedAt', 'updatedAt'])
        for r in sorted_rounds:
            w.writerow([r['roundId'], f"{r['price']:.8f}", r['startedAt'], r['updatedAt']])


def earliest_trade_ts():
    """Floor to candle boundary of the earliest G/K trade we care about."""
    earliest = None
    for path in ["/opt/polymarket-weather/strategy_g_log.csv",
                 "/opt/polymarket-weather/strategy_k_log.csv"]:
        try:
            with open(path) as f:
                for r in csv.DictReader(f):
                    try:
                        ts = datetime.strptime(r['timestamp'], '%Y-%m-%d %H:%M:%S').timestamp()
                        cs = int(ts // 300 * 300)
                        if earliest is None or cs < earliest:
                            earliest = cs
                    except Exception:
                        continue
        except FileNotFoundError:
            continue
    return earliest


def build_rounds(target_earliest_ts):
    """Walk Chainlink backwards from latest until we cover target_earliest_ts.
    Merges with existing rounds stored on disk."""
    existing = load_existing_rounds()
    print(f"Existing rounds on disk: {len(existing)}")

    latest = get_latest()
    if latest is None:
        print("ERROR: couldn't fetch latest Chainlink round")
        return existing
    existing[latest['roundId']] = latest
    print(f"Latest: ${latest['price']:,.2f}  rid={latest['roundId']}  "
          f"updatedAt={datetime.fromtimestamp(latest['updatedAt'], tz=timezone.utc).isoformat()}")

    # Forward fill: start from latest, walk backward one-by-one, skip if already have
    rid = latest['roundId'] - 1
    consec_fail = 0
    fetched = 0
    last_print = 0
    while True:
        if rid in existing:
            rd = existing[rid]
            # Stop condition: if we already have this and it covers our window, stop
            if rd['updatedAt'] < target_earliest_ts - 300:
                break
            rid -= 1
            continue

        rd = get_round(rid)
        if rd is None:
            consec_fail += 1
            if consec_fail >= 30:
                print(f"  STOP: {consec_fail} consec failures near rid={rid}")
                break
            rid -= 1
            continue
        consec_fail = 0
        existing[rid] = rd
        fetched += 1
        if rd['updatedAt'] < target_earliest_ts - 300:
            break
        rid -= 1
        time.sleep(0.03)
        if fetched % 100 == 0 and fetched > last_print:
            last_print = fetched
            print(f"  fetched {fetched} new rounds, oldest="
                  f"{datetime.fromtimestamp(rd['updatedAt'], tz=timezone.utc).isoformat()}", flush=True)

    print(f"New rounds fetched: {fetched}  total rounds stored: {len(existing)}")
    save_rounds(existing)
    return existing


def build_5m_directions(rounds_dict):
    """For every 5m candle boundary in the covered window, find Chainlink open and close prices.

    Convention: candle [cs, cs+300) → open = most recent round with updatedAt <= cs
                                      close = most recent round with updatedAt <= cs+300
    """
    if not rounds_dict:
        return {}
    sorted_rounds = sorted(rounds_dict.values(), key=lambda x: x['updatedAt'])
    earliest = sorted_rounds[0]['updatedAt']
    latest = sorted_rounds[-1]['updatedAt']

    # Align to candle boundaries
    first_cs = ((earliest + 300) // 300) * 300  # first boundary we can compute open for
    last_cs = (latest // 300) * 300 - 300        # last boundary we can compute close for (need close at cs+300)

    def price_at_or_before(ts):
        # binary search
        lo, hi = 0, len(sorted_rounds) - 1
        ans_idx = -1
        while lo <= hi:
            mid = (lo + hi) // 2
            if sorted_rounds[mid]['updatedAt'] <= ts:
                ans_idx = mid
                lo = mid + 1
            else:
                hi = mid - 1
        return sorted_rounds[ans_idx] if ans_idx >= 0 else None

    dirs = {}
    cs = first_cs
    while cs <= last_cs:
        op = price_at_or_before(cs)
        cl = price_at_or_before(cs + 300)
        if op and cl:
            dirs[cs] = {
                'open': op['price'],
                'close': cl['price'],
                'dir': 'UP' if cl['price'] >= op['price'] else 'DOWN',
                'open_round_age_s': cs - op['updatedAt'],
                'close_round_age_s': (cs + 300) - cl['updatedAt'],
            }
        cs += 300
    return dirs


def save_directions(dirs):
    with open(DIRS_CSV, 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['candle_start', 'open', 'close', 'direction', 'open_round_age_s', 'close_round_age_s'])
        for cs in sorted(dirs.keys()):
            d = dirs[cs]
            w.writerow([cs, f"{d['open']:.2f}", f"{d['close']:.2f}", d['dir'],
                        d['open_round_age_s'], d['close_round_age_s']])


if __name__ == '__main__':
    ets = earliest_trade_ts()
    if ets is None:
        print("No trades found; cannot determine window")
        raise SystemExit(1)
    print(f"Earliest trade candle: {datetime.fromtimestamp(ets, tz=timezone.utc).isoformat()}")

    rounds = build_rounds(ets)
    dirs = build_5m_directions(rounds)
    save_directions(dirs)
    print(f"Wrote {len(dirs)} 5m direction labels to {DIRS_CSV}")

    # Sanity
    if dirs:
        first = min(dirs.keys())
        last = max(dirs.keys())
        print(f"  Coverage: {datetime.fromtimestamp(first, tz=timezone.utc).isoformat()} "
              f"to {datetime.fromtimestamp(last, tz=timezone.utc).isoformat()}")
        ages = [d['open_round_age_s'] for d in dirs.values()] + [d['close_round_age_s'] for d in dirs.values()]
        from statistics import mean, median
        print(f"  Round staleness at candle boundaries: mean={mean(ages):.0f}s median={median(ages):.0f}s  max={max(ages)}s")
