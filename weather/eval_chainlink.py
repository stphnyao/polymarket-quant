"""Evaluate G and K strategies against Chainlink ground truth.

Reads:
  /opt/polymarket-weather/chainlink_5m_directions.csv
  /opt/polymarket-weather/strategy_g_log.csv
  /opt/polymarket-weather/strategy_k_log.csv
  /opt/polymarket-weather/binance_5m_directions.csv  (for side-by-side comparison)

Reports: WR and P&L for G and K under Chainlink vs Binance truth.
Breakdown: by fill-price bucket, by mode (K_NORMAL vs K_FLIP), by candle |move| magnitude.
"""
import csv
import os
import requests
from datetime import datetime

CHAINLINK_CSV = "/opt/polymarket-weather/chainlink_5m_directions.csv"
BINANCE_CSV = "/opt/polymarket-weather/binance_5m_directions.csv"


def load_dirs(path):
    d = {}
    if not os.path.exists(path):
        return d
    with open(path) as f:
        for r in csv.DictReader(f):
            d[int(r['candle_start'])] = {
                'open': float(r['open']),
                'close': float(r['close']),
                'dir': r['direction'],
                'move_bps': (float(r['close']) - float(r['open'])) / float(r['open']) * 10000,
            }
    return d


def refresh_binance(earliest_cs, latest_cs):
    """Fetch Binance klines to cover [earliest_cs, latest_cs]. Overwrites BINANCE_CSV."""
    dirs = {}
    end_ms = (latest_cs + 300) * 1000
    start_ms = earliest_cs * 1000
    cur_end = end_ms
    while cur_end > start_ms:
        try:
            resp = requests.get("https://api.binance.com/api/v3/klines",
                                params={"symbol": "BTCUSDT", "interval": "5m",
                                        "endTime": cur_end, "limit": 1000},
                                timeout=10).json()
            if not resp:
                break
            for k in resp:
                cs = int(k[0]) // 1000
                o = float(k[1])
                c = float(k[4])
                dirs[cs] = {'open': o, 'close': c,
                            'dir': 'UP' if c >= o else 'DOWN',
                            'move_bps': (c - o) / o * 10000}
            oldest = int(resp[0][0])
            if oldest <= start_ms:
                break
            cur_end = oldest - 1
        except Exception:
            break
    with open(BINANCE_CSV, 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['candle_start', 'open', 'close', 'direction'])
        for cs in sorted(dirs.keys()):
            d = dirs[cs]
            w.writerow([cs, f"{d['open']:.2f}", f"{d['close']:.2f}", d['dir']])
    return dirs


def load_trades(path, src):
    trades = []
    if not os.path.exists(path):
        return trades
    with open(path) as f:
        for r in csv.DictReader(f):
            if r.get('mode') == 'EXIT_OFI_DIVERGE':
                continue
            try:
                ts = datetime.strptime(r['timestamp'], '%Y-%m-%d %H:%M:%S').timestamp()
                cs = int(ts // 300 * 300)
                trades.append({
                    'src': src,
                    'cs': cs,
                    'ts': r['timestamp'],
                    'mode': r.get('mode', ''),
                    'side': r['side'],
                    'fill': float(r['fill_price']) if r.get('fill_price') else 0,
                    'shares': float(r.get('shares', 0)) if r.get('shares') else 0,
                    'cost': float(r.get('fill_cost', 0)) if r.get('fill_cost') else 0,
                    'fee': float(r.get('fee', 0)) if r.get('fee') else 0,
                })
            except Exception:
                continue
    # Dedup per candle (first trade per candle)
    seen = set()
    uniq = []
    for t in trades:
        k = (t['cs'], t.get('mode', ''))
        if k in seen:
            continue
        seen.add(k)
        uniq.append(t)
    return uniq


def pnl_for_trade(t, won):
    """Polymarket P&L: win → shares×$1.00 − cost − fee; loss → −(cost + fee)."""
    if t['shares'] <= 0 or t['cost'] <= 0:
        return 0.0
    if won:
        return t['shares'] * 1.0 - t['cost'] - t['fee']
    return -(t['cost'] + t['fee'])


def evaluate(trades, dirs_chainlink, dirs_binance, label=""):
    results = {
        'n': 0, 'cl_w': 0, 'cl_l': 0, 'bn_w': 0, 'bn_l': 0, 'unresolved_cl': 0, 'unresolved_bn': 0,
        'cl_pnl': 0.0, 'bn_pnl': 0.0, 'flip_cases': [],
    }
    for t in trades:
        cl = dirs_chainlink.get(t['cs'])
        bn = dirs_binance.get(t['cs'])
        results['n'] += 1
        if cl is None:
            results['unresolved_cl'] += 1
        else:
            cl_won = (t['side'] == cl['dir'])
            results['cl_w'] += 1 if cl_won else 0
            results['cl_l'] += 1 if not cl_won else 0
            results['cl_pnl'] += pnl_for_trade(t, cl_won)
        if bn is None:
            results['unresolved_bn'] += 1
        else:
            bn_won = (t['side'] == bn['dir'])
            results['bn_w'] += 1 if bn_won else 0
            results['bn_l'] += 1 if not bn_won else 0
            results['bn_pnl'] += pnl_for_trade(t, bn_won)
        if cl and bn and cl['dir'] != bn['dir']:
            cl_won = (t['side'] == cl['dir'])
            bn_won = (t['side'] == bn['dir'])
            results['flip_cases'].append({
                't': t, 'cl': cl, 'bn': bn,
                'cl_pnl': pnl_for_trade(t, cl_won),
                'bn_pnl': pnl_for_trade(t, bn_won),
            })
    print(f"\n══ {label} ══")
    print(f"  Trades: {results['n']}  (cl unresolved={results['unresolved_cl']}, bn unresolved={results['unresolved_bn']})")
    n_cl = results['cl_w'] + results['cl_l']
    n_bn = results['bn_w'] + results['bn_l']
    if n_cl:
        wr_cl = results['cl_w'] / n_cl * 100
        print(f"  CHAINLINK: {results['cl_w']}W/{results['cl_l']}L = {wr_cl:.0f}% WR  "
              f"P&L=${results['cl_pnl']:+.2f}  avg=${results['cl_pnl']/n_cl:+.3f}/trade")
    if n_bn:
        wr_bn = results['bn_w'] / n_bn * 100
        print(f"  BINANCE:   {results['bn_w']}W/{results['bn_l']}L = {wr_bn:.0f}% WR  "
              f"P&L=${results['bn_pnl']:+.2f}  avg=${results['bn_pnl']/n_bn:+.3f}/trade")
    if results['flip_cases']:
        net_swing = sum(f['cl_pnl'] - f['bn_pnl'] for f in results['flip_cases'])
        print(f"  Disagreement-driven P&L swing: ${net_swing:+.2f} over {len(results['flip_cases'])} candles")
    return results


def main():
    dirs_cl = load_dirs(CHAINLINK_CSV)
    if not dirs_cl:
        print(f"ERROR: {CHAINLINK_CSV} missing or empty — run chainlink_labeler.py first")
        return

    g = load_trades("/opt/polymarket-weather/strategy_g_log.csv", 'G')
    k = load_trades("/opt/polymarket-weather/strategy_k_log.csv", 'K')
    all_trades = g + k
    if not all_trades:
        print("No trades found")
        return

    earliest_cs = min(t['cs'] for t in all_trades)
    latest_cs = max(t['cs'] for t in all_trades) + 300
    print(f"Trade window: {datetime.fromtimestamp(earliest_cs).isoformat()} "
          f"to {datetime.fromtimestamp(latest_cs).isoformat()}")
    print(f"G trades: {len(g)}  K trades: {len(k)}")

    print("\nRefreshing Binance directions...")
    dirs_bn = refresh_binance(earliest_cs, latest_cs)
    print(f"  Binance candles: {len(dirs_bn)}")

    evaluate(g, dirs_cl, dirs_bn, label="STRATEGY G (all)")
    evaluate(k, dirs_cl, dirs_bn, label="STRATEGY K (all)")

    k_normal = [t for t in k if t.get('mode') == 'K_NORMAL']
    k_flip = [t for t in k if t.get('mode') == 'K_FLIP']
    if k_normal:
        evaluate(k_normal, dirs_cl, dirs_bn, label="K_NORMAL only")
    if k_flip:
        evaluate(k_flip, dirs_cl, dirs_bn, label="K_FLIP only")

    # Breakdown by candle |move| magnitude (Chainlink-derived)
    print("\n══ G WR vs |Chainlink move| buckets ══")
    buckets = [(0, 5), (5, 10), (10, 20), (20, 50), (50, 999)]
    for lo, hi in buckets:
        sub = [t for t in g if t['cs'] in dirs_cl and lo <= abs(dirs_cl[t['cs']]['move_bps']) < hi]
        if not sub:
            continue
        w = sum(1 for t in sub if t['side'] == dirs_cl[t['cs']]['dir'])
        n = len(sub)
        pnl = sum(pnl_for_trade(t, t['side'] == dirs_cl[t['cs']]['dir']) for t in sub)
        print(f"  |move| {lo:>2d}-{hi:<3d}bps: n={n:>3d}  {w}W/{n-w}L = {w/n*100:>4.0f}% WR  P&L=${pnl:+.2f}")

    print("\n══ K_FLIP fill-price bucket × truth source ══")
    for lo, hi, name in [(0, 0.15, '<$0.15'), (0.15, 0.25, '$0.15-0.25'),
                        (0.25, 0.50, '$0.25-0.50'), (0.50, 1.01, '>=$0.50')]:
        sub = [t for t in k_flip if lo <= t['fill'] < hi]
        if not sub:
            continue
        cl_w = cl_pnl = bn_w = bn_pnl = 0
        n_res = 0
        for t in sub:
            cl = dirs_cl.get(t['cs']); bn = dirs_bn.get(t['cs'])
            if not cl or not bn:
                continue
            n_res += 1
            cl_won = (t['side'] == cl['dir']); bn_won = (t['side'] == bn['dir'])
            cl_w += 1 if cl_won else 0
            bn_w += 1 if bn_won else 0
            cl_pnl += pnl_for_trade(t, cl_won)
            bn_pnl += pnl_for_trade(t, bn_won)
        if n_res:
            print(f"  {name:<12s} n={n_res:<3d}  CL: {cl_w}W/{n_res-cl_w}L ${cl_pnl:+.2f}  |  "
                  f"BN: {bn_w}W/{n_res-bn_w}L ${bn_pnl:+.2f}")


if __name__ == '__main__':
    main()
