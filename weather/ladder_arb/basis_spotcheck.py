#!/usr/bin/env python3
"""Spot-check report for ladder-basis data.

Summarizes `ladder_basis.csv` with distribution stats, moneyness/basis buckets,
current top-10 edges, and a count of "realistic" opportunities (edge > threshold,
short basis, decent PM depth).

Run:  python3 basis_spotcheck.py
      python3 basis_spotcheck.py /path/to/ladder_basis.csv
"""
import csv
import os
import sys
from collections import defaultdict
from datetime import datetime, timezone
from statistics import median

DEFAULT_PATH = "/opt/polymarket-weather/ladder_arb/ladder_basis.csv"

REALISTIC_EDGE_BPS = 100         # what we'd call a tradeable edge after fees
REALISTIC_BASIS_H = 12           # hedgeable within a same-day Binance perp roll
REALISTIC_DEPTH_USD = 500        # minimum PM ask-side depth within 1¢

MONEYNESS_BUCKETS = [
    ("deep-ITM  (pm>0.95)", lambda p: p > 0.95),
    ("near-ITM  (0.75<pm<=0.95)", lambda p: 0.75 < p <= 0.95),
    ("ATM       (0.40<pm<=0.75)", lambda p: 0.40 < p <= 0.75),
    ("near-OTM  (0.15<pm<=0.40)", lambda p: 0.15 < p <= 0.40),
    ("deep-OTM  (pm<=0.15)", lambda p: p <= 0.15),
]

BASIS_BUCKETS = [
    ("0-4h",   lambda h: abs(h) <= 4),
    ("4-12h",  lambda h: 4 < abs(h) <= 12),
    ("12-24h", lambda h: 12 < abs(h) <= 24),
    ("24-48h", lambda h: 24 < abs(h) <= 48),
]


def pct(xs, p):
    if not xs:
        return float("nan")
    xs = sorted(xs)
    k = min(int(len(xs) * p), len(xs) - 1)
    return xs[k]


def load_rows(path):
    rows = []
    with open(path) as f:
        for r in csv.DictReader(f):
            try:
                r["ts_ms"] = int(r["ts_ms"])
                r["strike"] = float(r["strike"])
                r["pm_mid"] = float(r["pm_mid"])
                r["d_prob_at_K"] = float(r["d_prob_at_K"])
                r["edge_bps"] = float(r["edge_bps"])
                r["d_basis_hours"] = float(r["d_basis_hours"])
                r["pm_ask_depth_usd_1c"] = float(r.get("pm_ask_depth_usd_1c") or 0)
                r["pm_dte_days"] = float(r["pm_dte_days"])
                rows.append(r)
            except (ValueError, KeyError):
                continue
    return rows


def fmt_ts(ms):
    return datetime.fromtimestamp(ms / 1000, tz=timezone.utc).strftime("%Y-%m-%d %H:%MZ")


def print_header(title):
    print("=" * 78)
    print(title)
    print("=" * 78)


def section_overview(rows):
    print_header("OVERVIEW")
    if not rows:
        print("  (no data)"); return
    ts_min, ts_max = min(r["ts_ms"] for r in rows), max(r["ts_ms"] for r in rows)
    duration_h = (ts_max - ts_min) / 3_600_000
    per_asset = defaultdict(int)
    for r in rows: per_asset[r["asset"]] += 1
    unique_markets = len({r["slug"] for r in rows})
    print(f"  rows:            {len(rows):>10,d}")
    print(f"  window:          {fmt_ts(ts_min)}  →  {fmt_ts(ts_max)}  ({duration_h:.1f} h)")
    print(f"  unique markets:  {unique_markets}")
    print(f"  by asset:        " + "  ".join(f"{a}={n:,}" for a, n in sorted(per_asset.items())))


def section_edge_dist(rows):
    print_header("EDGE DISTRIBUTION (|edge_bps|)")
    abs_edges = [abs(r["edge_bps"]) for r in rows]
    print(f"  median:  {pct(abs_edges, 0.50):>7.1f} bps")
    print(f"  p75:     {pct(abs_edges, 0.75):>7.1f} bps")
    print(f"  p90:     {pct(abs_edges, 0.90):>7.1f} bps")
    print(f"  p99:     {pct(abs_edges, 0.99):>7.1f} bps")
    print(f"  max:     {max(abs_edges or [0]):>7.1f} bps")
    print()
    print("  by asset (median / p90):")
    per_asset = defaultdict(list)
    for r in rows: per_asset[r["asset"]].append(abs(r["edge_bps"]))
    for a in sorted(per_asset):
        xs = per_asset[a]
        print(f"    {a}:  median={pct(xs, 0.50):>6.1f} bps  p90={pct(xs, 0.90):>6.1f} bps  n={len(xs):,}")


def section_moneyness(rows):
    print_header("BY MONEYNESS (pm_mid bucket)  — median |edge_bps|")
    print(f"  {'bucket':<30} {'n':>7} {'median':>8} {'p90':>8}")
    for name, fn in MONEYNESS_BUCKETS:
        sub = [abs(r["edge_bps"]) for r in rows if fn(r["pm_mid"])]
        if not sub:
            print(f"  {name:<30} {0:>7d} {'--':>8} {'--':>8}")
            continue
        print(f"  {name:<30} {len(sub):>7,d} {pct(sub, 0.50):>7.1f}  {pct(sub, 0.90):>7.1f}")


def section_basis(rows):
    print_header("BY |BASIS_HOURS| — median |edge_bps|")
    print(f"  {'bucket':<10} {'n':>7} {'median':>8} {'p90':>8}")
    for name, fn in BASIS_BUCKETS:
        sub = [abs(r["edge_bps"]) for r in rows if fn(r["d_basis_hours"])]
        if not sub:
            print(f"  {name:<10} {0:>7d} {'--':>8} {'--':>8}")
            continue
        print(f"  {name:<10} {len(sub):>7,d} {pct(sub, 0.50):>7.1f}  {pct(sub, 0.90):>7.1f}")


def section_realistic(rows):
    print_header(
        f"'REALISTIC' OPPORTUNITIES: |edge|>={REALISTIC_EDGE_BPS}bps AND "
        f"|basis|<={REALISTIC_BASIS_H}h AND ask_depth>=\${REALISTIC_DEPTH_USD}"
    )
    hits = [
        r for r in rows
        if abs(r["edge_bps"]) >= REALISTIC_EDGE_BPS
        and abs(r["d_basis_hours"]) <= REALISTIC_BASIS_H
        and r["pm_ask_depth_usd_1c"] >= REALISTIC_DEPTH_USD
    ]
    if not rows:
        print("  (no data)"); return
    total_snaps = max(1, len({r["ts_ms"] for r in rows}))
    print(f"  total qualifying snapshots:  {len(hits):,} (out of {len(rows):,} rows)")
    print(f"  qualifying per snapshot:     {len(hits)/total_snaps:.2f} / snap")
    # Per asset + per moneyness bucket
    per_asset = defaultdict(int)
    per_mny = defaultdict(int)
    for r in hits:
        per_asset[r["asset"]] += 1
        for name, fn in MONEYNESS_BUCKETS:
            if fn(r["pm_mid"]):
                per_mny[name] += 1
                break
    if per_asset:
        print("  by asset:    " + "  ".join(f"{a}={n}" for a, n in sorted(per_asset.items())))
    if per_mny:
        print("  by moneyness:")
        for name, _ in MONEYNESS_BUCKETS:
            if per_mny.get(name):
                print(f"    {name:<30} {per_mny[name]}")


def section_current_top(rows):
    print_header("LATEST SNAPSHOT — top 10 |edge|")
    if not rows:
        print("  (no data)"); return
    latest_ts = max(r["ts_ms"] for r in rows)
    current = [r for r in rows if r["ts_ms"] == latest_ts]
    current.sort(key=lambda r: abs(r["edge_bps"]), reverse=True)
    print(f"  snapshot at {fmt_ts(latest_ts)}  ({len(current)} markets)")
    print(f"  {'slug':<42} {'pm_mid':>7} {'d_prob':>7} {'edge_bps':>10} "
          f"{'basis_h':>8} {'depth':>10}")
    for r in current[:10]:
        print(f"  {r['slug'][:41]:<42} {r['pm_mid']:>7.4f} {r['d_prob_at_K']:>7.4f} "
              f"{r['edge_bps']:>+10.1f} {r['d_basis_hours']:>8.1f} "
              f"${r['pm_ask_depth_usd_1c']:>9,.0f}")


def main():
    path = sys.argv[1] if len(sys.argv) > 1 else DEFAULT_PATH
    if not os.path.exists(path):
        print(f"[error] {path} not found", file=sys.stderr)
        sys.exit(1)
    rows = load_rows(path)
    section_overview(rows)
    print()
    section_edge_dist(rows)
    print()
    section_moneyness(rows)
    print()
    section_basis(rows)
    print()
    section_realistic(rows)
    print()
    section_current_top(rows)


if __name__ == "__main__":
    main()
