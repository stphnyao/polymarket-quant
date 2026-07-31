#!/usr/bin/env python3
"""Bucket-sum arbitrage diagnostic.

For each (city, target_date) market, the YES prices of all 11 buckets should sum
to ~1.0 (modulo bid-ask spread). Where they don't:

    sum < 1: buying ALL buckets guarantees +($1 - sum) per dollar invested,
             since exactly one bucket wins.
    sum > 1: equivalently, shorting all YES (i.e. buying all NO) is the arb.

Run after a few days of paper-trade data accumulates, OR on the existing
historical snapshots in /opt/wx-paper-trade/data/.

USAGE:
    # Use historical Polymarket snapshots from your weather-research backtest:
    python3 bucket_sum_arb.py --source weather-research

    # Use accumulated paper-trade CSV data:
    python3 bucket_sum_arb.py --source paper-trade
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"

# Cost & opportunity assumptions
TAKER_FEE_PER_BUCKET = 0.02          # ~2% taker fee per leg
GROSS_ARB_THRESHOLD  = 0.05          # require ≥5pp gross before fees to consider
N_BUCKETS_EXPECTED   = 11            # most cities have 11 buckets (some 10 or 12)


def load_paper_trade(month: str | None = None) -> pd.DataFrame:
    """Load CSV from accumulated paper-trade data."""
    if month is None:
        month = pd.Timestamp.utcnow().strftime("%Y-%m")
    path = DATA / f"predictions_{month}.csv"
    if not path.exists():
        raise FileNotFoundError(f"no paper-trade data at {path}")
    df = pd.read_csv(path)
    df["target_date"] = pd.to_datetime(df["target_date"])
    df["market_mid"] = pd.to_numeric(df["market_mid"], errors="coerce")
    return df


def load_weather_research() -> pd.DataFrame:
    """Load historical Polymarket snapshots from the weather-research project."""
    src = Path("/Users/stphnyao/weather-research/data/processed/polymarket_edge")
    if not src.exists():
        # Try VPS path
        src = Path("/opt/polymarket-weather/data/processed/polymarket_edge")
        if not src.exists():
            raise FileNotFoundError("can't find weather-research price snapshots")
    rows = []
    for p in sorted(src.glob("K*_price_snapshots.parquet")):
        s = pd.read_parquet(p)
        station = p.stem.replace("_price_snapshots", "")
        # Map ICAO → city slug for readability
        city_map = {"KLGA": "nyc", "KORD": "chicago", "KATL": "atlanta",
                    "KDAL": "dallas", "KMIA": "miami", "KSEA": "seattle",
                    "KLAX": "los-angeles", "KBKF": "denver", "KAUS": "austin",
                    "KSFO": "san-francisco", "KHOU": "houston"}
        s["city"] = city_map.get(station, station)
        s["station"] = station
        s["market_mid"] = pd.to_numeric(s["price_9am_local"], errors="coerce")
        s["target_date"] = pd.to_datetime(s["target_date"])
        rows.append(s[["city", "station", "target_date", "bucket_label",
                       "bucket_lo", "bucket_hi", "market_mid",
                       "n_history", "resolved_yes"]])
    return pd.concat(rows, ignore_index=True)


def find_arbs(df: pd.DataFrame) -> pd.DataFrame:
    """Group by (city, target_date), sum YES prices, flag arb opportunities."""
    df = df.dropna(subset=["market_mid"]).copy()
    by_market = df.groupby(["city", "target_date"]).agg(
        n_buckets=("market_mid", "size"),
        sum_yes=("market_mid", "sum"),
        min_n_history=("n_history", "min") if "n_history" in df.columns else ("market_mid", "size"),
        ever_resolved=("resolved_yes", "any") if "resolved_yes" in df.columns else ("market_mid", "size"),
    ).reset_index()

    # Gross arb = max(0, 1 - sum) for sum<1 (long basket) or max(0, sum-1) for sum>1 (short basket)
    by_market["gross_long_basket"]  = np.maximum(0, 1 - by_market["sum_yes"])
    by_market["gross_short_basket"] = np.maximum(0, by_market["sum_yes"] - 1)
    # Net after taker fees on every leg of the basket
    fee_total = TAKER_FEE_PER_BUCKET * by_market["n_buckets"]
    by_market["net_long_basket"]  = by_market["gross_long_basket"]  - fee_total * by_market["sum_yes"] / by_market["n_buckets"]
    by_market["net_short_basket"] = by_market["gross_short_basket"] - fee_total * (by_market["sum_yes"] - 1).abs() / by_market["n_buckets"]

    # Direction
    by_market["direction"] = np.where(
        by_market["sum_yes"] < 1 - GROSS_ARB_THRESHOLD, "LONG_BASKET",
        np.where(by_market["sum_yes"] > 1 + GROSS_ARB_THRESHOLD, "SHORT_BASKET", None)
    )
    return by_market


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", choices=("paper-trade", "weather-research"), default="weather-research")
    ap.add_argument("--month", help="for paper-trade: YYYY-MM; default = current UTC month")
    ap.add_argument("--min-history", type=int, default=10,
                    help="filter to markets where every bucket had at least N CLOB history points")
    ap.add_argument("--top", type=int, default=20, help="rows to show in each direction")
    args = ap.parse_args()

    if args.source == "weather-research":
        df = load_weather_research()
        print(f"Loaded {len(df):,} (city, date, bucket) rows from weather-research snapshots")
    else:
        df = load_paper_trade(args.month)
        print(f"Loaded {len(df):,} rows from paper-trade {args.month or 'current month'}")

    flagged = find_arbs(df)

    print(f"\n=== Sum-of-YES distribution per (city, date) ===")
    print(flagged["sum_yes"].describe(percentiles=[0.05, 0.25, 0.50, 0.75, 0.95]).round(3).to_string())

    qualifying = flagged[flagged["direction"].notna()].copy()
    if "min_n_history" in qualifying.columns:
        qualifying = qualifying[qualifying["min_n_history"] >= args.min_history]

    print(f"\n=== Flagged: {len(qualifying)} (city, date) markets with arb potential ===")
    print(f"  (gross spread > {GROSS_ARB_THRESHOLD}, all buckets had ≥{args.min_history} CLOB history points)")

    if len(qualifying) == 0:
        print("  (none after filtering)")
        return 0

    long_arbs  = qualifying[qualifying["direction"] == "LONG_BASKET"].nsmallest(args.top, "sum_yes")
    short_arbs = qualifying[qualifying["direction"] == "SHORT_BASKET"].nlargest(args.top, "sum_yes")

    cols = ["city", "target_date", "n_buckets", "sum_yes",
            "gross_long_basket", "net_long_basket",
            "gross_short_basket", "net_short_basket", "direction"]
    if "min_n_history" in qualifying.columns:
        cols.insert(4, "min_n_history")

    if not long_arbs.empty:
        print(f"\n--- LONG BASKET (sum < 1) — top {len(long_arbs)} by smallest sum ---")
        print(long_arbs[cols].to_string(index=False))
    if not short_arbs.empty:
        print(f"\n--- SHORT BASKET (sum > 1) — top {len(short_arbs)} by largest sum ---")
        print(short_arbs[cols].to_string(index=False))

    print(f"\n=== Summary ===")
    print(f"  long-basket arbs: {(qualifying['direction']=='LONG_BASKET').sum()}")
    print(f"  short-basket arbs: {(qualifying['direction']=='SHORT_BASKET').sum()}")
    if (qualifying["direction"] == "LONG_BASKET").any():
        avg_net = qualifying.loc[qualifying["direction"] == "LONG_BASKET", "net_long_basket"].mean()
        print(f"  avg net long-basket arb (after {TAKER_FEE_PER_BUCKET*100:.0f}%/leg fees): {avg_net:+.3f}")
    if (qualifying["direction"] == "SHORT_BASKET").any():
        avg_net = qualifying.loc[qualifying["direction"] == "SHORT_BASKET", "net_short_basket"].mean()
        print(f"  avg net short-basket arb: {avg_net:+.3f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
