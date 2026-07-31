#!/usr/bin/env python3
"""W2 — late-day convergence strategy for daily-high temperature markets.

Mechanism (backtested 68/68 at 18:00 local, Apr-Jun 2026, PMXT asks):
by early evening the day's high is physically locked in the METAR record,
but the bucket containing the running max still asks 0.80-0.95. Buy YES,
hold to resolution.

Pre-registered rule (entries strictly inside backtest evidence):
  - city-local hour in {18, 19, 20}
  - bucket containing today's METAR running max
  - best ask in [0.80, 0.95] -> FAK buy at ask + 1c
  - one W2 entry per city/day; $1-2 micro size; wallet reserve respected

Logs into live_trades.csv (same schema as W1) so the daily settle picks
W2 positions up automatically. Result JSON carries strategy=W2_CONVERGENCE.
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from worker import (  # noqa: E402
    CITIES,
    clob_book,
    fetch_metar_window,
    parse_bucket_range,
    polymarket_event_for,
)
from wx_live_trade import LIVE_TRADES_CSV, load_env, make_client  # noqa: E402
from wx_w1_live_trade import (  # noqa: E402
    micro_size_for_price,
    pusd_balance,
)

import os
import requests

W2_WEBHOOK = os.environ.get("WX_DISCORD_WEBHOOK", "")


def discord_post(content: str) -> None:
    if not W2_WEBHOOK:
        return
    try:
        requests.post(W2_WEBHOOK, json={"content": f"[wx-w2-convergence] {content}"[:2000]},
                      timeout=10)
    except Exception:
        pass

STRATEGY = "W2_CONVERGENCE"
LOCAL_HOURS = {18, 19, 20}
MIN_ASK = 0.80
MAX_ASK = 0.95
PRICE_BUFFER = 0.01
MIN_PUSD_RESERVE = 0.75


def already_traded_w2(city: str, target_date: str) -> bool:
    if not LIVE_TRADES_CSV.exists():
        return False
    with LIVE_TRADES_CSV.open() as f:
        for row in csv.DictReader(f):
            if (row.get("city") == city and row.get("target_date") == target_date
                    and STRATEGY in (row.get("result") or "")):
                return True
    return False


def running_max_today(station: str, tz: str, today) -> tuple[float, str] | None:
    import time as _time
    hourly = None
    for attempt in range(2):
        try:
            hourly = fetch_metar_window(station, tz, today, today)
            break
        except Exception as exc:  # noqa: BLE001
            print(f"  metar fail {station} (try {attempt+1}): {exc}", file=sys.stderr)
            if attempt == 0:
                _time.sleep(45)
    if hourly is None:
        return None
    day = hourly[hourly["local_date"] == today]
    day = day[day["tmpf"].notna()]
    if len(day) < 5:
        return None
    idx = day["tmpf"].idxmax()
    return float(day.loc[idx, "tmpf"]), str(day.loc[idx, "valid"])


def evaluate_city(c, now_utc, execute: bool, client) -> str:
    local = now_utc.astimezone(ZoneInfo(c.tz))
    if local.hour not in LOCAL_HOURS:
        return "off-hours"
    today = local.date()
    tstr = today.isoformat()
    if already_traded_w2(c.slug, tstr):
        return "already traded"
    rm = running_max_today(c.station, c.tz, today)
    if rm is None:
        return "no metar"
    rmax, rmax_ts = rm
    event = polymarket_event_for(c.slug, today)
    if not event:
        return "no event"
    target = None
    for m in event.get("markets", []):
        label = m.get("groupItemTitle") or m.get("question")
        rng = parse_bucket_range(label)
        if rng is None:
            continue
        if rng[0] <= rmax <= rng[1]:
            try:
                tokens = json.loads(m.get("clobTokenIds") or "[]")
            except (TypeError, json.JSONDecodeError):
                tokens = []
            if tokens:
                target = (label, tokens[0])
            break
    if target is None:
        return f"no bucket for max {rmax:.1f}F"
    label, token = target
    book = clob_book(token) or {}
    ask = book.get("best_ask")
    if ask is None:
        return f"{label}: no ask"
    if not (MIN_ASK <= ask <= MAX_ASK):
        return f"{label}: ask {ask:.2f} outside [{MIN_ASK},{MAX_ASK}]"
    limit = round(min(ask + PRICE_BUFFER, 0.96), 2)
    size, notional = micro_size_for_price(limit)
    if not execute:
        return f"WOULD BUY {label} @ {limit} (${notional:.2f}) max={rmax:.1f}F"

    bal = pusd_balance(client)
    if bal - notional < MIN_PUSD_RESERVE:
        return f"reserve block: pUSD ${bal:.2f}"
    from py_clob_client_v2 import Side
    from py_clob_client_v2.clob_types import OrderArgs, OrderType, PartialCreateOrderOptions
    try:
        resp = client.create_and_post_order(
            order_args=OrderArgs(token_id=token, price=limit, side=Side.BUY, size=size),
            options=PartialCreateOrderOptions(tick_size="0.01"),
            order_type=OrderType.FAK,
        )
        result = {"resp": resp, "strategy": STRATEGY,
                  "running_max_f": rmax, "running_max_ts": rmax_ts,
                  "entry_ask": ask}
    except Exception as exc:  # noqa: BLE001
        result = {"error": f"{type(exc).__name__}: {exc}", "strategy": STRATEGY}
    row = {
        "ts_utc": now_utc.isoformat(timespec="seconds"),
        "city": c.slug, "target_date": tstr, "bucket_label": label,
        "token_id": token, "side": "BUY_YES", "limit_price": limit,
        "size": size, "notional_usd": notional,
        "edge": round(0.99 - limit, 4), "p_model": "",
        "result": json.dumps(result, default=str)[:2000],
    }
    write_header = not LIVE_TRADES_CSV.exists()
    with LIVE_TRADES_CSV.open("a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(row.keys()))
        if write_header:
            w.writeheader()
        w.writerow(row)
    ok = "error" not in result
    discord_post(f"W2 CONVERGENCE {'BUY' if ok else 'FAILED'} {c.slug} {label} "
                 f"@ ${limit:.2f} (${notional:.2f}) — obs max {rmax:.1f}F at {rmax_ts[-8:]}")
    return f"TRADED {label} @ {limit}" if ok else f"ORDER FAILED: {result.get('error','')[:80]}"


def main() -> int:
    ap = argparse.ArgumentParser()
    modes = ap.add_mutually_exclusive_group(required=True)
    modes.add_argument("--plan", action="store_true", help="dry-run: show candidates")
    modes.add_argument("--auto", action="store_true", help="execute (cron mode)")
    args = ap.parse_args()

    now_utc = datetime.now(timezone.utc)
    client = make_client(load_env()) if args.auto else None
    n_traded = 0
    for c in CITIES:
        try:
            status = evaluate_city(c, now_utc, execute=args.auto, client=client)
        except Exception as exc:  # noqa: BLE001
            status = f"ERROR {type(exc).__name__}: {exc}"
        if status != "off-hours":
            print(f"[w2] {c.slug:14s} {status}", flush=True)
        if status.startswith("TRADED"):
            n_traded += 1
    print(f"[w2] done: {n_traded} traded", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
