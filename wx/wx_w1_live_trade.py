#!/usr/bin/env python3
"""W1 weather micro live executor.

Strategy W1:
  - Daily-high bucket markets.
  - YES midpoint in [0.20, 0.50].
  - executable side-specific edge >= 0.05 after spread + price buffer.
  - Buy YES when model is above market; buy NO when model is below market.
  - One highest executable-edge bucket per city/day.

This is intentionally micro-sized for forward validation, not production sizing.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import os
import sys
import traceback
from dataclasses import dataclass, replace
from datetime import datetime, timezone
from pathlib import Path

import requests

from wx_live_trade import (
    DATA,
    LIVE_TRADES_CSV,
    load_env,
    make_client,
    result_counts_as_trade_attempt,
)

DISCORD_WEBHOOK = os.environ.get("WX_DISCORD_WEBHOOK", "")
DISCORD_PREFIX = "[wx-w1-micro]"

STRATEGY_NAME = "W1_MEDIUM_MODEL_EDGE"

MIN_EDGE = 0.05
MIN_YES_MID = 0.20
MAX_YES_MID = 0.50
PRICE_BUFFER = 0.01
# BUY_NO-only: env override, default ON (2026-06-14). Set WX_W1_BUY_NO_ONLY=0
# to re-enable BUY_YES if it ever earns validation.
W1_BUY_NO_ONLY = os.environ.get("WX_W1_BUY_NO_ONLY", "1").lower() in ("1", "true", "yes", "on")

TRADE_NOTIONAL_USD = 1.00
MIN_ORDER_NOTIONAL_USD = 1.00
MAX_NOTIONAL_USD = 2.00
MIN_PUSD_RESERVE = 0.75
MAX_SIGNAL_AGE_HOURS = 0.25
SIZE_SCALE = 10_000
CENTS_SCALE = 100


@dataclass
class TradePlan:
    city: str
    target_date: str
    bucket_label: str
    side_label: str
    yes_token_id: str
    no_token_id: str | None
    token_id: str
    price: float
    size: float
    notional: float
    edge: float
    p_model: float
    source_market_mid: float
    signal_ts_utc: str
    current_market_mid: float | None = None


def discord_post(content: str) -> None:
    if not DISCORD_WEBHOOK:
        return
    try:
        requests.post(
            DISCORD_WEBHOOK,
            json={"content": f"{DISCORD_PREFIX} {content}"[:2000]},
            timeout=10,
        )
    except Exception:
        pass


def is_nan(value) -> bool:
    try:
        return value is None or bool(math.isnan(float(value)))
    except Exception:
        return False


def _book_levels(book, side: str):
    if isinstance(book, dict):
        return book.get(side) or []
    return getattr(book, side, []) or []


def _level_price(level) -> float | None:
    price = level.get("price") if isinstance(level, dict) else getattr(level, "price", None)
    if price is None:
        return None
    try:
        return float(price)
    except (TypeError, ValueError):
        return None


def _book_best_bid_ask(book) -> tuple[float | None, float | None]:
    bids = [price for price in (_level_price(level) for level in _book_levels(book, "bids")) if price is not None]
    asks = [price for price in (_level_price(level) for level in _book_levels(book, "asks")) if price is not None]
    return (max(bids) if bids else None, min(asks) if asks else None)


def _midpoint(bid: float | None, ask: float | None) -> float | None:
    if bid is None or ask is None:
        return None
    return (bid + ask) / 2.0


def micro_size_for_price(price: float) -> tuple[float, float]:
    """Return an order size that satisfies Polymarket amount precision.

    For BUY orders the CLOB validates both the maker amount (USDC, max 2
    decimals) and taker amount (shares, max 4 decimals). A naive $1 / price
    size often creates maker amounts like 0.9996, which the API rejects.
    The CLOB also rejects marketable BUY orders below $1, so choose the
    smallest valid maker amount at or above the target/minimum.
    """
    price_cents = int(round(float(price) * CENTS_SCALE))
    if price_cents <= 0:
        raise ValueError(f"invalid price {price!r}")
    target_cents = int(round(max(TRADE_NOTIONAL_USD, MIN_ORDER_NOTIONAL_USD) * CENTS_SCALE))
    max_cents = int(round(MAX_NOTIONAL_USD * CENTS_SCALE))
    for maker_cents in range(target_cents, max_cents + 1):
        size_units = maker_cents * SIZE_SCALE
        if size_units % price_cents == 0:
            size = size_units // price_cents / SIZE_SCALE
            notional = maker_cents / CENTS_SCALE
            return float(size), float(notional)
    raise ValueError(
        f"could not construct valid micro order size for price={price:.2f} "
        f"within ${MIN_ORDER_NOTIONAL_USD:.2f}-${MAX_NOTIONAL_USD:.2f}"
    )


def event_slug(city: str, target_date: str) -> str:
    dt = datetime.fromisoformat(str(target_date)).date()
    return f"highest-temperature-in-{city}-on-{dt.strftime('%B').lower()}-{dt.day}-{dt.year}"


def event_url(city: str, target_date: str) -> str:
    return f"https://polymarket.com/event/{event_slug(city, target_date)}"


def already_traded_city_target(city: str, target_date: str) -> bool:
    if not LIVE_TRADES_CSV.exists():
        return False
    import pandas as pd

    df = pd.read_csv(LIVE_TRADES_CSV)
    if df.empty:
        return False
    if "result" in df.columns:
        df = df[df["result"].apply(result_counts_as_trade_attempt)]
    if df.empty:
        return False
    return bool(
        (
            (df["city"].astype(str) == str(city))
            & (df["target_date"].astype(str) == str(target_date))
        ).any()
    )


def find_eligible_rows(run_date, allow_stale: bool) -> list[dict]:
    import pandas as pd

    csv_path = DATA / f"predictions_{run_date.strftime('%Y-%m')}.csv"
    if not csv_path.exists():
        return []
    df = pd.read_csv(csv_path)
    if df.empty:
        return []
    df["ts_utc"] = pd.to_datetime(df["ts_utc"], utc=True)
    df = df[df["ts_utc"].dt.date == run_date].copy()
    if df.empty:
        return []

    now = datetime.now(timezone.utc)
    df["signal_age_hours"] = (now - df["ts_utc"]).dt.total_seconds() / 3600.0
    if not allow_stale:
        df = df[df["signal_age_hours"] <= MAX_SIGNAL_AGE_HOURS]
    if df.empty:
        return []

    df = df.dropna(subset=["edge", "p_model", "market_mid", "token_yes"])
    for col in ("edge", "p_model", "market_mid", "market_bid", "market_ask"):
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")
    # EXTREME ensemble-spread days (>q90) are toxic (-21%/trade); merely-high
    # spread is priced by the conditional sigma and still trades. Mirrors the
    # preflight gate; column absent on pre-June schemas.
    if "spread_gated" in df.columns:
        df = df[df["spread_gated"].astype(str).str.lower() != "true"]
        if df.empty:
            return []
    # City-skill gate (mirrors preflight NO_TRADE_CITY_SKILL).
    if "mae_gated" in df.columns:
        df = df[df["mae_gated"].astype(str).str.lower() != "true"]
        if df.empty:
            return []
    # BUY_NO-only gate (2026-06-14): BUY_NO is the statistically validated slice
    # (Apr/May/Jun backtest + live 11W-7L +$11.36); BUY_YES never validated and
    # is live 1W-4L -$4.23. edge>0 => model above market => BUY_YES; drop those.
    if W1_BUY_NO_ONLY:
        df = df[df["edge"] < 0]
        if df.empty:
            return []
    df = df[(df["market_mid"] >= MIN_YES_MID) & (df["market_mid"] <= MAX_YES_MID)]
    df = df[df["edge"].abs() >= MIN_EDGE]
    if df.empty:
        return []

    def approx_entry_price(row) -> float:
        if float(row["edge"]) > 0:
            raw = row.get("market_ask")
            return float(row["market_mid"] if pd.isna(raw) else raw)
        raw = row.get("market_bid")
        return float(1 - row["market_mid"] if pd.isna(raw) else 1 - raw)

    df = df.assign(_entry_price=df.apply(approx_entry_price, axis=1))
    df["_limit_price"] = (df["_entry_price"] + PRICE_BUFFER).clip(0.01, 0.99).round(2)
    df["_trade_edge"] = df.apply(
        lambda row: (
            float(row["p_model"]) - float(row["_limit_price"])
            if float(row["edge"]) > 0
            else (1 - float(row["p_model"])) - float(row["_limit_price"])
        ),
        axis=1,
    )
    df = df[df["_trade_edge"] >= MIN_EDGE]
    if df.empty:
        return []

    picks = df.loc[df.groupby(["city", "target_date"])["_trade_edge"].idxmax()]
    picks = picks.sort_values(["_trade_edge", "city"], ascending=[False, True])
    return [row.to_dict() for _, row in picks.iterrows()]


def build_plan(row: dict) -> TradePlan | None:
    edge = float(row["edge"])
    p_model = float(row["p_model"])
    market_mid = float(row["market_mid"])
    approx_trade_edge_raw = row.get("_trade_edge")
    approx_trade_edge = abs(edge) if is_nan(approx_trade_edge_raw) else float(approx_trade_edge_raw)
    yes_token_id = str(row["token_yes"])
    no_token_raw = row.get("token_no")
    no_token_id = None if is_nan(no_token_raw) else str(no_token_raw)

    if edge > 0:
        side_label = "BUY_YES"
        token_id = yes_token_id
        raw_price = row.get("market_ask")
        raw_price = market_mid if is_nan(raw_price) else float(raw_price)
    else:
        side_label = "BUY_NO"
        if not no_token_id:
            return None
        token_id = no_token_id
        yes_bid = row.get("market_bid")
        raw_price = 1 - market_mid if is_nan(yes_bid) else 1 - float(yes_bid)

    price = round(min(max(raw_price + PRICE_BUFFER, 0.01), 0.99), 2)
    size, notional = micro_size_for_price(price)
    if notional > MAX_NOTIONAL_USD:
        return None

    return TradePlan(
        city=str(row["city"]),
        target_date=str(row["target_date"]),
        bucket_label=str(row["bucket_label"]),
        side_label=side_label,
        yes_token_id=yes_token_id,
        no_token_id=no_token_id,
        token_id=token_id,
        price=price,
        size=size,
        notional=notional,
        edge=round(approx_trade_edge, 4),
        p_model=round(p_model, 4),
        source_market_mid=round(market_mid, 4),
        signal_ts_utc=pd_ts_iso(row["ts_utc"]),
    )


def pd_ts_iso(value) -> str:
    try:
        return value.isoformat()
    except Exception:
        return str(value)


def fmt_plan(plan: TradePlan) -> str:
    mid = plan.current_market_mid if plan.current_market_mid is not None else plan.source_market_mid
    return (
        "**W1 Micro Trade Plan**\n"
        "```\n"
        f"city          {plan.city}\n"
        f"target_date   {plan.target_date}\n"
        f"bucket        {plan.bucket_label}\n"
        f"side          {plan.side_label}\n"
        f"limit price   ${plan.price:.2f}\n"
        f"size          {plan.size:.4f} shares\n"
        f"notional      ${plan.notional:.4f}\n"
        f"trade_edge    {plan.edge:+.4f}\n"
        f"p_model       {plan.p_model:.4f}\n"
        f"yes_mid       {mid:.4f}\n"
        f"signal_ts     {plan.signal_ts_utc}\n"
        "```\n"
        f"{event_url(plan.city, plan.target_date)}"
    )


def revalidate_plan_against_book(plan: TradePlan, client) -> tuple[TradePlan | None, dict]:
    try:
        yes_bid, yes_ask = _book_best_bid_ask(client.get_order_book(plan.yes_token_id))
    except Exception as exc:
        return None, {"error": f"YES book fetch failed: {type(exc).__name__}: {exc}"}

    no_bid = no_ask = None
    if plan.no_token_id:
        try:
            no_bid, no_ask = _book_best_bid_ask(client.get_order_book(plan.no_token_id))
        except Exception as exc:
            return None, {"error": f"NO book fetch failed: {type(exc).__name__}: {exc}"}

    yes_mid = _midpoint(yes_bid, yes_ask)
    no_mid = _midpoint(no_bid, no_ask)
    if yes_mid is None and no_mid is not None:
        yes_mid = 1 - no_mid
    if yes_mid is None:
        return None, {
            "error": "missing executable YES midpoint",
            "yes_bid": yes_bid,
            "yes_ask": yes_ask,
            "no_bid": no_bid,
            "no_ask": no_ask,
        }

    current_mid_edge = plan.p_model - yes_mid
    if not (MIN_YES_MID <= yes_mid <= MAX_YES_MID):
        return None, {
            "error": f"current YES mid {yes_mid:.4f} outside W1 band",
            "current_mid_edge": current_mid_edge,
            "yes_mid": yes_mid,
            "yes_bid": yes_bid,
            "yes_ask": yes_ask,
            "no_bid": no_bid,
            "no_ask": no_ask,
        }
    if plan.side_label == "BUY_YES":
        if current_mid_edge <= 0:
            return None, {
                "error": f"BUY_YES direction decayed to mid_edge {current_mid_edge:+.4f}",
                "current_mid_edge": current_mid_edge,
                "yes_mid": yes_mid,
                "yes_bid": yes_bid,
                "yes_ask": yes_ask,
                "no_bid": no_bid,
                "no_ask": no_ask,
            }
        entry_ask = yes_ask
        side_probability = plan.p_model
    else:
        if current_mid_edge >= 0:
            return None, {
                "error": f"BUY_NO direction decayed to mid_edge {current_mid_edge:+.4f}",
                "current_mid_edge": current_mid_edge,
                "yes_mid": yes_mid,
                "yes_bid": yes_bid,
                "yes_ask": yes_ask,
                "no_bid": no_bid,
                "no_ask": no_ask,
            }
        entry_ask = no_ask
        side_probability = 1 - plan.p_model

    if entry_ask is None:
        return None, {
            "error": f"missing executable {plan.side_label} ask",
            "current_mid_edge": current_mid_edge,
            "yes_mid": yes_mid,
            "yes_bid": yes_bid,
            "yes_ask": yes_ask,
            "no_bid": no_bid,
            "no_ask": no_ask,
        }

    limit_price = round(min(max(entry_ask + PRICE_BUFFER, 0.01), 0.99), 2)
    trade_edge = side_probability - limit_price
    if trade_edge < MIN_EDGE:
        return None, {
            "error": f"{plan.side_label} executable edge {trade_edge:+.4f} below {MIN_EDGE:.4f}",
            "current_mid_edge": current_mid_edge,
            "trade_edge": trade_edge,
            "side_probability": side_probability,
            "yes_mid": yes_mid,
            "yes_bid": yes_bid,
            "yes_ask": yes_ask,
            "no_bid": no_bid,
            "no_ask": no_ask,
            "entry_ask": entry_ask,
            "limit_price": limit_price,
        }
    size, notional = micro_size_for_price(limit_price)
    if notional > MAX_NOTIONAL_USD:
        return None, {
            "error": f"micro notional ${notional:.4f} exceeds max ${MAX_NOTIONAL_USD:.2f}",
            "current_mid_edge": current_mid_edge,
            "trade_edge": trade_edge,
            "yes_mid": yes_mid,
            "entry_ask": entry_ask,
            "limit_price": limit_price,
            "size": size,
        }

    updated = replace(
        plan,
        price=limit_price,
        size=size,
        notional=notional,
        edge=round(trade_edge, 4),
        current_market_mid=round(yes_mid, 4),
    )
    return updated, {
        "source_market_mid": plan.source_market_mid,
        "current_market_mid": round(yes_mid, 4),
        "current_mid_edge": round(current_mid_edge, 4),
        "trade_edge": round(trade_edge, 4),
        "side_probability": round(side_probability, 4),
        "yes_bid": yes_bid,
        "yes_ask": yes_ask,
        "no_bid": no_bid,
        "no_ask": no_ask,
        "entry_ask": entry_ask,
        "limit_price": limit_price,
        "size": size,
        "notional": notional,
    }


def pusd_balance(client) -> float:
    from py_clob_client_v2.clob_types import AssetType, BalanceAllowanceParams

    bal = client.get_balance_allowance(BalanceAllowanceParams(asset_type=AssetType.COLLATERAL))
    return int(bal.get("balance", "0")) / 1e6


def execute(plan: TradePlan, client, revalidation: dict) -> dict:
    from py_clob_client_v2 import Side
    from py_clob_client_v2.clob_types import OrderArgs, OrderType, PartialCreateOrderOptions

    order_args = OrderArgs(
        token_id=plan.token_id,
        price=plan.price,
        side=Side.BUY,
        size=plan.size,
    )
    options = PartialCreateOrderOptions(tick_size="0.01")
    resp = client.create_and_post_order(
        order_args=order_args,
        options=options,
        order_type=OrderType.FAK,
    )
    return {"resp": resp, "strategy": STRATEGY_NAME, "revalidation": revalidation}


def log_trade(plan: TradePlan, result: dict) -> None:
    LIVE_TRADES_CSV.parent.mkdir(parents=True, exist_ok=True)
    row = {
        "ts_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "city": plan.city,
        "target_date": plan.target_date,
        "bucket_label": plan.bucket_label,
        "token_id": plan.token_id,
        "side": plan.side_label,
        "limit_price": plan.price,
        "size": plan.size,
        "notional_usd": plan.notional,
        "edge": plan.edge,
        "p_model": plan.p_model,
        "result": json.dumps(result, default=str)[:2000],
    }
    write_header = not LIVE_TRADES_CSV.exists()
    with LIVE_TRADES_CSV.open("a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(row.keys()))
        if write_header:
            writer.writeheader()
        writer.writerow(row)


def main() -> int:
    parser = argparse.ArgumentParser()
    modes = parser.add_mutually_exclusive_group(required=True)
    modes.add_argument("--plan", action="store_true", help="show W1 candidates without executing")
    modes.add_argument("--auto", action="store_true", help="execute W1 in cron mode")
    modes.add_argument("--confirm", action="store_true", help="execute W1 manually")
    parser.add_argument("--date", help="UTC prediction date to inspect, YYYY-MM-DD")
    parser.add_argument("--allow-stale", action="store_true", help="ignore signal-age gate; intended for diagnostics only")
    args = parser.parse_args()

    run_date = (
        datetime.fromisoformat(args.date).date()
        if args.date
        else datetime.now(timezone.utc).date()
    )
    rows = find_eligible_rows(run_date, allow_stale=args.allow_stale)
    if not rows:
        stale_note = " including stale signals" if args.allow_stale else ""
        print(
            f"no W1 candidates for UTC scan date {run_date}{stale_note} "
            f"(YES mid {MIN_YES_MID:.2f}-{MAX_YES_MID:.2f}, trade_edge >= {MIN_EDGE:.2f}, "
            f"max signal age {MAX_SIGNAL_AGE_HOURS:.1f}h)"
        )
        return 0

    env = load_env()
    client = make_client(env)
    initial_pusd = pusd_balance(client)
    spendable_pusd = max(0.0, initial_pusd - MIN_PUSD_RESERVE)
    placed = skipped = failed = 0
    planned_spend = 0.0

    for row in rows:
        city = str(row.get("city"))
        target_date = str(row.get("target_date"))
        if already_traded_city_target(city, target_date) and not args.plan:
            print(f"  skip {city}/{target_date}: already has an accepted live trade")
            skipped += 1
            continue

        plan = build_plan(row)
        if plan is None:
            print(f"  skip {city}/{target_date}: cannot build micro plan")
            skipped += 1
            continue

        revalidated, revalidation = revalidate_plan_against_book(plan, client)
        if revalidated is None:
            print(f"  skip {city}/{target_date}: {revalidation.get('error')}")
            skipped += 1
            continue
        plan = revalidated

        print(fmt_plan(plan))
        if args.plan:
            continue

        if planned_spend + plan.notional > spendable_pusd:
            print(
                f"  skip {city}/{target_date}: spendable pUSD ${spendable_pusd:.4f} "
                f"after ${MIN_PUSD_RESERVE:.2f} reserve is too low"
            )
            skipped += 1
            continue

        discord_post("placing micro live order: " + fmt_plan(plan))
        try:
            result = execute(plan, client, revalidation)
        except Exception as exc:
            tb = traceback.format_exc()[:1800]
            msg = f"EXECUTION FAILED ({city})\n{type(exc).__name__}: {exc}\n```\n{tb}\n```"
            print(msg)
            discord_post(msg)
            failed += 1
            continue

        log_trade(plan, {**result, "pusd_at_entry": initial_pusd})
        resp = result.get("resp", {})
        if isinstance(resp, dict) and (resp.get("errorMsg") or resp.get("success") is False):
            msg = f"ORDER REJECTED ({city}/{plan.bucket_label}/{plan.side_label})\n```{json.dumps(resp)[:1500]}```"
            print(msg)
            discord_post(msg)
            failed += 1
            continue

        planned_spend += plan.notional
        placed += 1
        msg = (
            f"ORDER PLACED {city}/{plan.bucket_label}/{plan.side_label} "
            f"for ${plan.notional:.4f} at ${plan.price:.2f}\n"
            f"{event_url(plan.city, plan.target_date)}\n"
            f"```{json.dumps(resp, indent=2)[:1500]}```"
        )
        print(msg)
        discord_post(msg)

    summary = (
        f"W1 micro summary: {placed} placed, {skipped} skipped, {failed} failed; "
        f"initial pUSD ${initial_pusd:.4f}, planned spend ${planned_spend:.4f}"
    )
    print(summary)
    if placed or failed:
        discord_post(summary)
    return 0


if __name__ == "__main__":
    sys.exit(main())
