#!/usr/bin/env python3
"""wx_live_trade.py — Strategy A: per-city BUY_NO autofire on Polymarket CLOB v2.

Strategy (validated on April 2026 backtest, n=19 trades, 58% hit rate, +$31.20 P&L):
  - BUY_NO direction only
  - |edge| >= 0.30
  - Market YES mid in [0.30, 0.70]
  - One trade per (city, day) — each city fires independently when its scan completes

Modes:
    --plan      compute the trade but don't submit (preview)
    --auto      cron mode: compute and execute without prompts
    --confirm   manual mode: same as --auto but separate flag for clarity
    --settle    look up resolution + record P&L for prior trades

Hardcoded safety limits — not env-configurable.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import sys
import traceback
from dataclasses import dataclass, replace
from datetime import datetime, timezone
from pathlib import Path

import requests

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
LOG_DIR = ROOT / "logs"
LIVE_TRADES_CSV = DATA / "live_trades.csv"

# Wallet env file — overridable via WX_POLYMARKET_ENV (set in .env);
# default stays the historical btc5m wallet for back-compat.
ENV_FILE = os.environ.get(
    "WX_POLYMARKET_ENV", "/opt/polymarket-weather/btc5m.env")

# Discord — same channel as worker
DISCORD_WEBHOOK = os.environ.get("WX_DISCORD_WEBHOOK", "")
DISCORD_PREFIX = "[wx-live-trade]"

# === SAFETY LIMITS — hardcoded ===
MAX_NOTIONAL_USD          = 5.00       # never spend more than this per trade
MIN_PUSD_BALANCE_REQUIRED = 5.50       # require slight buffer above MAX_NOTIONAL

# Strategy A filters (Apr 2026 backtest validated)
MIN_EDGE_FOR_LIVE_TRADE   = 0.30       # was 0.20 — tighter conviction
MIN_PRICE_FOR_TRADE       = 0.30       # was 0.02 — avoid cheap markets
MAX_PRICE_FOR_TRADE       = 0.70       # was 0.98 — avoid expensive markets
DIRECTION_FILTER          = "BUY_NO"   # was None — only BUY_NO trades
ONE_TRADE_PER_CITY_PER_DAY = True      # was ONE_TRADE_PER_DAY — per-city now

PRICE_BUFFER              = 0.02       # add to limit price for slippage tolerance
CHAIN_ID                  = 137        # Polygon
SIGNATURE_TYPE            = 1          # POLY_PROXY


def load_env() -> dict:
    env = {}
    with open(ENV_FILE) as f:
        for line in f:
            s = line.strip()
            if "=" in s and not s.startswith("#"):
                k, v = s.split("=", 1)
                env[k.strip()] = v.strip()
    required = ("POLYMARKET_PRIVATE_KEY", "POLYMARKET_API_KEY",
                "POLYMARKET_API_SECRET", "POLYMARKET_PASSPHRASE",
                "POLYMARKET_FUNDER")
    for k in required:
        if not env.get(k):
            raise RuntimeError(f"missing {k} in {ENV_FILE}")
    return env


def discord_post(content: str) -> None:
    if not DISCORD_WEBHOOK:
        return
    try:
        requests.post(DISCORD_WEBHOOK,
                      json={"content": f"{DISCORD_PREFIX} {content}"[:2000]},
                      timeout=10)
    except Exception:
        pass


def parse_json_obj(value) -> dict:
    if isinstance(value, dict):
        return value
    if value is None:
        return {}
    try:
        import pandas as pd
        if pd.isna(value):
            return {}
    except Exception:
        pass
    try:
        parsed = json.loads(str(value))
    except Exception:
        return {}
    return parsed if isinstance(parsed, dict) else {}


def response_payload(result: dict) -> dict:
    resp = result.get("resp", result)
    return resp if isinstance(resp, dict) else {}


def result_counts_as_trade_attempt(result_value) -> bool:
    """True only when Polymarket accepted an order attempt."""
    result = parse_json_obj(result_value)
    if not result or "error" in result:
        return False
    resp = response_payload(result)
    if resp.get("errorMsg"):
        return False
    if resp.get("success") is False:
        return False
    status = str(resp.get("status", "")).lower()
    return bool(resp.get("orderID")) and status in {"matched", "delayed", "live"}


def filled_execution_from_result(result_value) -> tuple[dict | None, str | None]:
    """Return actual fill amounts, or a reason the row is not settleable."""
    result = parse_json_obj(result_value)
    if not result:
        return None, "missing_result"
    if "error" in result:
        return None, f"error_result: {result['error']}"
    resp = response_payload(result)
    if resp.get("errorMsg"):
        return None, f"errorMsg: {resp.get('errorMsg')}"
    if resp.get("success") is False:
        return None, "success_false"
    status = str(resp.get("status", "")).lower()
    if status != "matched":
        return None, f"not_matched: {status or 'missing_status'}"
    taking = resp.get("takingAmount")
    making = resp.get("makingAmount")
    if taking in (None, "") or making in (None, ""):
        return None, "missing_fill_amounts"
    try:
        filled_size = float(taking)
        paid_usdc = float(making)
    except Exception:
        return None, "invalid_fill_amounts"
    if filled_size <= 0 or paid_usdc <= 0:
        return None, "nonpositive_fill_amounts"
    return {
        "filled_size": filled_size,
        "paid_usdc": paid_usdc,
        "order_id": resp.get("orderID"),
        "status": status,
    }, None


def already_traded_today_for_city(today_iso: str, city: str) -> bool:
    """Per-city version of the day-once check."""
    if not LIVE_TRADES_CSV.exists():
        return False
    import pandas as pd
    df = pd.read_csv(LIVE_TRADES_CSV)
    if df.empty:
        return False
    df["log_date"] = pd.to_datetime(df["ts_utc"], utc=True).dt.date.astype(str)
    today_trades = df[df["log_date"] == today_iso]
    if "result" in today_trades.columns:
        today_trades = today_trades[today_trades["result"].apply(result_counts_as_trade_attempt)]
    return city in set(today_trades["city"].astype(str).values)


def find_eligible_trades(today_utc_date) -> list[dict]:
    """Find one eligible trade per city for today (highest |edge| within filters).

    Filters (Strategy A):
      - direction == BUY_NO
      - |edge| >= MIN_EDGE_FOR_LIVE_TRADE
      - market_mid in [MIN_PRICE_FOR_TRADE, MAX_PRICE_FOR_TRADE]
    """
    import pandas as pd
    month = today_utc_date.strftime("%Y-%m")
    csv_path = DATA / f"predictions_{month}.csv"
    if not csv_path.exists():
        return []
    df = pd.read_csv(csv_path)
    if df.empty:
        return []
    df["ts_utc"] = pd.to_datetime(df["ts_utc"], utc=True)
    df = df[df["ts_utc"].dt.date == today_utc_date].copy()
    if df.empty:
        return []
    df = df.dropna(subset=["edge", "market_mid", "direction"])
    if DIRECTION_FILTER:
        df = df[df["direction"] == DIRECTION_FILTER]
    df = df[df["edge"].abs() >= MIN_EDGE_FOR_LIVE_TRADE]
    df = df[(df["market_mid"] >= MIN_PRICE_FOR_TRADE) &
            (df["market_mid"] <= MAX_PRICE_FOR_TRADE)]
    if df.empty:
        return []
    df = df.assign(_abs_edge=df["edge"].abs())
    # One trade per city — pick the highest |edge| bucket
    picks = df.loc[df.groupby("city")["_abs_edge"].idxmax()]
    return [r.to_dict() for _, r in picks.iterrows()]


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
    current_market_mid: float | None = None


def _is_nan(x) -> bool:
    try:
        import math
        return isinstance(x, float) and math.isnan(x)
    except Exception:
        return False


def build_plan(trade: dict) -> TradePlan | None:
    """Translate a CSV row into a TradePlan."""
    edge = float(trade["edge"])
    p_market_yes_mid = float(trade["market_mid"])
    yes_token_id = str(trade["token_yes"])
    no_token_raw = trade.get("token_no")
    no_token_id = None if (no_token_raw is None or _is_nan(no_token_raw)) else str(no_token_raw)
    if edge > 0:
        side_label = "BUY_YES"
        token_id = yes_token_id
        ask = trade.get("market_ask")
        raw_price = float(ask) if (ask is not None and not _is_nan(ask) and float(ask) > 0) else p_market_yes_mid
    else:
        side_label = "BUY_NO"
        token_id = no_token_id
        if not token_id:
            return None
        yes_bid = trade.get("market_bid")
        raw_price = (1 - float(yes_bid)) if (yes_bid is not None and not _is_nan(yes_bid)) else (1 - p_market_yes_mid)

    buffered_price = round(min(max(raw_price + PRICE_BUFFER, MIN_PRICE_FOR_TRADE), MAX_PRICE_FOR_TRADE), 2)
    if not (MIN_PRICE_FOR_TRADE <= buffered_price <= MAX_PRICE_FOR_TRADE):
        return None

    size = float(int(MAX_NOTIONAL_USD / buffered_price))
    if size < 1:
        return None
    return TradePlan(
        city=str(trade["city"]),
        target_date=str(trade["target_date"]),
        bucket_label=str(trade["bucket_label"]),
        side_label=side_label,
        yes_token_id=yes_token_id,
        no_token_id=no_token_id,
        token_id=str(token_id),
        price=buffered_price,
        size=size,
        notional=round(size * buffered_price, 4),
        edge=round(edge, 4),
        p_model=round(float(trade["p_model"]), 4),
        source_market_mid=round(p_market_yes_mid, 4),
    )


def fmt_plan(p: TradePlan, env: dict) -> str:
    return (
        f"**Trade Plan**\n"
        f"```\n"
        f"city          {p.city}\n"
        f"target_date   {p.target_date}\n"
        f"bucket        {p.bucket_label}\n"
        f"side          {p.side_label}\n"
        f"token_id      {p.token_id[:20]}…\n"
        f"limit price   ${p.price:.4f}\n"
        f"size          {p.size:.2f} shares\n"
        f"notional      ${p.notional:.4f}\n"
        f"edge          {p.edge:+.4f}\n"
        f"p_model       {p.p_model:.4f}\n"
        f"market_mid    {p.current_market_mid if p.current_market_mid is not None else p.source_market_mid}\n"
        f"funder        {env['POLYMARKET_FUNDER']}\n"
        f"```"
    )


def make_client(env: dict):
    from py_clob_client_v2.client import ClobClient
    from py_clob_client_v2.clob_types import ApiCreds
    creds = ApiCreds(
        api_key=env["POLYMARKET_API_KEY"],
        api_secret=env["POLYMARKET_API_SECRET"],
        api_passphrase=env["POLYMARKET_PASSPHRASE"],
    )
    return ClobClient(
        host="https://clob.polymarket.com",
        chain_id=CHAIN_ID,
        key=env["POLYMARKET_PRIVATE_KEY"],
        funder=env["POLYMARKET_FUNDER"],
        creds=creds,
        signature_type=SIGNATURE_TYPE,
    )


def _level_price(level) -> float | None:
    price = getattr(level, "price", None)
    if price is None and isinstance(level, dict):
        price = level.get("price")
    if price is None:
        return None
    try:
        return float(price)
    except Exception:
        return None


def _book_best_bid_ask(book) -> tuple[float | None, float | None]:
    bids = [_level_price(level) for level in getattr(book, "bids", [])]
    asks = [_level_price(level) for level in getattr(book, "asks", [])]
    bids = [p for p in bids if p is not None]
    asks = [p for p in asks if p is not None]
    return (max(bids) if bids else None, min(asks) if asks else None)


def _midpoint(bid: float | None, ask: float | None) -> float | None:
    if bid is None or ask is None:
        return None
    return (bid + ask) / 2


def revalidate_plan_against_book(plan: TradePlan, client) -> tuple[TradePlan | None, dict]:
    """Recheck executable book state immediately before posting the order."""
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

    current_edge = plan.p_model - yes_mid
    if not (MIN_PRICE_FOR_TRADE <= yes_mid <= MAX_PRICE_FOR_TRADE):
        return None, {
            "error": f"current YES mid {yes_mid:.4f} outside live band",
            "current_edge": current_edge,
            "yes_mid": yes_mid,
            "yes_bid": yes_bid,
            "yes_ask": yes_ask,
            "no_bid": no_bid,
            "no_ask": no_ask,
        }
    if plan.side_label == "BUY_NO":
        if current_edge > -MIN_EDGE_FOR_LIVE_TRADE:
            return None, {
                "error": f"BUY_NO edge decayed to {current_edge:+.4f}",
                "current_edge": current_edge,
                "yes_mid": yes_mid,
                "yes_bid": yes_bid,
                "yes_ask": yes_ask,
                "no_bid": no_bid,
                "no_ask": no_ask,
            }
        entry_ask = no_ask
    else:
        if current_edge < MIN_EDGE_FOR_LIVE_TRADE:
            return None, {
                "error": f"BUY_YES edge decayed to {current_edge:+.4f}",
                "current_edge": current_edge,
                "yes_mid": yes_mid,
                "yes_bid": yes_bid,
                "yes_ask": yes_ask,
                "no_bid": no_bid,
                "no_ask": no_ask,
            }
        entry_ask = yes_ask

    if entry_ask is None:
        return None, {
            "error": f"missing executable {plan.side_label} ask",
            "current_edge": current_edge,
            "yes_mid": yes_mid,
            "yes_bid": yes_bid,
            "yes_ask": yes_ask,
            "no_bid": no_bid,
            "no_ask": no_ask,
        }
    if not (MIN_PRICE_FOR_TRADE <= entry_ask <= MAX_PRICE_FOR_TRADE):
        return None, {
            "error": f"{plan.side_label} ask {entry_ask:.4f} outside live price band",
            "current_edge": current_edge,
            "yes_mid": yes_mid,
            "yes_bid": yes_bid,
            "yes_ask": yes_ask,
            "no_bid": no_bid,
            "no_ask": no_ask,
        }

    buffered_price = round(min(entry_ask + PRICE_BUFFER, MAX_PRICE_FOR_TRADE), 2)
    size = float(int(MAX_NOTIONAL_USD / buffered_price))
    if size < 1:
        return None, {"error": f"computed size < 1 at price {buffered_price:.2f}"}

    updated = replace(
        plan,
        price=buffered_price,
        size=size,
        notional=round(size * buffered_price, 4),
        edge=round(current_edge, 4),
        current_market_mid=round(yes_mid, 4),
    )
    return updated, {
        "source_market_mid": plan.source_market_mid,
        "current_market_mid": round(yes_mid, 4),
        "current_edge": round(current_edge, 4),
        "yes_bid": yes_bid,
        "yes_ask": yes_ask,
        "no_bid": no_bid,
        "no_ask": no_ask,
        "entry_ask": entry_ask,
        "limit_price": buffered_price,
        "size": size,
        "notional": updated.notional,
    }


def execute(plan: TradePlan, env: dict) -> tuple[dict, TradePlan | None]:
    from py_clob_client_v2 import Side
    from py_clob_client_v2.clob_types import (OrderArgs, OrderType,
                                                BalanceAllowanceParams, AssetType,
                                                PartialCreateOrderOptions)
    client = make_client(env)
    plan, revalidation = revalidate_plan_against_book(plan, client)
    if plan is None:
        return {"error": f"book revalidation failed: {revalidation.get('error')}", "revalidation": revalidation}, plan

    bal = client.get_balance_allowance(
        BalanceAllowanceParams(asset_type=AssetType.COLLATERAL))
    pusd_raw = int(bal.get("balance", "0"))
    pusd = pusd_raw / 1e6
    if pusd < MIN_PUSD_BALANCE_REQUIRED:
        return {"error": f"insufficient pUSD: ${pusd:.4f} < ${MIN_PUSD_BALANCE_REQUIRED}", "revalidation": revalidation}, plan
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
    return {"resp": resp, "pusd_at_entry": pusd, "revalidation": revalidation}, plan


def log_trade(plan: TradePlan, result: dict) -> None:
    LIVE_TRADES_CSV.parent.mkdir(parents=True, exist_ok=True)
    row = {
        "ts_utc":        datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "city":          plan.city,
        "target_date":   plan.target_date,
        "bucket_label":  plan.bucket_label,
        "token_id":      plan.token_id,
        "side":          plan.side_label,
        "limit_price":   plan.price,
        "size":          plan.size,
        "notional_usd":  plan.notional,
        "edge":          plan.edge,
        "p_model":       plan.p_model,
        "result":        json.dumps(result, default=str)[:2000],
    }
    write_header = not LIVE_TRADES_CSV.exists()
    with LIVE_TRADES_CSV.open("a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(row.keys()))
        if write_header:
            w.writeheader()
        w.writerow(row)


def fills_from_chain(funder: str, condition_id: str, token_id: str) -> dict | None:
    """Reconcile actual fills from the data API for orders whose submit-time
    status was 'delayed'/'live' (transient CLOB states that can still fill —
    3 such May orders filled $12.83 that settlements.csv missed). Sums BUY
    executions for this wallet+token; returns None when nothing filled.
    """
    try:
        r = requests.get(
            "https://data-api.polymarket.com/trades",
            params={"user": funder, "market": condition_id, "limit": 200},
            timeout=20,
        )
        r.raise_for_status()
        trades = r.json()
    except Exception as exc:
        print(f"  chain-fill lookup failed for token {token_id[:12]}: {exc}")
        return None
    if not isinstance(trades, list):
        return None
    size = paid = 0.0
    for t in trades:
        if str(t.get("asset")) != token_id or str(t.get("side")) != "BUY":
            continue
        s = float(t.get("size") or 0)
        p = float(t.get("price") or 0)
        size += s
        paid += s * p
    if size <= 0 or paid <= 0:
        return None
    return {"filled_size": size, "paid_usdc": paid,
            "order_id": None, "status": "chain_reconciled"}


def settle_open_trades(env: dict) -> int:
    if not LIVE_TRADES_CSV.exists():
        print("no live_trades.csv yet")
        return 0
    import pandas as pd
    df = pd.read_csv(LIVE_TRADES_CSV)
    if df.empty:
        print("live_trades.csv is empty")
        return 0
    settle_path = LIVE_TRADES_CSV.parent / "settlements.csv"
    already = set()
    if settle_path.exists():
        already = set(pd.read_csv(settle_path)["token_id"].astype(str).values)
    settled = 0
    for _, row in df.iterrows():
        token_id = str(row["token_id"])
        if token_id in already:
            continue
        fill, skip_reason = filled_execution_from_result(row.get("result"))
        # 'delayed'/'live' submit statuses can still fill later — defer those
        # rows to a chain-fill reconciliation after the market lookup instead
        # of skipping them forever.
        deferred = fill is None and str(skip_reason or "").startswith(
            ("not_matched: delayed", "not_matched: live"))
        if fill is None and not deferred:
            print(f"  skip unsettled/unfilled {row['city']} {row['bucket_label']}: {skip_reason}")
            continue
        # Look up via event slug (Gamma's clob_token_ids query doesn't accept
        # the plural arg correctly).
        city = str(row["city"])
        target_date = pd.to_datetime(row["target_date"]).date()
        month_name = target_date.strftime("%B").lower()
        slug = f"highest-temperature-in-{city}-on-{month_name}-{target_date.day}-2026"
        try:
            r = requests.get(
                f"https://gamma-api.polymarket.com/events/slug/{slug}",
                timeout=15,
            )
            r.raise_for_status()
            event = r.json()
        except Exception as exc:
            print(f"  fetch fail {slug}: {exc}")
            continue
        m = None
        for cand in event.get("markets", []):
            try:
                toks = json.loads(cand.get("clobTokenIds") or "[]")
            except Exception:
                toks = []
            if token_id in toks:
                m = cand
                break
        if m is None:
            print(f"  no matching market in {slug} for token {token_id[:12]} — skip")
            continue
        if not m.get("closed"):
            print(f"  not yet closed: {city} {row['bucket_label']}")
            continue
        if fill is None:  # deferred 'delayed'/'live' row — reconcile on-chain
            fill = fills_from_chain(
                env["POLYMARKET_FUNDER"], str(m.get("conditionId") or ""), token_id)
            if fill is None:
                # Market closed and the wallet never executed: record a zero
                # row so this token stops being rechecked every settle run.
                fill = {"filled_size": 0.0, "paid_usdc": 0.0,
                        "order_id": None, "status": "confirmed_unfilled"}
                print(f"  confirmed unfilled (delayed order never executed): "
                      f"{city} {row['bucket_label']}")
            else:
                print(f"  chain-reconciled fill: {city} {row['bucket_label']} "
                      f"size={fill['filled_size']:.4f} paid=${fill['paid_usdc']:.2f}")
        try:
            outcome_prices = json.loads(m.get("outcomePrices") or "[]")
        except Exception:
            outcome_prices = []
        won_yes = bool(outcome_prices and float(outcome_prices[0]) == 1.0)
        side = str(row["side"])
        bucket_won = won_yes if side == "BUY_YES" else (not won_yes)
        filled_size = fill["filled_size"]
        paid_usdc = fill["paid_usdc"]
        payoff = filled_size if bucket_won else 0.0
        pnl = payoff - paid_usdc
        out = {
            "settled_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "ts_utc":         row["ts_utc"],
            "city":           row["city"],
            "target_date":    row["target_date"],
            "bucket_label":   row["bucket_label"],
            "token_id":       token_id,
            "side":           side,
            "filled_size":    filled_size,
            "paid_usdc":      paid_usdc,
            "bucket_won":     bucket_won,
            "payoff_usdc":    payoff,
            "pnl_usdc":       round(pnl, 4),
            "roi_pct":        round((pnl / paid_usdc * 100) if paid_usdc > 0 else 0, 2),
        }
        write_header = not settle_path.exists()
        with settle_path.open("a", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(out.keys()))
            if write_header: w.writeheader()
            w.writerow(out)
        already.add(token_id)
        settled += 1
        print(f"  settled {row['city']} {row['bucket_label']}: "
              f"won={bucket_won}, P&L=${pnl:+.4f}, ROI={out['roi_pct']:+.2f}%")
        discord_post(
            f"🎯 SETTLED: {row['city']} {row['bucket_label']} ({side}) — "
            f"{'WON' if bucket_won else 'LOST'}, P&L = ${pnl:+.4f}"
        )
    print(f"settlement run: {settled} new resolutions recorded")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--plan",    action="store_true", help="show what would happen, no execution")
    g.add_argument("--auto",    action="store_true", help="cron mode — execute without prompt")
    g.add_argument("--confirm", action="store_true", help="manual mode — explicit confirmation")
    g.add_argument("--settle",  action="store_true", help="settle: record P&L for any resolved live trades")
    args = ap.parse_args()

    if args.settle:
        env = load_env()
        return settle_open_trades(env)

    env = load_env()
    today = datetime.now(timezone.utc).date()

    candidates = find_eligible_trades(today)
    if not candidates:
        # Log to stdout only — no Discord ping on quiet days
        msg = (f"ℹ️ no qualifying trades today "
               f"(Strategy A: {DIRECTION_FILTER}, |edge| ≥ {MIN_EDGE_FOR_LIVE_TRADE}, "
               f"{MIN_PRICE_FOR_TRADE} ≤ market_mid ≤ {MAX_PRICE_FOR_TRADE})")
        print(msg)
        return 0

    placed = 0
    skipped = 0
    failed = 0
    for trade in candidates:
        city = str(trade.get("city"))
        if (ONE_TRADE_PER_CITY_PER_DAY
                and already_traded_today_for_city(today.isoformat(), city)
                and not args.plan):
            print(f"  ⏸ {city}: already traded today — skip")
            skipped += 1
            continue

        plan = build_plan(trade)
        if plan is None:
            print(f"  ✗ {city}: plan build failed (no NO token, or price out of range)")
            failed += 1
            continue

        print(fmt_plan(plan, env))
        if args.plan:
            discord_post("📋 PLAN ONLY (no execution): " + fmt_plan(plan, env))
            continue

        discord_post("🟡 ABOUT TO PLACE: " + fmt_plan(plan, env))
        try:
            result, executed_plan = execute(plan, env)
        except Exception as exc:
            tb = traceback.format_exc()[:1800]
            msg = f"⛔ EXECUTION FAILED ({city})\n{type(exc).__name__}: {exc}\n```\n{tb}\n```"
            print(msg); discord_post(msg)
            failed += 1
            continue

        logged_plan = executed_plan or plan
        log_trade(logged_plan, result)
        if "error" in result:
            msg = f"⛔ ABORTED ({city}): {result['error']}"
            print(msg); discord_post(msg)
            failed += 1
            continue

        msg = (f"🟢 ORDER PLACED ({city}/{logged_plan.bucket_label}/{logged_plan.side_label}) — response:\n"
               f"```\n{json.dumps(result.get('resp'), indent=2)[:1500]}\n```")
        print(msg); discord_post(msg)
        placed += 1

    summary = (f"summary: {placed} placed, {skipped} skipped (already traded), "
               f"{failed} failed, of {len(candidates)} candidates")
    print(summary)
    if placed > 0 or failed > 0:
        discord_post("📊 " + summary)
    return 0


if __name__ == "__main__":
    sys.exit(main())
