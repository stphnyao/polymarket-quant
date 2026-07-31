#!/usr/bin/env python3
"""No-order W1 diagnostic across all configured weather cities."""
from __future__ import annotations

import argparse
import json
import math
import os
from datetime import date, datetime, timezone
from pathlib import Path

import numpy as np
import requests

from worker import (
    CITIES,
    TAIL_FLOOR,
    bucket_prob_empirical,
    clob_book,
    clob_last_price,
    parse_bucket_range,
    polymarket_event_for,
    predict_for_city,
)
from wx_w1_live_trade import (
    MIN_EDGE,
    MIN_YES_MID,
    MAX_YES_MID,
    PRICE_BUFFER,
    TRADE_NOTIONAL_USD,
    MAX_NOTIONAL_USD,
    micro_size_for_price,
)

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
DISCORD_WEBHOOK = os.environ.get("WX_DISCORD_WEBHOOK", "")
DISCORD_PREFIX = "[wx-w1-micro]"


def discord_post(content: str) -> bool:
    if not DISCORD_WEBHOOK:
        return False
    resp = requests.post(
        DISCORD_WEBHOOK,
        json={"content": f"{DISCORD_PREFIX} {content}"[:2000]},
        timeout=10,
    )
    resp.raise_for_status()
    return True


def event_url(city: str, target_date: date) -> str:
    month = target_date.strftime("%B").lower()
    return (
        "https://polymarket.com/event/"
        f"highest-temperature-in-{city}-on-{month}-{target_date.day}-{target_date.year}"
    )


def fmt(value, digits: int = 3) -> str:
    if value is None:
        return "NA"
    return f"{float(value):.{digits}f}"


def evaluate_city(city, target_date: date) -> dict:
    pred = predict_for_city(city, target_date)
    if pred is None:
        return {"city": city.slug, "status": "MODEL_UNAVAILABLE", "target_date": target_date.isoformat()}

    # City-skill gate: trailing MAE above threshold = the model chronically
    # mispredicts this city right now (skill persists, rho=+0.55). June OOS:
    # gate moved the portfolio -8.4% -> +2.3%.
    if pred.get("mae_gated"):
        return {
            "city": city.slug,
            "station": city.station,
            "status": "NO_TRADE_CITY_SKILL",
            "target_date": target_date.isoformat(),
            "mu_tmpf": pred["mu_tmpf"],
            "city_mae": pred.get("city_mae"),
        }

    # EXTREME ensemble-spread days (>q90, -21%/trade and 33% >3°F blowup rate)
    # are the only toxic slice — merely-elevated spread is priced by the wider
    # conditional sigma, so those days still trade.
    if pred.get("spread_gated"):
        return {
            "city": city.slug,
            "station": city.station,
            "status": "NO_TRADE_HIGH_SPREAD",
            "target_date": target_date.isoformat(),
            "mu_tmpf": pred["mu_tmpf"],
            "ens_spread": pred.get("ens_spread"),
            "sigma_regime": pred.get("sigma_regime"),
        }

    event = polymarket_event_for(city.slug, target_date)
    if not event:
        return {
            "city": city.slug,
            "status": "NO_EVENT",
            "target_date": target_date.isoformat(),
            "mu_tmpf": pred["mu_tmpf"],
        }

    rows = []
    for market in event.get("markets", []):
        label = market.get("groupItemTitle") or market.get("question")
        bucket_range = parse_bucket_range(label)
        if bucket_range is None:
            continue
        try:
            tokens = json.loads(market.get("clobTokenIds") or "[]")
        except Exception:
            tokens = []
        if not tokens:
            continue

        yes_token = tokens[0]
        no_token = tokens[1] if len(tokens) > 1 else None
        # Spread-conditional sigma: scale residuals by the regime ratio so the
        # preflight head matches the worker's primary p_model.
        ratio = pred.get("sigma_ratio") or 1.0
        p_model, n_used = bucket_prob_empirical(
            bucket_range[0],
            bucket_range[1],
            pred["mu_tmpf"],
            pred["residuals"] * ratio,
            pred["residual_doys"],
            pred["target_doy"],
            pred["bandwidth"] * ratio,
        )

        yes_book = clob_book(yes_token) or {}
        yes_bid = yes_book.get("best_bid")
        yes_ask = yes_book.get("best_ask")
        yes_mid = (yes_bid + yes_ask) / 2 if yes_bid is not None and yes_ask is not None else clob_last_price(yes_token)
        p_for_edge = float(np.clip(p_model, TAIL_FLOOR, 1 - TAIL_FLOOR))
        yes_edge = None if yes_mid is None else p_for_edge - yes_mid
        side = "BUY_YES" if yes_edge is not None and yes_edge > 0 else "BUY_NO" if yes_edge is not None and yes_edge < 0 else None

        no_bid = no_ask = None
        if no_token:
            no_book = clob_book(no_token) or {}
            no_bid = no_book.get("best_bid")
            no_ask = no_book.get("best_ask")

        entry = yes_ask if side == "BUY_YES" else no_ask if side == "BUY_NO" else None
        limit_price = round(min(entry + PRICE_BUFFER, 0.99), 2) if entry is not None else None
        side_probability = p_for_edge if side == "BUY_YES" else 1 - p_for_edge if side == "BUY_NO" else None
        trade_edge = side_probability - limit_price if side_probability is not None and limit_price is not None else None
        size = notional = None
        if limit_price is not None:
            size, notional = micro_size_for_price(limit_price)

        w1_price = yes_mid is not None and MIN_YES_MID <= yes_mid <= MAX_YES_MID
        w1_edge = trade_edge is not None and trade_edge >= MIN_EDGE
        executable = entry is not None and limit_price is not None and notional is not None
        blocked = []
        if not executable:
            blocked.append("no_quote")
        if not w1_price:
            blocked.append(f"mid_not_{MIN_YES_MID:.2f}-{MAX_YES_MID:.2f}")
        if not w1_edge:
            blocked.append(f"edge_lt_{MIN_EDGE:.2f}")
        rows.append(
            {
                "bucket_label": label,
                "bucket_lo": bucket_range[0],
                "bucket_hi": bucket_range[1],
                "p_model": p_model,
                "side_probability": side_probability,
                "yes_bid": yes_bid,
                "yes_ask": yes_ask,
                "yes_mid": yes_mid,
                "yes_edge": yes_edge,
                "edge": trade_edge,
                "trade_edge": trade_edge,
                "side": side,
                "no_bid": no_bid,
                "no_ask": no_ask,
                "entry": entry,
                "limit_price": limit_price,
                "size": size,
                "notional": notional,
                "w1_price": bool(w1_price),
                "w1_edge": bool(w1_edge),
                "w1_executable": bool(w1_price and w1_edge and executable),
                "blocked_reason": ",".join(blocked),
                "n_used_residuals": n_used,
            }
        )

    candidates = [row for row in rows if row["w1_executable"]]
    pick = max(candidates, key=lambda row: row["trade_edge"]) if candidates else None
    best = None
    comparable = [row for row in rows if row["trade_edge"] is not None]
    if comparable:
        best = max(comparable, key=lambda row: row["trade_edge"])

    return {
        "city": city.slug,
        "station": city.station,
        "target_date": target_date.isoformat(),
        "status": "PICK" if pick else "NO_TRADE",
        "mu_tmpf": pred["mu_tmpf"],
        "sigma": pred["sigma"],
        "ens_spread": pred.get("ens_spread"),
        "sigma_regime": pred.get("sigma_regime"),
        "sigma_day": pred.get("sigma_day"),
        "bandwidth": pred["bandwidth"],
        "pick": pick,
        "best_abs_edge": best,
        "buckets": rows,
        "event_url": event_url(city.slug, target_date),
    }


def summary_line(result: dict) -> str:
    city = result["city"]
    status = result["status"]
    if status == "PICK":
        pick = result["pick"]
        return (
            f"{city:<14} PICK {pick['side']:<7} {pick['bucket_label']:<14} "
            f"trade_edge={pick['trade_edge']:+.3f} p={pick['p_model']:.3f} mid={pick['yes_mid']:.3f} "
            f"limit=${pick['limit_price']:.2f}"
        )
    if status == "NO_TRADE_CITY_SKILL":
        return (f"{city:<14} NO_TRADE city skill degraded "
                f"(trailing MAE {fmt(result.get('city_mae'), 2)}°F) — stand down")
    if status == "NO_TRADE_HIGH_SPREAD":
        return (f"{city:<14} NO_TRADE high ensemble spread "
                f"({fmt(result.get('ens_spread'), 2)}) — stand down")
    if status in {"MODEL_UNAVAILABLE", "NO_EVENT"}:
        return f"{city:<14} {status}"
    best = result.get("best_abs_edge")
    if best:
        return (
            f"{city:<14} NO_TRADE best={best['bucket_label']:<14} "
            f"trade_edge={fmt(best['trade_edge'])} mid={fmt(best['yes_mid'])}"
        )
    return f"{city:<14} NO_TRADE no priced buckets"


def city_discord_message(result: dict, checked_at: str) -> str:
    header = (
        "MODEL-EDGE PREFLIGHT - no order placed\n"
        f"city {result['city']} target_date {result['target_date']} checked_at {checked_at}\n"
    )
    if result["status"] in {"MODEL_UNAVAILABLE", "NO_EVENT"}:
        return header + f"status {result['status']}"
    if result["status"] == "NO_TRADE_CITY_SKILL":
        return header + (
            f"status NO_TRADE_CITY_SKILL trailing_mae={fmt(result.get('city_mae'), 2)}F "
            f"mu={result['mu_tmpf']:.1f}F — model skill degraded for this city"
        )
    if result["status"] == "NO_TRADE_HIGH_SPREAD":
        return header + (
            f"status NO_TRADE_HIGH_SPREAD ens_spread={fmt(result.get('ens_spread'), 2)} "
            f"mu={result['mu_tmpf']:.1f}F — model error risk elevated, standing down"
        )

    model_line = (
        f"mu={result['mu_tmpf']:.1f}F sigma={result['sigma']:.2f} "
        f"bandwidth={result['bandwidth']:.2f}\n"
    )

    if result["status"] == "PICK":
        pick = result["pick"]
        decision = (
            f"DECISION: {pick['side']} {pick['bucket_label']} "
            f"(highest W1-eligible) | "
            f"trade_edge={pick['trade_edge']:+.3f} | p={pick['p_model']:.3f} "
            f"mid={pick['yes_mid']:.3f} | limit=${pick['limit_price']:.2f} "
            f"size={pick['size']:.6f} notional=${pick['notional']:.4f}\n"
        )
    else:
        best = result.get("best_abs_edge")
        if best:
            decision = (
                f"DECISION: NO TRADE | best={best['bucket_label']} "
                f"trade_edge={fmt(best['trade_edge'])} mid={fmt(best['yes_mid'])}\n"
            )
        else:
            decision = "DECISION: NO TRADE | no priced buckets\n"

    display_rows = sorted(
        [row for row in result["buckets"] if row.get("trade_edge") is not None],
        key=lambda row: (row.get("bucket_lo", float("inf")), row.get("bucket_hi", float("inf"))),
    )
    lines = [
        f"legend: PICK=selected, W1=eligible, --=blocked "
        f"(W1 yes_mid {MIN_YES_MID:.2f}-{MAX_YES_MID:.2f}, "
        f"trade_edge>={MIN_EDGE:.2f})"
    ]
    for row in display_rows:
        mark = "PICK" if result.get("pick") and row["bucket_label"] == result["pick"]["bucket_label"] else "W1" if row["w1_executable"] else "--"
        side = row["side"] or ""
        blocked = row.get("blocked_reason") or ""
        reason = f" blocked={blocked}" if blocked and mark == "--" else ""
        lines.append(
            f"{mark:<4} {row['bucket_label']:<14} p={fmt(row['p_model'])} "
            f"mid={fmt(row['yes_mid'])} trade_edge={fmt(row['trade_edge'])} "
            f"yes_edge={fmt(row['yes_edge'])} {side}{reason}"
        )

    return (
        header
        + model_line
        + decision
        + "```\n"
        + "\n".join(lines)
        + "\n```\n"
        + result.get("event_url", "")
    )


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--date", help="Target market date, YYYY-MM-DD. Defaults to current UTC date.")
    parser.add_argument("--discord", action="store_true", help="Post summary to WX_DISCORD_WEBHOOK.")
    parser.add_argument("--discord-per-city", action="store_true", help="Post one Discord message per city.")
    args = parser.parse_args()

    target_date = date.fromisoformat(args.date) if args.date else datetime.now(timezone.utc).date()
    checked_at = datetime.now(timezone.utc).replace(microsecond=0).isoformat()

    results = [evaluate_city(city, target_date) for city in CITIES]
    DATA.mkdir(parents=True, exist_ok=True)
    out_path = DATA / f"wx_w1_all_city_preflight_{target_date.isoformat()}.json"
    out_path.write_text(json.dumps({"checked_at": checked_at, "target_date": target_date.isoformat(), "results": results}, indent=2, default=str))

    lines = [summary_line(result) for result in results]
    content = (
        "ALL-CITY MODEL-EDGE PREFLIGHT - no orders placed\n"
        f"target_date {target_date.isoformat()} checked_at {checked_at}\n"
        f"W1: YES mid {MIN_YES_MID:.2f}-{MAX_YES_MID:.2f}, trade_edge>={MIN_EDGE:.2f}, "
        f"${TRADE_NOTIONAL_USD:.2f} target, ${MAX_NOTIONAL_USD:.2f} cap, no per-run cap\n"
        "```\n" + "\n".join(lines) + "\n```\n"
        f"saved {out_path}"
    )

    if args.discord:
        discord_post(content)
    if args.discord_per_city:
        for result in results:
            discord_post(city_discord_message(result, checked_at))

    print(content)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
