#!/usr/bin/env python3
"""Settle CS2 model-assisted live orders against PM resolutions.

The live trader logs fills into model_assisted_live_orders.csv with no
outcome tracking. This settler resolves each filled order's favorite token
via gamma (PM is the source of truth) and appends to settlements_live.csv.
Run daily via cron. Posts a Discord summary when anything settles.
"""
from __future__ import annotations

import csv
import json
import os
import time
from datetime import datetime, timezone
from pathlib import Path

import requests

ROOT = Path(__file__).resolve().parent.parent
LIVE_CSV = ROOT / "data" / "model_assisted_live_orders.csv"
SETTLE_CSV = ROOT / "data" / "settlements_live.csv"
WEBHOOK = os.environ.get("CS2_DISCORD_WEBHOOK", "")

FIELDS = ["settled_at_utc", "decision_at_utc", "event_slug", "title",
          "outcome_favorite", "token_favorite", "favorite_ask",
          "filled_shares", "paid", "won", "pnl_usd"]


def discord(msg: str) -> None:
    if not WEBHOOK:
        return
    try:
        requests.post(WEBHOOK, json={"content": f"[cs2-settle] {msg}"[:2000]}, timeout=10)
    except Exception:
        pass


def main() -> int:
    if not LIVE_CSV.exists():
        print("no live orders file")
        return 0
    rows = list(csv.DictReader(open(LIVE_CSV)))
    fills = [r for r in rows if str(r.get("matched", "")).lower() in ("true", "1")]
    done = set()
    if SETTLE_CSV.exists():
        done = {(r["decision_at_utc"], r["token_favorite"])
                for r in csv.DictReader(open(SETTLE_CSV))}
    new = []
    for r in fills:
        key = (r["decision_at_utc"], r["token_favorite"])
        if key in done:
            continue
        tok = (r["token_favorite"] or "").strip()
        try:
            m = requests.get("https://gamma-api.polymarket.com/markets",
                             params={"clob_token_ids": tok, "closed": "true"},
                             timeout=15).json()
        except Exception as exc:
            print(f"  fetch fail {r['title'][:40]}: {exc}")
            continue
        if not m:
            continue  # not closed yet
        mk = m[0]
        try:
            toks = json.loads(mk["clobTokenIds"])
            prices = [float(x) for x in json.loads(mk["outcomePrices"])]
            p = prices[toks.index(tok)]
        except (ValueError, KeyError, json.JSONDecodeError):
            continue
        if p not in (0.0, 1.0):
            continue  # closed but not binary-resolved (voided/etc) — leave pending
        shares = float(r.get("filled_shares") or 0)
        paid = float(r.get("paid") or 0)
        won = p == 1.0
        pnl = (shares - paid) if won else -paid
        new.append({
            "settled_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "decision_at_utc": r["decision_at_utc"], "event_slug": r["event_slug"],
            "title": r["title"], "outcome_favorite": r["outcome_favorite"],
            "token_favorite": tok, "favorite_ask": r["favorite_ask"],
            "filled_shares": shares, "paid": paid,
            "won": won, "pnl_usd": round(pnl, 4),
        })
        print(f"  settled {'W' if won else 'L'} {r['title'][:50]} pnl ${pnl:+.2f}")
        time.sleep(0.2)

    if new:
        write_header = not SETTLE_CSV.exists()
        with SETTLE_CSV.open("a", newline="") as f:
            w = csv.DictWriter(f, fieldnames=FIELDS)
            if write_header:
                w.writeheader()
            for row in new:
                w.writerow(row)
    # cumulative summary
    allrows = list(csv.DictReader(open(SETTLE_CSV))) if SETTLE_CSV.exists() else []
    wn = sum(r["won"] == "True" for r in allrows)
    pnl = sum(float(r["pnl_usd"]) for r in allrows)
    paid = sum(float(r["paid"]) for r in allrows)
    msg = (f"{len(new)} new settles. Cumulative: {wn}W-{len(allrows)-wn}L, "
           f"PnL ${pnl:+.2f} on ${paid:.2f} ({(pnl/paid if paid else 0):+.1%})")
    print(msg)
    if new:
        discord(msg)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
