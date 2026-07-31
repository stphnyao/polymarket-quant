"""Execute D1's recommended trades on Polymarket.

For each variant=D1 BET row from today's paper_trades.csv, submit a $1
BUY order (FAK = Fill-And-Kill, no resting). Idempotent via real_trades.csv
keyed by (game_date, gamePk).

Wallet: <FUNDER_ADDRESS> (the countryside-copy
proxy on the trading VPS, signature_type=1).
"""
from __future__ import annotations
import csv
import json
import os
import sys
import time
from datetime import date, datetime, timezone
from pathlib import Path

import pandas as pd

NOTIONAL = 1.0  # $1 per position per user instruction
TICK_SIZE = "0.01"
CHAIN_ID = 137
SIGNATURE_TYPE = 1
PAPER_CSV = "/opt/paper-mlb/data/paper_trades.csv"
LIVE_CSV = "/opt/paper-mlb/data/d1_live_trades.csv"

CFG = json.load(open("/opt/polymarket-bot/config.json"))["polymarket"]


def make_client():
    from py_clob_client_v2.client import ClobClient
    from py_clob_client_v2.clob_types import ApiCreds
    creds = ApiCreds(api_key=CFG["api_key"], api_secret=CFG["api_secret"],
                          api_passphrase=CFG["api_passphrase"])
    return ClobClient(host="https://clob.polymarket.com", chain_id=CHAIN_ID,
                          key=CFG["private_key"], funder=CFG["funder_address"],
                          creds=creds, signature_type=SIGNATURE_TYPE)


def get_pusd_balance(client):
    from py_clob_client_v2.clob_types import BalanceAllowanceParams, AssetType
    bal = client.get_balance_allowance(
        BalanceAllowanceParams(asset_type=AssetType.COLLATERAL))
    return int(bal.get("balance", "0")) / 1e6


def place_order(client, *, token_id: str, price: float, size: float) -> dict:
    """price MUST be on tick (multiple of 0.01); size MUST be integer (so
    price*size has at most 2 decimals — PM market-BUY constraint)."""
    from py_clob_client_v2 import Side
    from py_clob_client_v2.clob_types import (OrderArgs, OrderType,
                                                       PartialCreateOrderOptions)
    args = OrderArgs(
        token_id=str(token_id),
        price=round(float(price), 2),
        side=Side.BUY,
        size=float(size),
    )
    opts = PartialCreateOrderOptions(tick_size=TICK_SIZE)
    return client.create_and_post_order(order_args=args, options=opts,
                                                  order_type=OrderType.FAK)


def quantize_order(fill_price: float, target_notional: float) -> tuple[float, int, float]:
    """Given the predict_today fill price and a target notional, return
    (price_on_tick, integer_size, actual_notional). Price rounded UP to the
    next 0.01 to ensure crossing. Size = smallest integer such that
    price*size >= $1.00 (PM's min marketable BUY threshold) AND closest
    to target_notional. Integer size guarantees price*size has at most
    2 decimals (PM market-BUY accuracy constraint)."""
    import math
    price_tick = math.ceil(fill_price * 100) / 100
    # Smallest integer giving notional >= $1
    min_size = max(1, math.ceil(1.00 / price_tick))
    # Pick the candidate size in [min_size, min_size+2] closest to target
    candidates = [min_size, min_size + 1, min_size + 2]
    size = min(candidates, key=lambda s: abs(s * price_tick - target_notional))
    notional = round(price_tick * size, 2)
    return price_tick, size, notional


def main():
    df = pd.read_csv(PAPER_CSV)
    df = df[df["variant"] == "D1"].copy()
    df["game_date"] = df["game_date"].astype(str)
    today = date.today().isoformat()
    df = df[df["game_date"] == today]
    df["logged_at"] = pd.to_datetime(df["logged_at"])
    df = df.sort_values("logged_at").drop_duplicates(
        subset=["gamePk"], keep="last")
    bets = df[df["decision"] == "BET"].copy()
    print(f"=== D1 LIVE EXECUTE — {today} — {len(bets)} positions @ ${NOTIONAL:.2f} ===\n",
            file=sys.stderr)

    if not len(bets):
        print("  No BET rows found. Exiting.", file=sys.stderr)
        return 0

    # Idempotency: skip games whose orders SUCCEEDED today (error empty).
    # Failed attempts are retried (they didn't actually place an order).
    already_done: set = set()
    if Path(LIVE_CSV).exists() and Path(LIVE_CSV).stat().st_size > 0:
        prev = pd.read_csv(LIVE_CSV)
        prev = prev[prev["game_date"] == today]
        prev = prev[prev["error"].fillna("").astype(str) == ""]
        already_done = set(prev["gamePk"].astype(int).tolist())
        if already_done:
            print(f"  resuming: {len(already_done)} SUCCESSFUL orders already done today",
                    file=sys.stderr)

    client = make_client()
    start_bal = get_pusd_balance(client)
    print(f"  wallet USDC at start: ${start_bal:.4f}", file=sys.stderr)
    if start_bal < NOTIONAL * (len(bets) - len(already_done)):
        print(f"  WARNING: insufficient balance for {len(bets) - len(already_done)} "
                f"new orders @ ${NOTIONAL} each", file=sys.stderr)

    results = []
    for i, (_, row) in enumerate(bets.iterrows(), 1):
        gpk = int(row["gamePk"])
        matchup = f"{row['away_abbr']}@{row['home_abbr']}"
        if gpk in already_done:
            print(f"  [{i}/{len(bets)}] {matchup}  SKIP (already done)",
                    file=sys.stderr)
            continue
        token_id = str(row["token_id"]).split(".")[0]  # strip decimal
        raw_fill = float(row["fill"])
        price, size, actual_notional = quantize_order(raw_fill, NOTIONAL)
        side = row["side"]
        print(f"  [{i}/{len(bets)}] {matchup} {side:<4} "
                f"fill={raw_fill:.3f}->tick={price:.2f} size={size} "
                f"notional=${actual_notional:.2f} token=...{token_id[-12:]}",
                end="  ", file=sys.stderr, flush=True)
        fill_price = price  # for logging
        result: dict
        error: str | None = None
        try:
            t0 = time.time()
            resp = place_order(client, token_id=token_id, price=price,
                                    size=size)
            elapsed = time.time() - t0
            result = {"resp": resp}
            success = (isinstance(resp, dict) and
                          (resp.get("status") in ("matched", "delayed", "live")
                            or resp.get("success")))
            tag = "OK" if success else "?"
            print(f"-> {tag} ({elapsed:.1f}s)  resp={json.dumps(resp, default=str)[:120]}",
                    file=sys.stderr)
        except Exception as exc:
            error = f"{type(exc).__name__}: {exc}"
            result = {"error": error}
            print(f"-> ERROR: {error}", file=sys.stderr)
        ts = datetime.now(timezone.utc).isoformat(timespec="seconds")
        results.append({
            "ts_utc": ts, "game_date": today, "gamePk": gpk,
            "matchup": matchup, "side": side,
            "token_id": token_id, "price": price,
            "size": size, "notional_usd": actual_notional,
            "edge_home": row.get("edge_home"),
            "p_blend_home": row.get("p_blend_home"),
            "p_pm_home": row.get("p_pm_home"),
            "result": json.dumps(result, default=str)[:1500],
            "error": error or "",
        })
        time.sleep(0.5)  # spacing between orders

    if not results:
        print("\n  No new orders placed.", file=sys.stderr)
        return 0

    # Append to live trades CSV
    Path(LIVE_CSV).parent.mkdir(parents=True, exist_ok=True)
    write_header = not Path(LIVE_CSV).exists()
    with open(LIVE_CSV, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(results[0].keys()))
        if write_header:
            w.writeheader()
        for r in results:
            w.writerow(r)

    end_bal = get_pusd_balance(client)
    n_ok = sum(1 for r in results if not r["error"])
    n_err = sum(1 for r in results if r["error"])
    print(f"\n  done: {n_ok} OK / {n_err} ERR  "
            f"USDC: ${start_bal:.4f} -> ${end_bal:.4f}  "
            f"(diff: -${start_bal - end_bal:.4f})", file=sys.stderr)
    print(f"  logged to {LIVE_CSV}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
