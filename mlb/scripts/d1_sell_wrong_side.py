"""Close out the 3 wrong-side positions opened by today's bugged predict_today.

Strategy: place SELL FAK at the current best bid for each held token.
Recovers ~$1.00-$1.10 per position (slight spread loss).
"""
import csv, json, sys, time
from datetime import datetime, timezone
import requests
import pandas as pd

CFG = json.load(open("/opt/polymarket-bot/config.json"))["polymarket"]
sys.path.insert(0, "/opt/wx-paper-trade")
from py_clob_client_v2.client import ClobClient
from py_clob_client_v2.clob_types import (ApiCreds, OrderArgs, OrderType,
                                                   PartialCreateOrderOptions,
                                                   BalanceAllowanceParams, AssetType)
from py_clob_client_v2 import Side

CLOB = "https://clob.polymarket.com"
LIVE_CSV = "/opt/paper-mlb/data/d1_live_trades.csv"
SELLS_CSV = "/opt/paper-mlb/data/d1_sells.csv"

creds = ApiCreds(api_key=CFG["api_key"], api_secret=CFG["api_secret"],
                      api_passphrase=CFG["api_passphrase"])
client = ClobClient(host=CLOB, chain_id=137, key=CFG["private_key"],
                          funder=CFG["funder_address"], creds=creds, signature_type=1)


def current_bid(token_id: str) -> float | None:
    """Return the best bid price for this token."""
    try:
        book = client.get_order_book(token_id)
        bids = book.get("bids", []) if isinstance(book, dict) else []
        bid_prices = [float(b.get("price")) for b in bids if b.get("price")]
        return max(bid_prices) if bid_prices else None
    except Exception as e:
        print(f"  error fetching bid: {e}", file=sys.stderr)
        return None


def sell_position(token_id: str, size: float, price: float) -> dict:
    """Place a SELL FAK order at the given price + size."""
    args = OrderArgs(
        token_id=str(token_id),
        price=round(float(price), 2),
        side=Side.SELL,
        size=round(float(size), 4),
    )
    opts = PartialCreateOrderOptions(tick_size="0.01")
    return client.create_and_post_order(order_args=args, options=opts,
                                                  order_type=OrderType.FAK)


def main():
    df = pd.read_csv(LIVE_CSV)
    df = df[df["error"].fillna("").astype(str) == ""]
    print(f"=== D1 SELL WRONG-SIDE POSITIONS — {len(df)} positions ===\n",
            file=sys.stderr)
    bal_start = int(client.get_balance_allowance(
        BalanceAllowanceParams(asset_type=AssetType.COLLATERAL)).get("balance", 0)) / 1e6
    print(f"  USDC at start: ${bal_start:.4f}", file=sys.stderr)

    results = []
    for _, row in df.iterrows():
        tid = str(row["token_id"]).split(".")[0]
        size_held = float(row["size"])
        matchup = row["matchup"]
        cost = float(row["notional_usd"])
        bid = current_bid(tid)
        print(f"  {matchup}: holding {size_held} shares of "
                f"...{tid[-12:]}  cost=${cost:.2f}  best_bid={bid}",
                end="  ", file=sys.stderr, flush=True)
        if bid is None:
            print("SKIP (no bid)", file=sys.stderr)
            continue
        # Sell at best bid. For FAK SELL: limit ≤ best bid → crosses.
        sell_price = bid
        err = None
        result = {}
        try:
            t0 = time.time()
            resp = sell_position(tid, size_held, sell_price)
            elapsed = time.time() - t0
            result = {"resp": resp}
            print(f"-> OK ({elapsed:.1f}s) "
                    f"resp={json.dumps(resp, default=str)[:120]}", file=sys.stderr)
        except Exception as exc:
            err = f"{type(exc).__name__}: {exc}"
            result = {"error": err}
            print(f"-> ERROR: {err}", file=sys.stderr)

        ts = datetime.now(timezone.utc).isoformat(timespec="seconds")
        results.append({
            "ts_utc": ts, "matchup": matchup, "token_id": tid,
            "size_sold": size_held, "sell_price": sell_price,
            "expected_recovery": round(size_held * sell_price, 4),
            "original_cost": cost,
            "result": json.dumps(result, default=str)[:1500],
            "error": err or "",
        })
        time.sleep(0.5)

    if not results:
        print("  No positions to sell.", file=sys.stderr)
        return 0
    write_header = True
    import os
    if os.path.exists(SELLS_CSV):
        write_header = os.path.getsize(SELLS_CSV) == 0
    with open(SELLS_CSV, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(results[0].keys()))
        if write_header:
            w.writeheader()
        for r in results:
            w.writerow(r)
    bal_end = int(client.get_balance_allowance(
        BalanceAllowanceParams(asset_type=AssetType.COLLATERAL)).get("balance", 0)) / 1e6
    print(f"\n  USDC: ${bal_start:.4f} -> ${bal_end:.4f}  "
            f"(recovered: +${bal_end - bal_start:.4f})",
            file=sys.stderr)
    print(f"  logged to {SELLS_CSV}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
