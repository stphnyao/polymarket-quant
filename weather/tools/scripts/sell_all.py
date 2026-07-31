"""
One-time script: sell all open positions at market bid.
"""
import json
from py_clob_client.client import ClobClient
from py_clob_client.clob_types import OrderArgs, OrderType

import os


def _require_env(name: str) -> str:
    """Read a required secret from the environment. See .env.example."""
    value = os.environ.get(name)
    if not value:
        raise SystemExit(
            f"{name} is not set. Export it before running this script "
            "(see .env.example) — credentials are never committed."
        )
    return value


KEY = _require_env("POLYMARKET_PRIVATE_KEY")
FUNDER = _require_env("POLYMARKET_FUNDER_ADDRESS")
client = ClobClient(
    "https://clob.polymarket.com",
    key=KEY,
    chain_id=137,
)
creds = client.derive_api_key()
client = ClobClient(
    "https://clob.polymarket.com",
    key=KEY,
    chain_id=137,
    creds=creds,
    signature_type=1,
    funder=FUNDER,
)

with open("/opt/polymarket-weather/positions.json") as f:
    positions = json.load(f)

print(f"Found {len(positions)} positions to sell\n")

for pos in positions:
    token_id = pos["token_id"]
    shares = pos["shares"]
    city = pos["city"]
    side = pos["side"]
    temp_range = pos["temp_range"]
    cost = pos["cost_usd"]

    print(f"{city} {side} {temp_range} — {shares} shares (cost ${cost:.2f})")

    try:
        book = client.get_order_book(token_id)
        bids = book.bids if book.bids else []

        if not bids:
            print(f"  NO BIDS — skipping\n")
            continue

        best_bid = float(bids[0].price)
        sell_value = shares * best_bid
        pnl = sell_value - cost

        # Skip if bid is basically zero
        if best_bid < 0.01:
            print(f"  Bid too low (${best_bid:.3f}) — skipping\n")
            continue

        print(f"  Best bid: ${best_bid:.3f} → sell value ${sell_value:.2f} (pnl ${pnl:+.2f})")

        order_args = OrderArgs(
            price=best_bid,
            size=shares,
            side="SELL",
            token_id=token_id,
        )

        result = client.create_and_post_order(order_args)
        print(f"  RESULT: {result}")
        print()

    except Exception as e:
        print(f"  ERROR: {e}\n")

print("Done.")
