"""Sell all positions found in the wallet, not just those in positions.json."""
import requests, json
from py_clob_client.client import ClobClient
from py_clob_client.clob_types import OrderArgs, BalanceAllowanceParams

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
client = ClobClient("https://clob.polymarket.com", key=KEY, chain_id=137)
creds = client.derive_api_key()
client = ClobClient("https://clob.polymarket.com", key=KEY, chain_id=137, creds=creds, signature_type=1, funder=FUNDER)

# Cancel all open orders
try:
    client.cancel_all()
    print("Cancelled all open orders")
except:
    pass

# Find all tokens we hold from trade history
trades = client.get_trades()
buy_tokens = set()
for t in trades:
    if t.get("fee_rate_bps") == "0" and t.get("side") == "BUY":
        buy_tokens.add(t.get("asset_id"))

print(f"\nChecking {len(buy_tokens)} tokens from trade history...\n")

total_received = 0
for token_id in sorted(buy_tokens):
    try:
        params = BalanceAllowanceParams(asset_type="CONDITIONAL", token_id=token_id, signature_type=1)
        bal = client.get_balance_allowance(params)
        raw = int(bal.get("balance", "0"))
        shares = raw / 1_000_000
        if shares < 0.5:
            continue

        resp = requests.get("https://clob.polymarket.com/book", params={"token_id": token_id}, timeout=5)
        book = resp.json()
        bids = book.get("bids", [])
        best_bid = float(bids[0]["price"]) if bids else 0

        short = token_id[-12:]
        if best_bid < 0.005:
            print(f"  ...{short}: {shares:.1f} shares — no bids (hold to resolution)")
            continue

        print(f"  ...{short}: {shares:.1f} shares @ ${best_bid:.3f} = ${shares*best_bid:.2f}")

        result = client.create_and_post_order(OrderArgs(
            price=best_bid, size=shares, side="SELL", token_id=token_id,
        ))
        received = result.get("takingAmount", "0")
        # Convert from micro-units if needed
        recv_f = float(received)
        if recv_f > 1000:
            recv_f = recv_f / 1e6
        total_received += recv_f
        print(f"    SOLD: ${recv_f:.2f}")

    except Exception as e:
        print(f"  ...{token_id[-12:]}: error: {e}")

# Clear positions file
with open("/opt/polymarket-weather/positions.json", "w") as f:
    json.dump([], f)

# Check final USDC balance
params = BalanceAllowanceParams(asset_type="COLLATERAL", signature_type=1)
bal = client.get_balance_allowance(params)
usdc = int(bal.get("balance", "0")) / 1e6

print(f"\nTotal received from sells: ${total_received:.2f}")
print(f"USDC balance: ${usdc:.2f}")
print("Positions cleared.")
