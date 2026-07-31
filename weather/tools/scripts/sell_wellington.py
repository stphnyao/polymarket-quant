import requests, json
from py_clob_client.client import ClobClient
from py_clob_client.clob_types import OrderArgs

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

with open("/opt/polymarket-weather/positions.json") as f:
    positions = json.load(f)

for pos in positions:
    token_id = pos["token_id"]
    shares = pos["shares"]
    city = pos["city"]
    tr = pos["temp_range"]

    resp = requests.get("https://clob.polymarket.com/book", params={"token_id": token_id}, timeout=5)
    book = resp.json()
    bids = book.get("bids", [])
    if not bids:
        print(f"{city} {tr}: no bids")
        continue

    best_bid = float(bids[0]["price"])
    print(f"{city} {tr}: {shares} shares, bid=${best_bid:.3f}")

    if best_bid >= 0.005:
        result = client.create_and_post_order(OrderArgs(
            price=best_bid, size=shares, side="SELL", token_id=token_id,
        ))
        print(f"  SELL: status={result.get('status')} received={result.get('takingAmount')}")

with open("/opt/polymarket-weather/positions.json", "w") as f:
    json.dump([], f)
print("\nPositions cleared.")
