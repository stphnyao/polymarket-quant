from py_clob_client.client import ClobClient
from py_clob_client.clob_types import BalanceAllowanceParams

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

trades = client.get_trades()
recent_buys = [t for t in trades[:10] if t.get("fee_rate_bps") == "0" and t.get("side") == "BUY"]

print("Recent weather buys:")
for t in recent_buys:
    aid = t.get("asset_id", "")
    params = BalanceAllowanceParams(asset_type="CONDITIONAL", token_id=aid, signature_type=1)
    bal = client.get_balance_allowance(params)
    raw = int(bal.get("balance", "0"))
    shares = raw / 1e6
    sz = t.get("size", "?")
    pr = t.get("price", "?")
    st = t.get("status", "?")
    print("  ...{}: bought={} @{} status={} balance={:.1f}".format(aid[-15:], sz, pr, st, shares))

params2 = BalanceAllowanceParams(asset_type="COLLATERAL", signature_type=1)
b2 = client.get_balance_allowance(params2)
usdc = int(b2.get("balance", "0")) / 1e6
print("\nUSDC: ${:.2f}".format(usdc))
