#!/usr/bin/env python3
"""
Minimal Polymarket CLOB order placement via py-clob-client.
Used by copy_bot.py for live order execution.
"""
import argparse
import os
import sys

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--token", required=True)
    parser.add_argument("--side", required=True, choices=["BUY", "SELL"])
    parser.add_argument("--price", required=True, type=float)
    parser.add_argument("--size", required=True, type=float)
    parser.add_argument("--type", default="GTC", choices=["GTC", "FOK", "GTD"])
    parser.add_argument("--env", default="/opt/polymarket-weather/btc5m.env")
    args = parser.parse_args()

    # Load credentials from adaptive.env
    env = {}
    env_file = args.env
    if os.path.exists(env_file):
        with open(env_file) as f:
            for line in f:
                line = line.strip()
                if "=" in line and not line.startswith("#"):
                    k, v = line.split("=", 1)
                    env[k.strip()] = v.strip()

    private_key = env.get("POLYMARKET_PRIVATE_KEY", "")
    api_key = env.get("POLYMARKET_API_KEY", "")
    api_secret = env.get("POLYMARKET_API_SECRET", "")
    passphrase = env.get("POLYMARKET_PASSPHRASE", "")
    funder = env.get("POLYMARKET_FUNDER", "")

    if not all([private_key, api_key, api_secret, passphrase]):
        print("ERROR: Missing credentials in adaptive.env")
        sys.exit(1)

    try:
        from py_clob_client.client import ClobClient
        from py_clob_client.clob_types import OrderArgs, OrderType
        from py_clob_client.order_builder.constants import BUY, SELL
    except ImportError:
        print("ERROR: py-clob-client not installed. Run: pip install py-clob-client")
        sys.exit(1)

    # Initialize client
    host = "https://clob.polymarket.com"
    chain_id = 137  # Polygon

    from py_clob_client.clob_types import ApiCreds
    creds = ApiCreds(
        api_key=api_key,
        api_secret=api_secret,
        api_passphrase=passphrase,
    )

    # Use signature_type=1 for proxy wallets (POLY_PROXY)
    client = ClobClient(
        host,
        key=private_key,
        chain_id=chain_id,
        funder=funder,
        creds=creds,
        signature_type=1,  # proxy wallet
    )

    side = BUY if args.side == "BUY" else SELL

    # Round price to 2 decimals, size to 2 decimals
    price = round(args.price, 2)
    size = round(args.size, 2)

    order_args = OrderArgs(
        price=price,
        size=size,
        side=side,
        token_id=args.token,
    )

    if args.type == "GTC":
        signed_order = client.create_order(order_args)
        resp = client.post_order(signed_order, OrderType.GTC)
    elif args.type == "FOK":
        signed_order = client.create_order(order_args)
        resp = client.post_order(signed_order, OrderType.FOK)
    else:
        signed_order = client.create_order(order_args)
        resp = client.post_order(signed_order, OrderType.GTC)

    print(f"OK: {resp}")


if __name__ == "__main__":
    main()
