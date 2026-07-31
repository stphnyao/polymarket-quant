"""
Derive Polymarket CLOB API credentials from a private key.
Uses the CLOB /auth/derive-api-key endpoint with EIP-712 CLOB auth.
"""

import requests
import time
import json
import sys
from eth_account import Account
from eth_account.messages import encode_defunct

CLOB_BASE = "https://clob.polymarket.com"

def derive_api_key(private_key: str):
    account = Account.from_key(private_key)
    address = account.address
    print(f"Address: {address}")

    # Step 1: Get nonce
    nonce_resp = requests.get(
        f"{CLOB_BASE}/auth/nonce",
        timeout=10,
    )
    nonce_resp.raise_for_status()
    nonce = nonce_resp.json().get("nonce") or nonce_resp.text.strip().strip('"')
    print(f"Nonce: {nonce}")

    # Step 2: Sign the nonce with personal_sign
    message = encode_defunct(text=nonce)
    signed = account.sign_message(message)
    signature = signed.signature.hex()
    if not signature.startswith("0x"):
        signature = "0x" + signature
    print(f"Signature: {signature[:20]}...")

    # Step 3: Derive API key
    timestamp = int(time.time())
    payload = {
        "address": address,
        "signature": signature,
        "nonce": nonce,
        "timestamp": timestamp,
    }

    derive_resp = requests.post(
        f"{CLOB_BASE}/auth/derive-api-key",
        json=payload,
        timeout=10,
    )

    if derive_resp.status_code != 200:
        print(f"Error {derive_resp.status_code}: {derive_resp.text}")
        # Try alternative: create API key instead
        print("\nTrying /auth/api-key endpoint...")
        create_resp = requests.post(
            f"{CLOB_BASE}/auth/api-key",
            json=payload,
            timeout=10,
        )
        if create_resp.status_code != 200:
            print(f"Error {create_resp.status_code}: {create_resp.text}")
            sys.exit(1)
        result = create_resp.json()
    else:
        result = derive_resp.json()

    print("\n" + "=" * 50)
    print("POLYMARKET API CREDENTIALS")
    print("=" * 50)

    api_key = result.get("apiKey", result.get("api_key", ""))
    api_secret = result.get("secret", result.get("api_secret", ""))
    passphrase = result.get("passphrase", "")

    print(f"API Key:    {api_key}")
    print(f"API Secret: {api_secret}")
    print(f"Passphrase: {passphrase}")
    print("=" * 50)

    return api_key, api_secret, passphrase


if __name__ == "__main__":
    pk = sys.argv[1] if len(sys.argv) > 1 else input("Private key: ").strip()
    derive_api_key(pk)
