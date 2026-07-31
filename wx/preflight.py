#!/usr/bin/env python3
"""Pre-flight check for the W1 weather micro live setup."""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from wx_live_trade import ENV_FILE, CHAIN_ID, SIGNATURE_TYPE, load_env
from wx_w1_live_trade import (
    MAX_NOTIONAL_USD,
    MAX_SIGNAL_AGE_HOURS,
    MIN_PUSD_RESERVE,
    STRATEGY_NAME,
    TRADE_NOTIONAL_USD,
)

MIN_PUSD_BALANCE_REQUIRED = MAX_NOTIONAL_USD + MIN_PUSD_RESERVE


def fmt_usd(value: float) -> str:
    return f"${value:>10.4f}"


def main() -> int:
    blockers: list[str] = []
    ok: list[str] = []

    print(f"=== W1 Weather Micro Pre-flight — {ROOT} ===\n")
    print(f"  strategy:                         {STRATEGY_NAME}")
    print(f"  target trade notional:            {fmt_usd(TRADE_NOTIONAL_USD)}")
    print(f"  per-trade max incl. rounding:     {fmt_usd(MAX_NOTIONAL_USD)}")
    print("  per-run max:                      none; all qualifying cities")
    print(f"  reserve:                          {fmt_usd(MIN_PUSD_RESERVE)}")
    print(f"  max signal age:                   {MAX_SIGNAL_AGE_HOURS * 60:.1f} minutes")
    print(f"  minimum balance for one max trade:{fmt_usd(MIN_PUSD_BALANCE_REQUIRED)}")
    print()

    try:
        env = load_env()
        funder = env["POLYMARKET_FUNDER"]
        ok.append(f"env loaded from {ENV_FILE}; funder={funder}")
    except Exception as exc:
        blockers.append(f"env load failed: {exc}")
        print("\n".join(blockers))
        return 1

    try:
        from py_clob_client_v2.client import ClobClient
        from py_clob_client_v2.clob_types import ApiCreds, AssetType, BalanceAllowanceParams

        creds = ApiCreds(
            api_key=env["POLYMARKET_API_KEY"],
            api_secret=env["POLYMARKET_API_SECRET"],
            api_passphrase=env["POLYMARKET_PASSPHRASE"],
        )
        client = ClobClient(
            host="https://clob.polymarket.com",
            chain_id=CHAIN_ID,
            key=env["POLYMARKET_PRIVATE_KEY"],
            funder=funder,
            creds=creds,
            signature_type=SIGNATURE_TYPE,
        )
        ok.append("py-clob-client-v2 imports + initializes")
    except Exception as exc:
        blockers.append(f"v2 SDK init failed: {exc}")
        client = None

    if client is not None:
        try:
            bal = client.get_balance_allowance(BalanceAllowanceParams(asset_type=AssetType.COLLATERAL))
            pusd = int(bal["balance"]) / 1e6
            allowances = bal.get("allowances", {})
            print(f"  pUSD balance:                    {fmt_usd(pusd)}")
            if pusd >= MIN_PUSD_BALANCE_REQUIRED:
                ok.append(f"pUSD balance ${pusd:.4f} >= ${MIN_PUSD_BALANCE_REQUIRED:.2f}")
            else:
                blockers.append(f"pUSD balance ${pusd:.4f} < ${MIN_PUSD_BALANCE_REQUIRED:.2f}")

            print("\n  Exchange-contract allowances:")
            for addr, amount in allowances.items():
                amount_usd = int(amount) / 1e6 if amount else 0.0
                label = (
                    "CTF Exchange V2"
                    if addr.lower().startswith("0xe1111")
                    else "Neg Risk CTF Exchange V2"
                    if addr.lower().startswith("0xe2222")
                    else addr[:10]
                )
                status = "OK" if amount_usd >= MAX_NOTIONAL_USD else "ZERO/LOW"
                print(f"    {addr}  {label:<26}  {fmt_usd(amount_usd)}  {status}")
                if amount_usd < MAX_NOTIONAL_USD and addr.lower().startswith(("0xe1111", "0xe2222")):
                    blockers.append(f"{label} allowance ${amount_usd:.4f} < ${MAX_NOTIONAL_USD:.2f}")
            print()
        except Exception as exc:
            blockers.append(f"balance/allowance check failed: {exc}")

    try:
        cron = subprocess.check_output(["crontab", "-l"], text=True, stderr=subprocess.DEVNULL)
        auto_lines = [
            line for line in cron.splitlines()
            if "/opt/wx-paper-trade/auto.sh --auto" in line
        ]
        if not auto_lines:
            blockers.append("no active /opt/wx-paper-trade/auto.sh --auto cron entry found")
        else:
            line = auto_lines[0]
            if line.lstrip().startswith("#"):
                blockers.append("W1 auto cron entry is present but commented out")
            else:
                ok.append("W1 auto cron entry is active")
                print(f"  cron entry:\n    {line}")

        auto_sh = ROOT / "auto.sh"
        if not auto_sh.exists():
            blockers.append("auto.sh missing")
        else:
            body = auto_sh.read_text()
            if "wx_w1_live_trade.py" in body and "wx_live_trade.py" in body:
                ok.append("auto.sh routes live modes to W1 and --settle to old settler")
            else:
                blockers.append("auto.sh does not route to wx_w1_live_trade.py as expected")
    except Exception as exc:
        blockers.append(f"cron/wrapper check failed: {exc}")

    print("\n=== OK ===")
    for item in ok:
        print(f"  OK {item}")
    if blockers:
        print("\n=== BLOCKERS ===")
        for item in blockers:
            print(f"  BLOCKED {item}")
        print("\nFIX:")
        print(f"  Deposit enough pUSD for at least ${MIN_PUSD_BALANCE_REQUIRED:.2f},")
        print("  keep /opt/wx-paper-trade/auto.sh --auto enabled in cron,")
        print("  and rerun this script.")
        return 1

    print("\nALL CHECKS GREEN for W1 weather micro live.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
