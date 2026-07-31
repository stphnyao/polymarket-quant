"""Place the 2 clean retries (TEX@HOU + SD@SEA) using:
- Bug-fixed token mapping via fetch_pm_price (token_home / token_away)
- Current orderbook best ask (not stale pretip fills)
- Integer size meeting $1 min + 2-decimal-maker constraint
"""
import csv, json, math, sys, time
from datetime import datetime, timezone
import pandas as pd

sys.path.insert(0, "/opt/paper-mlb/scripts")
sys.path.insert(0, "/opt/wx-paper-trade")
from predict_today import fetch_pm_price
from py_clob_client_v2.client import ClobClient
from py_clob_client_v2.clob_types import (ApiCreds, OrderArgs, OrderType,
                                                   PartialCreateOrderOptions,
                                                   BalanceAllowanceParams, AssetType)
from py_clob_client_v2 import Side

CFG = json.load(open("/opt/polymarket-bot/config.json"))["polymarket"]
creds = ApiCreds(api_key=CFG["api_key"], api_secret=CFG["api_secret"],
                      api_passphrase=CFG["api_passphrase"])
client = ClobClient(host="https://clob.polymarket.com", chain_id=137,
                          key=CFG["private_key"], funder=CFG["funder_address"],
                          creds=creds, signature_type=1)

LIVE_CSV = "/opt/paper-mlb/data/d1_live_trades.csv"
TODAY = datetime.now(timezone.utc).date().isoformat()

# (home, away, side, model_p_blend_home)
TRADES = [
    ("HOU", "TEX", "home", 0.477),
    ("SEA", "SD",  "away", 0.477),
]


def get_best_ask(token_id: str) -> float | None:
    book = client.get_order_book(token_id)
    if not isinstance(book, dict):
        return None
    asks = book.get("asks", [])
    prices = [float(a.get("price")) for a in asks if a.get("price")]
    return min(prices) if prices else None


def main():
    bal_start = int(client.get_balance_allowance(
        BalanceAllowanceParams(asset_type=AssetType.COLLATERAL)).get("balance", 0)) / 1e6
    print(f"  USDC at start: ${bal_start:.4f}", file=sys.stderr)

    results = []
    for home, away, side, model_p in TRADES:
        matchup = f"{away}@{home}"
        pm = fetch_pm_price(home, away, TODAY)
        if pm is None:
            print(f"  {matchup}: no PM feed — SKIP", file=sys.stderr)
            continue
        if side == "home":
            tid = pm["token_home"]; bet_team = home
        else:
            tid = pm["token_away"]; bet_team = away
        ask = get_best_ask(tid)
        if ask is None:
            print(f"  {matchup}: no asks — SKIP", file=sys.stderr)
            continue
        # Bump price one tick above ask to ensure FAK crosses (tolerate 1¢ slippage)
        price = round(ask + 0.01, 2)
        size = max(1, math.ceil(1.00 / price))
        notional = round(price * size, 2)
        print(f"  {matchup} bet={bet_team} side={side}  ask={ask:.3f} "
                f"-> limit={price:.2f}  size={size}  notional=${notional:.2f}  "
                f"token=...{tid[-12:]}", end="  ", file=sys.stderr, flush=True)
        result = {}
        err = None
        try:
            t0 = time.time()
            resp = client.create_and_post_order(
                order_args=OrderArgs(token_id=str(tid),
                                          price=float(price),
                                          side=Side.BUY, size=float(size)),
                options=PartialCreateOrderOptions(tick_size="0.01"),
                order_type=OrderType.FAK,
            )
            elapsed = time.time() - t0
            result = {"resp": resp}
            print(f"-> OK ({elapsed:.1f}s) "
                    f"resp={json.dumps(resp, default=str)[:130]}", file=sys.stderr)
        except Exception as exc:
            err = f"{type(exc).__name__}: {exc}"
            result = {"error": err}
            print(f"-> ERROR: {err}", file=sys.stderr)
        ts = datetime.now(timezone.utc).isoformat(timespec="seconds")
        results.append({
            "ts_utc": ts, "game_date": TODAY, "gamePk": "",
            "matchup": matchup, "side": side,
            "token_id": tid, "price": price,
            "size": size, "notional_usd": notional,
            "edge_home": "", "p_blend_home": model_p,
            "p_pm_home": pm["p_home"],
            "result": json.dumps(result, default=str)[:1500],
            "error": err or "",
        })
        time.sleep(0.5)

    if results:
        from pathlib import Path
        write_header = not Path(LIVE_CSV).exists() or Path(LIVE_CSV).stat().st_size == 0
        with open(LIVE_CSV, "a", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(results[0].keys()))
            if write_header: w.writeheader()
            for r in results:
                w.writerow(r)

    bal_end = int(client.get_balance_allowance(
        BalanceAllowanceParams(asset_type=AssetType.COLLATERAL)).get("balance", 0)) / 1e6
    print(f"\n  USDC: ${bal_start:.4f} -> ${bal_end:.4f}  "
            f"(spent: -${bal_start - bal_end:.4f})", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
