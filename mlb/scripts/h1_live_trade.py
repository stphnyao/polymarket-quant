#!/usr/bin/env python3
"""H1 live trader: minimum-size BUY orders for the tight home-fav fade slice.

This is intentionally narrower than the paper H1 rule. Live execution only
uses the stronger forward slice:

    0.55 <= current home token midpoint < 0.60, buy the away token.

It reads already-logged H1 paper rows, refetches current Polymarket prices,
and places FAK limit BUYs at best ask + 1c. Defaults:
max $2/position, no per-run spend cap, and a $2 wallet reserve.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import os
import sys
import time
from datetime import date, datetime, timezone
from pathlib import Path

import pandas as pd
import requests

ROOT = Path(__file__).resolve().parent.parent
PAPER_CSV = ROOT / "data" / "paper_trades.csv"
LIVE_CSV = ROOT / "data" / "h1_live_trades.csv"

VARIANT = "H1"
DEFAULT_HOME_LO = 0.55
DEFAULT_HOME_HI = 0.60
ASK_BUFFER = 0.01
MIN_EXEC_PRICE = 0.05
MAX_EXEC_PRICE = 0.95
MAX_NOTIONAL_PER_POS = 2.00
MAX_RUN_SPEND = float("inf")  # uncapped 2026-06-09; wallet reserve still applies
MIN_WALLET_RESERVE = 2.00
PAUSE_SECONDS = 0.5


def _load_env_file(
    path: Path,
    *,
    override: bool = False,
    allowed_prefixes: tuple[str, ...] | None = None,
) -> None:
    if not path.exists():
        return
    for line in path.read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("export "):
            line = line[len("export "):].strip()
        if "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip().strip("\"'")
        if allowed_prefixes and not key.startswith(allowed_prefixes):
            continue
        if key:
            if override:
                os.environ[key] = value
            else:
                os.environ.setdefault(key, value)


_load_env_file(ROOT / ".env")
_load_env_file(Path("/opt/polymarket-weather/btc5m.env"))

# Wallet override: point H1 at a dedicated wallet env (mirrors MLB_D2_POLYMARKET_ENV).
if os.environ.get("MLB_H1_POLYMARKET_ENV"):
    _load_env_file(
        Path(os.environ["MLB_H1_POLYMARKET_ENV"]),
        override=True,
        allowed_prefixes=("POLYMARKET_",),
    )

sys.path.insert(0, str(ROOT / "scripts"))
import predict_today as pt  # noqa: E402

sys.path.insert(0, "/opt/wx-paper-trade")
from py_clob_client_v2.client import ClobClient  # noqa: E402
from py_clob_client_v2.clob_types import (  # noqa: E402
    ApiCreds,
    AssetType,
    BalanceAllowanceParams,
    OrderArgs,
    OrderType,
    PartialCreateOrderOptions,
)
from py_clob_client_v2 import Side  # noqa: E402


LIVE_DISCORD_WEBHOOK = os.environ.get("MLB_LIVE_DISCORD_WEBHOOK", "")


def _require_env(name: str) -> str:
    v = os.environ.get(name, "").strip()
    if not v:
        print(f"FATAL: missing required env {name}", file=sys.stderr)
        sys.exit(2)
    return v


def make_client():
    creds = ApiCreds(
        api_key=_require_env("POLYMARKET_API_KEY"),
        api_secret=_require_env("POLYMARKET_API_SECRET"),
        api_passphrase=_require_env("POLYMARKET_PASSPHRASE"),
    )
    return ClobClient(
        host="https://clob.polymarket.com",
        chain_id=137,
        key=_require_env("POLYMARKET_PRIVATE_KEY"),
        funder=_require_env("POLYMARKET_FUNDER"),
        creds=creds,
        signature_type=1,
    )


def discord_post(title: str, description: str, color: int,
                 url: str | None = None) -> None:
    if not LIVE_DISCORD_WEBHOOK:
        return
    embed = {
        "title": title[:256],
        "description": description[:4000],
        "color": color,
    }
    if url:
        embed["url"] = url
    try:
        r = requests.post(
            LIVE_DISCORD_WEBHOOK,
            json={"embeds": [embed]},
            timeout=10,
        )
        if not r.ok:
            print(f"[h1_live] discord {r.status_code}: {r.text[:200]}",
                  file=sys.stderr)
        else:
            print(f"[h1_live] discord posted {r.status_code}",
                  file=sys.stderr)
    except Exception as exc:
        print(f"[h1_live] discord failed: {exc}", file=sys.stderr)


def get_usdc(client) -> float:
    bal = client.get_balance_allowance(
        BalanceAllowanceParams(asset_type=AssetType.COLLATERAL)
    )
    return int(bal.get("balance", "0")) / 1e6


def get_best_ask(client, token_id: str) -> float | None:
    try:
        book = client.get_order_book(token_id)
        if not isinstance(book, dict):
            return None
        asks = book.get("asks", [])
        prices = [float(a.get("price")) for a in asks if a.get("price")]
        return min(prices) if prices else None
    except Exception as exc:
        print(f"  orderbook fetch failed: {exc}", file=sys.stderr)
        return None


def quantize_order(ask: float) -> tuple[float, int, float]:
    price = round(ask + ASK_BUFFER, 2)
    size = max(1, math.ceil(1.00 / price))
    notional = round(price * size, 2)
    return price, size, notional


def _response_payload(result: dict) -> dict:
    resp = result.get("resp", result)
    return resp if isinstance(resp, dict) else {}


def _matched_fill(resp: dict) -> tuple[float, float] | None:
    if resp.get("success") is False or resp.get("errorMsg"):
        return None
    if str(resp.get("status", "")).lower() != "matched":
        return None
    try:
        shares = float(resp.get("takingAmount"))
        paid = float(resp.get("makingAmount"))
    except Exception:
        return None
    if shares <= 0 or paid <= 0:
        return None
    return shares, paid


def _live_row_has_matched_fill(row) -> bool:
    err_val = row.get("error")
    err_str = "" if pd.isna(err_val) else str(err_val).strip()
    if err_str:
        return False
    try:
        result = json.loads(str(row.get("result") or "{}"))
    except Exception:
        return False
    return _matched_fill(_response_payload(result)) is not None


def _pm_url(pm: dict | None) -> str | None:
    slug = str((pm or {}).get("slug") or "").strip()
    return f"https://polymarket.com/event/{slug}" if slug else None


def _candidate_rows(args) -> pd.DataFrame:
    df = pd.read_csv(PAPER_CSV)
    df["game_date"] = df["game_date"].astype(str)
    rows = df[
        (df["variant"].astype(str) == VARIANT)
        & (df["game_date"] == args.date)
        & (df["snapshot"].astype(str) == args.snapshot)
        & (df["decision"].astype(str) == "BET")
        & (df["side"].astype(str) == "away")
    ].copy()
    if args.game_id:
        rows = rows[
            pd.to_numeric(rows["gamePk"], errors="coerce")
            == int(args.game_id)
        ].copy()
    rows["p_pm_home_num"] = pd.to_numeric(rows["p_pm_home"], errors="coerce")
    rows = rows[
        (rows["p_pm_home_num"] >= args.home_lo)
        & (rows["p_pm_home_num"] < args.home_hi)
    ].copy()
    return rows.sort_values("logged_at").drop_duplicates(
        subset=["gamePk"], keep="last")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--date", default=date.today().isoformat())
    ap.add_argument("--snapshot", required=True)
    ap.add_argument("--game-id", type=int,
                    help="Only execute the H1 row for this gamePk.")
    ap.add_argument("--home-lo", type=float, default=DEFAULT_HOME_LO)
    ap.add_argument("--home-hi", type=float, default=DEFAULT_HOME_HI)
    ap.add_argument("--max-run-spend", type=float, default=MAX_RUN_SPEND)
    ap.add_argument("--max-notional-per-pos", type=float,
                    default=MAX_NOTIONAL_PER_POS)
    ap.add_argument("--min-wallet-reserve", type=float,
                    default=MIN_WALLET_RESERVE)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--execute", action="store_true",
                    help="required to place live orders")
    args = ap.parse_args()

    if not args.dry_run and not args.execute:
        print("FATAL: pass --execute to place live H1 orders "
              "or --dry-run to inspect candidates", file=sys.stderr)
        return 2

    pt.load_env()
    rows = _candidate_rows(args)
    print(f"[h1_live] {args.date} snapshot={args.snapshot} "
          f"tight-slice rows={len(rows)} "
          f"home_mid=[{args.home_lo:.2f},{args.home_hi:.2f})",
          file=sys.stderr)
    if rows.empty:
        return 0

    already_done_tokens: set[str] = set()
    if LIVE_CSV.exists() and LIVE_CSV.stat().st_size > 0:
        try:
            prev = pd.read_csv(LIVE_CSV)
            prev = prev[prev["game_date"].astype(str) == args.date]
            if not prev.empty and "token_id" in prev.columns:
                prev = prev[prev.apply(_live_row_has_matched_fill, axis=1)]
                already_done_tokens = set(
                    prev["token_id"].astype(str).str.split(".").str[0].tolist())
        except Exception as exc:
            print(f"  WARN: idempotency check failed: {exc}",
                  file=sys.stderr)

    client = make_client()
    bal_start = get_usdc(client)
    print(f"  USDC at start: ${bal_start:.4f} "
          f"caps: ${args.max_notional_per_pos:.2f}/pos, "
          f"${args.max_run_spend:.2f}/run, "
          f"${args.min_wallet_reserve:.2f} reserve",
          file=sys.stderr)

    spent_so_far = 0.0
    results: list[dict] = []
    skipped: list[str] = []

    for _, row in rows.iterrows():
        matchup = f"{row['away_abbr']}@{row['home_abbr']}"
        pm = pt.fetch_pm_price(str(row["home_abbr"]), str(row["away_abbr"]),
                               str(row["game_date"]))
        if not pm:
            msg = f"{matchup} no current PM market"
            print(f"  SKIP {msg}", file=sys.stderr)
            skipped.append(msg)
            continue
        current_home = float(pm["p_home"])
        current_away = float(pm["p_away"])
        token_id = str(pm.get("token_away") or row.get("token_id") or "")
        token_id = token_id.split(".")[0]
        pm_url = _pm_url(pm)
        if token_id in already_done_tokens:
            msg = f"{matchup} already filled token ...{token_id[-12:]}"
            print(f"  SKIP {msg}", file=sys.stderr)
            skipped.append(msg)
            continue
        if not (args.home_lo <= current_home < args.home_hi):
            msg = (f"{matchup} current home_mid {current_home:.3f} outside "
                   f"[{args.home_lo:.2f},{args.home_hi:.2f})")
            print(f"  SKIP {msg}", file=sys.stderr)
            skipped.append(msg)
            continue
        ask = get_best_ask(client, token_id)
        if ask is None:
            msg = f"{matchup} no away asks"
            print(f"  SKIP {msg}", file=sys.stderr)
            skipped.append(msg)
            continue
        if not (MIN_EXEC_PRICE <= ask <= MAX_EXEC_PRICE):
            msg = f"{matchup} ask {ask:.3f} outside exec band"
            print(f"  SKIP {msg}", file=sys.stderr)
            skipped.append(msg)
            continue
        price, size, notional = quantize_order(ask)
        if notional > args.max_notional_per_pos:
            msg = (f"{matchup} notional ${notional:.2f} > "
                   f"${args.max_notional_per_pos:.2f}/pos cap")
            print(f"  SKIP {msg}", file=sys.stderr)
            skipped.append(msg)
            continue
        if spent_so_far + notional > args.max_run_spend:
            msg = f"{matchup} would exceed run cap ${args.max_run_spend:.2f}"
            print(f"  SKIP {msg}", file=sys.stderr)
            skipped.append(msg)
            continue
        bal_now = get_usdc(client)
        effective_bal_now = min(bal_now, bal_start - spent_so_far)
        if effective_bal_now - notional < args.min_wallet_reserve:
            msg = (f"{matchup} reserve block: bal ${bal_now:.2f} "
                   f"(effective ${effective_bal_now:.2f}) - "
                   f"${notional:.2f} < ${args.min_wallet_reserve:.2f}")
            print(f"  SKIP {msg}", file=sys.stderr)
            skipped.append(msg)
            continue

        print(f"  [{matchup}] BUY {row['away_abbr']} ask={ask:.3f} "
              f"limit={price:.2f} size={size} notional=${notional:.2f} "
              f"home_mid={current_home:.3f} token=...{token_id[-12:]}",
              file=sys.stderr, flush=True)
        if args.dry_run:
            continue

        err = None
        result: dict = {}
        try:
            t0 = time.time()
            resp = client.create_and_post_order(
                order_args=OrderArgs(
                    token_id=str(token_id),
                    price=float(price),
                    side=Side.BUY,
                    size=float(size),
                ),
                options=PartialCreateOrderOptions(tick_size="0.01"),
                order_type=OrderType.FAK,
            )
            elapsed = time.time() - t0
            result = {"resp": resp}
            fill = _matched_fill(resp)
            if fill is None:
                err = f"unfilled status={resp.get('status', 'missing')}"
                print(f"    -> UNFILLED ({elapsed:.1f}s) "
                      f"{json.dumps(resp, default=str)[:160]}",
                      file=sys.stderr)
                discord_post(
                    title=f"⚠ MLB-H1 LIVE · {matchup} AWAY unfilled",
                    description=(
                        f"BUY `{row['away_abbr']}` · limit `${price:.2f}` · "
                        f"size `{size}` · target `${notional:.2f}`\n"
                        f"home_mid `{current_home:.3f}` · away_mid "
                        f"`{current_away:.3f}`"
                    ),
                    color=0xf1c40f,
                    url=pm_url,
                )
            else:
                paid = fill[1]
                shares = fill[0]
                spent_so_far += paid
                print(f"    -> FILLED ({elapsed:.1f}s) "
                      f"paid=${paid:.4f} shares={shares:.4f}",
                      file=sys.stderr)
                discord_post(
                    title=f"✅ MLB-H1 LIVE · BUY {row['away_abbr']} ({matchup})",
                    description=(
                        f"Filled `${paid:.2f}` = `{shares:.4f}` shares "
                        f"at limit `${price:.2f}`\n"
                        f"home_mid `{current_home:.3f}` · away_mid "
                        f"`{current_away:.3f}` · ask `{ask:.3f}`\n"
                        f"wallet `${effective_bal_now:.2f}` → "
                        f"`${effective_bal_now-paid:.2f}`"
                    ),
                    color=0x2ecc71,
                    url=pm_url,
                )
        except Exception as exc:
            err = f"{type(exc).__name__}: {exc}"
            result = {"error": err}
            print(f"    -> ERROR {err}", file=sys.stderr)
            discord_post(
                title=f"❌ MLB-H1 LIVE · {matchup} AWAY failed",
                description=f"BUY `{row['away_abbr']}`\n```{err[:500]}```",
                color=0xe74c3c,
                url=pm_url,
            )

        ts = datetime.now(timezone.utc).isoformat(timespec="seconds")
        results.append({
            "ts_utc": ts,
            "game_date": args.date,
            "gamePk": int(row["gamePk"]),
            "matchup": matchup,
            "strategy": VARIANT,
            "snapshot": args.snapshot,
            "side": "away",
            "token_id": token_id,
            "price": price,
            "size": size,
            "notional_usd": notional,
            "home_mid_logged": row.get("p_pm_home", ""),
            "current_home_mid": current_home,
            "current_away_mid": current_away,
            "ask": ask,
            "pm_url": pm_url or "",
            "result": json.dumps(result, default=str)[:1500],
            "error": err or "",
        })
        time.sleep(PAUSE_SECONDS)

    if results:
        write_header = (not LIVE_CSV.exists()
                        or LIVE_CSV.stat().st_size == 0)
        with LIVE_CSV.open("a", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(results[0].keys()))
            if write_header:
                writer.writeheader()
            writer.writerows(results)

    bal_end = get_usdc(client)
    n_ok = sum(1 for r in results if not r["error"])
    n_err = sum(1 for r in results if r["error"])
    print(f"  done: {n_ok} filled/logged OK · {n_err} failed/unfilled · "
          f"{len(skipped)} skipped · USDC ${bal_start:.4f} -> ${bal_end:.4f}",
          file=sys.stderr)

    if not args.dry_run and (results or skipped):
        ok_lines = [
            f"• {r['matchup']} BUY away: ${r['notional_usd']:.2f}"
            for r in results if not r["error"]
        ]
        err_lines = [
            f"• {r['matchup']}: {r['error'][:100]}"
            for r in results if r["error"]
        ]
        desc = (
            f"`{n_ok}` filled/logged OK · `{n_err}` failed/unfilled · "
            f"`{len(skipped)}` skipped\n"
            f"`wallet ${bal_start:.2f} → ${bal_end:.2f}`\n"
        )
        if ok_lines:
            desc += "\n**Filled/logged:**\n" + "\n".join(ok_lines[:12])
        if skipped:
            desc += "\n\n**Skipped:**\n" + "\n".join(
                f"• {s}" for s in skipped[:12])
        if err_lines:
            desc += "\n\n**Errors:**\n" + "\n".join(err_lines[:12])
        discord_post(
            title=f"📊 MLB-H1 LIVE · run summary ({args.date})",
            description=desc,
            color=0x2ecc71 if n_ok and not n_err else 0xf1c40f,
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
