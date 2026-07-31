#!/usr/bin/env python3
"""D1 auto-trader: places real-money $1 BUY orders for tonight's D1 BET picks.

Reads today's variant=D1 BET rows from paper_trades.csv (which uses the
bug-fixed token_home / token_away mapping after 2026-05-16). For each, refetches
the current orderbook and places a FAK BUY at the current best ask + 1¢ buffer,
sized to clear PM's $1 minimum with integer share count.

Safety guards (all hardcoded — bypass requires editing this file):
  - Max $2 notional per position
  - Max $15 spent across all positions in one run
  - Min $2 USDC remaining after all orders (wallet reserve)
  - Skip games where current mid has drifted >10pp from recorded pretip mid
    (model thesis no longer applies once game is well into in-progress prices)
  - Idempotent via d1_live_trades.csv keyed by (game_date, gamePk + success)

Wired into run_pretip.sh after predict_today; failures don't block Discord
posts.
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


_load_env_file(Path(__file__).resolve().parents[1] / ".env")
if os.environ.get("MLB_D1_POLYMARKET_ENV"):
    _load_env_file(
        Path(os.environ["MLB_D1_POLYMARKET_ENV"]),
        override=True,
        allowed_prefixes=("POLYMARKET_",),
    )

# Safety caps
MAX_NOTIONAL_PER_POS = 2.00
MAX_RUN_SPEND = 15.00
MIN_WALLET_RESERVE = 2.00
MAX_DRIFT_FROM_PRETIP = 0.10  # skip if current mid drifted > 10pp from pretip
ASK_BUFFER = 0.01             # 1¢ over best ask to ensure FAK crosses
FRESH_ROW_MAX_AGE_MIN = 60    # only act on D1 BET rows logged in last hour
                                # (prevents auto-trader re-firing on stale logs
                                # from earlier in the day after the predict
                                # ran outside the pretip window)
MIN_EXEC_PRICE = 0.05          # protect against stale penny markets
MAX_EXEC_PRICE = 0.95
MIN_EXEC_EDGE = 0.01           # require p_my - fresh_limit_price still positive

PAPER_CSV = "/opt/paper-mlb/data/paper_trades.csv"
LIVE_CSV = "/opt/paper-mlb/data/d1_live_trades.csv"
LIVE_FIELDS = [
    "ts_utc", "game_date", "gamePk", "matchup", "side", "token_id",
    "price", "size", "notional_usd", "edge_home", "p_blend_home",
    "p_pm_home", "result", "error",
]

SPORT_KILL = os.environ.get("MLB_DISABLE_AUTOTRADE", "0") == "1"
VARIANT_KILL = os.environ.get("MLB_DISABLE_D1_AUTOTRADE", "1") == "1"


def _require_env(name: str) -> str:
    v = os.environ.get(name, "")
    if not v:
        print(f"FATAL: missing required env {name}", file=sys.stderr)
        sys.exit(2)
    return v


LIVE_DISCORD_WEBHOOK = (
    os.environ.get("MLB_D1_LIVE_DISCORD_WEBHOOK")
    or os.environ.get("MLB_LIVE_DISCORD_WEBHOOK", "")
)


def discord_post(title: str, description: str, color: int) -> None:
    if not LIVE_DISCORD_WEBHOOK:
        return
    try:
        sys.path.insert(0, "/opt/shared")
        sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent
                                / "shared"))
        from discord_post import post_embed as _post_embed
        _post_embed(LIVE_DISCORD_WEBHOOK, title=title,
                    description=description, color=color)
    except Exception as exc:
        print(f"[discord] post failed: {exc}", file=sys.stderr)

sys.path.insert(0, "/opt/wx-paper-trade")
from py_clob_client_v2.client import ClobClient
from py_clob_client_v2.clob_types import (ApiCreds, OrderArgs, OrderType,
                                                   PartialCreateOrderOptions,
                                                   BalanceAllowanceParams, AssetType)
from py_clob_client_v2 import Side


def make_client():
    creds = ApiCreds(api_key=_require_env("POLYMARKET_API_KEY"),
                     api_secret=_require_env("POLYMARKET_API_SECRET"),
                     api_passphrase=_require_env("POLYMARKET_PASSPHRASE"))
    return ClobClient(host="https://clob.polymarket.com", chain_id=137,
                      key=_require_env("POLYMARKET_PRIVATE_KEY"),
                      funder=_require_env("POLYMARKET_FUNDER"),
                      creds=creds, signature_type=1)


def get_usdc(client) -> float:
    bal = client.get_balance_allowance(
        BalanceAllowanceParams(asset_type=AssetType.COLLATERAL))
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


def get_mid(client, token_id: str) -> float | None:
    import requests
    try:
        r = requests.get("https://clob.polymarket.com/midpoint",
                          params={"token_id": token_id}, timeout=10)
        return float(r.json().get("mid")) if r.ok else None
    except Exception:
        return None


def quantize_order(ask: float) -> tuple[float, int, float]:
    """Pick limit price (ask + 1¢, on tick) and smallest integer size
    making notional >= $1.00."""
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


def _p_my(row, side: str) -> float | None:
    try:
        p_home = float(row["p_blend_home"])
    except Exception:
        return None
    return p_home if str(side).lower() == "home" else 1.0 - p_home


def parse_args(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--date", default=date.today().isoformat(),
                    help="target game_date to execute, default today")
    ap.add_argument("--dry-run", action="store_true",
                    help="validate candidates without posting orders or CSV rows")
    return ap.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    if SPORT_KILL:
        print("[d1_auto_trade] SKIP — MLB_DISABLE_AUTOTRADE=1",
              file=sys.stderr)
        return 0
    if VARIANT_KILL and not args.dry_run:
        print("[d1_auto_trade] SKIP — MLB_DISABLE_D1_AUTOTRADE=1",
              file=sys.stderr)
        return 0

    today = args.date
    df = pd.read_csv(PAPER_CSV)
    df = df[df["variant"] == "D1"].copy()
    df["game_date"] = df["game_date"].astype(str)
    df = df[df["game_date"] == today]
    df["logged_at"] = pd.to_datetime(df["logged_at"], utc=True)
    # Freshness guard: only act on rows logged within last
    # FRESH_ROW_MAX_AGE_MIN. Prevents accidental re-firing on stale logs.
    now_utc = pd.Timestamp.now("UTC")
    age_cutoff = now_utc - pd.Timedelta(minutes=FRESH_ROW_MAX_AGE_MIN)
    df = df[df["logged_at"] >= age_cutoff]
    df = df.sort_values("logged_at").drop_duplicates(
        subset=["gamePk"], keep="last")
    bets = df[df["decision"] == "BET"].copy()
    print(f"[d1_auto_trade] {today} — {len(bets)} fresh D1 BET picks to consider "
            f"(rows within last {FRESH_ROW_MAX_AGE_MIN}m)",
            file=sys.stderr)
    if not len(bets):
        return 0

    # Idempotency: skip (game_date, token_id) pairs that already SUCCEEDED today.
    # Using token_id (not gamePk) because token_id is always present and
    # unambiguously identifies the position; gamePk can be blank in some
    # ad-hoc retry rows.
    already_done_tokens: set = set()
    if Path(LIVE_CSV).exists() and Path(LIVE_CSV).stat().st_size > 0:
        try:
            prev = pd.read_csv(LIVE_CSV)
            prev = prev[prev["game_date"].astype(str) == today]
            if not prev.empty:
                prev = prev[prev.apply(_live_row_has_matched_fill, axis=1)]
            if not prev.empty and "token_id" in prev.columns:
                already_done_tokens = set(
                    prev["token_id"].astype(str).str.split(".").str[0].tolist())
        except Exception as exc:
            print(f"  WARN: idempotency check failed reading {LIVE_CSV}: {exc}",
                    file=sys.stderr)
            already_done_tokens = set()
        if already_done_tokens:
            print(f"  resuming: {len(already_done_tokens)} tokens already "
                    f"filled today", file=sys.stderr)

    client = make_client()
    bal_start = get_usdc(client)
    print(f"  USDC at start: ${bal_start:.4f}  "
            f"caps: ${MAX_NOTIONAL_PER_POS}/pos, ${MAX_RUN_SPEND}/run, "
            f"${MIN_WALLET_RESERVE} reserve", file=sys.stderr)
    spent_so_far = 0.0
    results = []

    for _, row in bets.iterrows():
        try:
            gpk = int(row["gamePk"])
        except Exception:
            gpk = 0
        matchup = f"{row['away_abbr']}@{row['home_abbr']}"
        token_id = str(row["token_id"]).split(".")[0]
        side = row["side"]
        if not token_id or token_id in ("nan", "None"):
            print(f"  [{matchup}] SKIP (no token_id)", file=sys.stderr)
            continue
        if token_id in already_done_tokens:
            print(f"  [{matchup}] SKIP (token already filled today: "
                    f"...{token_id[-12:]})", file=sys.stderr)
            continue

        # Re-fetch current ask (don't trust stale pretip fill column)
        ask = get_best_ask(client, token_id)
        if ask is None:
            print(f"  [{matchup}] SKIP (no asks)", file=sys.stderr)
            continue
        if not (MIN_EXEC_PRICE <= ask <= MAX_EXEC_PRICE):
            print(f"  [{matchup}] SKIP (ask {ask:.3f} outside "
                  f"[{MIN_EXEC_PRICE:.2f}, {MAX_EXEC_PRICE:.2f}])",
                  file=sys.stderr)
            continue

        # Drift check: compare current mid to recorded pretip fill (minus 0.01
        # taker offset → pretip mid for THAT side).
        cur_mid = get_mid(client, token_id) or ask
        pretip_fill = float(row["fill"]) if row["fill"] not in ("", None) else None
        if pretip_fill is not None:
            pretip_mid_side = pretip_fill - 0.01
            drift = abs(cur_mid - pretip_mid_side)
            if drift > MAX_DRIFT_FROM_PRETIP:
                print(f"  [{matchup}] SKIP (mid drifted {drift:.2f} "
                        f"from pretip {pretip_mid_side:.2f} → {cur_mid:.2f}; "
                        f"game in progress)", file=sys.stderr)
                continue

        price, size, notional = quantize_order(ask)
        p_my = _p_my(row, side)
        if p_my is None:
            print(f"  [{matchup}] SKIP (missing p_blend_home)",
                  file=sys.stderr)
            continue
        fresh_edge = p_my - price
        if fresh_edge < MIN_EXEC_EDGE:
            print(f"  [{matchup}] SKIP (fresh edge {fresh_edge:+.3f} "
                  f"< {MIN_EXEC_EDGE:.3f}; p_my={p_my:.3f}, limit={price:.2f})",
                  file=sys.stderr)
            continue
        if notional > MAX_NOTIONAL_PER_POS:
            print(f"  [{matchup}] SKIP (notional ${notional:.2f} > "
                    f"per-pos cap ${MAX_NOTIONAL_PER_POS})", file=sys.stderr)
            continue
        if spent_so_far + notional > MAX_RUN_SPEND:
            print(f"  [{matchup}] SKIP (run-spend cap; would exceed ${MAX_RUN_SPEND})",
                    file=sys.stderr)
            continue
        bal_now = get_usdc(client)
        if bal_now - notional < MIN_WALLET_RESERVE:
            print(f"  [{matchup}] SKIP (would breach ${MIN_WALLET_RESERVE} "
                    f"reserve; bal ${bal_now:.2f} - ${notional:.2f})",
                    file=sys.stderr)
            continue

        if args.dry_run:
            print(f"  [{matchup}] DRY-RUN {side} ask={ask:.3f} -> "
                  f"limit={price:.2f} size={size} notional=${notional:.2f} "
                  f"fresh_edge={fresh_edge:+.3f} token=...{token_id[-12:]}",
                  file=sys.stderr)
            continue

        print(f"  [{matchup}] {side} ask={ask:.3f} -> limit={price:.2f} "
                f"size={size} notional=${notional:.2f}  token=...{token_id[-12:]}",
                end="  ", file=sys.stderr, flush=True)
        err = None
        result = {}
        try:
            t0 = time.time()
            resp = client.create_and_post_order(
                order_args=OrderArgs(token_id=str(token_id),
                                          price=float(price),
                                          side=Side.BUY, size=float(size)),
                options=PartialCreateOrderOptions(tick_size="0.01"),
                order_type=OrderType.FAK,
            )
            elapsed = time.time() - t0
            result = {"resp": resp}
            fill = _matched_fill(resp)
            if fill is None:
                err = f"unfilled status={resp.get('status', 'missing')}"
                print(f"-> UNFILLED ({elapsed:.1f}s)  "
                      f"resp={json.dumps(resp, default=str)[:120]}",
                      file=sys.stderr)
                discord_post(
                    title=f"MLB-D1 LIVE · {matchup} {side.upper()} unfilled",
                    description=(
                        f"target ${notional:.2f} = {size} x ${price:.2f}\n"
                        f"```{json.dumps(resp, default=str)[:300]}```"
                    ),
                    color=0xf1c40f,
                )
            else:
                print(f"-> OK ({elapsed:.1f}s)  "
                      f"resp={json.dumps(resp, default=str)[:120]}",
                      file=sys.stderr)
                spent_so_far += notional
                order_id = ""
                try:
                    order_id = str(resp.get("orderID", ""))[:24]
                except Exception:
                    pass
                discord_post(
                    title=f"MLB-D1 LIVE · {matchup} {side.upper()} filled",
                    description=(
                        f"**${fill[1]:.2f}** = {fill[0]:.4f} shares "
                        f"(limit ${price:.2f})\n"
                        f"`fresh_edge={fresh_edge:+.3f}`  "
                        f"`p_my={p_my:.3f}`\n"
                        f"`wallet ${bal_now:.2f} -> ${bal_now-fill[1]:.2f}`"
                        + (f"\norder `{order_id}...`" if order_id else "")
                    ),
                    color=0x2ecc71,
                )
        except Exception as exc:
            err = f"{type(exc).__name__}: {exc}"
            result = {"error": err}
            print(f"-> ERROR: {err}", file=sys.stderr)
            discord_post(
                title=f"MLB-D1 LIVE · {matchup} {side.upper()} FAILED",
                description=(
                    f"target ${notional:.2f} = {size} x ${price:.2f}\n"
                    f"```{err[:300]}```"
                ),
                color=0xe74c3c,
            )

        ts = datetime.now(timezone.utc).isoformat(timespec="seconds")
        results.append({
            "ts_utc": ts, "game_date": today, "gamePk": gpk,
            "matchup": matchup, "side": side,
            "token_id": token_id, "price": price,
            "size": size, "notional_usd": notional,
            "edge_home": row.get("edge_home", ""),
            "p_blend_home": row.get("p_blend_home", ""),
            "p_pm_home": row.get("p_pm_home", ""),
            "fresh_edge": fresh_edge,
            "result": json.dumps(result, default=str)[:1500],
            "error": err or "",
        })
        time.sleep(0.5)

    if results:
        live_path = Path(LIVE_CSV)
        write_header = (not live_path.exists()
                            or live_path.stat().st_size == 0)
        fieldnames = LIVE_FIELDS
        if not write_header:
            try:
                with open(LIVE_CSV, newline="") as f:
                    existing_fields = csv.DictReader(f).fieldnames
                if existing_fields:
                    fieldnames = existing_fields
            except Exception as exc:
                print(f"  WARN: could not read existing live CSV header "
                      f"({exc}); using base schema", file=sys.stderr)
        with open(LIVE_CSV, "a", newline="") as f:
            w = csv.DictWriter(f, fieldnames=fieldnames,
                               extrasaction="ignore")
            if write_header: w.writeheader()
            for r in results:
                w.writerow(r)

    bal_end = get_usdc(client)
    n_ok = sum(1 for r in results if not r["error"])
    n_err = sum(1 for r in results if r["error"])
    print(f"  done: {n_ok} OK / {n_err} ERR  "
            f"USDC ${bal_start:.4f} -> ${bal_end:.4f}  spent ${spent_so_far:.2f}",
            file=sys.stderr)
    if results:
        ok_lines = []
        err_lines = []
        for r in results:
            if r["error"]:
                err_lines.append(f"* {r['matchup']} {r['side'].upper()}: "
                                 f"{r['error'][:80]}")
            else:
                ok_lines.append(f"* {r['matchup']} {r['side'].upper()}: "
                                f"${r['notional_usd']:.2f} "
                                f"edge={float(r['fresh_edge']):+.3f}")
        desc = (f"`{n_ok}` filled · `{n_err}` failed · "
                f"`${spent_so_far:.2f}` notional ordered\n"
                f"`wallet ${bal_start:.2f} -> ${bal_end:.2f}` "
                f"(`-${bal_start-bal_end:.2f}`)\n")
        if ok_lines:
            desc += "\n**Filled:**\n" + "\n".join(ok_lines[:20])
        if err_lines:
            desc += "\n\n**Errors:**\n" + "\n".join(err_lines[:10])
        color = 0x2ecc71 if n_err == 0 else (0xe74c3c if n_ok == 0 else 0xf1c40f)
        discord_post(
            title=f"MLB-D1 LIVE · run summary ({today})",
            description=desc,
            color=color,
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
