#!/usr/bin/env python3
"""D12 auto-trader: places real-money BUY orders for tonight's D12 BET picks.

Variant D12 = 3-arch MLP ensemble on D2's 93 features. Promoted to PROD
2026-05-19; see project_mlb_d12_promoted memory + CHANGELOG_MODELS.md.

What this does (each pretip cycle):
  1. Read variant=D12 BET rows from paper_trades.csv for today's date
     that were logged within the last FRESH_ROW_MAX_AGE_MIN minutes
  2. Idempotency: skip token_ids already filled successfully today
  3. For each candidate, re-fetch the current best ask + mid via the
     Polymarket CLOB; bail if mid drifted > MAX_DRIFT_FROM_PRETIP from
     the pretip fill (game is in progress, model thesis stale)
  4. Quantize to PM's $1-min via integer share count at (ask + 1¢)
  5. Place FAK BUY through py-clob-client-v2; log success/fail row to
     d12_live_trades.csv

Sizing (NEW — D12 uses Kelly, unlike D2's flat $1 minimum):
  - Per-bet target notional = bankroll × KELLY_FRAC × kelly_raw
    where kelly_raw is the standard (p_my×b − q)/b on net odds
    b = (1−fill)/fill and p_my is the model's P(bet side wins)
  - KELLY_FRAC = 0.10 (10% fractional Kelly; matches tennis prod)
  - Clipped to [MIN_NOTIONAL_FLOOR, MAX_NOTIONAL_PER_POS] = [$1, $2]
  - Quantized to integer share count at (ask + 1¢)

Safety guards (HARDCODED — bypass requires editing this file):
  - $1 PM minimum floor per position
  - $2 max notional per position (cap for Kelly target)
  - per-run total cap REMOVED 2026-05-20 (operator request); only the
    wallet-reserve floor caps cumulative spend now
  - $2 USDC reserve floor on the wallet
  - Skip games where current mid has drifted > 10pp from recorded
    pretip mid (model thesis no longer applies in-progress)
  - Idempotent via d12_live_trades.csv keyed by (game_date, token_id +
    no-error)

Master kill switches (both must be OFF for trading to fire):
  - MLB_DISABLE_AUTOTRADE=1 (sport-wide, kills both d2 + d12)
  - MLB_DISABLE_D12_AUTOTRADE=1 (D12-specific, lets D2 still run)

Wallet credentials are read from environment (POLYMARKET_PRIVATE_KEY,
POLYMARKET_API_KEY, POLYMARKET_API_SECRET, POLYMARKET_PASSPHRASE,
POLYMARKET_FUNDER). Same convention as /opt/wx-paper-trade/wx_live_trade.py
— replaced the legacy /opt/polymarket-bot/config.json indirection so the
script works wherever the env is sourced (cron, systemd, manual shell).

Discord notifications: when MLB_LIVE_DISCORD_WEBHOOK is set, posts a
single embed per successful fill, per error, and a run-summary embed
at the end. Safe-no-op when the env var is missing.
"""
from __future__ import annotations
import csv
import json
import math
import os
import sys
import time
from datetime import date, datetime, timezone
from pathlib import Path

import pandas as pd


def _load_env_file(path: Path) -> None:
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
        if key:
            os.environ.setdefault(key, value)


_load_env_file(Path(__file__).resolve().parents[1] / ".env")

# ----------------------------- sizing + safety caps ---------------------
# Sizing: fractional Kelly. Per-bet notional = bankroll × KELLY_FRAC × k,
# where k is the raw Kelly fraction (p_my × b − q)/b for net odds b =
# (1−fill)/fill. KELLY_FRAC=0.10 (10% fractional Kelly) matches tennis
# production. Conservative; reduces ruin risk if the model overstates
# edge. Quarter-Kelly (0.05) is even safer but cuts growth ~half.
KELLY_FRAC = 0.10
MIN_NOTIONAL_FLOOR = 1.00         # PM hard minimum; floor any positive-Kelly bet here
MAX_NOTIONAL_PER_POS = 2.00       # hard cap per position; Kelly target gets clipped to [floor, cap]
# Per-run total cap removed 2026-05-20 per operator request. Per-position cap
# + wallet-reserve floor still bound exposure: max daily ≈ (bal_start − reserve).
MAX_RUN_SPEND = float("inf")
MIN_WALLET_RESERVE = 2.00         # USDC floor we never spend below
MAX_DRIFT_FROM_PRETIP = 0.10      # skip if current mid drifted > 10pp from pretip
ASK_BUFFER = 0.01                 # 1¢ over best ask to ensure FAK crosses
FRESH_ROW_MAX_AGE_MIN = 60        # only act on D12 BET rows logged in last hour
MIN_EXEC_PRICE = 0.05             # protect against stale penny markets
MAX_EXEC_PRICE = 0.95
MIN_EXEC_EDGE = 0.01              # require p_my - fresh_limit_price still positive

PAPER_CSV = "/opt/paper-mlb/data/paper_trades.csv"
LIVE_CSV = "/opt/paper-mlb/data/d12_live_trades.csv"

# Kill switches — both can disable, controlled by /opt/paper-mlb/.env
SPORT_KILL = os.environ.get("MLB_DISABLE_AUTOTRADE", "0") == "1"
VARIANT_KILL = os.environ.get("MLB_DISABLE_D12_AUTOTRADE", "0") == "1"


def _require_env(name: str) -> str:
    v = os.environ.get(name, "")
    if not v:
        print(f"FATAL: missing required env {name}", file=sys.stderr)
        sys.exit(2)
    return v


# ----------------------------- Discord notifier -------------------------
# Each posted embed = one trade result OR the run summary. Safe-no-op
# when MLB_LIVE_DISCORD_WEBHOOK is absent.
LIVE_DISCORD_WEBHOOK = os.environ.get("MLB_LIVE_DISCORD_WEBHOOK", "")


def discord_post(title: str, description: str, color: int) -> None:
    """Post one embed with 429 retry. Colors: green 0x2ecc71,
    red 0xe74c3c, yellow 0xf1c40f, blue 0x3498db."""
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
from py_clob_client_v2.client import ClobClient        # noqa: E402
from py_clob_client_v2.clob_types import (              # noqa: E402
    ApiCreds, OrderArgs, OrderType, PartialCreateOrderOptions,
    BalanceAllowanceParams, AssetType,
)
from py_clob_client_v2 import Side                      # noqa: E402


def make_client():
    """Construct CLOB client from POLYMARKET_* env vars."""
    creds = ApiCreds(api_key=_require_env("POLYMARKET_API_KEY"),
                      api_secret=_require_env("POLYMARKET_API_SECRET"),
                      api_passphrase=_require_env("POLYMARKET_PASSPHRASE"))
    return ClobClient(host="https://clob.polymarket.com",
                       chain_id=137,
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


def kelly_target_notional(p_my: float, fill: float, bankroll: float) -> float:
    """Fractional-Kelly target stake in dollars.

    p_my  = model's P(bet side wins) after iso + α/γ blend.
    fill  = price we'll pay (ask + 1¢ buffer; corresponds to net odds
            b = (1-fill)/fill).
    bankroll = current wallet USDC.

    Returns 0.0 for non-positive edge (caller should skip). Otherwise
    returns the unfloored, uncapped target — caller applies clipping +
    PM-tick quantization.
    """
    if not (0 < fill < 1) or not (0 < p_my < 1) or bankroll <= 0:
        return 0.0
    b = (1.0 - fill) / fill           # net decimal odds
    kelly_raw = (p_my * b - (1.0 - p_my)) / b
    if kelly_raw <= 0:
        return 0.0
    return float(bankroll * KELLY_FRAC * kelly_raw)


def quantize_order(ask: float, target_notional: float) -> tuple[float, int, float, float]:
    """Convert a target notional to a PM-tradeable (price, size, notional).

    Steps:
      1. limit price = ask + 1¢ buffer, rounded to PM tick (0.01)
      2. notional = clip(target_notional, [MIN_NOTIONAL_FLOOR, MAX_NOTIONAL_PER_POS])
      3. size = smallest integer share count s.t. price*size >= clipped_notional
      4. final notional = price * size (re-derived after integer rounding)

    Returns (price, size, final_notional, kelly_raw_target).
    """
    price = round(ask + ASK_BUFFER, 2)
    clipped = max(MIN_NOTIONAL_FLOOR, min(MAX_NOTIONAL_PER_POS, target_notional))
    size = max(1, math.ceil(clipped / price))
    notional = round(price * size, 2)
    return price, size, notional, target_notional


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


def main() -> int:
    if SPORT_KILL:
        print("[d12_auto_trade] SKIP — MLB_DISABLE_AUTOTRADE=1",
              file=sys.stderr)
        return 0
    if VARIANT_KILL:
        print("[d12_auto_trade] SKIP — MLB_DISABLE_D12_AUTOTRADE=1",
              file=sys.stderr)
        return 0

    today = date.today().isoformat()
    df = pd.read_csv(PAPER_CSV)
    df = df[df["variant"] == "D12"].copy()
    df["game_date"] = df["game_date"].astype(str)
    df = df[df["game_date"] == today]
    df["logged_at"] = pd.to_datetime(df["logged_at"], utc=True)
    now_utc = pd.Timestamp.now("UTC")
    age_cutoff = now_utc - pd.Timedelta(minutes=FRESH_ROW_MAX_AGE_MIN)
    df = df[df["logged_at"] >= age_cutoff]
    df = df.sort_values("logged_at").drop_duplicates(
        subset=["gamePk"], keep="last")
    bets = df[df["decision"] == "BET"].copy()

    # Order candidates by Kelly priority (highest raw-Kelly first) so the
    # MAX_RUN_SPEND cap binds on the WEAKEST bets, not on whatever happens
    # to iterate first. Use the paper-trade `kelly_pct` column (per-row
    # raw Kelly fraction written by predict_today.py); fall back to
    # `stake` as a proxy when kelly_pct is missing.
    sort_col = next((c for c in ("kelly_pct", "stake")
                     if c in bets.columns), None)
    if sort_col:
        bets["_sort_key"] = pd.to_numeric(bets[sort_col], errors="coerce")
        bets = bets.sort_values("_sort_key", ascending=False)
        bets = bets.drop(columns=["_sort_key"])

    print(f"[d12_auto_trade] {today} — {len(bets)} fresh D12 BET picks "
            f"(rows within last {FRESH_ROW_MAX_AGE_MIN}m, "
            f"sorted by {sort_col or 'logged_at'} desc)",
            file=sys.stderr)
    if not len(bets):
        return 0

    # Idempotency
    already_done_tokens: set = set()
    if Path(LIVE_CSV).exists() and Path(LIVE_CSV).stat().st_size > 0:
        try:
            prev = pd.read_csv(LIVE_CSV)
            prev = prev[prev["game_date"].astype(str) == today]
            prev = prev[prev.apply(_live_row_has_matched_fill, axis=1)]
            already_done_tokens = set(
                prev["token_id"].astype(str).str.split(".").str[0].tolist())
        except Exception as exc:
            print(f"  WARN: idempotency check failed reading {LIVE_CSV}: "
                  f"{exc}", file=sys.stderr)
        if already_done_tokens:
            print(f"  resuming: {len(already_done_tokens)} tokens already "
                  f"filled today", file=sys.stderr)

    client = make_client()
    bal_start = get_usdc(client)
    run_cap_str = ("UNCAPPED" if MAX_RUN_SPEND == float("inf")
                    else f"${MAX_RUN_SPEND}")
    print(f"  USDC at start: ${bal_start:.4f}  "
            f"caps: ${MAX_NOTIONAL_PER_POS}/pos, {run_cap_str}/run, "
            f"${MIN_WALLET_RESERVE} reserve", file=sys.stderr)
    if bal_start < MIN_WALLET_RESERVE + MAX_NOTIONAL_PER_POS:
        print(f"  ABORT — wallet ${bal_start:.4f} below "
              f"min trade threshold "
              f"${MIN_WALLET_RESERVE + MAX_NOTIONAL_PER_POS:.2f}",
              file=sys.stderr)
        return 0

    spent_so_far = 0.0
    results: list[dict] = []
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

        ask = get_best_ask(client, token_id)
        if ask is None:
            print(f"  [{matchup}] SKIP (no asks)", file=sys.stderr)
            continue
        if not (MIN_EXEC_PRICE <= ask <= MAX_EXEC_PRICE):
            print(f"  [{matchup}] SKIP (ask {ask:.3f} outside "
                  f"[{MIN_EXEC_PRICE:.2f}, {MAX_EXEC_PRICE:.2f}])",
                  file=sys.stderr)
            continue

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

        # Compute p_my (model's P(bet side wins)) and current bankroll.
        bal_now = get_usdc(client)
        side_str = str(side).lower()
        try:
            p_blend_home = float(row["p_blend_home"])
        except Exception:
            print(f"  [{matchup}] SKIP (no p_blend_home in row)",
                  file=sys.stderr)
            continue
        p_my = p_blend_home if side_str == "home" else (1.0 - p_blend_home)

        # Fractional-Kelly target using FRESH ask (not stale pretip fill)
        fresh_fill = round(ask + ASK_BUFFER, 2)
        fresh_edge = p_my - fresh_fill
        if fresh_edge < MIN_EXEC_EDGE:
            print(f"  [{matchup}] SKIP (fresh edge {fresh_edge:+.3f} "
                  f"< {MIN_EXEC_EDGE:.3f}; p_my={p_my:.3f}, limit={fresh_fill:.2f})",
                  file=sys.stderr)
            continue
        kelly_target = kelly_target_notional(p_my, fresh_fill, bal_now)
        if kelly_target <= 0:
            print(f"  [{matchup}] SKIP (Kelly non-positive at fresh "
                  f"ask={ask:.3f}, p_my={p_my:.3f}, bal=${bal_now:.2f}; "
                  f"PM ask must have moved against us)", file=sys.stderr)
            continue

        price, size, notional, raw_target = quantize_order(ask, kelly_target)

        # Re-check the caps after quantization (size is integer, so notional
        # can creep slightly over the cap on low-price tokens — verify here)
        if notional > MAX_NOTIONAL_PER_POS + 0.01:
            print(f"  [{matchup}] SKIP (post-quant notional ${notional:.2f} "
                  f"> cap ${MAX_NOTIONAL_PER_POS})", file=sys.stderr)
            continue
        if spent_so_far + notional > MAX_RUN_SPEND:
            print(f"  [{matchup}] SKIP (run-spend cap; would exceed "
                  f"${MAX_RUN_SPEND})", file=sys.stderr)
            continue
        if bal_now - notional < MIN_WALLET_RESERVE:
            print(f"  [{matchup}] SKIP (would breach ${MIN_WALLET_RESERVE} "
                  f"reserve; bal ${bal_now:.2f} - ${notional:.2f})",
                  file=sys.stderr)
            continue

        print(f"  [{matchup}] {side} p_my={p_my:.3f}  ask={ask:.3f}  "
              f"kelly_tgt=${raw_target:.2f} -> "
              f"limit={price:.2f} size={size} notional=${notional:.2f}  "
              f"token=...{token_id[-12:]}",
              end="  ", file=sys.stderr, flush=True)
        err = None
        result: dict = {}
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
                    title=f"⚠ MLB-D12 LIVE · {matchup} {side_str.upper()} unfilled",
                    description=(
                        f"target ${notional:.2f} = {size} × ${price:.2f}\n"
                        f"`p_my={p_my:.3f}`\n"
                        f"```{json.dumps(resp, default=str)[:300]}```"
                    ),
                    color=0xf1c40f,
                )
            else:
                print(f"-> OK ({elapsed:.1f}s)  "
                      f"resp={json.dumps(resp, default=str)[:120]}",
                      file=sys.stderr)
                spent_so_far += notional
                edge_pct = float(row.get("edge_home", 0) or 0) * (
                    1 if side_str == "home" else -1)
                order_id = ""
                try:
                    order_id = str(resp.get("orderID", ""))[:24]
                except Exception:
                    pass
                discord_post(
                    title=f"✅ MLB-D12 LIVE · {matchup} {side_str.upper()} filled",
                    description=(
                        f"**${fill[1]:.2f}** = {fill[0]:.4f} shares "
                        f"(limit ${price:.2f})\n"
                        f"`p_my={p_my:.3f}`  `fresh_edge={fresh_edge:+.3f}`  "
                        f"`kelly_tgt=${raw_target:.2f}`"
                        + (f"  `floored`" if raw_target < MIN_NOTIONAL_FLOOR else "")
                        + (f"  `capped`" if raw_target > MAX_NOTIONAL_PER_POS else "")
                        + f"\n`wallet ${bal_now:.2f} → ${bal_now-fill[1]:.2f}`"
                        + (f"\norder `{order_id}...`" if order_id else "")
                    ),
                    color=0x2ecc71,
                )
        except Exception as exc:
            err = f"{type(exc).__name__}: {exc}"
            result = {"error": err}
            print(f"-> ERROR: {err}", file=sys.stderr)
            discord_post(
                title=f"❌ MLB-D12 LIVE · {matchup} {side_str.upper()} FAILED",
                description=(
                    f"target ${notional:.2f} = {size} × ${price:.2f}\n"
                    f"`p_my={p_my:.3f}`\n"
                    f"```{err[:300]}```"
                ),
                color=0xe74c3c,  # red
            )

        ts = datetime.now(timezone.utc).isoformat(timespec="seconds")
        results.append({
            "ts_utc": ts, "game_date": today, "gamePk": gpk,
            "matchup": matchup, "side": side,
            "token_id": token_id, "price": price,
            "size": size, "notional_usd": notional,
            # Kelly diagnostics — useful for post-hoc review of whether the
            # cap was binding vs Kelly was actually small.
            "kelly_target_usd": round(raw_target, 4),
            "p_my": round(p_my, 4),
            "bankroll_at_decision": round(bal_now, 4),
            "edge_home": row.get("edge_home", ""),
            "p_blend_home": row.get("p_blend_home", ""),
            "p_pm_home": row.get("p_pm_home", ""),
            "result": json.dumps(result, default=str)[:1500],
            "error": err or "",
        })
        time.sleep(0.5)

    if results:
        write_header = (not Path(LIVE_CSV).exists()
                            or Path(LIVE_CSV).stat().st_size == 0)
        with open(LIVE_CSV, "a", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(results[0].keys()))
            if write_header:
                w.writeheader()
            for r in results:
                w.writerow(r)

    bal_end = get_usdc(client)
    n_ok = sum(1 for r in results if not r["error"])
    n_err = sum(1 for r in results if r["error"])
    print(f"  done: {n_ok} OK / {n_err} ERR  "
            f"USDC ${bal_start:.4f} -> ${bal_end:.4f}  "
            f"spent ${spent_so_far:.2f}", file=sys.stderr)

    # Run-summary Discord embed. Skip if no trades attempted.
    if results:
        ok_lines = []
        err_lines = []
        for r in results:
            tag = f"{r['matchup']} {str(r['side']).upper()}"
            if r["error"]:
                err_lines.append(f"• {tag} — {r['error'][:80]}")
            else:
                ok_lines.append(
                    f"• {tag}: {int(r['size'])}×${r['price']:.2f} "
                    f"= **${r['notional_usd']:.2f}**")
        desc = (f"`{n_ok}` filled · `{n_err}` failed · "
                f"`${spent_so_far:.2f}` notional ordered\n"
                f"`wallet ${bal_start:.2f} → ${bal_end:.2f}` "
                f"(`-${bal_start-bal_end:.2f}`)\n")
        if ok_lines:
            desc += "\n**Filled:**\n" + "\n".join(ok_lines[:20])
        if err_lines:
            desc += "\n\n**Errors:**\n" + "\n".join(err_lines[:10])
        # Color: green if all OK, yellow if mixed, red if all failed
        color = (0x2ecc71 if n_err == 0
                  else (0xe74c3c if n_ok == 0 else 0xf1c40f))
        discord_post(
            title=(f"📊 MLB-D12 LIVE · run summary "
                    f"({date.today().isoformat()})"),
            description=desc,
            color=color,
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
