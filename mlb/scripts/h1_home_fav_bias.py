#!/usr/bin/env python3
"""H1 paper strategy: fade medium home favorites.

Mechanism:
    Polymarket MLB moneylines appear to overprice medium home favorites.

Pre-registered paper rule:
    At T-15, if the home token midpoint is in [0.55, 0.70), buy the
    away token at midpoint + 1c. Flat $1 paper stake. No live trading.

This is intentionally independent of D1/D2/D12 model outputs. It uses the
market price itself and is logged as variant=H1 for forward validation.
"""
from __future__ import annotations

import argparse
import os
import sys
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
import requests

ROOT = Path(__file__).resolve().parent.parent
PAPER_LOG = ROOT / "data" / "paper_trades.csv"

sys.path.insert(0, str(ROOT / "scripts"))
import predict_today as pt  # noqa: E402

VARIANT = "H1"
MIN_HOME_PRICE = 0.55
MAX_HOME_PRICE = 0.70
TAKER_COST = 0.01
STAKE = 1.0
MIN_FILL = 0.05
MAX_FILL = 0.95


def _pm_event_url(pm: dict | None) -> str | None:
    if not pm:
        return None
    slug = str(pm.get("slug") or "").strip()
    if not slug:
        return None
    return f"https://polymarket.com/event/{slug}"


def discord_post(row: dict, pm: dict | None = None) -> None:
    webhook = (os.environ.get("MLB_DISCORD_WEBHOOK_H1") or os.environ.get(
        "MLB_DISCORD_WEBHOOK", "")).strip()
    if not webhook:
        print("[h1] no discord webhook configured", file=sys.stderr)
        return
    prefix = os.environ.get("MLB_DISCORD_PREFIX_H1", "[paper-mlb-H1]")
    bet_team = str(row["away_abbr"])
    bet_side = str(row.get("side") or "away")
    title = f"MLB H1 PAPER · BUY {bet_team} ({bet_side})"
    pm_url = _pm_event_url(pm)
    desc_lines = [f"{prefix} home favorite bias"]
    if pm_url:
        desc_lines.append(f"[open Polymarket market]({pm_url})")
    desc_lines.append(
        f"bet side `BUY {bet_team}` · `{bet_side}` token"
    )
    desc_lines.append(
        f"home_mid `{float(row['p_pm_home']):.3f}` in "
        f"`[{MIN_HOME_PRICE:.2f}, {MAX_HOME_PRICE:.2f})`"
    )
    desc_lines.append(
        f"entry fill `{float(row['fill']):.3f}` · stake `${float(row['stake']):.2f}`\n"
        "paper only"
    )
    desc = "\n".join(desc_lines)
    embed = {
        "title": title[:256],
        "description": desc[:4000],
        "color": 0x3498db,
    }
    if pm_url:
        embed["url"] = pm_url
    try:
        r = requests.post(webhook, json={"embeds": [embed]}, timeout=10)
        if not r.ok:
            print(f"[h1] discord {r.status_code}: {r.text[:200]}",
                  file=sys.stderr)
        else:
            print(f"[h1] discord posted {r.status_code}", file=sys.stderr)
    except Exception as exc:
        print(f"[h1] discord failed: {exc}", file=sys.stderr)


def _today_utc() -> str:
    return datetime.now(timezone.utc).date().isoformat()


def _context_from_log(df: pd.DataFrame, game_id: int,
                      target_date: str) -> dict | None:
    rows = df[
        (pd.to_numeric(df.get("gamePk"), errors="coerce") == game_id)
        & (df.get("game_date", "").astype(str) == target_date)
    ]
    if rows.empty:
        return None
    row = rows.iloc[-1]
    return {
        "gamePk": int(game_id),
        "game_date": target_date,
        "home_abbr": str(row.get("home_abbr", "")),
        "away_abbr": str(row.get("away_abbr", "")),
        "home_sp": str(row.get("home_sp", "")),
        "away_sp": str(row.get("away_sp", "")),
    }


def _context_from_schedule(game_id: int, target_date: str) -> dict | None:
    try:
        games = pt.fetch_today_schedule(pd.Timestamp(target_date).date())
    except Exception:
        return None
    for game in games:
        if int(game.get("gamePk", 0)) == int(game_id):
            return {
                "gamePk": int(game_id),
                "game_date": target_date,
                "home_abbr": game.get("home_abbr", ""),
                "away_abbr": game.get("away_abbr", ""),
                "home_sp": game.get("home_sp_name", ""),
                "away_sp": game.get("away_sp_name", ""),
            }
    return None


def _already_logged(df: pd.DataFrame, game_id: int, target_date: str,
                    snapshot: str) -> bool:
    if "variant" not in df.columns:
        return False
    rows = df[
        (df["variant"].fillna("").astype(str) == VARIANT)
        & (pd.to_numeric(df.get("gamePk"), errors="coerce") == game_id)
        & (df.get("game_date", "").astype(str) == target_date)
        & (df.get("snapshot", "").astype(str) == snapshot)
    ]
    return not rows.empty


def _row(ctx: dict, pm: dict, snapshot: str) -> dict | None:
    p_home = float(pm["p_home"])
    p_away = float(pm["p_away"])
    fill = p_away + TAKER_COST
    decision = (
        "BET"
        if MIN_HOME_PRICE <= p_home < MAX_HOME_PRICE
        and MIN_FILL <= fill <= MAX_FILL
        else "PASS"
    )
    gate = (
        f"h1_home_fav_bias:home_mid={MIN_HOME_PRICE:.2f}-{MAX_HOME_PRICE:.2f};"
        f"away_mid_plus_1c"
    )
    if decision != "BET":
        return None
    return {
        "logged_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "game_date": ctx["game_date"],
        "gamePk": ctx["gamePk"],
        "snapshot": snapshot,
        "variant": VARIANT,
        "side": "away",
        "home_abbr": ctx["home_abbr"],
        "away_abbr": ctx["away_abbr"],
        "home_sp": ctx["home_sp"],
        "away_sp": ctx["away_sp"],
        "p_raw": "",
        "p_cal": "",
        "p_pm_home": p_home,
        "p_blend_home": "",
        "edge_home": "",
        "edge_away": "",
        "fill": fill,
        "kelly_frac": 0.0,
        "stake": STAKE,
        "bankroll": 100.0,
        "token_id": pm.get("token_away", ""),
        "outcome": "",
        "pnl": "",
        "closing_pm": "",
        "clv": "",
        "decision": decision,
        "gate_reason": gate,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--game-id", type=int, required=True)
    ap.add_argument("--date", default=None)
    ap.add_argument("--snapshot", default="game_t15")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    target_date = args.date or _today_utc()
    df = pd.read_csv(PAPER_LOG) if PAPER_LOG.exists() else pd.DataFrame()
    if _already_logged(df, args.game_id, target_date, args.snapshot):
        print("[h1] already logged", file=sys.stderr)
        return 0
    ctx = _context_from_log(df, args.game_id, target_date)
    if ctx is None:
        ctx = _context_from_schedule(args.game_id, target_date)
    if ctx is None:
        print("[h1] no game context", file=sys.stderr)
        return 0
    pt.load_env()
    pm = pt.fetch_pm_price(ctx["home_abbr"], ctx["away_abbr"], target_date)
    if not pm:
        print("[h1] no PM market", file=sys.stderr)
        return 0
    row = _row(ctx, pm, args.snapshot)
    if row is None:
        print(f"[h1] no bet: home_mid={float(pm['p_home']):.3f}",
              file=sys.stderr)
        return 0
    print(f"[h1] BET {ctx['away_abbr']}@{ctx['home_abbr']} away "
          f"home_mid={float(pm['p_home']):.3f} fill={float(row['fill']):.3f}",
          file=sys.stderr)
    if args.dry_run:
        return 0
    out = pd.concat([df, pd.DataFrame([row]).reindex(columns=df.columns)],
                    ignore_index=True) if not df.empty else pd.DataFrame([row])
    out.to_csv(PAPER_LOG, index=False)
    discord_post(row, pm)
    return 0


if __name__ == "__main__":
    sys.exit(main())
