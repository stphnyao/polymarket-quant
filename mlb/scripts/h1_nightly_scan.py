#!/usr/bin/env python3
"""Nightly no-trade H1 slate scan.

This posts a Discord diagnostic for the H1 home-favorite-bias rule without
writing paper-trade rows or submitting orders. The scheduled use case is
11pm Pacific, which scans the next Pacific calendar date.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data" / "historical"

sys.path.insert(0, str(ROOT / "scripts"))
import predict_today as pt  # noqa: E402

VARIANT = "H1"
MIN_HOME_PRICE = 0.55
MAX_HOME_PRICE = 0.70
TAKER_COST = 0.01
STAKE = 1.0
MIN_FILL = 0.05
MAX_FILL = 0.95
PACIFIC = ZoneInfo("America/Los_Angeles")


def default_target_date() -> date:
    """At 11pm Pacific, scan the next Pacific calendar day's games."""
    return datetime.now(PACIFIC).date() + timedelta(days=1)


def pm_event_url(pm: dict | None) -> str | None:
    if not pm:
        return None
    slug = str(pm.get("slug") or "").strip()
    return f"https://polymarket.com/event/{slug}" if slug else None


def _fmt(value: object, digits: int = 3) -> str:
    if value is None or value == "":
        return "NA"
    try:
        return f"{float(value):.{digits}f}"
    except (TypeError, ValueError):
        return str(value)


def _game_time_label(game: dict) -> str:
    raw = str(game.get("game_dt_utc") or "")
    if not raw:
        return "time TBD"
    try:
        dt_utc = datetime.fromisoformat(raw.replace("Z", "+00:00")).astimezone(timezone.utc)
        dt_pt = dt_utc.astimezone(PACIFIC)
        return f"{dt_pt:%-I:%M%p PT} / {dt_utc:%H:%M UTC}"
    except Exception:
        return raw


def evaluate_game(game: dict, target: date) -> dict:
    home = str(game.get("home_abbr") or "").upper()
    away = str(game.get("away_abbr") or "").upper()
    pm = pt.fetch_pm_price(home, away, target.isoformat()) if home and away else None
    url = pm_event_url(pm)
    base = {
        "gamePk": game.get("gamePk"),
        "target_date": target.isoformat(),
        "game_dt_utc": game.get("game_dt_utc"),
        "time_label": _game_time_label(game),
        "home_abbr": home,
        "away_abbr": away,
        "home_sp": game.get("home_sp_name") or "TBD",
        "away_sp": game.get("away_sp_name") or "TBD",
        "status": game.get("status") or "",
        "event_url": url,
    }
    if not pm:
        return {
            **base,
            "scan_status": "NO_PM_MARKET",
            "decision": "NO_TRADE",
            "reason": "No Polymarket moneyline event found.",
        }

    p_home = float(pm["p_home"])
    p_away = float(pm["p_away"])
    fill = p_away + TAKER_COST
    eligible = MIN_HOME_PRICE <= p_home < MAX_HOME_PRICE and MIN_FILL <= fill <= MAX_FILL
    decision = "BUY_AWAY" if eligible else "NO_TRADE"
    reason = (
        f"home_mid in [{MIN_HOME_PRICE:.2f}, {MAX_HOME_PRICE:.2f})"
        if eligible
        else f"home_mid outside [{MIN_HOME_PRICE:.2f}, {MAX_HOME_PRICE:.2f})"
    )
    return {
        **base,
        "scan_status": "PICK" if eligible else "NO_TRADE",
        "decision": decision,
        "reason": reason,
        "home_mid": p_home,
        "away_mid": p_away,
        "entry_fill": fill,
        "stake": STAKE,
        "token_away": pm.get("token_away", ""),
        "token_home": pm.get("token_home", ""),
        "pm_slug": pm.get("slug", ""),
    }


def scan_slate(target: date) -> list[dict]:
    games = pt.fetch_today_schedule(target)
    games.sort(key=lambda g: str(g.get("game_dt_utc") or ""))
    return [evaluate_game(game, target) for game in games]


def summary_embed(results: list[dict], target: date, checked_at: str) -> dict:
    picks = [row for row in results if row["scan_status"] == "PICK"]
    no_market = [row for row in results if row["scan_status"] == "NO_PM_MARKET"]
    description = "\n".join(
        [
            f"target_date `{target.isoformat()}`",
            f"checked_at `{checked_at}`",
            "no orders placed; no paper-trade rows written",
            f"rule: buy away when home_mid is `[{MIN_HOME_PRICE:.2f}, {MAX_HOME_PRICE:.2f})`; entry = away_mid + 1c; stake `${STAKE:.2f}`",
            f"games `{len(results)}` · picks `{len(picks)}` · no PM market `{len(no_market)}`",
        ]
    )
    return {
        "title": "MLB H1 Nightly Scan - no trades",
        "description": description,
        "color": 0x3498DB,
        "timestamp": checked_at,
    }


def game_embed(row: dict) -> dict:
    pick = row["scan_status"] == "PICK"
    no_market = row["scan_status"] == "NO_PM_MARKET"
    title_status = "PICK BUY AWAY" if pick else row["scan_status"].replace("_", " ")
    matchup = f"{row['away_abbr']} @ {row['home_abbr']}"
    fields = [
        {
            "name": "game",
            "value": (
                f"`{matchup}`\n"
                f"{row['time_label']} · `{row.get('status') or 'status unknown'}`\n"
                f"SP: {row.get('away_sp') or 'TBD'} @ {row.get('home_sp') or 'TBD'}"
            )[:1024],
            "inline": False,
        },
        {
            "name": "market",
            "value": (
                "PM market not found"
                if no_market
                else f"home_mid `{_fmt(row.get('home_mid'))}` · away_mid `{_fmt(row.get('away_mid'))}` · entry `{_fmt(row.get('entry_fill'))}`"
            )[:1024],
            "inline": False,
        },
        {
            "name": "decision",
            "value": (
                f"`{row['decision']}` · {row.get('reason') or ''}"
                + (f"\nscan stake `${float(row.get('stake') or 0):.2f}` · no order placed" if pick else "\nno order placed")
            )[:1024],
            "inline": False,
        },
    ]
    embed = {
        "title": f"{title_status}: {matchup}"[:256],
        "color": 0x2ECC71 if pick else 0x95A5A6 if not no_market else 0xE67E22,
        "fields": fields,
    }
    if row.get("event_url"):
        embed["url"] = row["event_url"]
    return embed


def post_discord(results: list[dict], target: date, checked_at: str) -> None:
    webhook = (os.environ.get("MLB_DISCORD_WEBHOOK_H1") or os.environ.get("MLB_DISCORD_WEBHOOK") or "").strip()
    if not webhook:
        print("[h1-nightly-scan] no Discord webhook configured", file=sys.stderr)
        return
    prefix = os.environ.get("MLB_DISCORD_PREFIX_H1", "[paper-mlb-H1]")
    embeds = [summary_embed(results, target, checked_at)] + [game_embed(row) for row in results]
    batches = pt.chunk_embeds_for_discord(embeds)
    for idx, batch in enumerate(batches, start=1):
        pt.discord_post(
            f"H1 nightly scan only - no trades ({idx}/{len(batches)})",
            batch,
            webhook=webhook,
            prefix=prefix,
        )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--date", help="Target MLB date, YYYY-MM-DD. Defaults to tomorrow in America/Los_Angeles.")
    parser.add_argument("--no-discord", action="store_true", help="Do not post Discord notifications.")
    args = parser.parse_args()

    pt.load_env()
    target = date.fromisoformat(args.date) if args.date else default_target_date()
    checked_at = datetime.now(timezone.utc).replace(microsecond=0).isoformat()
    results = scan_slate(target)

    DATA.mkdir(parents=True, exist_ok=True)
    out_path = DATA / f"h1_nightly_scan_{target.isoformat()}.json"
    out_path.write_text(json.dumps({"checked_at": checked_at, "target_date": target.isoformat(), "results": results}, indent=2))

    picks = [row for row in results if row["scan_status"] == "PICK"]
    print(
        f"[h1-nightly-scan] target={target.isoformat()} games={len(results)} "
        f"picks={len(picks)} saved={out_path}"
    )
    for row in results:
        if row["scan_status"] == "PICK":
            print(
                f"  PICK BUY_AWAY {row['away_abbr']}@{row['home_abbr']} "
                f"home_mid={row['home_mid']:.3f} entry={row['entry_fill']:.3f} "
                f"url={row.get('event_url') or 'NA'}"
            )
        else:
            print(
                f"  {row['scan_status']} {row['away_abbr']}@{row['home_abbr']} "
                f"{row.get('reason') or ''}"
            )

    if not args.no_discord:
        post_discord(results, target, checked_at)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
