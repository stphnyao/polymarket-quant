#!/usr/bin/env python3
"""MLB in-game truth-discount live scanner/trader.

Strategy under forward validation:
  - in-game only, inning <= 4
  - buy a side when MLBAM/Statcast home_win_exp implies that side is at
    least 7.5c richer than the current Polymarket ask
  - ask must be 15c..45c
  - side cannot be trailing by more than 1 run
  - max one matched order per game/side

Default mode is signal-only. Real orders require --execute and are still
blocked by MLB_IG_EXECUTE unless explicitly enabled in the environment.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import os
import sys
import time
from dataclasses import dataclass
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import pandas as pd
import requests

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
LIVE_CSV = DATA / "in_game_truth_live_trades.csv"
SIGNAL_CSV = DATA / "in_game_truth_signals.csv"

STATS_FEED = "https://statsapi.mlb.com/api/v1.1/game/{game_pk}/feed/live"
CLOB = "https://clob.polymarket.com"
UA = {"User-Agent": "polymarket-more-research/0.1 (mlb-in-game-truth)"}
TIMEOUT = 15

DEFAULT_MIN_ASK = 0.15
DEFAULT_MAX_ASK = 0.45
DEFAULT_MIN_EDGE = 0.075
DEFAULT_MIN_LIMIT_EDGE = 0.05
DEFAULT_MAX_INNING = 4
DEFAULT_MAX_TRAIL = -1
DEFAULT_MAX_STATCAST_AB_LAG = 2
ASK_BUFFER = 0.01
MAX_NOTIONAL_PER_POS = 1.50
MAX_DAILY_SPEND = 12.00
MIN_WALLET_RESERVE = 2.00
PAUSE_SECONDS = 0.5
_STATCAST_CACHE: dict[str, tuple[float, dict[int, "StatcastWp"]]] = {}

ACTIVE_STATUSES = {
    "In Progress",
    "Manager Challenge",
    "Delayed",
    "Delayed: Rain",
    "Suspended",
}
TERMINAL_STATUSES = {
    "Final",
    "Game Over",
    "Postponed",
    "Cancelled",
}


def _load_env_file(path: Path, *, override: bool = False) -> None:
    if not path.exists():
        return
    for raw in path.read_text().splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("export "):
            line = line[len("export "):].strip()
        if "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip().strip("\"'")
        if not key:
            continue
        if override:
            os.environ[key] = value
        else:
            os.environ.setdefault(key, value)


_load_env_file(ROOT / ".env")
if os.environ.get("MLB_IG_POLYMARKET_ENV"):
    _load_env_file(Path(os.environ["MLB_IG_POLYMARKET_ENV"]), override=True)

sys.path.insert(0, str(ROOT / "scripts"))
import predict_today as pt  # noqa: E402


WEBHOOK = (
    os.environ.get("MLB_IG_LIVE_DISCORD_WEBHOOK")
    or os.environ.get("MLB_LIVE_DISCORD_WEBHOOK")
    or ""
).strip()
SIGNAL_WEBHOOK = os.environ.get("MLB_IG_SIGNAL_DISCORD_WEBHOOK", "").strip()
PREFIX = os.environ.get("MLB_IG_DISCORD_PREFIX", "[mlb-ig-truth]")


@dataclass(frozen=True)
class GameState:
    game_pk: int
    status: str
    inning: int
    half: str
    home_score: int
    away_score: int
    live_at_bat_number: int
    elapsed_min: float
    home_abbr: str
    away_abbr: str


@dataclass(frozen=True)
class StatcastWp:
    game_pk: int
    at_bat_number: int
    pitch_number: int
    home_wp: float


@dataclass(frozen=True)
class SideQuote:
    side: str
    token_id: str
    mid: float | None
    bid: float | None
    ask: float | None


def _now_utc() -> datetime:
    return datetime.now(timezone.utc)


def _default_slate_date() -> date:
    now = _now_utc()
    # MLB West Coast games often finish after 00:00 UTC. If systemd restarts
    # the scanner overnight, keep targeting the slate that started yesterday.
    if now.hour < 10:
        return (now - timedelta(days=1)).date()
    return now.date()


def _to_ts(raw: Any) -> int | None:
    if not raw:
        return None
    try:
        ts = pd.Timestamp(raw)
        if ts.tzinfo is None:
            ts = ts.tz_localize(timezone.utc)
        else:
            ts = ts.tz_convert(timezone.utc)
        return int(ts.timestamp())
    except Exception:
        return None


def _safe_float(raw: Any) -> float | None:
    try:
        if raw in (None, ""):
            return None
        val = float(raw)
        if math.isnan(val):
            return None
        return val
    except Exception:
        return None


def discord_post(
    title: str,
    description: str,
    *,
    color: int = 0x3498DB,
    url: str | None = None,
    force: bool = False,
    signal: bool = False,
) -> None:
    if not force and os.environ.get("MLB_IG_DISABLE_DISCORD") == "1":
        return
    webhooks = []
    for hook in [WEBHOOK, SIGNAL_WEBHOOK if signal else ""]:
        hook = str(hook or "").strip()
        if hook and hook not in webhooks:
            webhooks.append(hook)
    if not webhooks:
        return
    embed = {
        "title": f"{PREFIX} {title}"[:256],
        "description": description[:4000],
        "color": color,
        "timestamp": _now_utc().isoformat(timespec="seconds"),
    }
    if url:
        embed["url"] = url
    try:
        for hook in webhooks:
            r = requests.post(hook, json={"embeds": [embed]}, timeout=10)
            if not r.ok:
                print(f"[in_game_truth] discord {r.status_code}: {r.text[:200]}", file=sys.stderr)
    except Exception as exc:
        print(f"[in_game_truth] discord failed: {exc}", file=sys.stderr)


def _request_json(url: str, *, params: dict | None = None) -> dict | list | None:
    try:
        r = requests.get(url, params=params, headers=UA, timeout=TIMEOUT)
        if not r.ok:
            return None
        return r.json()
    except Exception:
        return None


def _actual_start_ts(feed: dict, fallback_ts: int | None) -> int | None:
    plays = (((feed.get("liveData") or {}).get("plays") or {}).get("allPlays") or [])
    starts: list[int] = []
    for play in plays:
        about = play.get("about") or {}
        ts = _to_ts(about.get("startTime") or about.get("endTime") or play.get("playEndTime"))
        if ts is not None:
            starts.append(ts)
    if starts:
        return min(starts)
    return fallback_ts


def fetch_game_state(game: dict) -> tuple[GameState | None, str]:
    feed = _request_json(STATS_FEED.format(game_pk=game["gamePk"]))
    if not isinstance(feed, dict):
        return None, "no MLB live feed"

    status = str(((feed.get("gameData") or {}).get("status") or {}).get("detailedState") or game.get("status") or "")
    linescore = (feed.get("liveData") or {}).get("linescore") or {}
    teams = linescore.get("teams") or {}
    plays = (((feed.get("liveData") or {}).get("plays") or {}).get("allPlays") or [])
    last_play = plays[-1] if plays else {}
    about = last_play.get("about") or {}

    inning = int(linescore.get("currentInning") or about.get("inning") or 0)
    half = str(linescore.get("inningHalf") or about.get("halfInning") or "").lower()
    try:
        home_score = int((teams.get("home") or {}).get("runs") or 0)
        away_score = int((teams.get("away") or {}).get("runs") or 0)
    except Exception:
        home_score = away_score = 0

    at_bat_number = 0
    if plays:
        try:
            at_bat_number = int(about.get("atBatIndex", len(plays) - 1)) + 1
        except Exception:
            at_bat_number = len(plays)

    fallback_ts = _to_ts(game.get("game_dt_utc"))
    start_ts = _actual_start_ts(feed, fallback_ts)
    if not start_ts:
        return None, "game has no actual start timestamp yet"
    elapsed_min = (_now_utc().timestamp() - start_ts) / 60.0

    return GameState(
        game_pk=int(game["gamePk"]),
        status=status,
        inning=inning,
        half=half,
        home_score=home_score,
        away_score=away_score,
        live_at_bat_number=at_bat_number,
        elapsed_min=float(elapsed_min),
        home_abbr=str(game["home_abbr"]).upper(),
        away_abbr=str(game["away_abbr"]).upper(),
    ), ""


def fetch_statcast_wp(target: date, *, max_age_sec: int = 300) -> dict[int, StatcastWp]:
    cache_key = target.isoformat()
    cached = _STATCAST_CACHE.get(cache_key)
    now = time.time()
    if cached and now - cached[0] <= max_age_sec:
        return cached[1]

    try:
        import pybaseball as pyb
    except Exception as exc:
        print(f"[in_game_truth] pybaseball unavailable: {exc}", file=sys.stderr)
        _STATCAST_CACHE[cache_key] = (now, {})
        return {}

    try:
        df = pyb.statcast(start_dt=target.isoformat(), end_dt=target.isoformat(), verbose=False)
    except Exception as exc:
        print(f"[in_game_truth] statcast fetch failed: {exc}", file=sys.stderr)
        _STATCAST_CACHE[cache_key] = (now, {})
        return {}
    if df is None or df.empty:
        _STATCAST_CACHE[cache_key] = (now, {})
        return {}

    need = ["game_pk", "at_bat_number", "pitch_number", "home_win_exp"]
    missing = [c for c in need if c not in df.columns]
    if missing:
        print(f"[in_game_truth] statcast missing columns: {missing}", file=sys.stderr)
        _STATCAST_CACHE[cache_key] = (now, {})
        return {}

    work = df[need].dropna(subset=["game_pk", "at_bat_number", "pitch_number", "home_win_exp"]).copy()
    if work.empty:
        return {}
    work["game_pk"] = work["game_pk"].astype(int)
    work["at_bat_number"] = pd.to_numeric(work["at_bat_number"], errors="coerce")
    work["pitch_number"] = pd.to_numeric(work["pitch_number"], errors="coerce")
    work["home_win_exp"] = pd.to_numeric(work["home_win_exp"], errors="coerce")
    work = work.dropna(subset=["at_bat_number", "pitch_number", "home_win_exp"])
    work = work.sort_values(["game_pk", "at_bat_number", "pitch_number"])

    out: dict[int, StatcastWp] = {}
    for game_pk, grp in work.groupby("game_pk", sort=False):
        row = grp.iloc[-1]
        out[int(game_pk)] = StatcastWp(
            game_pk=int(game_pk),
            at_bat_number=int(row["at_bat_number"]),
            pitch_number=int(row["pitch_number"]),
            home_wp=float(row["home_win_exp"]),
        )
    _STATCAST_CACHE[cache_key] = (now, out)
    return out


def _best_book_prices(token_id: str) -> tuple[float | None, float | None]:
    data = _request_json(f"{CLOB}/book", params={"token_id": token_id})
    if not isinstance(data, dict):
        return None, None
    bids = [_safe_float(x.get("price")) for x in data.get("bids", []) if isinstance(x, dict)]
    asks = [_safe_float(x.get("price")) for x in data.get("asks", []) if isinstance(x, dict)]
    bids = [x for x in bids if x is not None]
    asks = [x for x in asks if x is not None]
    bid = max(bids) if bids else None
    ask = min(asks) if asks else None
    return bid, ask


def _midpoint(token_id: str) -> float | None:
    data = _request_json(f"{CLOB}/midpoint", params={"token_id": token_id})
    if not isinstance(data, dict):
        return None
    return _safe_float(data.get("mid"))


def side_quotes(pm: dict) -> list[SideQuote]:
    rows: list[SideQuote] = []
    for side, token_key in [("home", "token_home"), ("away", "token_away")]:
        token = str(pm.get(token_key) or "").split(".")[0]
        if not token:
            continue
        bid, ask = _best_book_prices(token)
        mid = _midpoint(token)
        rows.append(SideQuote(side=side, token_id=token, bid=bid, ask=ask, mid=mid))
    return rows


def _pm_url(pm: dict | None) -> str | None:
    slug = str((pm or {}).get("slug") or "").strip()
    return f"https://polymarket.com/event/{slug}" if slug else None


def _load_done_tokens(target: str, *, include_signals: bool) -> set[str]:
    done: set[str] = set()
    paths = [LIVE_CSV]
    if include_signals:
        paths.append(SIGNAL_CSV)
    for path in paths:
        if not path.exists() or path.stat().st_size == 0:
            continue
        try:
            df = pd.read_csv(path)
        except Exception:
            continue
        if "game_date" not in df.columns or "token_id" not in df.columns:
            continue
        df = df[df["game_date"].astype(str) == target]
        if path == LIVE_CSV and "matched" in df.columns:
            df = df[df["matched"].astype(str).str.lower().isin({"1", "true", "yes"})]
        elif path == SIGNAL_CSV and "mode" in df.columns:
            df = df[df["mode"].astype(str) == "signal"]
        done.update(df["token_id"].astype(str).str.split(".").str[0].tolist())
    return done


def _append_rows(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    write_header = not path.exists() or path.stat().st_size == 0
    fields = list(rows[0].keys())
    if path.exists() and path.stat().st_size > 0:
        try:
            with path.open(newline="") as f:
                existing = csv.DictReader(f).fieldnames
            if existing:
                fields = existing
        except Exception:
            pass
    with path.open("a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        if write_header:
            writer.writeheader()
        writer.writerows(rows)


def _import_clob():
    wx_site = "/opt/wx-paper-trade/.venv/lib/python3.11/site-packages"
    if wx_site not in sys.path:
        sys.path.insert(0, wx_site)
    from py_clob_client_v2 import Side
    from py_clob_client_v2.client import ClobClient
    from py_clob_client_v2.clob_types import (
        ApiCreds,
        AssetType,
        BalanceAllowanceParams,
        OrderArgs,
        OrderType,
        PartialCreateOrderOptions,
    )

    return {
        "Side": Side,
        "ClobClient": ClobClient,
        "ApiCreds": ApiCreds,
        "AssetType": AssetType,
        "BalanceAllowanceParams": BalanceAllowanceParams,
        "OrderArgs": OrderArgs,
        "OrderType": OrderType,
        "PartialCreateOrderOptions": PartialCreateOrderOptions,
    }


def _require_env(name: str) -> str:
    val = os.environ.get(name, "").strip()
    if not val:
        raise RuntimeError(f"missing required env {name}")
    return val


def make_client():
    mod = _import_clob()
    creds = mod["ApiCreds"](
        api_key=_require_env("POLYMARKET_API_KEY"),
        api_secret=_require_env("POLYMARKET_API_SECRET"),
        api_passphrase=_require_env("POLYMARKET_PASSPHRASE"),
    )
    return mod["ClobClient"](
        host=CLOB,
        chain_id=137,
        key=_require_env("POLYMARKET_PRIVATE_KEY"),
        funder=_require_env("POLYMARKET_FUNDER"),
        creds=creds,
        signature_type=1,
    )


def get_usdc(client) -> float:
    mod = _import_clob()
    params = mod["BalanceAllowanceParams"](asset_type=mod["AssetType"].COLLATERAL)
    bal = client.get_balance_allowance(params)
    return int(bal.get("balance", "0")) / 1e6


def quantize_order(ask: float) -> tuple[float, int, float]:
    price = round(ask + ASK_BUFFER, 2)
    size = max(1, math.ceil(1.00 / price))
    notional = round(price * size, 2)
    return price, size, notional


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


def _side_score_diff(state: GameState, side: str) -> int:
    if side == "home":
        return state.home_score - state.away_score
    return state.away_score - state.home_score


def _side_truth(wp: StatcastWp, side: str) -> float:
    return wp.home_wp if side == "home" else 1.0 - wp.home_wp


def eligible_signal(
    *,
    state: GameState,
    wp: StatcastWp,
    quote: SideQuote,
    args: argparse.Namespace,
) -> tuple[dict | None, str]:
    if state.status not in ACTIVE_STATUSES:
        return None, f"status={state.status}"
    if state.inning <= 0:
        return None, "inning unavailable"
    if state.inning > args.max_inning:
        return None, f"inning {state.inning} > {args.max_inning}"
    if not (0 <= state.elapsed_min <= args.max_elapsed_min):
        return None, f"elapsed {state.elapsed_min:.1f}m outside window"
    if wp.at_bat_number + args.max_statcast_ab_lag < state.live_at_bat_number:
        return None, (
            f"statcast lag: ab {wp.at_bat_number} vs live {state.live_at_bat_number}"
        )
    if quote.ask is None:
        return None, "no ask"
    if not (args.min_ask <= quote.ask <= args.max_ask):
        return None, f"ask {quote.ask:.3f} outside [{args.min_ask:.2f},{args.max_ask:.2f}]"
    side_diff = _side_score_diff(state, quote.side)
    if side_diff < args.min_side_score_diff:
        return None, f"side score diff {side_diff} < {args.min_side_score_diff}"

    truth = _side_truth(wp, quote.side)
    ask_edge = truth - quote.ask
    limit_price, size, notional = quantize_order(quote.ask)
    limit_edge = truth - limit_price
    if ask_edge < args.min_edge:
        return None, f"ask edge {ask_edge:+.3f} < {args.min_edge:+.3f}"
    if limit_edge < args.min_limit_edge:
        return None, f"limit edge {limit_edge:+.3f} < {args.min_limit_edge:+.3f}"
    if notional > args.max_notional_per_pos:
        return None, f"notional ${notional:.2f} > ${args.max_notional_per_pos:.2f}"

    return {
        "truth": truth,
        "ask_edge": ask_edge,
        "limit_edge": limit_edge,
        "limit_price": limit_price,
        "size": size,
        "notional": notional,
        "side_score_diff": side_diff,
    }, ""


def execute_order(client, token_id: str, price: float, size: int) -> tuple[dict, str, tuple[float, float] | None]:
    mod = _import_clob()
    try:
        resp = client.create_and_post_order(
            order_args=mod["OrderArgs"](
                token_id=str(token_id),
                price=float(price),
                side=mod["Side"].BUY,
                size=float(size),
            ),
            options=mod["PartialCreateOrderOptions"](tick_size="0.01"),
            order_type=mod["OrderType"].FAK,
        )
        fill = _matched_fill(resp)
        if fill is None:
            return {"resp": resp}, f"unfilled status={resp.get('status', 'missing')}", None
        return {"resp": resp}, "", fill
    except Exception as exc:
        return {"error": f"{type(exc).__name__}: {exc}"}, f"{type(exc).__name__}: {exc}", None


def _game_dt_utc(game: dict) -> datetime | None:
    raw = game.get("game_dt_utc")
    if not raw:
        return None
    try:
        ts = pd.Timestamp(raw)
        if ts.tzinfo is None:
            ts = ts.tz_localize(timezone.utc)
        else:
            ts = ts.tz_convert(timezone.utc)
        return ts.to_pydatetime()
    except Exception:
        return None


def scan_once(args: argparse.Namespace, *, client=None) -> dict:
    pt.load_env()
    target = date.fromisoformat(args.date)
    games = pt.fetch_today_schedule(target)
    done_tokens = _load_done_tokens(args.date, include_signals=not args.execute)

    signals: list[dict] = []
    live_rows: list[dict] = []
    skipped: list[str] = []
    active_states: list[tuple[dict, GameState]] = []
    active_seen = 0
    future_seen = 0
    terminal_seen = 0

    for game in games:
        status = str(game.get("status") or "")
        if status in TERMINAL_STATUSES:
            terminal_seen += 1
            continue
        game_dt = _game_dt_utc(game)
        if status not in ACTIVE_STATUSES and game_dt is not None and game_dt > _now_utc():
            future_seen += 1
            continue
        state, state_reason = fetch_game_state(game)
        if state is None:
            skipped.append(f"{game['away_abbr']}@{game['home_abbr']}: {state_reason}")
            continue
        if state.status in ACTIVE_STATUSES:
            active_seen += 1
            active_states.append((game, state))
            continue
        if state.status in TERMINAL_STATUSES:
            terminal_seen += 1
            continue
        if args.verbose:
            skipped.append(f"{game['away_abbr']}@{game['home_abbr']}: status={state.status}")

    wp_by_game = (
        fetch_statcast_wp(target, max_age_sec=args.statcast_refresh_sec)
        if active_states else {}
    )

    for game, state in active_states:
        wp = wp_by_game.get(int(game["gamePk"]))
        if wp is None:
            skipped.append(f"{game['away_abbr']}@{game['home_abbr']}: no Statcast win-exp yet")
            continue

        pm = pt.fetch_pm_price(state.home_abbr, state.away_abbr, game["official_date"])
        if not pm:
            skipped.append(f"{game['away_abbr']}@{game['home_abbr']}: no PM market")
            continue
        pm_url = _pm_url(pm)

        for quote in side_quotes(pm):
            if quote.token_id in done_tokens:
                continue
            decision, reason = eligible_signal(state=state, wp=wp, quote=quote, args=args)
            if decision is None:
                if args.verbose:
                    skipped.append(f"{game['away_abbr']}@{game['home_abbr']} {quote.side}: {reason}")
                continue

            matchup = f"{game['away_abbr']}@{game['home_abbr']}"
            team = state.home_abbr if quote.side == "home" else state.away_abbr
            ts = _now_utc().isoformat(timespec="seconds")
            base_row = {
                "ts_utc": ts,
                "mode": "live" if args.execute else "signal",
                "strategy": "IG_TRUTH_075",
                "game_date": args.date,
                "gamePk": int(game["gamePk"]),
                "matchup": matchup,
                "side": quote.side,
                "team": team,
                "token_id": quote.token_id,
                "status": state.status,
                "inning": state.inning,
                "half": state.half,
                "home_score": state.home_score,
                "away_score": state.away_score,
                "side_score_diff": decision["side_score_diff"],
                "elapsed_min": round(state.elapsed_min, 2),
                "statcast_at_bat": wp.at_bat_number,
                "live_at_bat": state.live_at_bat_number,
                "truth": round(decision["truth"], 4),
                "mid": None if quote.mid is None else round(quote.mid, 4),
                "bid": None if quote.bid is None else round(quote.bid, 4),
                "ask": round(quote.ask, 4),
                "ask_edge": round(decision["ask_edge"], 4),
                "limit_edge": round(decision["limit_edge"], 4),
                "limit_price": decision["limit_price"],
                "size": decision["size"],
                "notional_usd": decision["notional"],
                "pm_url": pm_url or "",
                "result": "",
                "error": "",
                "matched": False,
            }

            title = f"IG Truth signal · BUY {team} {quote.side.upper()}"
            desc = (
                f"`{matchup}` · `{state.status}` · inning `{state.inning} {state.half}`\n"
                f"score `{state.away_abbr} {state.away_score} - {state.home_score} {state.home_abbr}` · "
                f"side_diff `{decision['side_score_diff']}`\n"
                f"truth `{decision['truth']:.3f}` · ask `{quote.ask:.3f}` · "
                f"ask_edge `{decision['ask_edge']:+.3f}` · limit `${decision['limit_price']:.2f}`\n"
                f"size `{decision['size']}` · notional `${decision['notional']:.2f}` · "
                f"Statcast AB `{wp.at_bat_number}` / live AB `{state.live_at_bat_number}`"
            )

            if not args.execute:
                print(f"[SIGNAL] {matchup} BUY {team} ask={quote.ask:.3f} edge={decision['ask_edge']:+.3f}", file=sys.stderr)
                signals.append(base_row)
                discord_post(
                    title,
                    desc + "\n\nSIGNAL ONLY - no order placed",
                    color=0x3498DB,
                    url=pm_url,
                    signal=True,
                )
                done_tokens.add(quote.token_id)
                continue

            if client is None:
                raise RuntimeError("execute requested without CLOB client")
            bal_now = get_usdc(client)
            if args.spent_today + decision["notional"] > args.max_daily_spend:
                base_row["error"] = f"daily spend cap ${args.max_daily_spend:.2f}"
            elif bal_now - decision["notional"] < args.min_wallet_reserve:
                base_row["error"] = (
                    f"reserve block: bal ${bal_now:.2f} - ${decision['notional']:.2f} "
                    f"< ${args.min_wallet_reserve:.2f}"
                )
            else:
                result, err, fill = execute_order(
                    client, quote.token_id, decision["limit_price"], decision["size"]
                )
                base_row["result"] = json.dumps(result, default=str)[:1500]
                base_row["error"] = err
                if fill is not None:
                    base_row["matched"] = True
                    args.spent_today += float(fill[1])
                    discord_post(
                        f"LIVE FILLED · BUY {team}",
                        desc + f"\nfilled `${fill[1]:.2f}` / `{fill[0]:.4f}` shares",
                        color=0x2ECC71,
                        url=pm_url,
                        signal=True,
                    )
                    done_tokens.add(quote.token_id)
                else:
                    discord_post(
                        f"LIVE FAILED · BUY {team}",
                        desc + f"\n```{err[:500]}```",
                        color=0xE74C3C,
                        url=pm_url,
                        signal=True,
                    )
            live_rows.append(base_row)
            time.sleep(PAUSE_SECONDS)

    _append_rows(SIGNAL_CSV, signals)
    _append_rows(LIVE_CSV, live_rows)

    return {
        "games": len(games),
        "active": active_seen,
        "future": future_seen,
        "terminal": terminal_seen,
        "statcast_games": len(wp_by_game),
        "signals": len(signals),
        "live_attempts": len(live_rows),
        "skipped": skipped,
    }


def has_day_work_remaining(target: date) -> bool:
    games = pt.fetch_today_schedule(target)
    if not games:
        return False
    now = _now_utc()
    for game in games:
        status = str(game.get("status") or "")
        if status in ACTIVE_STATUSES:
            return True
        if status not in TERMINAL_STATUSES:
            try:
                game_dt = pd.Timestamp(game.get("game_dt_utc")).to_pydatetime()
                if game_dt.tzinfo is None:
                    game_dt = game_dt.replace(tzinfo=timezone.utc)
                if game_dt > now - timedelta(minutes=30):
                    return True
            except Exception:
                return True
    return False


def parse_args(argv=None) -> argparse.Namespace:
    ap = argparse.ArgumentParser()
    ap.add_argument("--date", default=_default_slate_date().isoformat())
    ap.add_argument("--loop", action="store_true")
    ap.add_argument("--scan-interval-sec", type=int, default=90)
    ap.add_argument("--statcast-refresh-sec", type=int, default=300)
    ap.add_argument("--max-runtime-hours", type=float, default=18.0)
    ap.add_argument("--execute", action="store_true", help="Place real orders if MLB_IG_EXECUTE=1.")
    ap.add_argument("--verbose", action="store_true")
    ap.add_argument("--min-ask", type=float, default=DEFAULT_MIN_ASK)
    ap.add_argument("--max-ask", type=float, default=DEFAULT_MAX_ASK)
    ap.add_argument("--min-edge", type=float, default=DEFAULT_MIN_EDGE)
    ap.add_argument("--min-limit-edge", type=float, default=DEFAULT_MIN_LIMIT_EDGE)
    ap.add_argument("--max-inning", type=int, default=DEFAULT_MAX_INNING)
    ap.add_argument("--max-elapsed-min", type=float, default=150.0)
    ap.add_argument("--min-side-score-diff", type=int, default=DEFAULT_MAX_TRAIL)
    ap.add_argument("--max-statcast-ab-lag", type=int, default=DEFAULT_MAX_STATCAST_AB_LAG)
    ap.add_argument("--max-notional-per-pos", type=float, default=MAX_NOTIONAL_PER_POS)
    ap.add_argument("--max-daily-spend", type=float, default=MAX_DAILY_SPEND)
    ap.add_argument("--min-wallet-reserve", type=float, default=MIN_WALLET_RESERVE)
    args = ap.parse_args(argv)
    args.spent_today = 0.0
    return args


def main(argv=None) -> int:
    args = parse_args(argv)
    env_execute = os.environ.get("MLB_IG_EXECUTE", "0") == "1"
    sport_kill = os.environ.get("MLB_DISABLE_AUTOTRADE", "0") == "1"
    variant_kill = os.environ.get("MLB_DISABLE_IG_AUTOTRADE", "1") == "1"
    if args.execute and not env_execute:
        print("[in_game_truth] --execute requested but MLB_IG_EXECUTE!=1; running signal-only", file=sys.stderr)
        args.execute = False
    if args.execute and (sport_kill or variant_kill):
        print("[in_game_truth] execution disabled by MLB_DISABLE_AUTOTRADE or MLB_DISABLE_IG_AUTOTRADE; signal-only", file=sys.stderr)
        args.execute = False

    client = None
    if args.execute:
        client = make_client()
        bal = get_usdc(client)
        print(f"[in_game_truth] LIVE execution enabled; USDC=${bal:.2f}", file=sys.stderr)
    else:
        print("[in_game_truth] signal-only mode", file=sys.stderr)

    started = _now_utc()
    target = date.fromisoformat(args.date)
    while True:
        summary = scan_once(args, client=client)
        print(f"[in_game_truth] {args.date} summary {summary}", file=sys.stderr, flush=True)
        if not args.loop:
            break
        if (_now_utc() - started).total_seconds() > args.max_runtime_hours * 3600:
            print("[in_game_truth] max runtime reached; exiting", file=sys.stderr)
            break
        if not has_day_work_remaining(target):
            print("[in_game_truth] no active/future work remaining; exiting", file=sys.stderr)
            break
        time.sleep(max(15, int(args.scan_interval_sec)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
