#!/usr/bin/env python3
"""CS2 favorite-calibration strategy.

This is a paper-only strategy around the empirical CS2 finding that
Polymarket favorites have recently resolved above their pre-start prices.

Core rule:
  1. Fit a rolling logistic calibration on recent PM-listed CS2 matches:
       p_cal_fav = sigmoid(intercept + gamma * logit(favorite_price))
  2. Only trade when gamma confirms a favorite-underpricing regime.
  3. Buy the favorite when p_cal_fav - executable_favorite_ask >= threshold.

Historical backtests use the stored pre-start token prices. Live scans use
current CLOB best asks and only log/post paper signals.

Usage:
  python3 cs2/scripts/favorite_strategy.py backtest
  python3 cs2/scripts/favorite_strategy.py scan --hours-ahead 168 --no-discord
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
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import requests
from scipy.optimize import minimize
from scipy.special import expit, logit

ROOT = Path(__file__).resolve().parent.parent
REPO_ROOT = ROOT.parent
DATA = ROOT / "data" / "historical"
FEATURES_PATH = DATA / "pm_universe_features.parquet"
STRATEGY_REPORT = DATA / "favorite_strategy_report.json"
PAPER_CSV = ROOT / "data" / "paper_trades.csv"
LOG_PATH = DATA / "favorite_strategy.log"
ALERT_STATE_PATH = ROOT / "data" / "favorite_strategy_alert_state.json"

for cand in (REPO_ROOT / "shared", Path("/opt/shared")):
    if cand.exists() and str(cand) not in sys.path:
        sys.path.insert(0, str(cand))
        break
try:
    from clob import fetch_orderbook, best_ask  # type: ignore
except Exception:  # pragma: no cover - local fallback for standalone runs.
    fetch_orderbook = None  # type: ignore
    best_ask = None  # type: ignore

if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
try:
    from cs2.scripts.fetch_polymarket import (  # type: ignore  # noqa: E402
        event_is_match_like,
        extract_match_market,
        parse_jsonish,
        to_unix,
    )
except ModuleNotFoundError:
    scripts_dir = ROOT / "scripts"
    if str(scripts_dir) not in sys.path:
        sys.path.insert(0, str(scripts_dir))
    from fetch_polymarket import (  # type: ignore  # noqa: E402
        event_is_match_like,
        extract_match_market,
        parse_jsonish,
        to_unix,
    )

GAMMA = "https://gamma-api.polymarket.com"
UA = {"User-Agent": "polymarket-more-research/0.1 (cs2-favorite-strategy)"}
TIMEOUT = 20
EPS = 1e-9

DEFAULT_LOOKBACK_DAYS = 60
DEFAULT_THRESHOLD = 0.02
DEFAULT_PRICE_MIN = 0.75
DEFAULT_PRICE_MAX = 0.90
DEFAULT_MIN_CAL_ROWS = 500
DEFAULT_MIN_GAMMA = 1.05
DEFAULT_STAKE = 1.0
DEFAULT_DEPTH_FRACTION = 0.25
DEFAULT_HOURS_AHEAD = 168
TAGS = ("counter-strike-2", "esports")


@dataclass
class Calibration:
    intercept: float
    gamma: float
    n_rows: int
    train_start: pd.Timestamp
    train_end: pd.Timestamp


def log(msg: str) -> None:
    line = f"{datetime.now(timezone.utc).isoformat(timespec='seconds')} {msg}"
    print(line, flush=True)
    LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
    with LOG_PATH.open("a") as f:
        f.write(line + "\n")


def load_env() -> None:
    env_path = ROOT / ".env"
    if not env_path.exists():
        return
    for line in env_path.read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        os.environ.setdefault(k.strip(), v.strip().strip('"').strip("'"))


def load_features() -> pd.DataFrame:
    if not FEATURES_PATH.exists():
        raise SystemExit(
            f"missing {FEATURES_PATH}; run "
            "python3 cs2/scripts/pm_universe_eval.py --price-buffer-sec 60 first"
        )
    df = pd.read_parquet(FEATURES_PATH).copy()
    df["match_date"] = pd.to_datetime(df["match_date"], utc=True)
    if "p_pm_favorite" not in df.columns:
        if "p_pm_team2" not in df.columns:
            raise SystemExit("features file is stale; rerun pm_universe_eval.py after the two-token patch")
        df["p_pm_favorite"] = np.maximum(df["p_pm_team1"], df["p_pm_team2"])
    if "favorite_won" not in df.columns:
        df["favorite_is_team1"] = (df["p_pm_team1"] >= df["p_pm_team2"]).astype(int)
        df["favorite_won"] = np.where(
            df["favorite_is_team1"] == 1,
            df["team1_won"],
            1 - df["team1_won"],
        ).astype(int)
    return df.sort_values(["match_date", "event_slug"]).reset_index(drop=True)


def _logloss(p: np.ndarray, y: np.ndarray) -> float:
    p = np.clip(p, EPS, 1 - EPS)
    return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))


def fit_calibration(frame: pd.DataFrame) -> Calibration:
    if frame.empty:
        raise ValueError("empty calibration frame")
    x = logit(np.clip(frame["p_pm_favorite"].to_numpy(float), EPS, 1 - EPS))
    y = frame["favorite_won"].to_numpy(float)

    def loss(theta: np.ndarray) -> float:
        return _logloss(expit(theta[0] + theta[1] * x), y)

    res = minimize(loss, x0=np.array([0.0, 1.0]), method="Nelder-Mead", options={"maxiter": 5000})
    return Calibration(
        intercept=float(res.x[0]),
        gamma=float(res.x[1]),
        n_rows=int(len(frame)),
        train_start=pd.Timestamp(frame["match_date"].min()),
        train_end=pd.Timestamp(frame["match_date"].max()),
    )


def score_price(cal: Calibration, favorite_price: float) -> tuple[float, float]:
    p_cal = float(expit(cal.intercept + cal.gamma * logit(np.clip(favorite_price, EPS, 1 - EPS))))
    return p_cal, p_cal - favorite_price


def rolling_calibration(
    df: pd.DataFrame,
    *,
    asof: pd.Timestamp,
    lookback_days: int,
    min_cal_rows: int,
) -> Calibration | None:
    lo = asof - pd.Timedelta(days=lookback_days)
    train = df[(df["match_date"] < asof) & (df["match_date"] >= lo)].copy()
    if len(train) < min_cal_rows:
        return None
    return fit_calibration(train)


def decision_reason(
    *,
    cal: Calibration | None,
    edge: float | None,
    favorite_price: float | None,
    threshold: float,
    price_min: float,
    price_max: float,
    min_gamma: float,
) -> tuple[str, str]:
    if cal is None:
        return "PASS", "not enough rolling calibration rows"
    if cal.gamma < min_gamma:
        return "PASS", f"gamma {cal.gamma:.3f} < {min_gamma:.3f}"
    if favorite_price is None:
        return "PASS", "missing favorite ask"
    if favorite_price < price_min or favorite_price > price_max:
        return "PASS", f"favorite ask {favorite_price:.3f} outside [{price_min:.2f}, {price_max:.2f}]"
    if edge is None or edge < threshold:
        e = "NA" if edge is None else f"{edge:+.3f}"
        return "PASS", f"edge {e} < {threshold:.3f}"
    return "BET", "favorite calibration edge"


def simulate_rows(
    frame: pd.DataFrame,
    *,
    threshold: float,
    price_min: float,
    price_max: float,
) -> dict[str, Any]:
    if frame.empty:
        return {
            "bets": 0,
            "wins": 0,
            "win_rate": None,
            "pnl": 0.0,
            "roi": None,
            "avg_price": None,
        }
    mask = (
        (frame["decision"] == "BET")
        & (frame["edge"] >= threshold)
        & (frame["p_pm_favorite"] >= price_min)
        & (frame["p_pm_favorite"] <= price_max)
    )
    bets = frame[mask].copy()
    if bets.empty:
        return {
            "bets": 0,
            "wins": 0,
            "win_rate": None,
            "pnl": 0.0,
            "roi": None,
            "avg_price": None,
        }
    pnl = np.where(
        bets["favorite_won"].astype(int).to_numpy() == 1,
        1.0 / bets["p_pm_favorite"].to_numpy(float) - 1.0,
        -1.0,
    )
    wins = int(bets["favorite_won"].sum())
    return {
        "bets": int(len(bets)),
        "wins": wins,
        "win_rate": float(wins / len(bets)),
        "pnl": float(pnl.sum()),
        "roi": float(pnl.mean()),
        "avg_price": float(bets["p_pm_favorite"].mean()),
    }


def rolling_backtest(
    df: pd.DataFrame,
    *,
    lookback_days: int,
    min_cal_rows: int,
    min_gamma: float,
    threshold: float,
    price_min: float,
    price_max: float,
    start_month: str,
    end_month: str | None,
) -> dict[str, Any]:
    start = pd.Period(start_month, freq="M")
    if end_month:
        end = pd.Period(end_month, freq="M")
    else:
        end = pd.Period(df["match_date"].max().strftime("%Y-%m"), freq="M")
    scored_parts: list[pd.DataFrame] = []
    months: list[dict[str, Any]] = []

    for period in pd.period_range(start, end, freq="M"):
        month_start = period.to_timestamp().tz_localize("UTC")
        month_end = (period + 1).to_timestamp().tz_localize("UTC")
        test = df[(df["match_date"] >= month_start) & (df["match_date"] < month_end)].copy()
        if test.empty:
            continue
        cal = rolling_calibration(
            df,
            asof=month_start,
            lookback_days=lookback_days,
            min_cal_rows=min_cal_rows,
        )
        if cal is None:
            test["p_cal_favorite"] = np.nan
            test["edge"] = np.nan
            test["decision"] = "PASS"
            gamma = np.nan
            intercept = np.nan
            reason = "not enough rolling calibration rows"
        else:
            favp = test["p_pm_favorite"].to_numpy(float)
            test["p_cal_favorite"] = expit(
                cal.intercept + cal.gamma * logit(np.clip(favp, EPS, 1 - EPS))
            )
            test["edge"] = test["p_cal_favorite"] - test["p_pm_favorite"]
            gamma = cal.gamma
            intercept = cal.intercept
            if cal.gamma < min_gamma:
                test["decision"] = "PASS"
                reason = f"gamma {cal.gamma:.3f} < {min_gamma:.3f}"
            else:
                test["decision"] = np.where(
                    (test["edge"] >= threshold)
                    & (test["p_pm_favorite"] >= price_min)
                    & (test["p_pm_favorite"] <= price_max),
                    "BET",
                    "PASS",
                )
                reason = "scored"
        sim = simulate_rows(test, threshold=threshold, price_min=price_min, price_max=price_max)
        months.append({
            "month": str(period),
            "rows": int(len(test)),
            "cal_rows": None if cal is None else cal.n_rows,
            "intercept": None if cal is None else float(intercept),
            "gamma": None if cal is None or math.isnan(gamma) else float(gamma),
            "reason": reason,
            **sim,
        })
        scored_parts.append(test)

    scored = pd.concat(scored_parts, ignore_index=True) if scored_parts else pd.DataFrame()
    overall = simulate_rows(scored, threshold=threshold, price_min=price_min, price_max=price_max)
    report = {
        "policy": {
            "name": "cs2_favorite_calibration_v1",
            "lookback_days": lookback_days,
            "min_cal_rows": min_cal_rows,
            "min_gamma": min_gamma,
            "threshold": threshold,
            "price_min": price_min,
            "price_max": price_max,
            "stake": "$1 historical notional per bet",
            "price_source": "historical pre-start last-trade style token prices",
        },
        "date_min": str(df["match_date"].min()),
        "date_max": str(df["match_date"].max()),
        "months": months,
        "summary": overall,
    }
    STRATEGY_REPORT.write_text(json.dumps(report, indent=2))
    return report


def fetch_upcoming_events(hours_ahead: int) -> list[dict[str, Any]]:
    now = datetime.now(timezone.utc)
    cutoff = now + timedelta(hours=hours_ahead)
    sess = requests.Session()
    events: dict[str, dict[str, Any]] = {}

    for tag in TAGS:
        offset = 0
        while offset <= 1000:
            try:
                r = sess.get(
                    f"{GAMMA}/events",
                    params={
                        "tag_slug": tag,
                        "closed": "false",
                        "limit": 100,
                        "offset": offset,
                        "order": "startDate",
                        "ascending": "true",
                    },
                    headers=UA,
                    timeout=TIMEOUT,
                )
                r.raise_for_status()
                batch = r.json()
            except Exception as exc:
                log(f"gamma fetch failed tag={tag} offset={offset}: {exc}")
                break
            if isinstance(batch, dict):
                batch = batch.get("events") or batch.get("data") or []
            if not batch:
                break
            for ev in batch:
                slug = ev.get("slug") or ""
                if slug in events:
                    continue
                if not event_is_match_like(ev):
                    continue
                market = extract_match_market(ev)
                if not market:
                    continue
                if bool(market.get("closed")):
                    continue
                if market.get("active") is False:
                    continue
                gst_raw = market.get("gameStartTime")
                if not gst_raw:
                    continue
                try:
                    gst_unix = to_unix(gst_raw)
                    gst_dt = datetime.fromtimestamp(gst_unix, tz=timezone.utc)
                except Exception:
                    continue
                if gst_dt < now - timedelta(minutes=15):
                    continue
                if gst_dt > cutoff:
                    continue
                outcomes = parse_jsonish(market.get("outcomes")) or []
                tokens = parse_jsonish(market.get("clobTokenIds")) or []
                if len(outcomes) != 2 or len(tokens) < 2:
                    continue
                events[slug] = {
                    "slug": slug,
                    "title": ev.get("title") or market.get("question") or slug,
                    "url": f"https://polymarket.com/event/{slug}",
                    "gst_dt": gst_dt,
                    "gst_unix": gst_unix,
                    "outcomes": [str(outcomes[0]), str(outcomes[1])],
                    "tokens": [str(tokens[0]), str(tokens[1])],
                    "volume": float(ev.get("volume") or market.get("volumeNum") or 0.0),
                }
            if len(batch) < 100:
                break
            offset += 100
    return sorted(events.values(), key=lambda x: (x["gst_dt"], x["slug"]))


def _fallback_orderbook(token_id: str) -> dict | None:
    try:
        r = requests.get(
            "https://clob.polymarket.com/book",
            params={"token_id": token_id},
            headers=UA,
            timeout=TIMEOUT,
        )
        if not r.ok:
            return None
        return {"bids": r.json().get("bids", []), "asks": r.json().get("asks", [])}
    except Exception:
        return None


def _fallback_best_ask(book: dict, depth_budget_cents: int = 3) -> tuple[float, float] | None:
    asks = book.get("asks", [])
    if not asks:
        return None
    asks = sorted(asks, key=lambda x: float(x.get("price", 1.0)))
    best = float(asks[0].get("price", 1.0))
    cutoff = best + depth_budget_cents / 100.0
    depth = 0.0
    for row in asks:
        price = float(row.get("price", 1.0))
        if price > cutoff:
            break
        depth += price * float(row.get("size", 0.0))
    return best, depth


def read_orderbook(token_id: str, depth_budget_cents: int = 3) -> tuple[float, float] | None:
    book = fetch_orderbook(token_id) if fetch_orderbook else _fallback_orderbook(token_id)
    if not book:
        return None
    fn = best_ask if best_ask else _fallback_best_ask
    return fn(book, depth_budget_cents=depth_budget_cents)


def stake_for_signal(stake: float, depth_usd: float, depth_fraction: float) -> float:
    if depth_usd <= 0:
        return 0.0
    return round(max(0.0, min(stake, depth_usd * depth_fraction)), 4)


def signal_key(row: dict[str, Any]) -> str:
    return "|".join([
        "cs2_favorite_calibration_v1",
        str(row.get("slug") or ""),
        str(row.get("favorite_token") or ""),
        str(row.get("decision") or ""),
    ])


def load_alert_state(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {"sent": {}}
    try:
        state = json.loads(path.read_text())
        if not isinstance(state, dict):
            return {"sent": {}}
        if not isinstance(state.get("sent"), dict):
            state["sent"] = {}
        return state
    except Exception:
        return {"sent": {}}


def save_alert_state(path: Path, state: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(state, indent=2, sort_keys=True))
    tmp.replace(path)


def select_alert_rows(rows: list[dict[str, Any]], mode: str) -> list[dict[str, Any]]:
    if mode == "none":
        return []
    if mode == "all":
        return list(rows)
    return [r for r in rows if r.get("decision") == "BET"]


def apply_alert_dedupe(
    rows: list[dict[str, Any]],
    *,
    state_path: Path,
    dedupe: bool,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    state = load_alert_state(state_path)
    if not dedupe:
        return rows, state
    sent = state.setdefault("sent", {})
    fresh = [r for r in rows if signal_key(r) not in sent]
    return fresh, state


def mark_alerts_sent(state: dict[str, Any], rows: list[dict[str, Any]], state_path: Path) -> None:
    sent = state.setdefault("sent", {})
    now = datetime.now(timezone.utc).isoformat(timespec="seconds")
    for row in rows:
        sent[signal_key(row)] = {
            "sent_at_utc": now,
            "slug": row.get("slug"),
            "favorite": row.get("favorite"),
            "favorite_ask": row.get("favorite_ask"),
            "edge": row.get("edge"),
            "decision": row.get("decision"),
            "start": row.get("gst_dt").isoformat() if row.get("gst_dt") else None,
        }
    save_alert_state(state_path, state)


def score_live_events(
    *,
    df: pd.DataFrame,
    events: list[dict[str, Any]],
    lookback_days: int,
    min_cal_rows: int,
    min_gamma: float,
    threshold: float,
    price_min: float,
    price_max: float,
    stake: float,
    depth_fraction: float,
    depth_budget_cents: int,
) -> tuple[Calibration | None, list[dict[str, Any]]]:
    now_ts = pd.Timestamp(datetime.now(timezone.utc))
    cal = rolling_calibration(
        df,
        asof=now_ts,
        lookback_days=lookback_days,
        min_cal_rows=min_cal_rows,
    )
    rows: list[dict[str, Any]] = []
    for ev in events:
        book1 = read_orderbook(ev["tokens"][0], depth_budget_cents)
        book2 = read_orderbook(ev["tokens"][1], depth_budget_cents)
        if book1 is None or book2 is None:
            rows.append({
                **ev,
                "decision": "PASS",
                "reason": "orderbook unavailable",
                "favorite": None,
                "favorite_token": None,
                "favorite_ask": None,
                "other_ask": None,
                "p_cal_favorite": None,
                "edge": None,
                "stake": 0.0,
                "shares": 0.0,
            })
            continue
        ask1, depth1 = book1
        ask2, depth2 = book2
        if ask1 >= ask2:
            fav_idx = 0
            favorite_ask, other_ask = ask1, ask2
            favorite_depth = depth1
        else:
            fav_idx = 1
            favorite_ask, other_ask = ask2, ask1
            favorite_depth = depth2
        p_cal, edge = score_price(cal, favorite_ask) if cal else (None, None)
        decision, reason = decision_reason(
            cal=cal,
            edge=edge,
            favorite_price=favorite_ask,
            threshold=threshold,
            price_min=price_min,
            price_max=price_max,
            min_gamma=min_gamma,
        )
        stake_usd = stake_for_signal(stake, favorite_depth, depth_fraction) if decision == "BET" else 0.0
        if decision == "BET" and stake_usd <= 0:
            decision, reason = "PASS", "no depth within slippage budget"
        rows.append({
            **ev,
            "decision": decision,
            "reason": reason,
            "favorite_idx": fav_idx,
            "favorite": ev["outcomes"][fav_idx],
            "other": ev["outcomes"][1 - fav_idx],
            "favorite_token": ev["tokens"][fav_idx],
            "other_token": ev["tokens"][1 - fav_idx],
            "favorite_ask": float(favorite_ask),
            "other_ask": float(other_ask),
            "favorite_depth_usd": float(favorite_depth),
            "p_cal_favorite": None if p_cal is None else float(p_cal),
            "edge": None if edge is None else float(edge),
            "stake": float(stake_usd),
            "shares": float(stake_usd / favorite_ask) if stake_usd > 0 else 0.0,
            "cal_rows": None if cal is None else cal.n_rows,
            "cal_intercept": None if cal is None else cal.intercept,
            "cal_gamma": None if cal is None else cal.gamma,
        })
    return cal, rows


def append_paper_rows(rows: list[dict[str, Any]]) -> None:
    PAPER_CSV.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "decision_at_utc",
        "strategy",
        "event_slug",
        "polymarket_url",
        "title",
        "match_date",
        "gst_unix",
        "outcome_favorite",
        "outcome_other",
        "token_favorite",
        "token_other",
        "favorite_ask",
        "other_ask",
        "favorite_depth_usd",
        "p_cal_favorite",
        "edge",
        "cal_rows",
        "cal_intercept",
        "cal_gamma",
        "threshold",
        "price_min",
        "price_max",
        "decision",
        "reason",
        "stake",
        "shares",
        "outcome",
        "pnl",
        "settled_at",
    ]
    write_header = not PAPER_CSV.exists()
    now = datetime.now(timezone.utc).isoformat(timespec="seconds")
    with PAPER_CSV.open("a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        if write_header:
            writer.writeheader()
        for r in rows:
            writer.writerow({
                "decision_at_utc": now,
                "strategy": "cs2_favorite_calibration_v1",
                "event_slug": r["slug"],
                "polymarket_url": r["url"],
                "title": r["title"],
                "match_date": r["gst_dt"].isoformat(),
                "gst_unix": r["gst_unix"],
                "outcome_favorite": r.get("favorite"),
                "outcome_other": r.get("other"),
                "token_favorite": r.get("favorite_token"),
                "token_other": r.get("other_token"),
                "favorite_ask": r.get("favorite_ask"),
                "other_ask": r.get("other_ask"),
                "favorite_depth_usd": r.get("favorite_depth_usd"),
                "p_cal_favorite": r.get("p_cal_favorite"),
                "edge": r.get("edge"),
                "cal_rows": r.get("cal_rows"),
                "cal_intercept": r.get("cal_intercept"),
                "cal_gamma": r.get("cal_gamma"),
                "threshold": r.get("threshold"),
                "price_min": r.get("price_min"),
                "price_max": r.get("price_max"),
                "decision": r.get("decision"),
                "reason": r.get("reason"),
                "stake": r.get("stake"),
                "shares": r.get("shares"),
                "outcome": "",
                "pnl": "",
                "settled_at": "",
            })


def fmt_pct(x: float | None) -> str:
    if x is None or pd.isna(x):
        return "NA"
    return f"{x:+.1%}"


def discord_embed(row: dict[str, Any], *, threshold: float, price_min: float, price_max: float) -> dict[str, Any]:
    is_bet = row["decision"] == "BET"
    title = f"{row['decision']} CS2 favorite: {row.get('favorite') or 'no side'}"
    desc = (
        f"{row['title']}\n"
        f"start_utc `{row['gst_dt'].isoformat()}`\n"
        f"reason `{row['reason']}`"
    )
    edge_value = "None" if row.get("edge") is None else f"{row['edge']:+.4f}"
    fields = [
        {"name": "favorite ask", "value": f"`{row.get('favorite_ask')}`", "inline": True},
        {"name": "p_cal", "value": f"`{None if row.get('p_cal_favorite') is None else round(row['p_cal_favorite'], 4)}`", "inline": True},
        {"name": "edge", "value": f"`{edge_value}`", "inline": True},
        {"name": "cal", "value": f"`n={row.get('cal_rows')} gamma={None if row.get('cal_gamma') is None else round(row['cal_gamma'], 3)}`", "inline": True},
        {"name": "policy", "value": f"`edge>={threshold:.2f}, ask {price_min:.2f}-{price_max:.2f}`", "inline": True},
        {"name": "paper size", "value": f"`${row.get('stake', 0):.2f}`", "inline": True},
    ]
    return {
        "title": title[:256],
        "url": row["url"],
        "description": desc[:4000],
        "color": 0x2ECC71 if is_bet else 0x95A5A6,
        "fields": fields,
    }


def post_discord(rows: list[dict[str, Any]], *, threshold: float, price_min: float, price_max: float) -> list[dict[str, Any]]:
    webhook = os.environ.get("CS2_DISCORD_WEBHOOK", "").strip()
    if not webhook:
        log("CS2_DISCORD_WEBHOOK not set; skipping Discord")
        return []
    posted: list[dict[str, Any]] = []
    for row in rows:
        body = {
            "content": "[paper-cs2] favorite-calibration signal - no order placed",
            "embeds": [discord_embed(row, threshold=threshold, price_min=price_min, price_max=price_max)],
        }
        try:
            r = requests.post(webhook, json=body, timeout=TIMEOUT)
            log(f"discord {row['slug']} -> {r.status_code}")
            if r.ok:
                posted.append(row)
            time.sleep(0.2)
        except Exception as exc:
            log(f"discord {row['slug']} failed: {exc}")
    return posted


def print_backtest(report: dict[str, Any]) -> None:
    print(json.dumps({
        "policy": report["policy"],
        "summary": report["summary"],
        "months": report["months"],
        "wrote": str(STRATEGY_REPORT),
    }, indent=2))


def cmd_backtest(args: argparse.Namespace) -> int:
    df = load_features()
    report = rolling_backtest(
        df,
        lookback_days=args.lookback_days,
        min_cal_rows=args.min_cal_rows,
        min_gamma=args.min_gamma,
        threshold=args.threshold,
        price_min=args.price_min,
        price_max=args.price_max,
        start_month=args.start_month,
        end_month=args.end_month,
    )
    print_backtest(report)
    return 0


def cmd_scan(args: argparse.Namespace) -> int:
    load_env()
    df = load_features()
    events = fetch_upcoming_events(args.hours_ahead)
    log(f"found {len(events)} upcoming CS2 match-winner event(s)")
    cal, rows = score_live_events(
        df=df,
        events=events,
        lookback_days=args.lookback_days,
        min_cal_rows=args.min_cal_rows,
        min_gamma=args.min_gamma,
        threshold=args.threshold,
        price_min=args.price_min,
        price_max=args.price_max,
        stake=args.stake,
        depth_fraction=args.depth_fraction,
        depth_budget_cents=args.depth_budget_cents,
    )
    for r in rows:
        r["threshold"] = args.threshold
        r["price_min"] = args.price_min
        r["price_max"] = args.price_max
    payload = {
        "policy": {
            "name": "cs2_favorite_calibration_v1",
            "lookback_days": args.lookback_days,
            "min_cal_rows": args.min_cal_rows,
            "min_gamma": args.min_gamma,
            "threshold": args.threshold,
            "price_min": args.price_min,
            "price_max": args.price_max,
            "stake": args.stake,
            "depth_fraction": args.depth_fraction,
        },
        "calibration": None if cal is None else {
            "rows": cal.n_rows,
            "intercept": cal.intercept,
            "gamma": cal.gamma,
            "train_start": str(cal.train_start),
            "train_end": str(cal.train_end),
        },
        "events": [
            {
                "slug": r["slug"],
                "start": r["gst_dt"].isoformat(),
                "favorite": r.get("favorite"),
                "favorite_ask": r.get("favorite_ask"),
                "p_cal_favorite": r.get("p_cal_favorite"),
                "edge": r.get("edge"),
                "decision": r.get("decision"),
                "reason": r.get("reason"),
                "url": r.get("url"),
            }
            for r in rows
        ],
    }
    if not args.quiet:
        print(json.dumps(payload, indent=2, default=str))
    alert_candidates = select_alert_rows(rows, args.notify)
    alert_rows, alert_state = apply_alert_dedupe(
        alert_candidates,
        state_path=Path(args.alert_state),
        dedupe=not args.no_dedupe_alerts,
    )
    log(
        f"alert mode={args.notify} candidates={len(alert_candidates)} "
        f"fresh={len(alert_rows)} dedupe={not args.no_dedupe_alerts}"
    )
    posted_rows: list[dict[str, Any]] = []
    if not args.no_discord and alert_rows:
        posted_rows = post_discord(
            alert_rows,
            threshold=args.threshold,
            price_min=args.price_min,
            price_max=args.price_max,
        )
    csv_rows = posted_rows if not args.no_discord else alert_rows
    if args.write_csv and csv_rows:
        append_paper_rows(csv_rows)
        log(f"wrote {len(csv_rows)} paper alert row(s) to {PAPER_CSV}")
    if posted_rows and not args.no_dedupe_alerts:
        mark_alerts_sent(alert_state, posted_rows, Path(args.alert_state))
        log(f"marked {len(posted_rows)} alert(s) sent in {args.alert_state}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="command", required=True)

    def add_policy(p: argparse.ArgumentParser) -> None:
        p.add_argument("--lookback-days", type=int, default=DEFAULT_LOOKBACK_DAYS)
        p.add_argument("--min-cal-rows", type=int, default=DEFAULT_MIN_CAL_ROWS)
        p.add_argument("--min-gamma", type=float, default=DEFAULT_MIN_GAMMA)
        p.add_argument("--threshold", type=float, default=DEFAULT_THRESHOLD)
        p.add_argument("--price-min", type=float, default=DEFAULT_PRICE_MIN)
        p.add_argument("--price-max", type=float, default=DEFAULT_PRICE_MAX)

    bt = sub.add_parser("backtest")
    add_policy(bt)
    bt.add_argument("--start-month", default="2026-01")
    bt.add_argument("--end-month")
    bt.set_defaults(func=cmd_backtest)

    scan = sub.add_parser("scan")
    add_policy(scan)
    scan.add_argument("--hours-ahead", type=int, default=DEFAULT_HOURS_AHEAD)
    scan.add_argument("--stake", type=float, default=DEFAULT_STAKE)
    scan.add_argument("--depth-fraction", type=float, default=DEFAULT_DEPTH_FRACTION)
    scan.add_argument("--depth-budget-cents", type=int, default=3)
    scan.add_argument("--write-csv", action="store_true")
    scan.add_argument("--no-discord", action="store_true")
    scan.add_argument("--quiet", action="store_true")
    scan.add_argument("--notify", choices=("bets", "all", "none"), default="bets")
    scan.add_argument("--alert-state", default=str(ALERT_STATE_PATH))
    scan.add_argument("--no-dedupe-alerts", action="store_true")
    scan.set_defaults(func=cmd_scan)
    return ap


def main() -> int:
    args = build_parser().parse_args()
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
