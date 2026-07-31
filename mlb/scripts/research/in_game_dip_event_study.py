#!/usr/bin/env python3
"""MLB in-game dip event study.

This tests a specific market hypothesis:

    Early in-game price drops may be overreactions when the scoreboard/base-out
    state has not deteriorated enough to justify the move.

The script joins Polymarket in-game price history to MLB live-feed state
timestamps and Statcast/MLBAM win expectancy. It is deliberately an event
study, not a parameter optimizer.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from dataclasses import asdict, dataclass
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd
import requests

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data" / "historical"
OUT_DIR = DATA / "in_game_dips"
FEED_CACHE = DATA / "mlb_live_feeds"
PRICE_CACHE = DATA / "in_game_pm_prices.json"
OUT_DIR.mkdir(parents=True, exist_ok=True)
FEED_CACHE.mkdir(parents=True, exist_ok=True)

sys.path.insert(0, str(ROOT / "scripts"))
import benter_seasonal_eval as ev  # noqa: E402

CLOB = "https://clob.polymarket.com"
MLB_FEED = "https://statsapi.mlb.com/api/v1.1/game/{game_pk}/feed/live"
UA = {"User-Agent": "polymarket-more-research/0.1 (in-game-dip-study)"}
TIMEOUT = 20
TAKER_COST = 0.01
MIN_ENTRY = 0.05
MAX_ENTRY = 0.95


@dataclass(frozen=True)
class GameMeta:
    game_pk: int
    game_date: str
    slug: str
    home_abbr: str
    away_abbr: str
    game_start_ts: int
    home_token: str
    away_token: str


def _json_list(value) -> list:
    if isinstance(value, list):
        return value
    try:
        parsed = json.loads(value or "[]")
    except Exception:
        parsed = []
    return parsed if isinstance(parsed, list) else []


def _read_json(path: Path, default):
    if not path.exists():
        return default
    try:
        return json.loads(path.read_text())
    except Exception:
        return default


def _write_json(path: Path, obj) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj))
    tmp.replace(path)


def _to_ts(raw) -> int | None:
    if raw in (None, ""):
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


def _moneyline_market(event: dict | None) -> dict | None:
    if not event:
        return None
    for market in event.get("markets") or []:
        question = str(market.get("question") or "")
        if "Spread" in question or "O/U" in question or "Will the" in question:
            continue
        if not (" vs." in question or " vs " in question):
            continue
        if not market.get("gameStartTime"):
            continue
        tokens = _json_list(market.get("clobTokenIds"))
        outcomes = _json_list(market.get("outcomes"))
        if len(tokens) >= 2 and len(outcomes) >= 2:
            return market
    return None


def _derive_slug(home_abbr: str, away_abbr: str, game_date: str) -> str | None:
    home = ev.MLB_TO_PM.get(str(home_abbr).upper())
    away = ev.MLB_TO_PM.get(str(away_abbr).upper())
    if not home or not away:
        return None
    return f"mlb-{away}-{home}-{game_date}"


def _token_map(market: dict, home_abbr: str, away_abbr: str) -> tuple[str, str] | None:
    tokens = [str(x) for x in _json_list(market.get("clobTokenIds"))]
    outcomes = [str(x).lower().strip() for x in _json_list(market.get("outcomes"))]
    home_name = ev.ABBR_TO_NAME.get(str(home_abbr).upper(), "")
    away_name = ev.ABBR_TO_NAME.get(str(away_abbr).upper(), "")
    home_token = None
    away_token = None
    for token, outcome in zip(tokens, outcomes):
        if home_name and (home_name in outcome or outcome in home_name):
            home_token = token
        if away_name and (away_name in outcome or outcome in away_name):
            away_token = token
    if home_token and away_token:
        return home_token, away_token
    if len(tokens) >= 2:
        # Polymarket MLB moneyline outcomes are usually away, home. Use only as
        # a fallback when the name mapping cannot match an outcome string.
        return tokens[1], tokens[0]
    return None


def _schedule_games(start: date, end: date) -> list[dict]:
    schedules = _read_json(DATA / "schedules.json", {})
    out = []
    for games in schedules.values():
        for game in games or []:
            official = game.get("officialDate") or str(game.get("gameDate") or "")[:10]
            if not official:
                continue
            game_date = date.fromisoformat(official)
            if game_date < start or game_date > end:
                continue
            if game.get("gameType") and game.get("gameType") != "R":
                continue
            teams = game.get("teams") or {}
            home = ((teams.get("home") or {}).get("team") or {}).get("abbreviation")
            away = ((teams.get("away") or {}).get("team") or {}).get("abbreviation")
            game_pk = game.get("gamePk")
            game_ts = _to_ts(game.get("gameDate"))
            if not (home and away and game_pk and game_ts):
                continue
            out.append({
                "game_pk": int(game_pk),
                "game_date": official,
                "home_abbr": str(home).upper(),
                "away_abbr": str(away).upper(),
                "schedule_start_ts": game_ts,
            })
    return sorted(out, key=lambda x: (x["game_date"], x["game_pk"]))


def _game_meta_rows(start: date, end: date) -> list[GameMeta]:
    gamma = _read_json(DATA / "gamma_events.json", {})
    rows = []
    for game in _schedule_games(start, end):
        slug = _derive_slug(game["home_abbr"], game["away_abbr"], game["game_date"])
        if not slug:
            continue
        market = _moneyline_market(gamma.get(slug))
        if market is None:
            continue
        gst = _to_ts(market.get("gameStartTime")) or game["schedule_start_ts"]
        tokens = _token_map(market, game["home_abbr"], game["away_abbr"])
        if tokens is None:
            continue
        home_token, away_token = tokens
        rows.append(GameMeta(
            game_pk=game["game_pk"],
            game_date=game["game_date"],
            slug=slug,
            home_abbr=game["home_abbr"],
            away_abbr=game["away_abbr"],
            game_start_ts=gst,
            home_token=home_token,
            away_token=away_token,
        ))
    return rows


def _fetch_price_history(
    token: str,
    game_start_ts: int,
    cache: dict,
    *,
    hours: float,
    fidelity: int,
    refresh: bool,
) -> list[dict]:
    key = f"{token}@{game_start_ts}@ig_{hours:g}h_f{fidelity}"
    if not refresh and key in cache:
        return cache.get(key) or []
    params = {
        "market": token,
        "startTs": game_start_ts - 5 * 60,
        "endTs": int(game_start_ts + hours * 3600),
        "fidelity": fidelity,
    }
    try:
        resp = requests.get(f"{CLOB}/prices-history", params=params, headers=UA, timeout=TIMEOUT)
        history = resp.json().get("history", []) if resp.ok else []
    except Exception:
        history = []
    cache[key] = history
    time.sleep(0.05)
    return history


def _price_at(history: list[dict], target_ts: int) -> float:
    vals = [
        (int(p.get("t")), float(p.get("p")))
        for p in history
        if p.get("t") is not None and p.get("p") is not None
    ]
    if not vals:
        return float("nan")
    vals.sort()
    prior = [price for ts, price in vals if ts <= target_ts]
    if prior:
        return float(prior[-1])
    return float(vals[0][1])


def _fetch_feed(game_pk: int, *, refresh: bool) -> dict | None:
    path = FEED_CACHE / f"{game_pk}.json"
    if path.exists() and not refresh:
        return _read_json(path, None)
    try:
        resp = requests.get(MLB_FEED.format(game_pk=game_pk), headers=UA, timeout=TIMEOUT)
        if not resp.ok:
            return None
        feed = resp.json()
        _write_json(path, feed)
        time.sleep(0.05)
        return feed
    except Exception:
        return None


def _is_final(feed: dict) -> bool:
    state = str(feed.get("gameData", {}).get("status", {}).get("detailedState") or "").lower()
    return "final" in state or "game over" in state


def _final_home_won(feed: dict) -> int | None:
    try:
        teams = feed["liveData"]["linescore"]["teams"]
        home = int(teams["home"]["runs"])
        away = int(teams["away"]["runs"])
        return int(home > away)
    except Exception:
        return None


def _actual_start_ts(feed: dict, fallback_ts: int) -> int:
    plays = feed.get("liveData", {}).get("plays", {}).get("allPlays", []) or []
    starts = []
    for play in plays:
        about = play.get("about") or {}
        ts = _to_ts(about.get("startTime") or about.get("endTime") or play.get("playEndTime"))
        if ts is not None:
            starts.append(ts)
    return min(starts) if starts else fallback_ts


def _base_mask_from_runners(runners: list[dict]) -> int:
    mask = 0
    base_to_bit = {"1B": 1, "2B": 2, "3B": 4}
    for runner in runners or []:
        movement = runner.get("movement") or {}
        if movement.get("isOut"):
            continue
        end_base = movement.get("end")
        if end_base in base_to_bit:
            mask |= base_to_bit[end_base]
    return mask


def _is_hit_event(event_type: str) -> bool:
    return str(event_type or "").lower() in {"single", "double", "triple", "home_run"}


def _load_statcast_wp(start: date, end: date) -> tuple[dict[tuple[int, int], float], dict[int, float]]:
    files = []
    cur = date(start.year, start.month, 1)
    while cur <= end:
        path = DATA / "statcast_pbp" / f"pbp_{cur.year}_{cur.month:02d}.parquet"
        if path.exists():
            files.append(path)
        if cur.month == 12:
            cur = date(cur.year + 1, 1, 1)
        else:
            cur = date(cur.year, cur.month + 1, 1)

    if not files:
        return {}, {}

    frames = []
    cols = ["game_pk", "game_date", "at_bat_number", "pitch_number", "home_win_exp"]
    for path in files:
        df = pd.read_parquet(path, columns=cols)
        df["game_date"] = pd.to_datetime(df["game_date"]).dt.date
        df = df[(df["game_date"] >= start) & (df["game_date"] <= end)]
        frames.append(df)
    if not frames:
        return {}, {}

    pbp = pd.concat(frames, ignore_index=True)
    pbp = pbp.dropna(subset=["game_pk", "at_bat_number", "pitch_number", "home_win_exp"])
    pbp = pbp.sort_values(["game_pk", "at_bat_number", "pitch_number"])
    first_pitch = pbp.groupby(["game_pk", "at_bat_number"], as_index=False).first()

    initial_wp: dict[int, float] = {}
    after_wp: dict[tuple[int, int], float] = {}
    for game_pk, grp in first_pitch.groupby("game_pk"):
        grp = grp.sort_values("at_bat_number")
        abs_ = grp["at_bat_number"].astype(int).to_numpy()
        wps = grp["home_win_exp"].astype(float).to_numpy()
        if len(abs_):
            initial_wp[int(game_pk)] = float(wps[0])
        for i, ab in enumerate(abs_):
            if i + 1 < len(abs_):
                after_wp[(int(game_pk), int(ab))] = float(wps[i + 1])
    return after_wp, initial_wp


def _state_rows(meta: GameMeta, feed: dict, after_wp: dict, initial_wp: dict,
                actual_start_ts: int) -> pd.DataFrame:
    home_won = _final_home_won(feed)
    plays = feed.get("liveData", {}).get("plays", {}).get("allPlays", []) or []
    initial_home_wp = initial_wp.get(meta.game_pk, 0.5)
    rows = [{
        "state_ts": actual_start_ts - 1,
        "at_bat_number": 0,
        "inning": 1,
        "half": "top",
        "outs": 0,
        "base_mask": 0,
        "home_score": 0,
        "away_score": 0,
        "home_hits": 0,
        "away_hits": 0,
        "last_scoring_ts": np.nan,
        "event_type": "game_start",
        "home_wp_neutral": float(initial_home_wp),
    }]

    home_hits = 0
    away_hits = 0
    last_scoring_ts = np.nan
    prev_home_score = 0
    prev_away_score = 0

    for i, play in enumerate(plays):
        about = play.get("about") or {}
        result = play.get("result") or {}
        end_ts = _to_ts(about.get("endTime") or play.get("playEndTime"))
        if end_ts is None:
            continue
        at_bat_number = int(about.get("atBatIndex", i)) + 1
        event_type = str(result.get("eventType") or result.get("event") or "").lower()
        is_top = bool(about.get("isTopInning"))
        if _is_hit_event(event_type):
            if is_top:
                away_hits += 1
            else:
                home_hits += 1

        home_score = int(result.get("homeScore", prev_home_score) or 0)
        away_score = int(result.get("awayScore", prev_away_score) or 0)
        if home_score != prev_home_score or away_score != prev_away_score:
            last_scoring_ts = float(end_ts)
        prev_home_score = home_score
        prev_away_score = away_score

        count = play.get("count") or {}
        outs = int(count.get("outs", 0) or 0)
        base_mask = _base_mask_from_runners(play.get("runners") or [])
        inning = int(about.get("inning", 1) or 1)
        half = str(about.get("halfInning") or ("top" if is_top else "bottom")).lower()
        if outs >= 3 and i + 1 < len(plays):
            next_about = plays[i + 1].get("about") or {}
            inning = int(next_about.get("inning", inning) or inning)
            half = str(next_about.get("halfInning") or half).lower()
            outs = 0
            base_mask = 0

        home_wp = after_wp.get((meta.game_pk, at_bat_number))
        if home_wp is None and home_won is not None and i + 1 >= len(plays):
            home_wp = float(home_won)

        rows.append({
            "state_ts": end_ts,
            "at_bat_number": at_bat_number,
            "inning": inning,
            "half": half,
            "outs": outs,
            "base_mask": base_mask,
            "home_score": home_score,
            "away_score": away_score,
            "home_hits": home_hits,
            "away_hits": away_hits,
            "last_scoring_ts": last_scoring_ts,
            "event_type": event_type,
            "home_wp_neutral": float(home_wp) if home_wp is not None else np.nan,
        })
    return pd.DataFrame(rows).sort_values("state_ts")


def _clip_prob(p: float) -> float:
    return min(0.999, max(0.001, float(p)))


def _logit(p: float) -> float:
    p = _clip_prob(p)
    return math.log(p / (1.0 - p))


def _expit(x: float) -> float:
    if x >= 0:
        z = math.exp(-x)
        return 1.0 / (1.0 + z)
    z = math.exp(x)
    return z / (1.0 + z)


def _prior_adjusted_home_wp(home_ref: float, neutral_home_wp: float) -> float:
    if not np.isfinite(home_ref) or not np.isfinite(neutral_home_wp):
        return float("nan")
    return _expit(_logit(home_ref) + _logit(neutral_home_wp))


def _price_rows(meta: GameMeta, home_hist: list[dict], away_hist: list[dict],
                actual_start_ts: int) -> pd.DataFrame:
    home_ref = _price_at(home_hist, actual_start_ts)
    away_ref = _price_at(away_hist, actual_start_ts)
    rows = []
    for side, token, ref_price, history in [
        ("home", meta.home_token, home_ref, home_hist),
        ("away", meta.away_token, away_ref, away_hist),
    ]:
        for point in history or []:
            if point.get("t") is None or point.get("p") is None:
                continue
            ts = int(point["t"])
            if ts < actual_start_ts:
                continue
            rows.append({
                "gamePk": meta.game_pk,
                "game_date": meta.game_date,
                "slug": meta.slug,
                "home_abbr": meta.home_abbr,
                "away_abbr": meta.away_abbr,
                "game_start_ts": actual_start_ts,
                "scheduled_start_ts": meta.game_start_ts,
                "ts": ts,
                "elapsed_min": (ts - actual_start_ts) / 60.0,
                "side": side,
                "token_id": token,
                "price": float(point["p"]),
                "ref_price": float(ref_price),
                "home_ref_price": float(home_ref),
                "away_ref_price": float(away_ref),
            })
    df = pd.DataFrame(rows)
    if not len(df):
        return df
    df = df.sort_values(["gamePk", "side", "ts"])
    df["recent_max_price"] = df.groupby(["gamePk", "side"])["price"].cummax()
    return df


def _joined_rows(meta: GameMeta, feed: dict, home_hist: list[dict], away_hist: list[dict],
                 after_wp: dict, initial_wp: dict) -> pd.DataFrame:
    home_won = _final_home_won(feed)
    if home_won is None:
        return pd.DataFrame()
    actual_start_ts = _actual_start_ts(feed, meta.game_start_ts)
    states = _state_rows(meta, feed, after_wp, initial_wp, actual_start_ts)
    prices = _price_rows(meta, home_hist, away_hist, actual_start_ts)
    if not len(prices) or not len(states):
        return pd.DataFrame()
    joined = pd.merge_asof(
        prices.sort_values("ts"),
        states.sort_values("state_ts"),
        left_on="ts",
        right_on="state_ts",
        direction="backward",
    )
    joined["home_won"] = int(home_won)
    joined["side_won"] = np.where(joined["side"] == "home", joined["home_won"], 1 - joined["home_won"])
    joined["entry"] = joined["price"] + TAKER_COST
    joined["pnl_per_dollar"] = np.where(joined["side_won"] == 1, 1.0 / joined["entry"] - 1.0, -1.0)
    joined.loc[(joined["entry"] < MIN_ENTRY) | (joined["entry"] > MAX_ENTRY), "pnl_per_dollar"] = np.nan
    joined["drop_from_ref"] = joined["ref_price"] - joined["price"]
    joined["drop_from_recent_max"] = joined["recent_max_price"] - joined["price"]
    joined["home_wp_prior_adj"] = [
        _prior_adjusted_home_wp(href, wp)
        for href, wp in zip(joined["home_ref_price"], joined["home_wp_neutral"])
    ]
    joined["side_wp_prior_adj"] = np.where(
        joined["side"] == "home",
        joined["home_wp_prior_adj"],
        1.0 - joined["home_wp_prior_adj"],
    )
    joined["side_wp_neutral"] = np.where(
        joined["side"] == "home",
        joined["home_wp_neutral"],
        1.0 - joined["home_wp_neutral"],
    )
    joined["state_edge"] = joined["side_wp_prior_adj"] - joined["price"]
    joined["state_decline"] = joined["ref_price"] - joined["side_wp_prior_adj"]
    joined["unjustified_drop"] = joined["drop_from_ref"] - joined["state_decline"].clip(lower=0)
    joined["side_score_diff"] = np.where(
        joined["side"] == "home",
        joined["home_score"] - joined["away_score"],
        joined["away_score"] - joined["home_score"],
    )
    joined["total_score"] = joined["home_score"] + joined["away_score"]
    joined["total_hits"] = joined["home_hits"] + joined["away_hits"]
    joined["minutes_since_score"] = (joined["ts"] - joined["last_scoring_ts"]) / 60.0
    joined.loc[joined["last_scoring_ts"].isna(), "minutes_since_score"] = np.inf
    return joined


def build_dataset(
    start: date,
    end: date,
    *,
    hours: float,
    fidelity: int,
    max_games: int | None,
    refresh_prices: bool,
    refresh_feeds: bool,
) -> tuple[pd.DataFrame, dict]:
    metas = _game_meta_rows(start, end)
    if max_games:
        metas = metas[:max_games]
    after_wp, initial_wp = _load_statcast_wp(start, end)
    price_cache = _read_json(PRICE_CACHE, {})

    rows = []
    stats = {
        "scheduled_market_games": len(metas),
        "final_games": 0,
        "games_with_prices": 0,
        "games_joined": 0,
        "skipped_non_final": 0,
        "skipped_no_feed": 0,
        "skipped_no_prices": 0,
    }
    for i, meta in enumerate(metas, 1):
        feed = _fetch_feed(meta.game_pk, refresh=refresh_feeds)
        if not feed:
            stats["skipped_no_feed"] += 1
            continue
        if not _is_final(feed):
            stats["skipped_non_final"] += 1
            continue
        stats["final_games"] += 1
        actual_start_ts = _actual_start_ts(feed, meta.game_start_ts)
        home_hist = _fetch_price_history(
            meta.home_token, actual_start_ts, price_cache,
            hours=hours, fidelity=fidelity, refresh=refresh_prices,
        )
        away_hist = _fetch_price_history(
            meta.away_token, actual_start_ts, price_cache,
            hours=hours, fidelity=fidelity, refresh=refresh_prices,
        )
        if not home_hist or not away_hist:
            stats["skipped_no_prices"] += 1
            continue
        stats["games_with_prices"] += 1
        joined = _joined_rows(meta, feed, home_hist, away_hist, after_wp, initial_wp)
        if len(joined):
            rows.append(joined)
            stats["games_joined"] += 1
        if i % 25 == 0:
            _write_json(PRICE_CACHE, price_cache)
            print(f"[in-game] processed {i}/{len(metas)} games", file=sys.stderr, flush=True)

    _write_json(PRICE_CACHE, price_cache)
    panel = pd.concat(rows, ignore_index=True) if rows else pd.DataFrame()
    return panel, stats


def _event_subset(df: pd.DataFrame, threshold: float, rule: str) -> pd.DataFrame:
    base = (
        (df["inning"] <= 4)
        & (df["elapsed_min"] >= 0)
        & (df["elapsed_min"] <= 150)
        & (df["price"] >= 0.15)
        & (df["price"] <= 0.45)
        & (df["entry"] >= MIN_ENTRY)
        & (df["entry"] <= MAX_ENTRY)
        & (df["drop_from_ref"] >= threshold)
        & (df["side_score_diff"] >= -1)
    )
    if rule == "basic":
        mask = base
    elif rule == "state_edge_5c":
        mask = base & (df["state_edge"] >= 0.05)
    elif rule == "unjustified_5c":
        mask = base & (df["unjustified_drop"] >= 0.05)
    elif rule == "scoreless":
        mask = base & (df["total_score"] == 0)
    elif rule == "scoreless_state_edge_5c":
        mask = base & (df["total_score"] == 0) & (df["state_edge"] >= 0.05)
    elif rule == "scoreless_no_hits":
        mask = base & (df["total_score"] == 0) & (df["total_hits"] == 0)
    else:
        raise ValueError(rule)

    out = df.loc[mask].copy()
    if not len(out):
        return out
    # One add-on per game/side/rule. This avoids treating every one-minute
    # snapshot during a persistent dip as a separate independent bet.
    return (
        out.sort_values(["gamePk", "side", "ts"])
        .groupby(["gamePk", "side"], as_index=False)
        .first()
    )


def _metrics(rows: pd.DataFrame) -> dict:
    if not len(rows):
        return {
            "n": 0,
            "wins": 0,
            "win_rate": None,
            "avg_entry": None,
            "avg_price": None,
            "avg_state_edge": None,
            "avg_unjustified_drop": None,
            "pnl_per_1usd": 0.0,
            "roi": None,
            "median_elapsed_min": None,
        }
    pnl = rows["pnl_per_dollar"].astype(float)
    wins = rows["side_won"].astype(int)
    return {
        "n": int(len(rows)),
        "wins": int(wins.sum()),
        "win_rate": float(wins.mean()),
        "avg_entry": float(rows["entry"].mean()),
        "avg_price": float(rows["price"].mean()),
        "avg_state_edge": float(rows["state_edge"].mean()),
        "avg_unjustified_drop": float(rows["unjustified_drop"].mean()),
        "pnl_per_1usd": float(pnl.sum()),
        "roi": float(pnl.mean()),
        "median_elapsed_min": float(rows["elapsed_min"].median()),
    }


def run_event_study(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    thresholds = [0.10, 0.15, 0.20]
    rules = [
        "basic",
        "state_edge_5c",
        "unjustified_5c",
        "scoreless",
        "scoreless_state_edge_5c",
        "scoreless_no_hits",
    ]
    summary_rows = []
    event_frames = []
    for threshold in thresholds:
        for rule in rules:
            events = _event_subset(df, threshold, rule)
            metrics = _metrics(events)
            rec = {"threshold": threshold, "rule": rule, **metrics}
            summary_rows.append(rec)
            if len(events):
                tmp = events.copy()
                tmp["threshold"] = threshold
                tmp["rule"] = rule
                event_frames.append(tmp)
    summary = pd.DataFrame(summary_rows).sort_values(["threshold", "rule"])
    events_all = pd.concat(event_frames, ignore_index=True) if event_frames else pd.DataFrame()
    return summary, events_all


def _iso(ts: int | float) -> str:
    if ts is None or not np.isfinite(ts):
        return ""
    return datetime.fromtimestamp(float(ts), tz=timezone.utc).isoformat(timespec="seconds")


def _add_readable_times(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    for col in ["ts", "state_ts", "game_start_ts", "last_scoring_ts"]:
        if col in out.columns:
            out[f"{col}_utc"] = [_iso(x) for x in out[col]]
    return out


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--start", default="2026-04-01")
    parser.add_argument("--end", default=date.today().isoformat())
    parser.add_argument("--hours", type=float, default=4.0, help="Hours after first pitch to fetch PM prices.")
    parser.add_argument("--fidelity", type=int, default=1, help="Polymarket price-history fidelity.")
    parser.add_argument("--max-games", type=int)
    parser.add_argument("--refresh-prices", action="store_true")
    parser.add_argument("--refresh-feeds", action="store_true")
    args = parser.parse_args()

    start = date.fromisoformat(args.start)
    end = date.fromisoformat(args.end)
    panel, stats = build_dataset(
        start,
        end,
        hours=args.hours,
        fidelity=args.fidelity,
        max_games=args.max_games,
        refresh_prices=args.refresh_prices,
        refresh_feeds=args.refresh_feeds,
    )
    run_id = f"{start.isoformat()}_{end.isoformat()}"
    if args.max_games:
        run_id += f"_max{args.max_games}"

    panel_out = OUT_DIR / f"in_game_dip_panel_{run_id}.csv"
    summary_out = OUT_DIR / f"in_game_dip_summary_{run_id}.csv"
    events_out = OUT_DIR / f"in_game_dip_events_{run_id}.csv"
    json_out = OUT_DIR / f"in_game_dip_summary_{run_id}.json"

    if len(panel):
        _add_readable_times(panel).to_csv(panel_out, index=False)
        summary, events = run_event_study(panel)
        summary.to_csv(summary_out, index=False)
        if len(events):
            event_cols = [
                "threshold", "rule", "gamePk", "game_date", "slug", "home_abbr", "away_abbr",
                "side", "ts_utc", "elapsed_min", "inning", "half", "outs", "base_mask",
                "home_score", "away_score", "home_hits", "away_hits", "price", "entry",
                "ref_price", "drop_from_ref", "side_wp_prior_adj", "state_edge",
                "unjustified_drop", "side_score_diff", "side_won", "pnl_per_dollar",
                "event_type",
            ]
            _add_readable_times(events).to_csv(events_out, index=False, columns=[c for c in event_cols if c in _add_readable_times(events).columns])
        else:
            events_out.write_text("")
        payload = {
            "start": start.isoformat(),
            "end": end.isoformat(),
            "hours": args.hours,
            "fidelity": args.fidelity,
            "stats": stats,
            "summary": summary.to_dict(orient="records"),
            "outputs": {
                "panel_csv": str(panel_out),
                "summary_csv": str(summary_out),
                "events_csv": str(events_out),
            },
        }
        json_out.write_text(json.dumps(payload, indent=2))
        print(summary.to_string(index=False))
    else:
        payload = {
            "start": start.isoformat(),
            "end": end.isoformat(),
            "hours": args.hours,
            "fidelity": args.fidelity,
            "stats": stats,
            "summary": [],
            "outputs": {},
        }
        json_out.write_text(json.dumps(payload, indent=2))
        print("No joined rows produced.")

    print(f"\nWrote {json_out}")
    print(json.dumps(stats, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
