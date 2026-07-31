#!/usr/bin/env python3
"""Live paper scanner for CS2 favorite + state-model confirmation.

The strategy is intentionally constrained:
  1. The favorite-calibration strategy must pass.
  2. The state-only HistGBDT Benter blend must also show favorite edge.
  3. It posts paper alerts by default. Real orders require --execute plus
     CS2_LIVE_EXECUTE=1 and no CS2 kill switch.

Run:
  python3 cs2/scripts/model_assisted_live_strategy.py scan --no-discord
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import os
import sys
import time
import warnings
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
REPO_ROOT = ROOT.parent
DATA = ROOT / "data" / "historical"
PAPER_CSV = ROOT / "data" / "model_assisted_paper_trades.csv"
LIVE_CSV = ROOT / "data" / "model_assisted_live_orders.csv"
LOG_PATH = DATA / "model_assisted_live_strategy.log"
ALERT_STATE_PATH = ROOT / "data" / "model_assisted_alert_state.json"
LIVE_STATE_PATH = ROOT / "data" / "model_assisted_live_order_state.json"

if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

try:
    from favorite_strategy import (  # type: ignore
        DEFAULT_DEPTH_FRACTION,
        DEFAULT_HOURS_AHEAD,
        DEFAULT_LOOKBACK_DAYS,
        DEFAULT_MIN_CAL_ROWS,
        DEFAULT_MIN_GAMMA,
        DEFAULT_PRICE_MAX,
        DEFAULT_PRICE_MIN,
        DEFAULT_STAKE,
        DEFAULT_THRESHOLD,
        EPS,
        decision_reason,
        fetch_upcoming_events,
        load_env,
        load_features,
        read_orderbook,
        rolling_calibration,
        score_price,
        select_alert_rows,
        stake_for_signal,
    )
    from pm_universe_eval import (  # type: ignore
        ELO_K,
        EMA_ALPHA,
        TeamState,
        bo_from_title,
        elo_prob,
        norm_team,
        rest_days,
        tournament_key,
    )
    from train_team_state_model import (  # type: ignore
        apply_benter,
        apply_platt,
        feature_columns,
        fit_benter,
        fit_platt,
        model_specs,
    )
except ModuleNotFoundError:
    scripts_dir = ROOT / "scripts"
    if str(scripts_dir) not in sys.path:
        sys.path.insert(0, str(scripts_dir))
    from favorite_strategy import (  # type: ignore
        DEFAULT_DEPTH_FRACTION,
        DEFAULT_HOURS_AHEAD,
        DEFAULT_LOOKBACK_DAYS,
        DEFAULT_MIN_CAL_ROWS,
        DEFAULT_MIN_GAMMA,
        DEFAULT_PRICE_MAX,
        DEFAULT_PRICE_MIN,
        DEFAULT_STAKE,
        DEFAULT_THRESHOLD,
        EPS,
        decision_reason,
        fetch_upcoming_events,
        load_env,
        load_features,
        read_orderbook,
        rolling_calibration,
        score_price,
        select_alert_rows,
        stake_for_signal,
    )
    from pm_universe_eval import (  # type: ignore
        ELO_K,
        EMA_ALPHA,
        TeamState,
        bo_from_title,
        elo_prob,
        norm_team,
        rest_days,
        tournament_key,
    )
    from train_team_state_model import (  # type: ignore
        apply_benter,
        apply_platt,
        feature_columns,
        fit_benter,
        fit_platt,
        model_specs,
    )

TIMEOUT = 20
DEFAULT_MODEL_NAME = "hist_gbdt"
DEFAULT_MODEL_CAL_DAYS = 45
DEFAULT_MIN_CORE_ROWS = 800
DEFAULT_MODEL_BLEND_EDGE_THRESHOLD = 0.02
DEFAULT_LIVE_MAX_DAILY_SPEND = 5.0
DEFAULT_LIVE_MAX_NOTIONAL = 2.0
DEFAULT_LIVE_MIN_WALLET_RESERVE = 2.0
DEFAULT_LIVE_ASK_BUFFER = 0.01
DEFAULT_LIVE_MIN_LIMIT_EDGE = 0.01
DEFAULT_LIVE_MIN_START_DELAY_MIN = 10.0
MIN_ORDER_NOTIONAL_USD = 1.0
CENTS_SCALE = 100
SIZE_SCALE = 10_000
CLOB = "https://clob.polymarket.com"
STRATEGY_NAME = "cs2_favorite_plus_state_model_v0"


@dataclass
class LiveModel:
    model_name: str
    model: Any
    features: list[str]
    platt: tuple[float, float]
    benter: tuple[float, float, float]
    core_rows: int
    cal_rows: int
    cal_start: pd.Timestamp
    asof: pd.Timestamp


def log(msg: str) -> None:
    line = f"{datetime.now(timezone.utc).isoformat(timespec='seconds')} {msg}"
    print(line, flush=True)
    LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
    with LOG_PATH.open("a") as f:
        f.write(line + "\n")


def prep_model_frame(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out["match_date"] = pd.to_datetime(out["match_date"], utc=True)
    out["rest_diff"] = out["rest_team1"] - out["rest_team2"]
    out["games_diff"] = out["games_team1"] - out["games_team2"]
    out["log_volume"] = np.log1p(out["volume"].clip(lower=0))
    out["bo_cat"] = out["bo"].astype(str)
    if "team1_norm" not in out.columns:
        out["team1_norm"] = out["team1"].map(norm_team)
    if "team2_norm" not in out.columns:
        out["team2_norm"] = out["team2"].map(norm_team)
    return out.sort_values(["match_date", "event_slug"]).reset_index(drop=True)


def train_live_model(
    df: pd.DataFrame,
    *,
    asof: pd.Timestamp,
    model_name: str,
    cal_days: int,
    min_core_rows: int,
    min_cal_rows: int,
) -> LiveModel | None:
    numeric, categorical = feature_columns(include_team_id=False)
    features = numeric + categorical
    cal_start = asof - pd.Timedelta(days=cal_days)
    core = df[df["match_date"] < cal_start].copy()
    cal = df[(df["match_date"] >= cal_start) & (df["match_date"] < asof)].copy()
    if len(core) < min_core_rows or len(cal) < min_cal_rows:
        log(
            f"model unavailable core_rows={len(core)} cal_rows={len(cal)} "
            f"min_core={min_core_rows} min_cal={min_cal_rows}"
        )
        return None

    spec_by_name = {spec.name: spec for spec in model_specs(numeric, categorical)}
    if model_name not in spec_by_name:
        raise SystemExit(f"unknown model {model_name}; choices={sorted(spec_by_name)}")
    spec = spec_by_name[model_name]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = spec.estimator
        model.fit(core[features], core["team1_won"].to_numpy(int))
        p_cal_raw = model.predict_proba(cal[features])[:, 1]

    platt = fit_platt(p_cal_raw, cal["team1_won"].to_numpy(int))
    p_cal_model = apply_platt(p_cal_raw, *platt)
    benter = fit_benter(
        p_cal_model,
        cal["p_pm_team1"].to_numpy(float),
        cal["team1_won"].to_numpy(int),
    )
    return LiveModel(
        model_name=model_name,
        model=model,
        features=features,
        platt=platt,
        benter=benter,
        core_rows=int(len(core)),
        cal_rows=int(len(cal)),
        cal_start=cal_start,
        asof=asof,
    )


def build_current_states(df: pd.DataFrame, *, asof: pd.Timestamp) -> dict[str, TeamState]:
    states: dict[str, TeamState] = {}

    def get(team: str) -> TeamState:
        if team not in states:
            states[team] = TeamState()
        return states[team]

    hist = df[df["match_date"] < asof].sort_values(["match_date", "event_slug"])
    for r in hist.itertuples(index=False):
        t1 = str(r.team1_norm)
        t2 = str(r.team2_norm)
        s1 = get(t1)
        s2 = get(t2)
        p_elo = elo_prob(s1.elo - s2.elo)
        score1 = float(r.team1_won)
        delta = ELO_K * (score1 - p_elo)
        s1.elo += delta
        s2.elo -= delta
        s1.games += 1
        s2.games += 1
        s1.win_ema = EMA_ALPHA * score1 + (1 - EMA_ALPHA) * s1.win_ema
        s2.win_ema = EMA_ALPHA * (1 - score1) + (1 - EMA_ALPHA) * s2.win_ema
        match_date = pd.Timestamp(r.match_date)
        s1.last_date = match_date
        s2.last_date = match_date
    return states


def state_for(states: dict[str, TeamState], team: str) -> TeamState:
    return states.get(team, TeamState())


def live_feature_row(
    ev: dict[str, Any],
    *,
    ask1: float,
    ask2: float,
    states: dict[str, TeamState],
) -> pd.DataFrame:
    team1 = ev["outcomes"][0]
    team2 = ev["outcomes"][1]
    team1_norm = norm_team(team1)
    team2_norm = norm_team(team2)
    s1 = state_for(states, team1_norm)
    s2 = state_for(states, team2_norm)
    match_date = pd.Timestamp(ev["gst_dt"])
    elo_diff = s1.elo - s2.elo
    bo = bo_from_title(ev.get("title") or "")
    row = {
        "event_slug": ev["slug"],
        "title": ev["title"],
        "match_date": match_date,
        "team1": team1,
        "team2": team2,
        "team1_norm": team1_norm,
        "team2_norm": team2_norm,
        "p_pm_team1": float(ask1),
        "p_pm_team2": float(ask2),
        "p_pm_favorite": float(max(ask1, ask2)),
        "p_elo_team1": float(elo_prob(elo_diff)),
        "elo_diff": float(elo_diff),
        "games_team1": int(s1.games),
        "games_team2": int(s2.games),
        "games_min": int(min(s1.games, s2.games)),
        "games_diff": int(s1.games - s2.games),
        "win_ema_team1": float(s1.win_ema),
        "win_ema_team2": float(s2.win_ema),
        "win_ema_diff": float(s1.win_ema - s2.win_ema),
        "rest_team1": float(rest_days(s1, match_date)),
        "rest_team2": float(rest_days(s2, match_date)),
        "rest_diff": float(rest_days(s1, match_date) - rest_days(s2, match_date)),
        "volume": float(ev.get("volume") or 0.0),
        "log_volume": float(math.log1p(max(0.0, float(ev.get("volume") or 0.0)))),
        "bo": int(bo),
        "bo_cat": str(bo),
        "tournament_key": tournament_key(ev.get("title") or ""),
    }
    return pd.DataFrame([row])


def score_state_model(model: LiveModel, row: pd.DataFrame) -> tuple[float, float]:
    p_raw = model.model.predict_proba(row[model.features])[:, 1]
    p_model = apply_platt(p_raw, *model.platt)
    p_blend = apply_benter(p_model, row["p_pm_team1"].to_numpy(float), model.benter)
    return float(p_model[0]), float(p_blend[0])


def signal_key(row: dict[str, Any]) -> str:
    return "|".join([
        STRATEGY_NAME,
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
            "favorite_edge": row.get("favorite_edge"),
            "blend_favorite_edge": row.get("blend_favorite_edge"),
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
    favorite_edge_threshold: float,
    price_min: float,
    price_max: float,
    stake: float,
    depth_fraction: float,
    depth_budget_cents: int,
    model_name: str,
    model_cal_days: int,
    min_core_rows: int,
    blend_edge_threshold: float,
) -> tuple[Any, LiveModel | None, list[dict[str, Any]]]:
    now_ts = pd.Timestamp(datetime.now(timezone.utc))
    df = prep_model_frame(df)
    cal = rolling_calibration(
        df,
        asof=now_ts,
        lookback_days=lookback_days,
        min_cal_rows=min_cal_rows,
    )
    live_model = train_live_model(
        df,
        asof=now_ts,
        model_name=model_name,
        cal_days=model_cal_days,
        min_core_rows=min_core_rows,
        min_cal_rows=min_cal_rows,
    )
    states = build_current_states(df, asof=now_ts)
    rows: list[dict[str, Any]] = []

    for ev in events:
        book1 = read_orderbook(ev["tokens"][0], depth_budget_cents)
        book2 = read_orderbook(ev["tokens"][1], depth_budget_cents)
        if book1 is None or book2 is None:
            rows.append({
                **ev,
                "decision": "PASS",
                "base_decision": "PASS",
                "reason": "orderbook unavailable",
                "favorite": None,
                "favorite_token": None,
                "favorite_ask": None,
                "other_ask": None,
                "p_cal_favorite": None,
                "favorite_edge": None,
                "p_model_favorite": None,
                "p_blend_favorite": None,
                "blend_favorite_edge": None,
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

        p_cal, favorite_edge = score_price(cal, favorite_ask) if cal else (None, None)
        base_decision, reason = decision_reason(
            cal=cal,
            edge=favorite_edge,
            favorite_price=favorite_ask,
            threshold=favorite_edge_threshold,
            price_min=price_min,
            price_max=price_max,
            min_gamma=min_gamma,
        )
        decision = base_decision
        p_model_favorite = None
        p_blend_favorite = None
        blend_favorite_edge = None

        if live_model is None:
            if decision == "BET":
                decision = "PASS"
                reason = "state model unavailable"
        else:
            feat = live_feature_row(ev, ask1=ask1, ask2=ask2, states=states)
            p_model_team1, p_blend_team1 = score_state_model(live_model, feat)
            p_model_favorite = p_model_team1 if fav_idx == 0 else 1.0 - p_model_team1
            p_blend_favorite = p_blend_team1 if fav_idx == 0 else 1.0 - p_blend_team1
            blend_favorite_edge = p_blend_favorite - favorite_ask
            if decision == "BET":
                if blend_favorite_edge < blend_edge_threshold:
                    decision = "PASS"
                    reason = f"model blend edge {blend_favorite_edge:+.3f} < {blend_edge_threshold:.3f}"
                else:
                    reason = "favorite calibration + state model blend edge"

        stake_usd = stake_for_signal(stake, favorite_depth, depth_fraction) if decision == "BET" else 0.0
        if decision == "BET" and stake_usd <= 0:
            decision, reason = "PASS", "no depth within slippage budget"

        rows.append({
            **ev,
            "decision": decision,
            "base_decision": base_decision,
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
            "favorite_edge": None if favorite_edge is None else float(favorite_edge),
            "p_model_favorite": None if p_model_favorite is None else float(p_model_favorite),
            "p_blend_favorite": None if p_blend_favorite is None else float(p_blend_favorite),
            "blend_favorite_edge": None if blend_favorite_edge is None else float(blend_favorite_edge),
            "stake": float(stake_usd),
            "shares": float(stake_usd / favorite_ask) if stake_usd > 0 else 0.0,
            "cal_rows": None if cal is None else cal.n_rows,
            "cal_intercept": None if cal is None else cal.intercept,
            "cal_gamma": None if cal is None else cal.gamma,
            "model_name": None if live_model is None else live_model.model_name,
            "model_core_rows": None if live_model is None else live_model.core_rows,
            "model_cal_rows": None if live_model is None else live_model.cal_rows,
            "model_benter_alpha": None if live_model is None else live_model.benter[1],
            "model_benter_gamma": None if live_model is None else live_model.benter[2],
        })
    return cal, live_model, rows


def append_paper_rows(rows: list[dict[str, Any]]) -> None:
    PAPER_CSV.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "decision_at_utc",
        "strategy",
        "event_slug",
        "polymarket_url",
        "title",
        "match_date",
        "outcome_favorite",
        "outcome_other",
        "token_favorite",
        "favorite_ask",
        "other_ask",
        "p_cal_favorite",
        "favorite_edge",
        "p_model_favorite",
        "p_blend_favorite",
        "blend_favorite_edge",
        "cal_gamma",
        "model_name",
        "model_core_rows",
        "model_cal_rows",
        "decision",
        "base_decision",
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
                "strategy": STRATEGY_NAME,
                "event_slug": r["slug"],
                "polymarket_url": r["url"],
                "title": r["title"],
                "match_date": r["gst_dt"].isoformat(),
                "outcome_favorite": r.get("favorite"),
                "outcome_other": r.get("other"),
                "token_favorite": r.get("favorite_token"),
                "favorite_ask": r.get("favorite_ask"),
                "other_ask": r.get("other_ask"),
                "p_cal_favorite": r.get("p_cal_favorite"),
                "favorite_edge": r.get("favorite_edge"),
                "p_model_favorite": r.get("p_model_favorite"),
                "p_blend_favorite": r.get("p_blend_favorite"),
                "blend_favorite_edge": r.get("blend_favorite_edge"),
                "cal_gamma": r.get("cal_gamma"),
                "model_name": r.get("model_name"),
                "model_core_rows": r.get("model_core_rows"),
                "model_cal_rows": r.get("model_cal_rows"),
                "decision": r.get("decision"),
                "base_decision": r.get("base_decision"),
                "reason": r.get("reason"),
                "stake": r.get("stake"),
                "shares": r.get("shares"),
                "outcome": "",
                "pnl": "",
                "settled_at": "",
            })


def fmt(x: Any, digits: int = 4) -> str:
    if x is None or (isinstance(x, float) and pd.isna(x)):
        return "NA"
    if isinstance(x, float):
        return f"{x:.{digits}f}"
    return str(x)


def discord_embed(row: dict[str, Any], *, favorite_edge_threshold: float, price_min: float, price_max: float, blend_edge_threshold: float) -> dict[str, Any]:
    is_bet = row["decision"] == "BET"
    title = f"{row['decision']} CS2 model-assisted favorite: {row.get('favorite') or 'no side'}"
    desc = (
        f"{row['title']}\n"
        f"start_utc `{row['gst_dt'].isoformat()}`\n"
        f"reason `{row['reason']}`"
    )
    fields = [
        {"name": "favorite ask", "value": f"`{fmt(row.get('favorite_ask'))}`", "inline": True},
        {"name": "fav p_cal", "value": f"`{fmt(row.get('p_cal_favorite'))}`", "inline": True},
        {"name": "fav edge", "value": f"`{fmt(row.get('favorite_edge'))}`", "inline": True},
        {"name": "model fav p", "value": f"`{fmt(row.get('p_model_favorite'))}`", "inline": True},
        {"name": "blend fav p", "value": f"`{fmt(row.get('p_blend_favorite'))}`", "inline": True},
        {"name": "blend edge", "value": f"`{fmt(row.get('blend_favorite_edge'))}`", "inline": True},
        {"name": "cal", "value": f"`n={row.get('cal_rows')} gamma={fmt(row.get('cal_gamma'), 3)}`", "inline": True},
        {"name": "model", "value": f"`{row.get('model_name')} core={row.get('model_core_rows')} cal={row.get('model_cal_rows')}`", "inline": True},
        {"name": "policy", "value": f"`fav_edge>={favorite_edge_threshold:.2f}, blend_edge>={blend_edge_threshold:.2f}, ask {price_min:.2f}-{price_max:.2f}`", "inline": False},
        {"name": "paper size", "value": f"`${row.get('stake', 0):.2f}`", "inline": True},
    ]
    return {
        "title": title[:256],
        "url": row["url"],
        "description": desc[:4000],
        "color": 0x2ECC71 if is_bet else 0x95A5A6,
        "fields": fields,
    }


def post_discord(
    rows: list[dict[str, Any]],
    *,
    favorite_edge_threshold: float,
    price_min: float,
    price_max: float,
    blend_edge_threshold: float,
) -> list[dict[str, Any]]:
    webhook = os.environ.get("CS2_DISCORD_WEBHOOK", "").strip()
    if not webhook:
        log("CS2_DISCORD_WEBHOOK not set; skipping Discord")
        return []
    posted: list[dict[str, Any]] = []
    for row in rows:
        body = {
            "content": "[paper-cs2] model-assisted favorite signal - no order placed",
            "embeds": [discord_embed(
                row,
                favorite_edge_threshold=favorite_edge_threshold,
                price_min=price_min,
                price_max=price_max,
                blend_edge_threshold=blend_edge_threshold,
            )],
        }
        try:
            r = requests_post(webhook, body)
            log(f"discord {row['slug']} -> {r.status_code}")
            if r.ok:
                posted.append(row)
            time.sleep(0.2)
        except Exception as exc:
            log(f"discord {row['slug']} failed: {exc}")
    return posted


def requests_post(webhook: str, body: dict[str, Any]) -> Any:
    import requests

    return requests.post(webhook, json=body, timeout=TIMEOUT)


def _load_env_file(
    path: Path,
    *,
    override: bool = False,
    allowed_prefixes: tuple[str, ...] | None = None,
) -> None:
    if not path.exists():
        raise RuntimeError(f"env file does not exist: {path}")
    for line in path.read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        if allowed_prefixes and not key.startswith(allowed_prefixes):
            continue
        value = value.strip().strip('"').strip("'")
        if override:
            os.environ[key] = value
        else:
            os.environ.setdefault(key, value)


def load_execution_env(args: argparse.Namespace) -> None:
    env_path = (
        args.polymarket_env
        or os.environ.get("CS2_POLYMARKET_ENV", "")
        or os.environ.get("POLYMARKET_ENV", "")
    ).strip()
    if env_path:
        _load_env_file(Path(env_path), override=True, allowed_prefixes=("POLYMARKET_",))


def _require_env(name: str) -> str:
    value = os.environ.get(name, "").strip()
    if not value:
        raise RuntimeError(f"missing required env {name}")
    return value


def _import_clob() -> dict[str, Any]:
    wx_site = "/opt/wx-paper-trade/.venv/lib/python3.11/site-packages"
    if Path(wx_site).exists() and wx_site not in sys.path:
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
        "ApiCreds": ApiCreds,
        "AssetType": AssetType,
        "BalanceAllowanceParams": BalanceAllowanceParams,
        "ClobClient": ClobClient,
        "OrderArgs": OrderArgs,
        "OrderType": OrderType,
        "PartialCreateOrderOptions": PartialCreateOrderOptions,
        "Side": Side,
    }


def make_client() -> Any:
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


def get_usdc(client: Any) -> float:
    mod = _import_clob()
    params = mod["BalanceAllowanceParams"](asset_type=mod["AssetType"].COLLATERAL)
    bal = client.get_balance_allowance(params)
    return int(bal.get("balance", "0")) / 1e6


def micro_size_for_price(
    price: float,
    *,
    target_notional: float,
    max_notional: float,
) -> tuple[float, float]:
    """Smallest valid BUY size at or above target_notional.

    Polymarket validates maker amount to 2 decimals and taker amount to
    4 decimals. Prime-cent prices like 77c require a notional above $1 for
    both constraints to be exactly satisfiable.
    """
    price_cents = int(round(float(price) * CENTS_SCALE))
    if price_cents <= 0:
        raise ValueError(f"invalid price {price!r}")
    target_cents = int(round(max(target_notional, MIN_ORDER_NOTIONAL_USD) * CENTS_SCALE))
    max_cents = int(round(max_notional * CENTS_SCALE))
    for maker_cents in range(target_cents, max_cents + 1):
        size_units = maker_cents * SIZE_SCALE
        if size_units % price_cents == 0:
            size = size_units // price_cents / SIZE_SCALE
            notional = maker_cents / CENTS_SCALE
            return float(size), float(notional)
    raise ValueError(
        f"could not construct valid micro order size for price={price:.2f} "
        f"within ${target_notional:.2f}-${max_notional:.2f}"
    )


def live_order_key(row: dict[str, Any]) -> str:
    return "|".join([
        STRATEGY_NAME,
        str(row.get("slug") or ""),
        str(row.get("favorite_token") or ""),
    ])


def load_live_state(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {"filled": {}}
    try:
        state = json.loads(path.read_text())
    except Exception:
        return {"filled": {}}
    if not isinstance(state, dict):
        return {"filled": {}}
    state.setdefault("filled", {})
    return state


def save_live_state(path: Path, state: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(state, indent=2, sort_keys=True, default=str))
    tmp.replace(path)


def spent_today_from_csv(path: Path) -> float:
    if not path.exists():
        return 0.0
    today = datetime.now(timezone.utc).date().isoformat()
    total = 0.0
    try:
        with path.open(newline="") as f:
            for row in csv.DictReader(f):
                if not str(row.get("decision_at_utc", "")).startswith(today):
                    continue
                if str(row.get("matched", "")).lower() != "true":
                    continue
                total += float(row.get("paid") or 0.0)
    except Exception as exc:
        log(f"spent_today_from_csv failed: {exc}")
    return total


def _matched_fill(resp: dict[str, Any]) -> tuple[float, float] | None:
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


def execute_order(client: Any, *, token_id: str, price: float, size: float) -> tuple[dict[str, Any], str, tuple[float, float] | None]:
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


def execution_enabled(args: argparse.Namespace) -> bool:
    if not args.execute:
        return False
    env_execute = os.environ.get("CS2_LIVE_EXECUTE", "0") == "1"
    sport_kill = os.environ.get("CS2_DISABLE_AUTOTRADE", "0") == "1"
    live_kill = os.environ.get("CS2_DISABLE_LIVE_AUTOTRADE", "1") == "1"
    if not env_execute:
        log("--execute requested but CS2_LIVE_EXECUTE!=1; live execution disabled")
        return False
    if sport_kill or live_kill:
        log(
            "--execute requested but CS2 kill switch is active "
            f"(CS2_DISABLE_AUTOTRADE={sport_kill}, CS2_DISABLE_LIVE_AUTOTRADE={live_kill})"
        )
        return False
    return True


def live_discord_webhook() -> str:
    return (
        os.environ.get("CS2_LIVE_DISCORD_WEBHOOK")
        or os.environ.get("CS2_DISCORD_WEBHOOK")
        or ""
    ).strip()


def post_live_discord(title: str, description: str, *, url: str | None, color: int) -> None:
    webhook = live_discord_webhook()
    if not webhook:
        log("live discord webhook not set; skipping live notification")
        return
    body = {
        "content": "[live-cs2] model-assisted favorite",
        "embeds": [{
            "title": title[:256],
            "description": description[:4000],
            "url": url or None,
            "color": color,
        }],
    }
    try:
        r = requests_post(webhook, body)
        log(f"live discord -> {r.status_code}")
    except Exception as exc:
        log(f"live discord failed: {exc}")


def append_live_row(path: Path, row: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "decision_at_utc",
        "strategy",
        "event_slug",
        "polymarket_url",
        "title",
        "match_date",
        "outcome_favorite",
        "token_favorite",
        "favorite_ask",
        "fresh_ask",
        "limit_price",
        "p_cal_favorite",
        "favorite_edge",
        "p_model_favorite",
        "p_blend_favorite",
        "blend_favorite_edge",
        "limit_edge",
        "cal_gamma",
        "model_name",
        "stake_target",
        "size",
        "notional",
        "matched",
        "paid",
        "filled_shares",
        "wallet_before",
        "wallet_after",
        "error",
        "result",
    ]
    write_header = not path.exists()
    with path.open("a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        if write_header:
            writer.writeheader()
        writer.writerow({name: row.get(name, "") for name in fieldnames})


def revalidate_live_row(row: dict[str, Any], args: argparse.Namespace) -> tuple[dict[str, Any] | None, str]:
    start = row.get("gst_dt")
    if start is not None:
        start_ts = pd.Timestamp(start)
        if start_ts.tzinfo is None:
            start_ts = start_ts.tz_localize(timezone.utc)
        now_ts = pd.Timestamp(datetime.now(timezone.utc))
        min_start = now_ts + pd.Timedelta(minutes=args.min_start_delay_min)
        if start_ts <= min_start:
            return None, (
                f"start guard: {start_ts.isoformat()} <= "
                f"now+{args.min_start_delay_min:.0f}m"
            )

    fav_token = row.get("favorite_token")
    other_token = row.get("other_token")
    if not fav_token or not other_token:
        return None, "missing token ids"
    fav_quote = read_orderbook(str(fav_token), args.depth_budget_cents)
    other_quote = read_orderbook(str(other_token), args.depth_budget_cents)
    if fav_quote is None or other_quote is None:
        return None, "orderbook unavailable during revalidation"
    fresh_ask, fresh_depth = fav_quote
    other_ask, _ = other_quote
    if fresh_ask < args.price_min or fresh_ask > args.price_max:
        return None, f"fresh ask {fresh_ask:.3f} outside [{args.price_min:.2f},{args.price_max:.2f}]"
    if fresh_ask < other_ask:
        return None, f"selected side no longer favorite: fresh={fresh_ask:.3f} other={other_ask:.3f}"
    if abs(fresh_ask - float(row.get("favorite_ask") or fresh_ask)) > args.max_reprice_drift:
        return None, f"ask drifted from {row.get('favorite_ask')} to {fresh_ask:.3f}"

    limit_price = round(min(0.99, fresh_ask + args.ask_buffer), 2)
    p_blend = row.get("p_blend_favorite")
    if p_blend is None:
        return None, "missing blend probability"
    limit_edge = float(p_blend) - limit_price
    if limit_edge < args.live_min_limit_edge:
        return None, f"limit edge {limit_edge:+.3f} < {args.live_min_limit_edge:+.3f}"

    size, notional = micro_size_for_price(
        limit_price,
        target_notional=args.stake,
        max_notional=args.max_notional_per_trade,
    )
    if notional > args.max_notional_per_trade:
        return None, f"notional ${notional:.2f} > ${args.max_notional_per_trade:.2f}"
    if fresh_depth * args.depth_fraction < notional:
        return None, (
            f"depth block: ${fresh_depth:.2f} * {args.depth_fraction:.2f} "
            f"< ${notional:.2f}"
        )
    return {
        "fresh_ask": fresh_ask,
        "limit_price": limit_price,
        "limit_edge": limit_edge,
        "size": size,
        "notional": notional,
    }, ""


def execute_live_rows(rows: list[dict[str, Any]], args: argparse.Namespace) -> list[dict[str, Any]]:
    if not rows:
        log("live execute: no candidate rows")
        return []
    load_execution_env(args)
    client = make_client()
    state_path = Path(args.live_state)
    live_csv = Path(args.live_csv)
    state = load_live_state(state_path)
    spent_today = spent_today_from_csv(live_csv)
    executed: list[dict[str, Any]] = []
    log(
        f"live execute: candidates={len(rows)} spent_today=${spent_today:.2f} "
        f"cap=${args.max_daily_spend:.2f}"
    )

    for row in rows:
        if row.get("decision") != "BET":
            continue
        key = live_order_key(row)
        if key in state.get("filled", {}):
            log(f"live skip {row['slug']}: already filled")
            continue

        now = datetime.now(timezone.utc).isoformat(timespec="seconds")
        live_row = {
            "decision_at_utc": now,
            "strategy": STRATEGY_NAME,
            "event_slug": row.get("slug"),
            "polymarket_url": row.get("url"),
            "title": row.get("title"),
            "match_date": row.get("gst_dt").isoformat() if row.get("gst_dt") else "",
            "outcome_favorite": row.get("favorite"),
            "token_favorite": row.get("favorite_token"),
            "favorite_ask": row.get("favorite_ask"),
            "p_cal_favorite": row.get("p_cal_favorite"),
            "favorite_edge": row.get("favorite_edge"),
            "p_model_favorite": row.get("p_model_favorite"),
            "p_blend_favorite": row.get("p_blend_favorite"),
            "blend_favorite_edge": row.get("blend_favorite_edge"),
            "cal_gamma": row.get("cal_gamma"),
            "model_name": row.get("model_name"),
            "stake_target": args.stake,
            "matched": False,
        }
        try:
            plan, reason = revalidate_live_row(row, args)
        except Exception as exc:
            plan, reason = None, f"{type(exc).__name__}: {exc}"
        if plan is None:
            live_row["error"] = reason
            append_live_row(live_csv, live_row)
            log(f"live skip {row['slug']}: {reason}")
            continue
        live_row.update(plan)

        if spent_today + plan["notional"] > args.max_daily_spend:
            reason = f"daily spend cap ${spent_today:.2f}+${plan['notional']:.2f} > ${args.max_daily_spend:.2f}"
            live_row["error"] = reason
            append_live_row(live_csv, live_row)
            log(f"live skip {row['slug']}: {reason}")
            continue

        bal_before = get_usdc(client)
        live_row["wallet_before"] = bal_before
        if bal_before - plan["notional"] < args.min_wallet_reserve:
            reason = (
                f"reserve block: wallet ${bal_before:.2f} - ${plan['notional']:.2f} "
                f"< ${args.min_wallet_reserve:.2f}"
            )
            live_row["error"] = reason
            append_live_row(live_csv, live_row)
            post_live_discord(
                f"SKIP reserve · {row.get('favorite')}",
                f"{row.get('title')}\n{reason}",
                url=row.get("url"),
                color=0xF1C40F,
            )
            log(f"live skip {row['slug']}: {reason}")
            continue

        result, err, fill = execute_order(
            client,
            token_id=str(row["favorite_token"]),
            price=float(plan["limit_price"]),
            size=float(plan["size"]),
        )
        live_row["result"] = json.dumps(result, default=str)[:1500]
        live_row["error"] = err
        bal_after = get_usdc(client)
        live_row["wallet_after"] = bal_after
        if fill is not None:
            shares, paid = fill
            live_row["matched"] = True
            live_row["filled_shares"] = shares
            live_row["paid"] = paid
            spent_today += paid
            state.setdefault("filled", {})[key] = {
                "filled_at_utc": now,
                "event_slug": row.get("slug"),
                "token": row.get("favorite_token"),
                "paid": paid,
                "shares": shares,
                "limit_price": plan["limit_price"],
            }
            save_live_state(state_path, state)
            post_live_discord(
                f"LIVE FILLED · BUY {row.get('favorite')}",
                (
                    f"{row.get('title')}\n"
                    f"limit `${plan['limit_price']:.2f}` · paid `${paid:.2f}` · "
                    f"shares `{shares:.4f}`\n"
                    f"blend_p `{float(row['p_blend_favorite']):.3f}` · "
                    f"limit_edge `{plan['limit_edge']:+.3f}` · "
                    f"gamma `{float(row['cal_gamma']):.3f}`\n"
                    f"wallet `${bal_before:.2f}` -> `${bal_after:.2f}`"
                ),
                url=row.get("url"),
                color=0x2ECC71,
            )
        else:
            post_live_discord(
                f"LIVE FAILED · BUY {row.get('favorite')}",
                (
                    f"{row.get('title')}\n"
                    f"limit `${plan['limit_price']:.2f}` · size `{plan['size']:.4f}` · "
                    f"notional `${plan['notional']:.2f}`\n"
                    f"```{err[:500]}```"
                ),
                url=row.get("url"),
                color=0xE74C3C,
            )
        append_live_row(live_csv, live_row)
        executed.append(live_row)
        time.sleep(0.25)
    return executed


def cmd_scan(args: argparse.Namespace) -> int:
    load_env()
    execute_mode = execution_enabled(args)
    df = load_features()
    events = fetch_upcoming_events(args.hours_ahead)
    log(f"found {len(events)} upcoming CS2 match-winner event(s)")
    cal, live_model, rows = score_live_events(
        df=df,
        events=events,
        lookback_days=args.lookback_days,
        min_cal_rows=args.min_cal_rows,
        min_gamma=args.min_gamma,
        favorite_edge_threshold=args.threshold,
        price_min=args.price_min,
        price_max=args.price_max,
        stake=args.stake,
        depth_fraction=args.depth_fraction,
        depth_budget_cents=args.depth_budget_cents,
        model_name=args.model_name,
        model_cal_days=args.model_cal_days,
        min_core_rows=args.min_core_rows,
        blend_edge_threshold=args.blend_edge_threshold,
    )
    payload = {
        "policy": {
            "name": STRATEGY_NAME,
            "lookback_days": args.lookback_days,
            "min_cal_rows": args.min_cal_rows,
            "min_gamma": args.min_gamma,
            "favorite_edge_threshold": args.threshold,
            "price_min": args.price_min,
            "price_max": args.price_max,
            "stake": args.stake,
            "depth_fraction": args.depth_fraction,
            "model_name": args.model_name,
            "model_cal_days": args.model_cal_days,
            "blend_edge_threshold": args.blend_edge_threshold,
        },
        "calibration": None if cal is None else {
            "rows": cal.n_rows,
            "intercept": cal.intercept,
            "gamma": cal.gamma,
            "train_start": str(cal.train_start),
            "train_end": str(cal.train_end),
        },
        "model": None if live_model is None else {
            "name": live_model.model_name,
            "core_rows": live_model.core_rows,
            "cal_rows": live_model.cal_rows,
            "cal_start": str(live_model.cal_start),
            "benter_alpha_model": live_model.benter[1],
            "benter_gamma_market": live_model.benter[2],
        },
        "events": [
            {
                "slug": r["slug"],
                "start": r["gst_dt"].isoformat(),
                "favorite": r.get("favorite"),
                "favorite_ask": r.get("favorite_ask"),
                "p_cal_favorite": r.get("p_cal_favorite"),
                "favorite_edge": r.get("favorite_edge"),
                "p_blend_favorite": r.get("p_blend_favorite"),
                "blend_favorite_edge": r.get("blend_favorite_edge"),
                "base_decision": r.get("base_decision"),
                "decision": r.get("decision"),
                "reason": r.get("reason"),
                "url": r.get("url"),
            }
            for r in rows
        ],
    }
    if not args.quiet:
        print(json.dumps(payload, indent=2, default=str))

    if args.execute:
        if not execute_mode:
            log("live execute requested but disabled; exiting without paper alert side effects")
            return 0
        live_candidates = select_alert_rows(rows, args.notify)
        live_rows = execute_live_rows(live_candidates, args)
        log(f"live execute complete: wrote {len(live_rows)} attempt row(s)")
        return 0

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
            favorite_edge_threshold=args.threshold,
            price_min=args.price_min,
            price_max=args.price_max,
            blend_edge_threshold=args.blend_edge_threshold,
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
    scan = sub.add_parser("scan")
    scan.add_argument("--hours-ahead", type=int, default=DEFAULT_HOURS_AHEAD)
    scan.add_argument("--lookback-days", type=int, default=DEFAULT_LOOKBACK_DAYS)
    scan.add_argument("--min-cal-rows", type=int, default=DEFAULT_MIN_CAL_ROWS)
    scan.add_argument("--min-gamma", type=float, default=DEFAULT_MIN_GAMMA)
    scan.add_argument("--threshold", type=float, default=DEFAULT_THRESHOLD)
    scan.add_argument("--price-min", type=float, default=DEFAULT_PRICE_MIN)
    scan.add_argument("--price-max", type=float, default=DEFAULT_PRICE_MAX)
    scan.add_argument("--stake", type=float, default=DEFAULT_STAKE)
    scan.add_argument("--depth-fraction", type=float, default=DEFAULT_DEPTH_FRACTION)
    scan.add_argument("--depth-budget-cents", type=int, default=3)
    scan.add_argument("--model-name", default=DEFAULT_MODEL_NAME)
    scan.add_argument("--model-cal-days", type=int, default=DEFAULT_MODEL_CAL_DAYS)
    scan.add_argument("--min-core-rows", type=int, default=DEFAULT_MIN_CORE_ROWS)
    scan.add_argument("--blend-edge-threshold", type=float, default=DEFAULT_MODEL_BLEND_EDGE_THRESHOLD)
    scan.add_argument("--write-csv", action="store_true")
    scan.add_argument("--no-discord", action="store_true")
    scan.add_argument("--quiet", action="store_true")
    scan.add_argument("--notify", choices=("bets", "all", "none"), default="bets")
    scan.add_argument("--alert-state", default=str(ALERT_STATE_PATH))
    scan.add_argument("--no-dedupe-alerts", action="store_true")
    scan.add_argument("--execute", action="store_true", help="Place real orders only when CS2_LIVE_EXECUTE=1 and kill switch is off.")
    scan.add_argument("--polymarket-env", default="", help="Optional env file containing POLYMARKET_* credentials.")
    scan.add_argument("--live-state", default=str(LIVE_STATE_PATH))
    scan.add_argument("--live-csv", default=str(LIVE_CSV))
    scan.add_argument("--max-daily-spend", type=float, default=DEFAULT_LIVE_MAX_DAILY_SPEND)
    scan.add_argument("--max-notional-per-trade", type=float, default=DEFAULT_LIVE_MAX_NOTIONAL)
    scan.add_argument("--min-wallet-reserve", type=float, default=DEFAULT_LIVE_MIN_WALLET_RESERVE)
    scan.add_argument("--ask-buffer", type=float, default=DEFAULT_LIVE_ASK_BUFFER)
    scan.add_argument("--live-min-limit-edge", type=float, default=DEFAULT_LIVE_MIN_LIMIT_EDGE)
    scan.add_argument("--max-reprice-drift", type=float, default=0.02)
    scan.add_argument("--min-start-delay-min", type=float, default=DEFAULT_LIVE_MIN_START_DELAY_MIN)
    scan.set_defaults(func=cmd_scan)
    return ap


def main() -> int:
    args = build_parser().parse_args()
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
