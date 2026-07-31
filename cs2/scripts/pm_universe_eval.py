#!/usr/bin/env python3
"""Evaluate a CS2 PM-listed-universe Elo baseline.

This is a fallback model. It uses only prior Polymarket-listed CS2 match
results to build pre-match team state, then compares that state to the
Polymarket pre-tip price history.

It is useful as a feasibility gate, not as a final deployable model.
"""
from __future__ import annotations

import argparse
import json
import math
import re
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit, logit

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data" / "historical"
EVENTS = DATA / "gamma_events.json"
PRICES = DATA / "pm_prices.json"
FEATURES = DATA / "pm_universe_features.parquet"
REPORT = DATA / "pm_universe_eval_report.json"

ELO_K = 24.0
ELO_SCALE = 400.0
EMA_ALPHA = 0.20
EPS = 1e-9


@dataclass
class TeamState:
    elo: float = 1500.0
    games: int = 0
    win_ema: float = 0.50
    last_date: pd.Timestamp | None = None


def norm_team(value: Any) -> str:
    s = "" if value is None else str(value).lower().replace("&", "and")
    s = re.sub(r"[^a-z0-9]+", " ", s)
    s = " ".join(s.split())
    aliases = {
        "natus vincere": "navi",
        "na vi": "navi",
        "the mongolz": "mongolz",
        "team spirit": "spirit",
        "spirit academy": "spirit academy",
        "betboom team": "betboom",
        "bb team": "betboom",
        "virtus pro": "vp",
        "vp prodigy": "vp prodigy",
        "mouz nxt": "mouz nxt",
    }
    for suffix in (" esports", " gaming", " clan", " team"):
        if s.endswith(suffix):
            s = s[: -len(suffix)].strip()
    return aliases.get(s, s)


def parse_jsonish(value: Any) -> Any:
    if isinstance(value, str):
        try:
            return json.loads(value)
        except Exception:
            return value
    return value


def to_unix(value: str) -> int:
    s = str(value).strip().replace("Z", "+00:00")
    if " " in s and "T" not in s:
        s = s.replace(" ", "T", 1)
    if s.endswith("+00"):
        s += ":00"
    dt = datetime.fromisoformat(s)
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return int(dt.astimezone(timezone.utc).timestamp())


def latest_price_before(history: list[dict[str, Any]], gst: int, buffer_sec: int) -> tuple[float | None, int | None]:
    points = []
    for row in history or []:
        try:
            t = int(row["t"])
            p = float(row["p"])
        except Exception:
            continue
        if t <= gst - buffer_sec and 0.0 < p < 1.0:
            points.append((t, p))
    if not points:
        return None, None
    t, p = max(points, key=lambda x: x[0])
    return p, t


def bo_from_title(title: str) -> int:
    m = re.search(r"\bBO(\d+)\b", title or "", re.I)
    return int(m.group(1)) if m else 3


def tournament_key(title: str) -> str:
    if " - " in (title or ""):
        part = title.rsplit(" - ", 1)[-1]
    else:
        part = title or ""
    part = part.lower()
    for key in ("iem", "blast", "pgl", "esl challenger", "cct", "roman imperium", "a1 gaming", "rush b"):
        if key in part:
            return key.replace(" ", "_")
    return "other"


def build_matches(*, price_buffer_sec: int) -> pd.DataFrame:
    events = json.loads(EVENTS.read_text())
    prices = json.loads(PRICES.read_text()) if PRICES.exists() else {}
    rows: list[dict[str, Any]] = []

    for slug, ev in events.items():
        m = ev.get("market") or {}
        outcomes = parse_jsonish(m.get("outcomes")) or []
        tokens = parse_jsonish(m.get("clobTokenIds")) or []
        outcome_prices = parse_jsonish(m.get("outcomePrices")) or []
        if len(outcomes) != 2 or len(tokens) < 2 or len(outcome_prices) != 2:
            continue
        try:
            resolved = [float(x) for x in outcome_prices]
        except Exception:
            continue
        if sorted(resolved) != [0.0, 1.0]:
            continue
        gst_raw = m.get("gameStartTime")
        if not gst_raw:
            continue
        try:
            gst = to_unix(gst_raw)
        except Exception:
            continue
        key1 = f"{tokens[0]}@{gst}"
        key2 = f"{tokens[1]}@{gst}"
        p_pm_1, p_ts_1 = latest_price_before(prices.get(key1, []), gst, price_buffer_sec)
        p_pm_2, p_ts_2 = latest_price_before(prices.get(key2, []), gst, price_buffer_sec)
        if p_pm_1 is None or p_pm_2 is None:
            continue
        if not (0.02 <= p_pm_1 <= 0.98 and 0.02 <= p_pm_2 <= 0.98):
            continue

        title = ev.get("title") or m.get("question") or slug
        rows.append({
            "event_slug": slug,
            "title": title,
            "match_date": datetime.fromtimestamp(gst, tz=timezone.utc),
            "team1": str(outcomes[0]),
            "team2": str(outcomes[1]),
            "team1_norm": norm_team(outcomes[0]),
            "team2_norm": norm_team(outcomes[1]),
            "team1_won": int(resolved[0] == 1.0),
            "p_pm_team1": float(p_pm_1),
            "p_pm_team2": float(p_pm_2),
            "pm_price_ts": datetime.fromtimestamp(int(p_ts_1), tz=timezone.utc) if p_ts_1 else pd.NaT,
            "pm_price_ts_team2": datetime.fromtimestamp(int(p_ts_2), tz=timezone.utc) if p_ts_2 else pd.NaT,
            "pm_pretip_age_min": (gst - int(p_ts_1)) / 60.0 if p_ts_1 else np.nan,
            "pm_pretip_age_min_team2": (gst - int(p_ts_2)) / 60.0 if p_ts_2 else np.nan,
            "pm_price_sum": float(p_pm_1 + p_pm_2),
            "volume": float(ev.get("volume") or m.get("volumeNum") or 0.0),
            "bo": bo_from_title(title),
            "tournament_key": tournament_key(title),
        })
    df = pd.DataFrame(rows)
    if df.empty:
        return df
    return df.sort_values(["match_date", "event_slug"]).reset_index(drop=True)


def rest_days(state: TeamState, match_date: pd.Timestamp) -> float:
    if state.last_date is None:
        return 30.0
    return float(max(0, min(60, (match_date - state.last_date).days)))


def elo_prob(diff: float) -> float:
    return 1.0 / (1.0 + 10.0 ** (-diff / ELO_SCALE))


def build_feature_frame(matches: pd.DataFrame) -> pd.DataFrame:
    states: dict[str, TeamState] = {}
    rows: list[dict[str, Any]] = []

    def get(team: str) -> TeamState:
        if team not in states:
            states[team] = TeamState()
        return states[team]

    for r in matches.itertuples(index=False):
        t1 = str(r.team1_norm)
        t2 = str(r.team2_norm)
        s1 = get(t1)
        s2 = get(t2)
        match_date = pd.Timestamp(r.match_date)
        diff = s1.elo - s2.elo
        p_elo = elo_prob(diff)

        rows.append({
            "event_slug": r.event_slug,
            "title": r.title,
            "match_date": match_date,
            "team1": r.team1,
            "team2": r.team2,
            "team1_norm": t1,
            "team2_norm": t2,
            "team1_won": int(r.team1_won),
            "p_pm_team1": float(r.p_pm_team1),
            "p_pm_team2": float(r.p_pm_team2),
            "pm_price_sum": float(r.pm_price_sum),
            "p_elo_team1": float(p_elo),
            "elo_team1": float(s1.elo),
            "elo_team2": float(s2.elo),
            "elo_diff": float(diff),
            "games_team1": int(s1.games),
            "games_team2": int(s2.games),
            "games_min": int(min(s1.games, s2.games)),
            "win_ema_team1": float(s1.win_ema),
            "win_ema_team2": float(s2.win_ema),
            "win_ema_diff": float(s1.win_ema - s2.win_ema),
            "rest_team1": rest_days(s1, match_date),
            "rest_team2": rest_days(s2, match_date),
            "bo": int(r.bo),
            "tournament_key": r.tournament_key,
            "volume": float(r.volume),
            "pm_pretip_age_min": float(r.pm_pretip_age_min),
            "pm_pretip_age_min_team2": float(r.pm_pretip_age_min_team2),
        })

        score1 = float(r.team1_won)
        exp1 = p_elo
        delta = ELO_K * (score1 - exp1)
        s1.elo += delta
        s2.elo -= delta
        s1.games += 1
        s2.games += 1
        s1.win_ema = EMA_ALPHA * score1 + (1 - EMA_ALPHA) * s1.win_ema
        s2.win_ema = EMA_ALPHA * (1 - score1) + (1 - EMA_ALPHA) * s2.win_ema
        s1.last_date = match_date
        s2.last_date = match_date

    return pd.DataFrame(rows)


def logloss(p: np.ndarray, y: np.ndarray) -> float:
    p = np.clip(p, EPS, 1 - EPS)
    return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))


def rho2(p: np.ndarray, y: np.ndarray) -> float:
    return 1.0 - logloss(p, y) / math.log(2.0)


def fit_alpha_gamma(p_solo: np.ndarray, p_market: np.ndarray, y: np.ndarray) -> tuple[float, float]:
    lf = logit(np.clip(p_solo, EPS, 1 - EPS))
    lm = logit(np.clip(p_market, EPS, 1 - EPS))

    def loss(theta: np.ndarray) -> float:
        p = expit(theta[0] * lf + theta[1] * lm)
        return logloss(p, y)

    res = minimize(loss, x0=np.array([0.2, 0.8]), method="Nelder-Mead", options={"maxiter": 5000})
    return float(res.x[0]), float(res.x[1])


def fit_intercept_gamma(p_market: np.ndarray, y: np.ndarray) -> tuple[float, float]:
    lm = logit(np.clip(p_market, EPS, 1 - EPS))

    def loss(theta: np.ndarray) -> float:
        p = expit(theta[0] + theta[1] * lm)
        return logloss(p, y)

    res = minimize(loss, x0=np.array([0.0, 1.0]), method="Nelder-Mead", options={"maxiter": 5000})
    return float(res.x[0]), float(res.x[1])


def simulate_thresholds(df: pd.DataFrame, p_col: str, thresholds: list[float]) -> list[dict[str, Any]]:
    out = []
    y = df["team1_won"].astype(int).to_numpy()
    p_model = df[p_col].astype(float).to_numpy()
    p_market_1 = df["p_pm_team1"].astype(float).to_numpy()
    p_market_2 = df["p_pm_team2"].astype(float).to_numpy()
    for th in thresholds:
        edge1 = p_model - p_market_1
        edge2 = (1.0 - p_model) - p_market_2
        choose1 = edge1 >= edge2
        best_edge = np.where(choose1, edge1, edge2)
        bet = best_edge >= th
        if not bet.any():
            out.append({"threshold": th, "bets": 0, "wins": 0, "win_rate": None, "pnl": 0.0, "roi": None})
            continue
        side_price = np.where(choose1, p_market_1, p_market_2)
        won = np.where(choose1, y == 1, y == 0)
        pnl = np.where(won, 1.0 / side_price - 1.0, -1.0)
        out.append({
            "threshold": th,
            "bets": int(bet.sum()),
            "wins": int(won[bet].sum()),
            "win_rate": float(won[bet].mean()),
            "pnl": float(pnl[bet].sum()),
            "roi": float(pnl[bet].mean()),
            "avg_price": float(side_price[bet].mean()),
        })
    return out


def simulate_favorite_thresholds(df: pd.DataFrame, thresholds: list[float]) -> list[dict[str, Any]]:
    out = []
    edge = df["favorite_edge"].astype(float).to_numpy()
    side_price = df["p_pm_favorite"].astype(float).to_numpy()
    won = df["favorite_won"].astype(bool).to_numpy()
    for th in thresholds:
        bet = edge >= th
        if not bet.any():
            out.append({"threshold": th, "bets": 0, "wins": 0, "win_rate": None, "pnl": 0.0, "roi": None})
            continue
        pnl = np.where(won, 1.0 / side_price - 1.0, -1.0)
        out.append({
            "threshold": th,
            "bets": int(bet.sum()),
            "wins": int(won[bet].sum()),
            "win_rate": float(won[bet].mean()),
            "pnl": float(pnl[bet].sum()),
            "roi": float(pnl[bet].mean()),
            "avg_price": float(side_price[bet].mean()),
        })
    return out


def favorite_band_report(test: pd.DataFrame) -> list[dict[str, Any]]:
    frame = test.copy()
    frame["favorite_band"] = pd.cut(
        frame["p_pm_favorite"],
        [0.50, 0.55, 0.60, 0.65, 0.70, 0.75, 0.80, 0.85, 0.90, 0.95, 0.99],
        include_lowest=True,
    )
    rows = (
        frame.groupby("favorite_band", observed=True)
        .agg(
            n=("favorite_won", "size"),
            win_rate=("favorite_won", "mean"),
            avg_price=("p_pm_favorite", "mean"),
            avg_edge=("favorite_edge", "mean"),
        )
        .reset_index()
    )
    rows["favorite_band"] = rows["favorite_band"].astype(str)
    return rows.to_dict(orient="records")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--cal-start", default="2025-12-01")
    ap.add_argument("--test-start", default="2026-01-15")
    ap.add_argument(
        "--price-buffer-sec",
        type=int,
        default=60,
        help="use the latest price at least this many seconds before scheduled start",
    )
    args = ap.parse_args()

    matches = build_matches(price_buffer_sec=args.price_buffer_sec)
    if matches.empty:
        raise SystemExit("no CS2 matches with pre-tip PM prices; run fetch_polymarket first")
    features = build_feature_frame(matches)
    features["p_pm_favorite"] = np.maximum(features["p_pm_team1"], features["p_pm_team2"])
    features["favorite_is_team1"] = (features["p_pm_team1"] >= features["p_pm_team2"]).astype(int)
    features["favorite_won"] = np.where(
        features["favorite_is_team1"] == 1,
        features["team1_won"],
        1 - features["team1_won"],
    ).astype(int)

    cal_start = pd.Timestamp(args.cal_start, tz="UTC")
    test_start = pd.Timestamp(args.test_start, tz="UTC")
    cal = features[(features["match_date"] >= cal_start) & (features["match_date"] < test_start)].copy()
    test = features[features["match_date"] >= test_start].copy()
    if len(cal) < 30 or len(test) < 30:
        raise SystemExit(f"not enough cal/test rows: cal={len(cal)} test={len(test)}")

    a, g = fit_alpha_gamma(
        cal["p_elo_team1"].to_numpy(float),
        cal["p_pm_team1"].to_numpy(float),
        cal["team1_won"].to_numpy(int),
    )
    fav_intercept, fav_gamma = fit_intercept_gamma(
        cal["p_pm_favorite"].to_numpy(float),
        cal["favorite_won"].to_numpy(int),
    )
    for frame in (features, cal, test):
        frame["p_blend_team1"] = expit(
            a * logit(np.clip(frame["p_elo_team1"].to_numpy(float), EPS, 1 - EPS))
            + g * logit(np.clip(frame["p_pm_team1"].to_numpy(float), EPS, 1 - EPS))
        )
        frame["p_favorite_calibrated"] = expit(
            fav_intercept
            + fav_gamma * logit(np.clip(frame["p_pm_favorite"].to_numpy(float), EPS, 1 - EPS))
        )
        frame["favorite_edge"] = frame["p_favorite_calibrated"] - frame["p_pm_favorite"]

    y_test = test["team1_won"].to_numpy(int)
    y_fav_test = test["favorite_won"].to_numpy(int)
    thresholds = [0.01, 0.02, 0.03, 0.05, 0.07, 0.10, 0.15]
    report = {
        "policy": "PM-listed-universe CS2 baseline; prior PM outcomes only; PM price is pre-tip last-trade proxy",
        "rows": int(len(features)),
        "date_min": str(features["match_date"].min()),
        "date_max": str(features["match_date"].max()),
        "cal_start": args.cal_start,
        "test_start": args.test_start,
        "price_buffer_sec": int(args.price_buffer_sec),
        "cal_rows": int(len(cal)),
        "test_rows": int(len(test)),
        "alpha": float(a),
        "gamma": float(g),
        "test_logloss": {
            "elo": logloss(test["p_elo_team1"].to_numpy(float), y_test),
            "market": logloss(test["p_pm_team1"].to_numpy(float), y_test),
            "blend": logloss(test["p_blend_team1"].to_numpy(float), y_test),
            "favorite_market": logloss(test["p_pm_favorite"].to_numpy(float), y_fav_test),
            "favorite_calibrated": logloss(test["p_favorite_calibrated"].to_numpy(float), y_fav_test),
        },
        "test_rho2": {
            "elo": rho2(test["p_elo_team1"].to_numpy(float), y_test),
            "market": rho2(test["p_pm_team1"].to_numpy(float), y_test),
            "blend": rho2(test["p_blend_team1"].to_numpy(float), y_test),
            "favorite_market": rho2(test["p_pm_favorite"].to_numpy(float), y_fav_test),
            "favorite_calibrated": rho2(test["p_favorite_calibrated"].to_numpy(float), y_fav_test),
        },
        "thresholds_elo": simulate_thresholds(test, "p_elo_team1", thresholds),
        "thresholds_blend": simulate_thresholds(test, "p_blend_team1", thresholds),
        "favorite_calibration": {
            "intercept": float(fav_intercept),
            "gamma": float(fav_gamma),
            "interpretation": "gamma > 1 implies Polymarket favorites were underpriced in the calibration window",
        },
        "thresholds_favorite_calibrated": simulate_favorite_thresholds(test, thresholds),
        "favorite_bands_test": favorite_band_report(test),
        "by_tournament_test": (
            test.assign(correct_market=((test["p_pm_team1"] >= 0.5).astype(int) == test["team1_won"]))
            .groupby("tournament_key")
            .agg(n=("event_slug", "size"), market_acc=("correct_market", "mean"), volume_med=("volume", "median"))
            .sort_values("n", ascending=False)
            .reset_index()
            .to_dict(orient="records")
        ),
    }
    REPORT.write_text(json.dumps(report, indent=2))
    FEATURES.parent.mkdir(parents=True, exist_ok=True)
    features.to_parquet(FEATURES, index=False)

    print(json.dumps({
        "rows": report["rows"],
        "date_min": report["date_min"],
        "date_max": report["date_max"],
        "cal_rows": report["cal_rows"],
        "test_rows": report["test_rows"],
        "alpha": report["alpha"],
        "gamma": report["gamma"],
        "test_logloss": report["test_logloss"],
        "test_rho2": report["test_rho2"],
        "thresholds_blend": report["thresholds_blend"],
        "favorite_calibration": report["favorite_calibration"],
        "thresholds_favorite_calibrated": report["thresholds_favorite_calibrated"],
    }, indent=2))
    print(f"wrote {FEATURES}")
    print(f"wrote {REPORT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
