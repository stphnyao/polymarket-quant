#!/usr/bin/env python3
"""Evaluate a CS2 favorite strategy with a team-state model confirmation layer.

This does not create a standalone model betting strategy. It starts from the
favorite-calibration strategy, then keeps only bets where the walk-forward
Benter blend also says the favorite is underpriced.

Run:
  python3 cs2/scripts/model_assisted_strategy.py
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.special import expit, logit

try:
    from favorite_strategy import (  # type: ignore
        DEFAULT_MIN_CAL_ROWS,
        DEFAULT_MIN_GAMMA,
        DEFAULT_PRICE_MAX,
        DEFAULT_PRICE_MIN,
        DEFAULT_THRESHOLD,
        EPS,
        load_features,
        rolling_calibration,
    )
except ModuleNotFoundError:  # pragma: no cover
    from cs2.scripts.favorite_strategy import (  # type: ignore
        DEFAULT_MIN_CAL_ROWS,
        DEFAULT_MIN_GAMMA,
        DEFAULT_PRICE_MAX,
        DEFAULT_PRICE_MIN,
        DEFAULT_THRESHOLD,
        EPS,
        load_features,
        rolling_calibration,
    )

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data" / "historical"
DEFAULT_PREDICTIONS_PATH = DATA / "team_state_model_predictions_state.parquet"
REPORT_PATH = DATA / "model_assisted_strategy_report.json"
PICKS_PATH = DATA / "model_assisted_strategy_picks.parquet"


def metric_block(frame: pd.DataFrame, mask: pd.Series | np.ndarray) -> dict[str, Any]:
    bets = frame.loc[mask].copy()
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
        bets["favorite_won"].to_numpy(int) == 1,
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


def add_favorite_calibration_scores(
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
) -> pd.DataFrame:
    start = pd.Period(start_month, freq="M")
    end = pd.Period(end_month, freq="M") if end_month else pd.Period(df["match_date"].max().strftime("%Y-%m"), freq="M")
    parts: list[pd.DataFrame] = []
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
        test["month"] = str(period)
        test["fav_cal_gamma"] = np.nan
        test["fav_cal_p"] = np.nan
        test["fav_cal_edge"] = np.nan
        test["base_favorite_bet"] = False
        if cal is None:
            parts.append(test)
            continue

        favp = test["p_pm_favorite"].to_numpy(float)
        p_cal = expit(cal.intercept + cal.gamma * logit(np.clip(favp, EPS, 1 - EPS)))
        test["fav_cal_gamma"] = float(cal.gamma)
        test["fav_cal_p"] = p_cal
        test["fav_cal_edge"] = p_cal - favp
        test["base_favorite_bet"] = (
            (cal.gamma >= min_gamma)
            & (test["fav_cal_edge"] >= threshold)
            & (test["p_pm_favorite"] >= price_min)
            & (test["p_pm_favorite"] <= price_max)
        )
        parts.append(test)

    if not parts:
        raise SystemExit("no monthly rows scored")
    return pd.concat(parts, ignore_index=True)


def load_model_predictions(path: Path, model_name: str) -> pd.DataFrame:
    if not path.exists():
        raise SystemExit(f"missing {path}; run cs2/scripts/train_team_state_model.py first")
    preds = pd.read_parquet(path).copy()
    preds["match_date"] = pd.to_datetime(preds["match_date"], utc=True)
    preds = preds[preds["model_name"] == model_name].copy()
    if preds.empty:
        raise SystemExit(f"no model_name={model_name!r} rows in {path}")
    return preds[[
        "event_slug",
        "match_date",
        "model_name",
        "p_model_team1",
        "p_blend_team1",
    ]].rename(columns={
        "p_model_team1": "p_state_model_team1",
        "p_blend_team1": "p_state_blend_team1",
    })


def threshold_grid(scored: pd.DataFrame, thresholds: list[float]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    base = scored["base_favorite_bet"].astype(bool)
    for threshold in thresholds:
        mask = base & (scored["blend_favorite_edge"] >= threshold)
        rows.append({"blend_favorite_edge_threshold": threshold, **metric_block(scored, mask)})
    return rows


def monthly_metrics(scored: pd.DataFrame, mask: pd.Series | np.ndarray) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    mask_series = pd.Series(mask, index=scored.index)
    for month, month_rows in scored.groupby("month", sort=True):
        rows.append({"month": str(month), **metric_block(month_rows, mask_series.loc[month_rows.index])})
    return rows


def evaluate(args: argparse.Namespace) -> dict[str, Any]:
    features = load_features()
    scored = add_favorite_calibration_scores(
        features,
        lookback_days=args.lookback_days,
        min_cal_rows=args.min_cal_rows,
        min_gamma=args.min_gamma,
        threshold=args.favorite_edge_threshold,
        price_min=args.price_min,
        price_max=args.price_max,
        start_month=args.start_month,
        end_month=args.end_month,
    )

    preds = load_model_predictions(Path(args.predictions), args.model_name)
    scored = scored.merge(
        preds,
        on=["event_slug", "match_date"],
        how="inner",
        validate="one_to_one",
    )
    scored["favorite_is_team1"] = scored["p_pm_team1"] >= scored["p_pm_team2"]
    scored["p_model_favorite"] = np.where(
        scored["favorite_is_team1"],
        scored["p_state_model_team1"],
        1.0 - scored["p_state_model_team1"],
    )
    scored["p_blend_favorite"] = np.where(
        scored["favorite_is_team1"],
        scored["p_state_blend_team1"],
        1.0 - scored["p_state_blend_team1"],
    )
    scored["model_favorite_edge"] = scored["p_model_favorite"] - scored["p_pm_favorite"]
    scored["blend_favorite_edge"] = scored["p_blend_favorite"] - scored["p_pm_favorite"]
    scored["model_assisted_bet"] = (
        scored["base_favorite_bet"].astype(bool)
        & (scored["blend_favorite_edge"] >= args.blend_edge_threshold)
    )

    grid_thresholds = sorted(set([0.0, 0.01, args.blend_edge_threshold, 0.03, 0.05]))
    report = {
        "policy": {
            "name": "cs2_favorite_plus_state_model_v0",
            "status": "research candidate, not live-deployed",
            "base_strategy": "cs2_favorite_calibration_v1",
            "model_role": "confirmation/veto only; strategy still buys only the favorite",
            "model_name": args.model_name,
            "predictions": str(Path(args.predictions)),
            "lookback_days": args.lookback_days,
            "min_cal_rows": args.min_cal_rows,
            "min_gamma": args.min_gamma,
            "favorite_edge_threshold": args.favorite_edge_threshold,
            "price_min": args.price_min,
            "price_max": args.price_max,
            "blend_favorite_edge_threshold": args.blend_edge_threshold,
            "stake": "$1 historical notional per bet",
        },
        "date_min": str(scored["match_date"].min()),
        "date_max": str(scored["match_date"].max()),
        "base_favorite": {
            "summary": metric_block(scored, scored["base_favorite_bet"]),
            "months": monthly_metrics(scored, scored["base_favorite_bet"]),
        },
        "model_assisted": {
            "summary": metric_block(scored, scored["model_assisted_bet"]),
            "months": monthly_metrics(scored, scored["model_assisted_bet"]),
            "threshold_grid": threshold_grid(scored, grid_thresholds),
        },
        "notes": [
            "The model is not strong enough to trade all sides by itself.",
            "This candidate uses the model's Benter blend with the market as a veto on favorite-calibration bets.",
            "Live deployment needs a live feature builder and forward paper CLV before it should replace the current scanner.",
        ],
    }

    REPORT_PATH.write_text(json.dumps(report, indent=2))
    picks = scored[scored["model_assisted_bet"]].copy()
    picks.to_parquet(PICKS_PATH, index=False)
    report["artifacts"] = {
        "report": str(REPORT_PATH),
        "picks": str(PICKS_PATH),
    }
    return report


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--predictions", default=str(DEFAULT_PREDICTIONS_PATH))
    ap.add_argument("--model-name", default="hist_gbdt")
    ap.add_argument("--start-month", default="2026-01")
    ap.add_argument("--end-month")
    ap.add_argument("--lookback-days", type=int, default=60)
    ap.add_argument("--min-cal-rows", type=int, default=DEFAULT_MIN_CAL_ROWS)
    ap.add_argument("--min-gamma", type=float, default=DEFAULT_MIN_GAMMA)
    ap.add_argument("--favorite-edge-threshold", type=float, default=DEFAULT_THRESHOLD)
    ap.add_argument("--price-min", type=float, default=DEFAULT_PRICE_MIN)
    ap.add_argument("--price-max", type=float, default=DEFAULT_PRICE_MAX)
    ap.add_argument("--blend-edge-threshold", type=float, default=0.02)
    args = ap.parse_args()

    report = evaluate(args)
    print(json.dumps({
        "policy": report["policy"],
        "base_favorite_summary": report["base_favorite"]["summary"],
        "model_assisted_summary": report["model_assisted"]["summary"],
        "artifacts": report["artifacts"],
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
