#!/usr/bin/env python3
"""Train/evaluate CS2 team-state models with walk-forward validation.

This is a v0 CS2 model built only from prior PM-listed CS2 match history:
Elo, rolling win form, prior match counts, rest, BO format, tournament
bucket, and optional team identity. It intentionally does not use live
HLTV/player/map data.

The evaluation is monthly walk-forward:
  - core train: all matches before the calibration window
  - calibration: trailing N days before the test month
  - test: the next month

For each month/model it reports:
  - model-only log-loss/AUC
  - market log-loss/AUC
  - Benter blend of model + market, fit only on the calibration slice
  - threshold PnL using actual side token prices

Run:
  python3 cs2/scripts/train_team_state_model.py
  python3 cs2/scripts/train_team_state_model.py --include-team-id
"""
from __future__ import annotations

import argparse
import json
import math
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit, logit
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import ExtraTreesClassifier, HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss, roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

try:
    from xgboost import XGBClassifier
except Exception:  # pragma: no cover
    XGBClassifier = None  # type: ignore

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data" / "historical"
FEATURES_PATH = DATA / "pm_universe_features.parquet"
REPORT_PATH = DATA / "team_state_model_report.json"
PREDICTIONS_PATH = DATA / "team_state_model_predictions.parquet"
EPS = 1e-9


@dataclass(frozen=True)
class ModelSpec:
    name: str
    estimator: Any


def read_features() -> pd.DataFrame:
    if not FEATURES_PATH.exists():
        raise SystemExit(f"missing {FEATURES_PATH}; run pm_universe_eval.py first")
    df = pd.read_parquet(FEATURES_PATH).copy()
    df["match_date"] = pd.to_datetime(df["match_date"], utc=True)
    df = df.sort_values(["match_date", "event_slug"]).reset_index(drop=True)
    df["rest_diff"] = df["rest_team1"] - df["rest_team2"]
    df["games_diff"] = df["games_team1"] - df["games_team2"]
    df["log_volume"] = np.log1p(df["volume"].clip(lower=0))
    df["bo_cat"] = df["bo"].astype(str)
    return df


def feature_columns(include_team_id: bool) -> tuple[list[str], list[str]]:
    numeric = [
        "elo_diff",
        "p_elo_team1",
        "games_team1",
        "games_team2",
        "games_min",
        "games_diff",
        "win_ema_team1",
        "win_ema_team2",
        "win_ema_diff",
        "rest_team1",
        "rest_team2",
        "rest_diff",
        "log_volume",
    ]
    categorical = ["bo_cat", "tournament_key"]
    if include_team_id:
        categorical += ["team1_norm", "team2_norm"]
    return numeric, categorical


def make_preprocessor(numeric: list[str], categorical: list[str], *, scale_numeric: bool) -> ColumnTransformer:
    num_steps: list[tuple[str, Any]] = [("impute", SimpleImputer(strategy="median"))]
    if scale_numeric:
        num_steps.append(("scale", StandardScaler()))
    num_pipe = Pipeline(num_steps)
    cat_pipe = Pipeline([
        ("impute", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore", min_frequency=5)),
    ])
    return ColumnTransformer(
        [
            ("num", num_pipe, numeric),
            ("cat", cat_pipe, categorical),
        ],
        sparse_threshold=0.0,
    )


def model_specs(numeric: list[str], categorical: list[str]) -> list[ModelSpec]:
    specs: list[ModelSpec] = [
        ModelSpec(
            "logit",
            Pipeline([
                ("pre", make_preprocessor(numeric, categorical, scale_numeric=True)),
                ("clf", LogisticRegression(C=0.5, max_iter=2000)),
            ]),
        ),
        ModelSpec(
            "extra_trees",
            Pipeline([
                ("pre", make_preprocessor(numeric, categorical, scale_numeric=False)),
                ("clf", ExtraTreesClassifier(
                    n_estimators=500,
                    max_depth=8,
                    min_samples_leaf=20,
                    random_state=7,
                    n_jobs=-1,
                )),
            ]),
        ),
        ModelSpec(
            "hist_gbdt",
            Pipeline([
                ("pre", make_preprocessor(numeric, categorical, scale_numeric=False)),
                ("clf", HistGradientBoostingClassifier(
                    max_iter=180,
                    learning_rate=0.035,
                    max_leaf_nodes=15,
                    l2_regularization=0.1,
                    min_samples_leaf=25,
                    random_state=7,
                )),
            ]),
        ),
    ]
    if XGBClassifier is not None:
        specs.append(
            ModelSpec(
                "xgb",
                Pipeline([
                    ("pre", make_preprocessor(numeric, categorical, scale_numeric=False)),
                    ("clf", XGBClassifier(
                        n_estimators=260,
                        max_depth=2,
                        learning_rate=0.035,
                        subsample=0.85,
                        colsample_bytree=0.85,
                        reg_lambda=8.0,
                        reg_alpha=0.1,
                        min_child_weight=10,
                        objective="binary:logistic",
                        eval_metric="logloss",
                        random_state=7,
                        n_jobs=2,
                    )),
                ]),
            )
        )
    return specs


def safe_logloss(y: np.ndarray, p: np.ndarray) -> float:
    return float(log_loss(y, np.clip(p, EPS, 1 - EPS), labels=[0, 1]))


def safe_auc(y: np.ndarray, p: np.ndarray) -> float | None:
    if len(np.unique(y)) < 2:
        return None
    return float(roc_auc_score(y, p))


def fit_platt(p: np.ndarray, y: np.ndarray) -> tuple[float, float]:
    x = logit(np.clip(p, EPS, 1 - EPS))

    def loss(theta: np.ndarray) -> float:
        return safe_logloss(y, expit(theta[0] + theta[1] * x))

    res = minimize(loss, x0=np.array([0.0, 1.0]), method="Nelder-Mead", options={"maxiter": 5000})
    return float(res.x[0]), float(res.x[1])


def apply_platt(p: np.ndarray, intercept: float, slope: float) -> np.ndarray:
    return expit(intercept + slope * logit(np.clip(p, EPS, 1 - EPS)))


def fit_benter(p_model: np.ndarray, p_market: np.ndarray, y: np.ndarray) -> tuple[float, float, float]:
    lm = logit(np.clip(p_model, EPS, 1 - EPS))
    lp = logit(np.clip(p_market, EPS, 1 - EPS))

    def loss(theta: np.ndarray) -> float:
        return safe_logloss(y, expit(theta[0] + theta[1] * lm + theta[2] * lp))

    res = minimize(loss, x0=np.array([0.0, 0.2, 0.9]), method="Nelder-Mead", options={"maxiter": 5000})
    return float(res.x[0]), float(res.x[1]), float(res.x[2])


def apply_benter(p_model: np.ndarray, p_market: np.ndarray, theta: tuple[float, float, float]) -> np.ndarray:
    intercept, alpha, gamma = theta
    return expit(
        intercept
        + alpha * logit(np.clip(p_model, EPS, 1 - EPS))
        + gamma * logit(np.clip(p_market, EPS, 1 - EPS))
    )


def threshold_pnl(frame: pd.DataFrame, p_col: str, thresholds: list[float]) -> list[dict[str, Any]]:
    y = frame["team1_won"].to_numpy(int)
    p_model = frame[p_col].to_numpy(float)
    p1 = frame["p_pm_team1"].to_numpy(float)
    p2 = frame["p_pm_team2"].to_numpy(float)
    rows = []
    for threshold in thresholds:
        edge1 = p_model - p1
        edge2 = (1.0 - p_model) - p2
        choose_team1 = edge1 >= edge2
        best_edge = np.where(choose_team1, edge1, edge2)
        bet = best_edge >= threshold
        if not bet.any():
            rows.append({
                "threshold": threshold,
                "bets": 0,
                "wins": 0,
                "win_rate": None,
                "pnl": 0.0,
                "roi": None,
                "avg_price": None,
            })
            continue
        side_price = np.where(choose_team1, p1, p2)
        won = np.where(choose_team1, y == 1, y == 0)
        pnl = np.where(won, 1.0 / side_price - 1.0, -1.0)
        rows.append({
            "threshold": threshold,
            "bets": int(bet.sum()),
            "wins": int(won[bet].sum()),
            "win_rate": float(won[bet].mean()),
            "pnl": float(pnl[bet].sum()),
            "roi": float(pnl[bet].mean()),
            "avg_price": float(side_price[bet].mean()),
        })
    return rows


def feature_importance(model: Pipeline, numeric: list[str], categorical: list[str], top_n: int = 20) -> list[dict[str, Any]]:
    clf = model.named_steps.get("clf")
    if not hasattr(clf, "feature_importances_"):
        return []
    pre = model.named_steps["pre"]
    try:
        names = list(pre.get_feature_names_out())
    except Exception:
        return []
    importances = np.asarray(clf.feature_importances_, dtype=float)
    if len(names) != len(importances):
        return []
    rows = sorted(zip(names, importances), key=lambda x: x[1], reverse=True)[:top_n]
    return [{"feature": str(k), "importance": float(v)} for k, v in rows]


def walk_forward(
    df: pd.DataFrame,
    *,
    include_team_id: bool,
    start_month: str,
    end_month: str | None,
    cal_days: int,
    min_core_rows: int,
    min_cal_rows: int,
) -> dict[str, Any]:
    numeric, categorical = feature_columns(include_team_id)
    specs = model_specs(numeric, categorical)
    start = pd.Period(start_month, freq="M")
    end = pd.Period(end_month, freq="M") if end_month else pd.Period(df["match_date"].max().strftime("%Y-%m"), freq="M")
    thresholds = [0.01, 0.02, 0.03, 0.05, 0.07, 0.10]
    pred_parts: list[pd.DataFrame] = []
    month_reports: list[dict[str, Any]] = []
    feature_importances: dict[str, list[dict[str, Any]]] = {}

    features = numeric + categorical
    for period in pd.period_range(start, end, freq="M"):
        test_start = period.to_timestamp().tz_localize("UTC")
        test_end = (period + 1).to_timestamp().tz_localize("UTC")
        cal_start = test_start - pd.Timedelta(days=cal_days)
        core = df[df["match_date"] < cal_start].copy()
        cal = df[(df["match_date"] >= cal_start) & (df["match_date"] < test_start)].copy()
        test = df[(df["match_date"] >= test_start) & (df["match_date"] < test_end)].copy()
        if len(core) < min_core_rows or len(cal) < min_cal_rows or test.empty:
            month_reports.append({
                "month": str(period),
                "skipped": True,
                "core_rows": int(len(core)),
                "cal_rows": int(len(cal)),
                "test_rows": int(len(test)),
            })
            continue

        y_core = core["team1_won"].to_numpy(int)
        y_cal = cal["team1_won"].to_numpy(int)
        y_test = test["team1_won"].to_numpy(int)
        X_core = core[features]
        X_cal = cal[features]
        X_test = test[features]

        month_report: dict[str, Any] = {
            "month": str(period),
            "skipped": False,
            "core_rows": int(len(core)),
            "cal_rows": int(len(cal)),
            "test_rows": int(len(test)),
            "market_logloss": safe_logloss(y_test, test["p_pm_team1"].to_numpy(float)),
            "market_auc": safe_auc(y_test, test["p_pm_team1"].to_numpy(float)),
            "models": {},
        }
        for spec in specs:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                model = spec.estimator
                model.fit(X_core, y_core)
                p_cal_raw = model.predict_proba(X_cal)[:, 1]
                p_test_raw = model.predict_proba(X_test)[:, 1]

            platt = fit_platt(p_cal_raw, y_cal)
            p_cal_model = apply_platt(p_cal_raw, *platt)
            p_test_model = apply_platt(p_test_raw, *platt)
            benter = fit_benter(p_cal_model, cal["p_pm_team1"].to_numpy(float), y_cal)
            p_test_blend = apply_benter(p_test_model, test["p_pm_team1"].to_numpy(float), benter)

            out = test[[
                "event_slug", "title", "match_date", "team1", "team2", "team1_won",
                "p_pm_team1", "p_pm_team2", "p_pm_favorite", "favorite_won", "bo",
                "tournament_key",
            ]].copy()
            out["month"] = str(period)
            out["model_name"] = spec.name
            out["p_model_raw_team1"] = p_test_raw
            out["p_model_team1"] = p_test_model
            out["p_blend_team1"] = p_test_blend
            pred_parts.append(out)

            month_report["models"][spec.name] = {
                "platt_intercept": float(platt[0]),
                "platt_slope": float(platt[1]),
                "benter_intercept": float(benter[0]),
                "benter_alpha_model": float(benter[1]),
                "benter_gamma_market": float(benter[2]),
                "raw_logloss": safe_logloss(y_test, p_test_raw),
                "model_logloss": safe_logloss(y_test, p_test_model),
                "blend_logloss": safe_logloss(y_test, p_test_blend),
                "raw_auc": safe_auc(y_test, p_test_raw),
                "model_auc": safe_auc(y_test, p_test_model),
                "blend_auc": safe_auc(y_test, p_test_blend),
            }
            if spec.name not in feature_importances:
                feature_importances[spec.name] = feature_importance(model, numeric, categorical)
        month_reports.append(month_report)

    if not pred_parts:
        raise SystemExit("no walk-forward predictions generated")
    preds = pd.concat(pred_parts, ignore_index=True)

    summary: dict[str, Any] = {}
    for model_name, g in preds.groupby("model_name"):
        y = g["team1_won"].to_numpy(int)
        summary[model_name] = {
            "rows": int(len(g)),
            "market_logloss": safe_logloss(y, g["p_pm_team1"].to_numpy(float)),
            "model_logloss": safe_logloss(y, g["p_model_team1"].to_numpy(float)),
            "blend_logloss": safe_logloss(y, g["p_blend_team1"].to_numpy(float)),
            "market_auc": safe_auc(y, g["p_pm_team1"].to_numpy(float)),
            "model_auc": safe_auc(y, g["p_model_team1"].to_numpy(float)),
            "blend_auc": safe_auc(y, g["p_blend_team1"].to_numpy(float)),
            "thresholds_model": threshold_pnl(g, "p_model_team1", thresholds),
            "thresholds_blend": threshold_pnl(g, "p_blend_team1", thresholds),
        }

    report = {
        "policy": {
            "name": "cs2_team_state_model_v0",
            "include_team_id": include_team_id,
            "start_month": start_month,
            "end_month": str(end),
            "cal_days": cal_days,
            "min_core_rows": min_core_rows,
            "min_cal_rows": min_cal_rows,
            "features_numeric": numeric,
            "features_categorical": categorical,
            "note": "Uses only prior PM-listed CS2 outcomes; no HLTV/player/map feed yet.",
        },
        "date_min": str(df["match_date"].min()),
        "date_max": str(df["match_date"].max()),
        "months": month_reports,
        "summary": summary,
        "feature_importances": feature_importances,
    }
    suffix = "teamid" if include_team_id else "state"
    report_path = DATA / f"team_state_model_report_{suffix}.json"
    predictions_path = DATA / f"team_state_model_predictions_{suffix}.parquet"
    report_path.write_text(json.dumps(report, indent=2))
    preds.to_parquet(predictions_path, index=False)
    report["artifacts"] = {
        "report": str(report_path),
        "predictions": str(predictions_path),
    }
    return report


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--include-team-id", action="store_true")
    ap.add_argument("--start-month", default="2026-01")
    ap.add_argument("--end-month")
    ap.add_argument("--cal-days", type=int, default=45)
    ap.add_argument("--min-core-rows", type=int, default=800)
    ap.add_argument("--min-cal-rows", type=int, default=200)
    args = ap.parse_args()

    df = read_features()
    report = walk_forward(
        df,
        include_team_id=args.include_team_id,
        start_month=args.start_month,
        end_month=args.end_month,
        cal_days=args.cal_days,
        min_core_rows=args.min_core_rows,
        min_cal_rows=args.min_cal_rows,
    )
    printable = {
        "policy": report["policy"],
        "summary": report["summary"],
        "artifacts": report["artifacts"],
    }
    print(json.dumps(printable, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
