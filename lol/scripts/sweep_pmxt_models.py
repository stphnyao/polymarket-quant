#!/usr/bin/env python3
"""Sweep alternate model families on the PMXT leak-clean LoL setup.

This intentionally reuses the v8d leak-clean row construction and PMXT bid/ask
holdout. The goal is to test whether the current XGBoost model choice is the
problem, without changing the evaluation protocol.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
import warnings
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import xgboost as xgb
from scipy.special import expit, logit
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import (
    ExtraTreesClassifier,
    HistGradientBoostingClassifier,
    RandomForestClassifier,
)
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")

sys.path.insert(0, str(Path(__file__).resolve().parent))
from backtest_v8d_leak_clean import (  # noqa: E402
    CAL_END,
    DATA,
    DEPLOY_LEAGUES,
    EPS,
    ISO_CAP,
    MIN_GAMES_GATE,
    PATCH_MIN_RECENT,
    TRAIN_CUTOFF,
    TRAIN_WINDOW_DAYS,
    V8_ALPHA,
    V8_GAMMA,
    build_inference_matrix,
    fit_ag,
    rho2,
    sim_thresholds,
)
from diagnose_pmxt_edge import safe_metrics  # noqa: E402


@dataclass
class ModelSpec:
    name: str
    kind: str
    params: dict
    sample_weight: bool = True


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--ask-file", default="series_dataset_with_pmxt_ask.parquet",
                    help="PMXT ASK Parquet under data/historical, or absolute path.")
    ap.add_argument("--out", default="v8d_pmxt_model_sweep.json",
                    help="Output JSON under data/historical, or absolute path.")
    ap.add_argument("--min-prior", type=int, default=50,
                    help="Minimum prior PMXT rows for online calibration.")
    ap.add_argument("--only", default=None,
                    help="Comma-separated model names to run, e.g. catboost_default,catboost_reg.")
    return ap.parse_args()


def data_path(value: str) -> Path:
    path = Path(value)
    return path if path.is_absolute() else DATA / path


def model_specs() -> list[ModelSpec]:
    return [
        ModelSpec("logreg_l2_c0.25", "logreg", {"C": 0.25}),
        ModelSpec("logreg_l2_c1", "logreg", {"C": 1.0}),
        ModelSpec("extra_trees_shallow", "extra_trees", {
            "n_estimators": 700, "max_depth": 5, "min_samples_leaf": 25,
            "max_features": "sqrt", "n_jobs": -1, "random_state": 42,
        }),
        ModelSpec("extra_trees_deeper", "extra_trees", {
            "n_estimators": 700, "max_depth": 8, "min_samples_leaf": 15,
            "max_features": 0.5, "n_jobs": -1, "random_state": 43,
        }),
        ModelSpec("random_forest", "random_forest", {
            "n_estimators": 700, "max_depth": 6, "min_samples_leaf": 20,
            "max_features": "sqrt", "n_jobs": -1, "random_state": 44,
        }),
        ModelSpec("hist_gbm_l2", "hist_gbm", {
            "max_iter": 350, "learning_rate": 0.035, "max_leaf_nodes": 15,
            "l2_regularization": 1.0, "min_samples_leaf": 25,
            "random_state": 45,
        }),
        ModelSpec("catboost_default", "catboost", {
            "iterations": 500, "depth": 6, "learning_rate": 0.05,
            "l2_leaf_reg": 3.0, "random_seed": 42, "verbose": False,
            "allow_writing_files": False,
        }),
        ModelSpec("catboost_shallow_reg", "catboost", {
            "iterations": 900, "depth": 4, "learning_rate": 0.03,
            "l2_leaf_reg": 8.0, "random_seed": 43, "verbose": False,
            "allow_writing_files": False,
        }),
        ModelSpec("catboost_deep_reg", "catboost", {
            "iterations": 700, "depth": 8, "learning_rate": 0.03,
            "l2_leaf_reg": 10.0, "random_seed": 44, "verbose": False,
            "allow_writing_files": False,
        }),
        ModelSpec("xgb_current", "xgb", {
            "n_estimators": 500, "max_depth": 6, "learning_rate": 0.05,
            "reg_lambda": 1.0, "random_state": 42, "eval_metric": "logloss",
        }),
        ModelSpec("xgb_shallow_reg", "xgb", {
            "n_estimators": 700, "max_depth": 3, "learning_rate": 0.03,
            "reg_lambda": 8.0, "reg_alpha": 0.25, "min_child_weight": 12,
            "subsample": 0.85, "colsample_bytree": 0.75,
            "random_state": 46, "eval_metric": "logloss",
        }),
        ModelSpec("xgb_medium_reg", "xgb", {
            "n_estimators": 500, "max_depth": 4, "learning_rate": 0.035,
            "reg_lambda": 5.0, "reg_alpha": 0.1, "min_child_weight": 8,
            "subsample": 0.9, "colsample_bytree": 0.85,
            "random_state": 47, "eval_metric": "logloss",
        }),
        ModelSpec("xgb_linear", "xgb", {
            "booster": "gblinear", "n_estimators": 350, "learning_rate": 0.03,
            "reg_lambda": 3.0, "reg_alpha": 0.05,
            "random_state": 48, "eval_metric": "logloss",
        }),
    ]


def fit_predict(spec: ModelSpec, X: np.ndarray, y: np.ndarray,
                train_mask: np.ndarray, sample_weight: np.ndarray) -> tuple[np.ndarray, float]:
    t0 = time.time()
    X_train = X[train_mask]
    y_train = y[train_mask]
    sw = sample_weight if spec.sample_weight else None

    if spec.kind == "logreg":
        model = make_pipeline(
            StandardScaler(),
            LogisticRegression(
                C=float(spec.params["C"]), solver="lbfgs",
                max_iter=3000, random_state=42,
            ),
        )
        fit_kwargs = {"logisticregression__sample_weight": sw} if sw is not None else {}
        model.fit(X_train, y_train, **fit_kwargs)
        pred = model.predict_proba(X)[:, 1]
    elif spec.kind == "extra_trees":
        model = ExtraTreesClassifier(**spec.params)
        model.fit(X_train, y_train, sample_weight=sw)
        pred = model.predict_proba(X)[:, 1]
    elif spec.kind == "random_forest":
        model = RandomForestClassifier(**spec.params)
        model.fit(X_train, y_train, sample_weight=sw)
        pred = model.predict_proba(X)[:, 1]
    elif spec.kind == "hist_gbm":
        model = HistGradientBoostingClassifier(**spec.params)
        model.fit(X_train, y_train, sample_weight=sw)
        pred = model.predict_proba(X)[:, 1]
    elif spec.kind == "catboost":
        from catboost import CatBoostClassifier
        model = CatBoostClassifier(**spec.params)
        model.fit(X_train, y_train, sample_weight=sw)
        pred = model.predict_proba(X)[:, 1]
    elif spec.kind == "xgb":
        model = xgb.XGBClassifier(**spec.params)
        model.fit(X_train, y_train, sample_weight=sw)
        pred = model.predict_proba(X)[:, 1]
    else:
        raise ValueError(f"unknown model kind: {spec.kind}")

    pred = np.clip(np.asarray(pred, dtype=float), EPS, 1 - EPS)
    return pred, time.time() - t0


def isotonic_all(p_fund: np.ndarray, y: np.ndarray,
                 cal_mask: np.ndarray) -> np.ndarray:
    from sklearn.isotonic import IsotonicRegression
    iso = IsotonicRegression(out_of_bounds="clip").fit(
        p_fund[cal_mask], y[cal_mask])
    return np.clip(iso.predict(p_fund), 1 - ISO_CAP, ISO_CAP)


def blend_fixed(p_cal: np.ndarray, p_mkt: np.ndarray) -> np.ndarray:
    return np.clip(
        expit(V8_ALPHA * logit(np.clip(p_cal, EPS, 1 - EPS))
              + V8_GAMMA * logit(np.clip(p_mkt, EPS, 1 - EPS))),
        EPS, 1 - EPS,
    )


def online_alpha_gamma(df: pd.DataFrame, y: np.ndarray, p_fund: np.ndarray,
                       p_mkt: np.ndarray, have_book: np.ndarray,
                       usable: np.ndarray, min_prior: int) -> np.ndarray:
    from sklearn.isotonic import IsotonicRegression
    book_ix = np.where(have_book & usable)[0]
    book_ix = book_ix[np.argsort(df.iloc[book_ix]["date"].to_numpy())]
    dates = df["date"].to_numpy()
    out = np.full(len(df), np.nan)
    for idx in book_ix:
        if df.at[idx, "date"] < CAL_END:
            continue
        prior = book_ix[dates[book_ix] < dates[idx]]
        if len(prior) < min_prior or len(set(y[prior].astype(int).tolist())) < 2:
            continue
        iso = IsotonicRegression(out_of_bounds="clip").fit(p_fund[prior], y[prior])
        p_cal_prior = np.clip(iso.predict(p_fund[prior]), 1 - ISO_CAP, ISO_CAP)
        alpha, gamma = fit_ag(p_cal_prior, p_mkt[prior], y[prior])
        p_cal_i = float(np.clip(iso.predict([p_fund[idx]])[0],
                                1 - ISO_CAP, ISO_CAP))
        out[idx] = float(np.clip(
            expit(alpha * logit(np.clip(p_cal_i, EPS, 1 - EPS))
                  + gamma * logit(np.clip(p_mkt[idx], EPS, 1 - EPS))),
            EPS, 1 - EPS))
    return out


def threshold_10(sweep: list[dict]) -> dict:
    return next(r for r in sweep if abs(r["threshold"] - 0.10) < 1e-12)


def main() -> int:
    args = parse_args()
    t0 = time.time()
    ask_path = data_path(args.ask_file)
    out_path = data_path(args.out)

    fm = pd.read_parquet(DATA / "feature_matrix_v8b.parquet")
    fm["date"] = pd.to_datetime(fm["date"])
    base_cols = json.loads((DATA / "feature_cols_v8b.json").read_text())
    clean, cols = build_inference_matrix(fm, base_cols)

    ask = pd.read_parquet(ask_path)
    ask["date"] = pd.to_datetime(ask["date"])
    df = clean.merge(
        ask[["series_id", "slug", "p_a_pm", "best_ask_a", "best_ask_b", "mid_a"]],
        on="series_id", how="left")

    X = df[cols].fillna(0.0).astype(float).to_numpy()
    y = df["won_by_team_a"].astype(int).to_numpy()
    usable = df["state_ok"].to_numpy() & df["feature_ok"].to_numpy()

    cutoff = TRAIN_CUTOFF
    window_start = cutoff - pd.Timedelta(days=TRAIN_WINDOW_DAYS)
    s1 = (df["date"] < cutoff).to_numpy()
    recent = s1 & (df["date"] >= window_start).to_numpy()
    pcs = df.loc[recent, "patch"].value_counts()
    valid_patches = set(pcs[pcs >= PATCH_MIN_RECENT].index)
    train_mask = recent & df["patch"].isin(valid_patches).to_numpy() & usable
    full_counts = df.loc[s1, "patch"].value_counts()
    sw = df.loc[train_mask, "patch"].map(
        lambda p: 1.0 / full_counts.get(p, 1)).to_numpy()
    sw = sw / sw.mean()

    cal_mask = ((df["date"] >= cutoff).to_numpy()
                & (df["date"] < CAL_END).to_numpy()
                & usable)
    have_book = (df["mid_a"].notna().to_numpy()
                 & df["best_ask_a"].notna().to_numpy()
                 & df["best_ask_b"].notna().to_numpy())
    deploy_ok = df["league"].astype(str).isin(DEPLOY_LEAGUES).to_numpy()
    min_games = np.minimum(
        df.get("team_a_n_games_min", pd.Series(0, index=df.index)).astype(float).to_numpy(),
        df.get("team_b_n_games_min", pd.Series(0, index=df.index)).astype(float).to_numpy(),
    )
    thick_ok = min_games >= MIN_GAMES_GATE
    hold_mask = ((df["date"] >= CAL_END).to_numpy()
                 & have_book & usable & deploy_ok & thick_ok)
    p_mkt = np.clip(df["mid_a"].astype(float).to_numpy(), EPS, 1 - EPS)
    online_base_mask = np.zeros(len(df), dtype=bool)

    results = []
    print("PMXT MODEL SWEEP")
    print(f"features={len(cols)} train={int(train_mask.sum())} "
          f"cal={int(cal_mask.sum())} holdout={int(hold_mask.sum())}")
    print(f"market holdout: auc={roc_auc_score(y[hold_mask], p_mkt[hold_mask]):.4f} "
          f"rho2={rho2(p_mkt[hold_mask], y[hold_mask]):.4f} "
          f"logloss={log_loss(y[hold_mask], p_mkt[hold_mask], labels=[0, 1]):.4f}")

    specs = model_specs()
    if args.only:
        wanted = {name.strip() for name in args.only.split(",") if name.strip()}
        specs = [spec for spec in specs if spec.name in wanted]
        missing = sorted(wanted - {spec.name for spec in specs})
        if missing:
            raise SystemExit(f"unknown --only model(s): {missing}")

    for spec in specs:
        print(f"\ntraining {spec.name}", flush=True)
        try:
            p_fund, train_s = fit_predict(spec, X, y, train_mask, sw)
            p_iso = isotonic_all(p_fund, y, cal_mask)
            p_static = blend_fixed(p_iso, p_mkt)
            p_online = online_alpha_gamma(
                df, y, p_fund, p_mkt, have_book, usable, int(args.min_prior))
            online_mask = hold_mask & np.isfinite(p_online)
            online_base_mask |= online_mask

            static_metrics = {
                "fund_raw": safe_metrics(y[hold_mask], p_fund[hold_mask]),
                "fund_iso": safe_metrics(y[hold_mask], p_iso[hold_mask]),
                "blend_fixed": safe_metrics(y[hold_mask], p_static[hold_mask]),
            }
            online_metrics = {
                "alpha_gamma": safe_metrics(y[online_mask], p_online[online_mask]),
            }
            static_sweep = sim_thresholds(df, hold_mask, p_static, p_mkt)
            online_sweep = sim_thresholds(df, online_mask, p_online, p_mkt)
            s10 = threshold_10(static_sweep)
            o10 = threshold_10(online_sweep)

            row = {
                "name": spec.name,
                "kind": spec.kind,
                "params": spec.params,
                "train_s": train_s,
                "n_online": int(online_mask.sum()),
                "static_metrics": static_metrics,
                "online_metrics": online_metrics,
                "static_threshold_sweep": static_sweep,
                "online_threshold_sweep": online_sweep,
            }
            results.append(row)
            print(
                f"  train={train_s:.1f}s "
                f"fund_auc={static_metrics['fund_raw'].get('auc'):.4f} "
                f"static_blend_auc={static_metrics['blend_fixed'].get('auc'):.4f} "
                f"static_drho2={static_metrics['blend_fixed']['rho2'] - rho2(p_mkt[hold_mask], y[hold_mask]):+.4f} "
                f"static_10 n={s10['n_bets']} pnl={s10['pnl_per_dollar']:+.3f} "
                f"online_auc={online_metrics['alpha_gamma'].get('auc'):.4f} "
                f"online_drho2={online_metrics['alpha_gamma']['rho2'] - rho2(p_mkt[online_mask], y[online_mask]):+.4f} "
                f"online_10 n={o10['n_bets']} pnl={o10['pnl_per_dollar']:+.3f}"
            )
        except Exception as exc:
            print(f"  FAILED {spec.name}: {exc}", flush=True)
            results.append({
                "name": spec.name, "kind": spec.kind,
                "params": spec.params, "error": str(exc),
            })

    market_metrics = {
        "holdout": safe_metrics(y[hold_mask], p_mkt[hold_mask]),
        "online_common": safe_metrics(y[online_base_mask], p_mkt[online_base_mask]),
    }
    out = {
        "spec": "pmxt_v8d_leak_clean_model_sweep",
        "ask_file": str(ask_path),
        "n_features": len(cols),
        "n_train": int(train_mask.sum()),
        "n_cal": int(cal_mask.sum()),
        "n_holdout": int(hold_mask.sum()),
        "market_metrics": market_metrics,
        "results": results,
        "runtime_s": time.time() - t0,
    }
    out_path.write_text(json.dumps(out, indent=2))

    print("\nSUMMARY")
    print(f"{'model':24s} {'fund':>6s} {'s_auc':>6s} {'s_dR2':>7s} "
          f"{'s10':>7s} {'o_auc':>6s} {'o_dR2':>7s} {'o10':>7s}")
    mkt_r2_hold = rho2(p_mkt[hold_mask], y[hold_mask])
    for row in sorted(
        [r for r in results if "error" not in r],
        key=lambda r: threshold_10(r["online_threshold_sweep"])["pnl_per_dollar"],
        reverse=True,
    ):
        sm = row["static_metrics"]
        om = row["online_metrics"]
        s10 = threshold_10(row["static_threshold_sweep"])
        o10 = threshold_10(row["online_threshold_sweep"])
        # All models use same online mask count here, but compute the exact
        # market baseline for each row in case min-prior logic changes.
        print(
            f"{row['name'][:24]:24s} "
            f"{sm['fund_raw'].get('auc'):6.4f} "
            f"{sm['blend_fixed'].get('auc'):6.4f} "
            f"{sm['blend_fixed']['rho2'] - mkt_r2_hold:+7.4f} "
            f"{s10['pnl_per_dollar']:+7.3f} "
            f"{om['alpha_gamma'].get('auc'):6.4f} "
            f"{om['alpha_gamma']['rho2'] - market_metrics['online_common']['rho2']:+7.4f} "
            f"{o10['pnl_per_dollar']:+7.3f}"
        )
    print(f"\nwrote {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
