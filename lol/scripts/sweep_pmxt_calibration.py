#!/usr/bin/env python3
"""Walk-forward calibration sweep for the xgb-linear LoL model.

This freezes the leak-clean xgb-linear fundamental model and compares several
calibration/combine layers against PMXT bid/ask history:

  * market-only baseline
  * raw model, Platt, beta, isotonic, and binned-isotonic model calibration
  * regularized market+model logistic combinations
  * current-style alpha/gamma combinations

All online predictions are fit with only prior settled PMXT book rows.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
import xgboost as xgb
from scipy.special import expit, logit
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss, roc_auc_score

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
    build_inference_matrix,
    fit_ag,
    rho2,
    sim_thresholds,
)
from diagnose_pmxt_edge import safe_metrics  # noqa: E402

XGB_LINEAR_PARAMS = {
    "booster": "gblinear",
    "n_estimators": 350,
    "learning_rate": 0.03,
    "reg_lambda": 3.0,
    "reg_alpha": 0.05,
    "random_state": 48,
    "eval_metric": "logloss",
}


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--ask-file", default="series_dataset_with_pmxt_ask.parquet",
                    help="PMXT ASK Parquet under data/historical, or absolute path.")
    ap.add_argument("--out", default="v8d_pmxt_calibration_sweep.json",
                    help="Output JSON under data/historical, or absolute path.")
    ap.add_argument("--min-prior", type=int, default=50,
                    help="Minimum prior PMXT rows before emitting online predictions.")
    ap.add_argument("--bin-size", type=int, default=25,
                    help="Minimum rows per binned-isotonic calibration bin.")
    ap.add_argument("--prior-strength", type=float, default=10.0,
                    help="Shrink binned observed rates toward global prior by this many pseudo-rows.")
    return ap.parse_args()


def data_path(value: str) -> Path:
    path = Path(value)
    return path if path.is_absolute() else DATA / path


def train_xgb_linear(df: pd.DataFrame, cols: list[str]) -> tuple[np.ndarray, dict]:
    X = df[cols].fillna(0.0).astype(float).to_numpy()
    y = df["won_by_team_a"].astype(int).to_numpy()
    cutoff = TRAIN_CUTOFF
    window_start = cutoff - pd.Timedelta(days=TRAIN_WINDOW_DAYS)
    s1 = (df["date"] < cutoff).to_numpy()
    recent = s1 & (df["date"] >= window_start).to_numpy()
    pcs = df.loc[recent, "patch"].value_counts()
    valid_patches = set(pcs[pcs >= PATCH_MIN_RECENT].index)
    usable = df["state_ok"].to_numpy() & df["feature_ok"].to_numpy()
    train_mask = recent & df["patch"].isin(valid_patches).to_numpy() & usable
    full_counts = df.loc[s1, "patch"].value_counts()
    sw = df.loc[train_mask, "patch"].map(
        lambda p: 1.0 / full_counts.get(p, 1)).to_numpy()
    sw = sw / sw.mean()

    model = xgb.XGBClassifier(**XGB_LINEAR_PARAMS)
    model.fit(X[train_mask], y[train_mask], sample_weight=sw)
    p_fund = np.clip(model.predict_proba(X)[:, 1], EPS, 1 - EPS)
    meta = {
        "n_train": int(train_mask.sum()),
        "n_patches_kept": int(len(valid_patches)),
        "params": XGB_LINEAR_PARAMS,
    }
    return p_fund, meta


def _logit_col(p: np.ndarray) -> np.ndarray:
    return logit(np.clip(np.asarray(p, dtype=float), EPS, 1 - EPS))


def _log_col(p: np.ndarray) -> np.ndarray:
    return np.log(np.clip(np.asarray(p, dtype=float), EPS, 1 - EPS))


def fit_lr(x_prior: np.ndarray, y_prior: np.ndarray, c: float = 1.0):
    if len(y_prior) < 10 or len(set(y_prior.astype(int).tolist())) < 2:
        return None
    model = LogisticRegression(C=c, solver="lbfgs", max_iter=1000)
    model.fit(x_prior, y_prior.astype(int))
    return model


def predict_lr(model, x_row: np.ndarray) -> float:
    return float(model.predict_proba(x_row.reshape(1, -1))[0, 1])


def binned_iso_predict(scores: np.ndarray, y: np.ndarray,
                       score_row: float, min_bin: int,
                       prior_strength: float) -> float:
    scores = np.clip(np.asarray(scores, dtype=float), EPS, 1 - EPS)
    y = np.asarray(y, dtype=float)
    if len(scores) < max(10, min_bin) or len(set(y.astype(int).tolist())) < 2:
        return float(np.mean(y)) if len(y) else 0.5

    order = np.argsort(scores)
    scores = scores[order]
    y = y[order]
    bins: list[np.ndarray] = []
    start = 0
    while start < len(scores):
        end = min(len(scores), start + min_bin)
        if len(scores) - end < max(5, min_bin // 2) and bins:
            bins[-1] = np.arange(bins[-1][0], len(scores))
            start = len(scores)
        else:
            bins.append(np.arange(start, end))
            start = end

    global_rate = float(np.mean(y))
    xs, ys, ws = [], [], []
    for ix in bins:
        n = len(ix)
        xs.append(float(np.mean(scores[ix])))
        rate = float(np.mean(y[ix]))
        smooth = (rate * n + global_rate * prior_strength) / (n + prior_strength)
        ys.append(smooth)
        ws.append(float(n))

    if len(xs) == 1:
        return float(np.clip(ys[0], EPS, 1 - EPS))
    iso = IsotonicRegression(out_of_bounds="clip").fit(xs, ys, sample_weight=ws)
    return float(np.clip(iso.predict([score_row])[0], EPS, 1 - EPS))


def beta_features(p: np.ndarray) -> np.ndarray:
    p = np.clip(np.asarray(p, dtype=float), EPS, 1 - EPS)
    return np.column_stack([np.log(p), np.log1p(-p)])


def eval_threshold_10(sweep: list[dict]) -> dict:
    return next(r for r in sweep if abs(r["threshold"] - 0.10) < 1e-12)


def make_output_frame(df: pd.DataFrame, methods: dict[str, np.ndarray],
                      online_mask: np.ndarray) -> pd.DataFrame:
    base = df.loc[online_mask, [
        "series_id", "date", "league", "slug", "team_a_name", "team_b_name",
        "won_by_team_a", "mid_a", "best_ask_a", "best_ask_b",
    ]].copy()
    for name, p in methods.items():
        base[name] = p[online_mask]
        base[f"{name}_edge"] = p[online_mask] - base["mid_a"].astype(float)
    return base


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
        ask[["series_id", "slug", "mid_a", "best_ask_a", "best_ask_b"]],
        on="series_id", how="left")
    y = df["won_by_team_a"].astype(int).to_numpy()
    p_fund, train_meta = train_xgb_linear(df, cols)

    have_book = (df["mid_a"].notna().to_numpy()
                 & df["best_ask_a"].notna().to_numpy()
                 & df["best_ask_b"].notna().to_numpy())
    usable = df["state_ok"].to_numpy() & df["feature_ok"].to_numpy()
    deploy_ok = df["league"].astype(str).isin(DEPLOY_LEAGUES).to_numpy()
    min_games = np.minimum(
        df.get("team_a_n_games_min", pd.Series(0, index=df.index)).astype(float).to_numpy(),
        df.get("team_b_n_games_min", pd.Series(0, index=df.index)).astype(float).to_numpy(),
    )
    thick_ok = min_games >= MIN_GAMES_GATE
    hold_mask = ((df["date"] >= CAL_END).to_numpy()
                 & have_book & usable & deploy_ok & thick_ok)
    p_mkt = np.clip(df["mid_a"].astype(float).to_numpy(), EPS, 1 - EPS)

    method_names = [
        "market_raw",
        "model_raw",
        "model_platt",
        "model_beta",
        "model_iso",
        "model_binned_iso",
        "market_plus_raw_lr_c1",
        "market_plus_raw_lr_c025",
        "market_plus_platt_lr_c1",
        "market_plus_beta_lr_c1",
        "market_plus_iso_lr_c1",
        "market_plus_binned_lr_c1",
        "alpha_gamma_iso",
        "alpha_gamma_binned",
    ]
    methods = {name: np.full(len(df), np.nan) for name in method_names}
    methods["market_raw"] = p_mkt.copy()
    methods["model_raw"] = p_fund.copy()
    coef_trace = defaultdict(list)

    book_ix = np.where(have_book & usable)[0]
    book_ix = book_ix[np.argsort(df.iloc[book_ix]["date"].to_numpy())]
    dates = df["date"].to_numpy()

    for idx in book_ix:
        if df.at[idx, "date"] < CAL_END:
            continue
        prior = book_ix[dates[book_ix] < dates[idx]]
        if len(prior) < args.min_prior or len(set(y[prior].astype(int).tolist())) < 2:
            continue

        y_prior = y[prior]
        p_f_prior = p_fund[prior]
        p_m_prior = p_mkt[prior]

        # Model-only calibrators.
        platt = fit_lr(_logit_col(p_f_prior).reshape(-1, 1), y_prior, c=1.0)
        if platt is not None:
            methods["model_platt"][idx] = predict_lr(
                platt, np.array([_logit_col([p_fund[idx]])[0]]))
            coef_trace["model_platt"].append([
                float(platt.intercept_[0]), float(platt.coef_[0][0])])

        beta = fit_lr(beta_features(p_f_prior), y_prior, c=1.0)
        if beta is not None:
            methods["model_beta"][idx] = predict_lr(
                beta, beta_features([p_fund[idx]])[0])
            coef_trace["model_beta"].append([
                float(beta.intercept_[0]), *[float(v) for v in beta.coef_[0]]])

        iso = IsotonicRegression(out_of_bounds="clip").fit(p_f_prior, y_prior)
        p_iso_prior = np.clip(
            iso.predict(p_f_prior), 1 - ISO_CAP, ISO_CAP)
        p_iso_idx = float(np.clip(
            iso.predict([p_fund[idx]])[0], 1 - ISO_CAP, ISO_CAP))
        methods["model_iso"][idx] = p_iso_idx

        p_bin_prior = np.array([
            binned_iso_predict(
                np.delete(p_f_prior, j),
                np.delete(y_prior, j),
                p_f_prior[j],
                int(args.bin_size),
                float(args.prior_strength),
            )
            for j in range(len(p_f_prior))
        ])
        p_bin_idx = binned_iso_predict(
            p_f_prior, y_prior, p_fund[idx],
            int(args.bin_size), float(args.prior_strength))
        methods["model_binned_iso"][idx] = p_bin_idx

        # Market + model logistic combinations.
        def fit_plus(name: str, model_probs_prior: np.ndarray,
                     model_prob_idx: float, c: float = 1.0) -> None:
            X_prior = np.column_stack([
                _logit_col(p_m_prior),
                _logit_col(model_probs_prior),
            ])
            lr = fit_lr(X_prior, y_prior, c=c)
            if lr is None:
                return
            methods[name][idx] = predict_lr(lr, np.array([
                _logit_col([p_mkt[idx]])[0],
                _logit_col([model_prob_idx])[0],
            ]))
            coef_trace[name].append([
                float(lr.intercept_[0]), *[float(v) for v in lr.coef_[0]]])

        fit_plus("market_plus_raw_lr_c1", p_f_prior, p_fund[idx], c=1.0)
        fit_plus("market_plus_raw_lr_c025", p_f_prior, p_fund[idx], c=0.25)
        if np.isfinite(methods["model_platt"][idx]):
            p_platt_prior = platt.predict_proba(
                _logit_col(p_f_prior).reshape(-1, 1))[:, 1]
            fit_plus("market_plus_platt_lr_c1", p_platt_prior,
                     methods["model_platt"][idx], c=1.0)
        if np.isfinite(methods["model_beta"][idx]):
            p_beta_prior = beta.predict_proba(beta_features(p_f_prior))[:, 1]
            fit_plus("market_plus_beta_lr_c1", p_beta_prior,
                     methods["model_beta"][idx], c=1.0)
        fit_plus("market_plus_iso_lr_c1", p_iso_prior, p_iso_idx, c=1.0)
        fit_plus("market_plus_binned_lr_c1", p_bin_prior, p_bin_idx, c=1.0)

        # Alpha/gamma combinations.
        alpha_i, gamma_i = fit_ag(p_iso_prior, p_m_prior, y_prior)
        methods["alpha_gamma_iso"][idx] = float(np.clip(
            expit(alpha_i * logit(np.clip(p_iso_idx, EPS, 1 - EPS))
                  + gamma_i * logit(np.clip(p_mkt[idx], EPS, 1 - EPS))),
            EPS, 1 - EPS))
        coef_trace["alpha_gamma_iso"].append([alpha_i, gamma_i])

        alpha_b, gamma_b = fit_ag(
            np.clip(p_bin_prior, EPS, 1 - EPS), p_m_prior, y_prior)
        methods["alpha_gamma_binned"][idx] = float(np.clip(
            expit(alpha_b * logit(np.clip(p_bin_idx, EPS, 1 - EPS))
                  + gamma_b * logit(np.clip(p_mkt[idx], EPS, 1 - EPS))),
            EPS, 1 - EPS))
        coef_trace["alpha_gamma_binned"].append([alpha_b, gamma_b])

    common_online = hold_mask.copy()
    for name in method_names:
        common_online &= np.isfinite(methods[name])

    metrics = {}
    thresholds = {}
    for name in method_names:
        mask = hold_mask & np.isfinite(methods[name])
        metrics[name] = {
            "holdout_mask_n": int(mask.sum()),
            **safe_metrics(y[mask], methods[name][mask]),
        }
        thresholds[name] = sim_thresholds(df, mask, methods[name], p_mkt)

    common_metrics = {
        name: safe_metrics(y[common_online], methods[name][common_online])
        for name in method_names
    }
    common_thresholds = {
        name: sim_thresholds(df, common_online, methods[name], p_mkt)
        for name in method_names
    }

    coef_summary = {}
    for name, vals in coef_trace.items():
        arr = np.asarray(vals, dtype=float)
        if len(arr) == 0:
            continue
        coef_summary[name] = {
            "n": int(len(arr)),
            "mean": [float(v) for v in np.mean(arr, axis=0)],
            "median": [float(v) for v in np.median(arr, axis=0)],
            "p10": [float(v) for v in np.quantile(arr, 0.10, axis=0)],
            "p90": [float(v) for v in np.quantile(arr, 0.90, axis=0)],
        }

    pred_rows = make_output_frame(df, methods, common_online)
    out = {
        "spec": "v8d_xgb_linear_pmxt_walkforward_calibration_sweep",
        "ask_file": str(ask_path),
        "n_features": len(cols),
        "train_meta": train_meta,
        "n_holdout": int(hold_mask.sum()),
        "n_common_online": int(common_online.sum()),
        "min_prior": int(args.min_prior),
        "bin_size": int(args.bin_size),
        "prior_strength": float(args.prior_strength),
        "metrics": metrics,
        "thresholds": thresholds,
        "common_metrics": common_metrics,
        "common_thresholds": common_thresholds,
        "coef_summary": coef_summary,
        "prediction_sample": pred_rows.head(20).to_dict(orient="records"),
        "runtime_s": time.time() - t0,
    }
    out_path.write_text(json.dumps(out, indent=2, default=str))

    market_rho2 = common_metrics["market_raw"]["rho2"]
    print("PMXT XGB-LINEAR CALIBRATION SWEEP")
    print(f"train={train_meta['n_train']} holdout={int(hold_mask.sum())} "
          f"common_online={int(common_online.sum())}")
    print(f"market common: auc={common_metrics['market_raw'].get('auc'):.4f} "
          f"rho2={market_rho2:.4f} "
          f"logloss={common_metrics['market_raw'].get('logloss'):.4f}")
    print(f"\n{'method':30s} {'auc':>6s} {'dR2':>7s} {'ll':>7s} "
          f"{'bets10':>6s} {'pnl10':>8s} {'bets12':>6s} {'pnl12':>8s}")
    for name in sorted(method_names,
                       key=lambda n: common_metrics[n].get("rho2", -999),
                       reverse=True):
        met = common_metrics[name]
        t10 = eval_threshold_10(common_thresholds[name])
        t12 = next(r for r in common_thresholds[name]
                   if abs(r["threshold"] - 0.12) < 1e-12)
        auc = met.get("auc")
        print(f"{name:30s} "
              f"{auc if auc is not None else float('nan'):6.4f} "
              f"{met['rho2'] - market_rho2:+7.4f} "
              f"{met['logloss']:7.4f} "
              f"{t10['n_bets']:6d} {t10['pnl_per_dollar']:+8.3f} "
              f"{t12['n_bets']:6d} {t12['pnl_per_dollar']:+8.3f}")
    print(f"\nwrote {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
