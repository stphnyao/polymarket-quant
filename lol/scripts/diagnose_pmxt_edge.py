#!/usr/bin/env python3
"""Diagnose whether the leak-clean LoL model has PMXT-validated edge.

This uses the same v8d leak-clean feature construction and model fit as
backtest_v8d_leak_clean.py, then compares:

  * raw market mid
  * fundamental model, raw and isotonic-calibrated
  * fixed deployed blend
  * walk-forward market-only logistic calibration
  * walk-forward model-only logistic calibration
  * walk-forward market+model logistic calibration
  * the existing walk-forward alpha/gamma blend

The goal is not to create another strategy variant; it is to answer whether
the fundamental model has standalone or residual edge after PMXT prices.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import xgboost as xgb
from scipy.special import expit, logit
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parent))
from backtest_v8d_leak_clean import (  # noqa: E402
    CAL_END,
    DATA,
    DEPLOY_LEAGUES,
    EPS,
    ISO_CAP,
    MIN_GAMES_GATE,
    PATCH_MIN_RECENT,
    THRESHOLDS,
    TRAIN_CUTOFF,
    TRAIN_WINDOW_DAYS,
    V8_ALPHA,
    V8_GAMMA,
    build_inference_matrix,
    fit_ag,
    sim_thresholds,
)


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--ask-file", default="series_dataset_with_pmxt_ask.parquet",
                    help="ASK/top-book Parquet under data/historical, or absolute path.")
    ap.add_argument("--out", default="v8d_pmxt_edge_diagnostics.json",
                    help="Output JSON under data/historical, or absolute path.")
    ap.add_argument("--min-prior", type=int, default=50,
                    help="Minimum prior PMXT rows for online calibration.")
    return ap.parse_args()


def data_path(value: str) -> Path:
    path = Path(value)
    return path if path.is_absolute() else DATA / path


def safe_metrics(y: np.ndarray, p: np.ndarray) -> dict:
    mask = np.isfinite(p)
    y = y[mask].astype(int)
    p = np.clip(p[mask].astype(float), EPS, 1 - EPS)
    if len(y) == 0:
        return {"n": 0}
    out = {
        "n": int(len(y)),
        "logloss": float(log_loss(y, p, labels=[0, 1])),
        "brier": float(brier_score_loss(y, p)),
        "rho2": float(1 - log_loss(y, p, labels=[0, 1]) / np.log(2)),
    }
    if len(set(y.tolist())) == 2:
        out["auc"] = float(roc_auc_score(y, p))
    else:
        out["auc"] = None
    return out


def fit_lr_predict(x_prior: np.ndarray, y_prior: np.ndarray,
                   x_row: np.ndarray) -> tuple[float | None, list[float] | None]:
    if len(y_prior) < 10 or len(set(y_prior.astype(int).tolist())) < 2:
        return None, None
    model = LogisticRegression(C=1.0, solver="lbfgs", max_iter=1000)
    model.fit(x_prior, y_prior.astype(int))
    pred = float(model.predict_proba(x_row.reshape(1, -1))[0, 1])
    coefs = [float(model.intercept_[0]), *[float(v) for v in model.coef_[0]]]
    return pred, coefs


def edge_bins(df: pd.DataFrame, mask: np.ndarray, edge: np.ndarray,
              p_ref: np.ndarray, label: str) -> list[dict]:
    bins = [
        ("b <= -15", -np.inf, -0.15),
        ("-15..-10", -0.15, -0.10),
        ("-10..-06", -0.10, -0.06),
        ("-06..+06", -0.06, 0.06),
        ("+06..+10", 0.06, 0.10),
        ("+10..+15", 0.10, 0.15),
        ("a >= +15", 0.15, np.inf),
    ]
    y = df["won_by_team_a"].astype(int).to_numpy()
    ask_a = df["best_ask_a"].astype(float).to_numpy()
    ask_b = df["best_ask_b"].astype(float).to_numpy()
    out = []
    for name, lo, hi in bins:
        ix = mask & (edge >= lo) & (edge < hi)
        idx = np.where(ix)[0]
        if len(idx) == 0:
            out.append({"model": label, "bin": name, "n": 0})
            continue
        bet_a = edge[idx] > 0
        fills = np.where(bet_a, ask_a[idx], ask_b[idx])
        wins = np.where(bet_a, y[idx] == 1, y[idx] == 0)
        pnl = np.where(wins, (1.0 / fills) - 1.0, -1.0)
        out.append({
            "model": label,
            "bin": name,
            "n": int(len(idx)),
            "team_a_win_rate": float(y[idx].mean()),
            "avg_market_p_a": float(p_ref[idx].mean()),
            "avg_edge": float(edge[idx].mean()),
            "avg_abs_edge": float(np.abs(edge[idx]).mean()),
            "bet_hit_rate": float(wins.mean()),
            "pnl_per_dollar": float(pnl.mean()),
            "avg_fill": float(fills.mean()),
        })
    return out


def group_thresholds(df: pd.DataFrame, mask: np.ndarray,
                     p: np.ndarray, p_mkt: np.ndarray) -> dict:
    out: dict[str, list[dict]] = {}
    for league in sorted(df.loc[mask, "league"].astype(str).unique()):
        submask = mask & (df["league"].astype(str).to_numpy() == league)
        out[f"league:{league}"] = sim_thresholds(df, submask, p, p_mkt)
    months = pd.to_datetime(df["date"]).dt.strftime("%Y-%m").astype(str).to_numpy()
    for month in sorted(set(months[mask])):
        submask = mask & (months == month)
        out[f"month:{month}"] = sim_thresholds(df, submask, p, p_mkt)
    return out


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
    book_cols = ["series_id", "slug", "p_a_pm", "best_ask_a", "best_ask_b",
                 "best_bid_a", "best_bid_b", "mid_a"]
    df = clean.merge(ask[book_cols], on="series_id", how="left")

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

    model = xgb.XGBClassifier(
        n_estimators=500, max_depth=6, learning_rate=0.05,
        reg_lambda=1.0, random_state=42, eval_metric="logloss")
    model.fit(X[train_mask], y[train_mask], sample_weight=sw)
    p_fund = model.predict_proba(X)[:, 1]

    cal_mask = ((df["date"] >= cutoff).to_numpy()
                & (df["date"] < CAL_END).to_numpy()
                & usable)
    iso = IsotonicRegression(out_of_bounds="clip").fit(
        p_fund[cal_mask], y[cal_mask])
    p_cal_static = np.clip(iso.predict(p_fund), 1 - ISO_CAP, ISO_CAP)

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
    p_blend_static = np.clip(
        expit(V8_ALPHA * logit(np.clip(p_cal_static, EPS, 1 - EPS))
              + V8_GAMMA * logit(p_mkt)),
        EPS, 1 - EPS,
    )

    # Walk-forward diagnostics over prior PMXT/book rows. The model is frozen,
    # but calibration/combine fits use only earlier PMXT-covered matches.
    book_ix = np.where(have_book & usable)[0]
    book_ix = book_ix[np.argsort(df.iloc[book_ix]["date"].to_numpy())]
    p_cal_online = np.full(len(df), np.nan)
    p_market_lr_online = np.full(len(df), np.nan)
    p_fund_lr_online = np.full(len(df), np.nan)
    p_plus_lr_online = np.full(len(df), np.nan)
    p_ag_online = np.full(len(df), np.nan)
    coef_trace = []

    dates = df["date"].to_numpy()
    for idx in book_ix:
        if df.at[idx, "date"] < CAL_END:
            continue
        prior = book_ix[dates[book_ix] < dates[idx]]
        if len(prior) < args.min_prior:
            continue
        y_prior = y[prior]
        if len(set(y_prior.astype(int).tolist())) < 2:
            continue

        iso_i = IsotonicRegression(out_of_bounds="clip").fit(
            p_fund[prior], y_prior)
        p_cal_prior = np.clip(iso_i.predict(p_fund[prior]), 1 - ISO_CAP, ISO_CAP)
        p_cal_i = float(np.clip(iso_i.predict([p_fund[idx]])[0],
                                1 - ISO_CAP, ISO_CAP))
        p_cal_online[idx] = p_cal_i

        x_market = logit(np.clip(p_mkt[prior], EPS, 1 - EPS)).reshape(-1, 1)
        x_fund = logit(np.clip(p_cal_prior, EPS, 1 - EPS)).reshape(-1, 1)
        x_plus = np.column_stack([x_market[:, 0], x_fund[:, 0]])
        x_market_i = np.array([logit(np.clip(p_mkt[idx], EPS, 1 - EPS))])
        x_fund_i = np.array([logit(np.clip(p_cal_i, EPS, 1 - EPS))])
        x_plus_i = np.array([x_market_i[0], x_fund_i[0]])

        pred, coef = fit_lr_predict(x_market, y_prior, x_market_i)
        if pred is not None:
            p_market_lr_online[idx] = pred
        pred, coef_f = fit_lr_predict(x_fund, y_prior, x_fund_i)
        if pred is not None:
            p_fund_lr_online[idx] = pred
        pred, coef_p = fit_lr_predict(x_plus, y_prior, x_plus_i)
        if pred is not None:
            p_plus_lr_online[idx] = pred

        alpha_i, gamma_i = fit_ag(p_cal_prior, p_mkt[prior], y_prior)
        p_ag_online[idx] = float(np.clip(
            expit(alpha_i * logit(np.clip(p_cal_i, EPS, 1 - EPS))
                  + gamma_i * logit(p_mkt[idx])),
            EPS, 1 - EPS))
        coef_trace.append({
            "date": str(df.at[idx, "date"]),
            "n_prior": int(len(prior)),
            "market_lr": coef,
            "fund_lr": coef_f,
            "plus_lr": coef_p,
            "ag_alpha_model": float(alpha_i),
            "ag_gamma_market": float(gamma_i),
        })

    online_mask = hold_mask & np.isfinite(p_plus_lr_online) & np.isfinite(p_ag_online)

    static_probs = {
        "market_raw": p_mkt,
        "fund_raw": p_fund,
        "fund_iso_static": p_cal_static,
        "blend_fixed": p_blend_static,
    }
    online_probs = {
        "market_raw": p_mkt,
        "market_lr_online": p_market_lr_online,
        "fund_iso_online": p_cal_online,
        "fund_lr_online": p_fund_lr_online,
        "market_plus_fund_lr_online": p_plus_lr_online,
        "alpha_gamma_online": p_ag_online,
    }

    static_metrics = {k: safe_metrics(y[hold_mask], v[hold_mask])
                      for k, v in static_probs.items()}
    online_metrics = {k: safe_metrics(y[online_mask], v[online_mask])
                      for k, v in online_probs.items()}

    edge_tables = []
    edge_tables += edge_bins(df, hold_mask, p_cal_static - p_mkt, p_mkt,
                             "fund_iso_static")
    edge_tables += edge_bins(df, hold_mask, p_blend_static - p_mkt, p_mkt,
                             "blend_fixed")
    edge_tables += edge_bins(df, online_mask, p_cal_online - p_mkt, p_mkt,
                             "fund_iso_online")
    edge_tables += edge_bins(df, online_mask, p_plus_lr_online - p_mkt, p_mkt,
                             "market_plus_fund_lr_online")
    edge_tables += edge_bins(df, online_mask, p_ag_online - p_mkt, p_mkt,
                             "alpha_gamma_online")

    def threshold_at_10(sweep: list[dict]) -> dict:
        return next(r for r in sweep if abs(r["threshold"] - 0.10) < 1e-12)

    threshold_summary = {
        "static_blend_fixed": {
            "all": sim_thresholds(df, hold_mask, p_blend_static, p_mkt),
            "groups": group_thresholds(df, hold_mask, p_blend_static, p_mkt),
        },
        "online_alpha_gamma": {
            "all": sim_thresholds(df, online_mask, p_ag_online, p_mkt),
            "groups": group_thresholds(df, online_mask, p_ag_online, p_mkt),
        },
        "online_market_plus_fund_lr": {
            "all": sim_thresholds(df, online_mask, p_plus_lr_online, p_mkt),
            "groups": group_thresholds(df, online_mask, p_plus_lr_online, p_mkt),
        },
    }

    plus_coefs = np.array([
        row["plus_lr"] for row in coef_trace
        if row.get("plus_lr") is not None
    ], dtype=float)
    ag_coefs = np.array([
        [row["ag_alpha_model"], row["ag_gamma_market"]]
        for row in coef_trace
    ], dtype=float)
    coef_summary = {}
    if len(plus_coefs):
        coef_summary["plus_lr_median"] = {
            "intercept": float(np.median(plus_coefs[:, 0])),
            "market_logit": float(np.median(plus_coefs[:, 1])),
            "model_logit": float(np.median(plus_coefs[:, 2])),
        }
        coef_summary["plus_lr_mean"] = {
            "intercept": float(np.mean(plus_coefs[:, 0])),
            "market_logit": float(np.mean(plus_coefs[:, 1])),
            "model_logit": float(np.mean(plus_coefs[:, 2])),
        }
    if len(ag_coefs):
        coef_summary["alpha_gamma_median"] = {
            "model_alpha": float(np.median(ag_coefs[:, 0])),
            "market_gamma": float(np.median(ag_coefs[:, 1])),
        }
        coef_summary["alpha_gamma_mean"] = {
            "model_alpha": float(np.mean(ag_coefs[:, 0])),
            "market_gamma": float(np.mean(ag_coefs[:, 1])),
        }

    out = {
        "spec": "pmxt_edge_diagnostics_v8d_leak_clean",
        "ask_file": str(ask_path),
        "n_features": len(cols),
        "n_train": int(train_mask.sum()),
        "n_iso_static_cal": int(cal_mask.sum()),
        "n_holdout_deploy": int(hold_mask.sum()),
        "n_online_deploy": int(online_mask.sum()),
        "ask_rows": int(len(ask)),
        "ask_date_min": str(ask["date"].min()),
        "ask_date_max": str(ask["date"].max()),
        "deploy_leagues": sorted(DEPLOY_LEAGUES),
        "min_games_gate": MIN_GAMES_GATE,
        "min_online_prior": int(args.min_prior),
        "static_metrics": static_metrics,
        "online_metrics": online_metrics,
        "edge_bins": edge_tables,
        "threshold_summary": threshold_summary,
        "coef_summary": coef_summary,
        "coef_trace_sample": (
            coef_trace[::max(1, len(coef_trace) // 12)]
            if coef_trace else []
        ),
        "runtime_s": time.time() - t0,
    }
    out_path.write_text(json.dumps(out, indent=2))

    print("PMXT EDGE DIAGNOSTICS")
    print(f"ask_rows={out['ask_rows']} holdout={out['n_holdout_deploy']} "
          f"online={out['n_online_deploy']} train={out['n_train']}")
    print("\nstatic holdout metrics")
    for name, met in static_metrics.items():
        print(f"  {name:18s} auc={met.get('auc')} "
              f"rho2={met.get('rho2')} logloss={met.get('logloss')}")
    print("\nonline walk-forward metrics")
    for name, met in online_metrics.items():
        print(f"  {name:28s} auc={met.get('auc')} "
              f"rho2={met.get('rho2')} logloss={met.get('logloss')}")
    print("\n10% threshold pnl")
    for name, block in threshold_summary.items():
        r = threshold_at_10(block["all"])
        print(f"  {name:28s} bets={r['n_bets']:3d} "
              f"wins={r['n_wins']:3d} pnl/$={r['pnl_per_dollar']:+.3f}")
    if coef_summary:
        print("\ncoefs")
        print(json.dumps(coef_summary, indent=2))
    print(f"\nwrote {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
