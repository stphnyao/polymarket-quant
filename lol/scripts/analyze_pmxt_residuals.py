#!/usr/bin/env python3
"""Residual diagnostics for the PMXT xgb-linear LoL walk-forward candidate.

The calibration sweep tells us aggregate logloss/PnL. This script keeps the
same frozen xgb-linear fundamental model and same online capped-isotonic +
alpha/gamma combiner, then explains where the row-level errors come from:

  * model-vs-market logloss deltas
  * signed and absolute edge bands
  * league/month/price/spread/experience buckets
  * threshold-10 bet residuals and worst rows
  * feature correlations with model-underperformance
"""
from __future__ import annotations

import argparse
import json
import pickle
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import expit, logit
from sklearn.isotonic import IsotonicRegression

sys.path.insert(0, str(Path(__file__).resolve().parent))
from backtest_v8d_leak_clean import (  # noqa: E402
    CAL_END,
    DATA,
    DEPLOY_LEAGUES,
    EPS,
    ISO_CAP,
    MIN_GAMES_GATE,
    build_inference_matrix,
    fit_ag,
)
from diagnose_pmxt_edge import safe_metrics  # noqa: E402
from sweep_pmxt_calibration import data_path, train_xgb_linear  # noqa: E402


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--ask-file", default="series_dataset_with_pmxt_ask.parquet",
                    help="PMXT ASK Parquet under data/historical, or absolute path.")
    ap.add_argument("--out-json", default="v8d_pmxt_residual_analysis.json",
                    help="Summary JSON under data/historical, or absolute path.")
    ap.add_argument("--out-csv", default="v8d_pmxt_residual_rows.csv",
                    help="Row-level CSV under data/historical, or absolute path.")
    ap.add_argument("--model-source", choices=["artifact", "train"],
                    default="artifact",
                    help="Use active artifact model, or retrain xgb-linear.")
    ap.add_argument("--artifact-file", default="production_artifact_v8c.pkl",
                    help="Artifact under data/historical, or absolute path.")
    ap.add_argument("--min-prior", type=int, default=50,
                    help="Minimum prior PMXT rows before online scoring.")
    return ap.parse_args()


def log_loss_vec(y: np.ndarray, p: np.ndarray) -> np.ndarray:
    p = np.clip(np.asarray(p, dtype=float), EPS, 1 - EPS)
    y = np.asarray(y, dtype=float)
    return -(y * np.log(p) + (1.0 - y) * np.log1p(-p))


def brier_vec(y: np.ndarray, p: np.ndarray) -> np.ndarray:
    y = np.asarray(y, dtype=float)
    p = np.asarray(p, dtype=float)
    return (y - p) ** 2


def pnl_for_side(y: np.ndarray, side: np.ndarray,
                 ask_a: np.ndarray, ask_b: np.ndarray) -> np.ndarray:
    fill = np.where(side == "A", ask_a, ask_b)
    wins = np.where(side == "A", y == 1, y == 0)
    return np.where(wins, (1.0 / fill) - 1.0, -1.0)


def summarize_mask(rows: pd.DataFrame, mask: np.ndarray) -> dict:
    sub = rows.loc[mask].copy()
    if len(sub) == 0:
        return {
            "n": 0,
            "logloss_alpha_gamma_iso": None,
            "logloss_market": None,
            "delta_logloss_vs_market": None,
        }

    bet10 = sub["bet_side_10"].isin(["A", "B"])
    out = {
        "n": int(len(sub)),
        "a_win_rate": float(sub["won_by_team_a"].mean()),
        "avg_market_p_a": float(sub["p_market"].mean()),
        "avg_model_raw_p_a": float(sub["p_model_raw"].mean()),
        "avg_alpha_gamma_p_a": float(sub["p_alpha_gamma_iso"].mean()),
        "avg_signed_edge": float(sub["edge_alpha_gamma"].mean()),
        "avg_abs_edge": float(sub["abs_edge_alpha_gamma"].mean()),
        "avg_market_residual": float(sub["resid_market_y_minus_p"].mean()),
        "avg_alpha_gamma_residual": float(
            sub["resid_alpha_gamma_y_minus_p"].mean()),
        "mean_abs_error_alpha_gamma": float(
            sub["abs_resid_alpha_gamma"].mean()),
        "logloss_alpha_gamma_iso": float(sub["ll_alpha_gamma_iso"].mean()),
        "logloss_market": float(sub["ll_market"].mean()),
        "delta_logloss_vs_market": float(sub["delta_ll_ag_vs_market"].mean()),
        "brier_alpha_gamma_iso": float(sub["brier_alpha_gamma_iso"].mean()),
        "brier_market": float(sub["brier_market"].mean()),
        "delta_brier_vs_market": float(
            sub["delta_brier_ag_vs_market"].mean()),
        "n_bets_10": int(bet10.sum()),
        "pnl_10": None,
        "hit_10": None,
        "avg_fill_10": None,
    }
    if bet10.any():
        out["pnl_10"] = float(sub.loc[bet10, "pnl_10"].mean())
        out["hit_10"] = float(sub.loc[bet10, "win_10"].mean())
        out["avg_fill_10"] = float(sub.loc[bet10, "fill_10"].mean())
    return out


def summarize_groups(rows: pd.DataFrame, group_col: str,
                     min_n: int = 1) -> list[dict]:
    out: list[dict] = []
    for key, sub in rows.groupby(group_col, dropna=False, observed=False):
        if len(sub) < min_n:
            continue
        summary = summarize_mask(rows, np.asarray(rows.index.isin(sub.index)))
        summary[group_col] = str(key)
        out.append(summary)
    return sorted(out, key=lambda r: (-r["n"], r[group_col]))


def row_records(df: pd.DataFrame, n: int = 20) -> list[dict]:
    keep = [
        "date", "league", "slug", "team_a_name", "team_b_name",
        "won_by_team_a", "p_market", "p_model_raw", "p_alpha_gamma_iso",
        "edge_alpha_gamma", "ll_alpha_gamma_iso", "ll_market",
        "delta_ll_ag_vs_market", "bet_side_10", "fill_10", "pnl_10",
        "team_elo_diff", "tlm_golddiffat15_diff", "tlm_dpm_diff",
        "tlm_gspd_diff", "team_a_n_games_min", "team_b_n_games_min",
    ]
    cols = [c for c in keep if c in df.columns]
    return df[cols].head(n).to_dict(orient="records")


def feature_correlations(rows: pd.DataFrame, feature_cols: list[str],
                         target_col: str, top_n: int = 25) -> list[dict]:
    target = rows[target_col].astype(float)
    out: list[dict] = []
    for col in feature_cols:
        if col not in rows.columns:
            continue
        vals = pd.to_numeric(rows[col], errors="coerce")
        mask = vals.notna() & target.notna()
        if mask.sum() < 20:
            continue
        if float(vals[mask].std()) <= EPS:
            continue
        corr = float(vals[mask].corr(target[mask]))
        if np.isfinite(corr):
            out.append({"feature": col, "corr": corr, "abs_corr": abs(corr)})
    return sorted(out, key=lambda r: r["abs_corr"], reverse=True)[:top_n]


def load_artifact_model(path: Path, clean: pd.DataFrame) -> tuple[np.ndarray, list[str], dict]:
    artifact = pickle.loads(path.read_bytes())
    if not isinstance(artifact, dict):
        raise TypeError(f"Expected dict artifact at {path}, got {type(artifact)}")
    cols = list(artifact["feature_cols"])
    missing = [c for c in cols if c not in clean.columns]
    if missing:
        raise ValueError(f"Artifact needs missing columns: {missing[:10]}")
    X = clean[cols].fillna(0.0).astype(float).to_numpy()
    p_fund = np.clip(artifact["model"].predict_proba(X)[:, 1], EPS, 1 - EPS)
    meta = dict(artifact.get("metadata", {}))
    meta["artifact_file"] = str(path)
    meta["artifact_version"] = artifact.get("version")
    meta["artifact_alpha"] = artifact.get("alpha")
    meta["artifact_gamma"] = artifact.get("gamma")
    return p_fund, cols, meta


def add_bins(rows: pd.DataFrame) -> pd.DataFrame:
    rows = rows.copy()
    rows["month"] = pd.to_datetime(rows["date"]).dt.strftime("%Y-%m")
    rows["candidate_side"] = np.where(
        rows["edge_alpha_gamma"] >= 0, "A", "B")
    rows["candidate_team"] = np.where(
        rows["candidate_side"] == "A",
        rows["team_a_name"], rows["team_b_name"],
    )
    rows["candidate_fill"] = np.where(
        rows["candidate_side"] == "A",
        rows["best_ask_a"], rows["best_ask_b"],
    )
    rows["candidate_won"] = np.where(
        rows["candidate_side"] == "A",
        rows["won_by_team_a"] == 1, rows["won_by_team_a"] == 0,
    )
    rows["edge_band_signed"] = pd.cut(
        rows["edge_alpha_gamma"],
        [-np.inf, -0.20, -0.15, -0.12, -0.10, -0.08, -0.06,
         -0.04, 0.04, 0.06, 0.08, 0.10, 0.12, 0.15, 0.20, np.inf],
        labels=[
            "<=-20", "-20..-15", "-15..-12", "-12..-10", "-10..-08",
            "-08..-06", "-06..-04", "-04..+04", "+04..+06",
            "+06..+08", "+08..+10", "+10..+12", "+12..+15",
            "+15..+20", ">=+20",
        ],
    )
    rows["abs_edge_band"] = pd.cut(
        rows["abs_edge_alpha_gamma"],
        [-0.001, 0.04, 0.06, 0.08, 0.10, 0.12, 0.15, 0.20, np.inf],
        labels=["0..04", "04..06", "06..08", "08..10", "10..12",
                "12..15", "15..20", "20+"],
    )
    rows["market_prob_bin"] = pd.cut(
        rows["p_market"],
        [0.0, 0.20, 0.35, 0.45, 0.55, 0.65, 0.80, 1.0],
        labels=["0..20", "20..35", "35..45", "45..55", "55..65",
                "65..80", "80..100"],
        include_lowest=True,
    )
    rows["candidate_fill_bin"] = pd.cut(
        rows["candidate_fill"],
        [0.0, 0.35, 0.45, 0.55, 0.65, 0.80, 1.0],
        labels=["0..35", "35..45", "45..55", "55..65", "65..80",
                "80..100"],
        include_lowest=True,
    )
    rows["quoted_spread"] = rows[["spread_a", "spread_b"]].max(axis=1)
    rows["spread_bin"] = pd.cut(
        rows["quoted_spread"],
        [-0.001, 0.02, 0.04, 0.06, 0.10, 0.20, 1.0],
        labels=["0..02", "02..04", "04..06", "06..10", "10..20",
                "20+"],
    )
    min_games = np.minimum(
        rows["team_a_n_games_min"].astype(float),
        rows["team_b_n_games_min"].astype(float),
    )
    rows["min_games_pair"] = min_games
    rows["min_games_bin"] = pd.cut(
        min_games,
        [-1, 30, 60, 100, 200, np.inf],
        labels=["<=30", "31..60", "61..100", "101..200", "200+"],
    )
    if "team_elo_diff" in rows.columns:
        rows["elo_diff_bin"] = pd.cut(
            rows["team_elo_diff"].astype(float),
            [-np.inf, -150, -75, -25, 25, 75, 150, np.inf],
            labels=["<=-150", "-150..-75", "-75..-25", "-25..25",
                    "25..75", "75..150", "150+"],
        )
    return rows


def main() -> int:
    args = parse_args()
    t0 = time.time()
    ask_path = data_path(args.ask_file)
    out_json = data_path(args.out_json)
    out_csv = data_path(args.out_csv)

    fm = pd.read_parquet(DATA / "feature_matrix_v8b.parquet")
    fm["date"] = pd.to_datetime(fm["date"])
    base_cols = json.loads((DATA / "feature_cols_v8b.json").read_text())
    if args.model_source == "artifact":
        artifact_path = data_path(args.artifact_file)
        artifact = pickle.loads(artifact_path.read_bytes())
        artifact_cols = list(artifact["feature_cols"])
        clean, cols = build_inference_matrix(fm, artifact_cols)
        p_fund, cols, train_meta = load_artifact_model(artifact_path, clean)
        train_meta["model_source"] = "artifact"
    else:
        clean, cols = build_inference_matrix(fm, base_cols)
        train_meta = {"model_source": "train"}

    ask = pd.read_parquet(ask_path)
    ask["date"] = pd.to_datetime(ask["date"])
    ask_cols = [
        "series_id", "slug", "p_a_pm", "best_ask_a", "best_ask_b",
        "best_bid_a", "best_bid_b", "mid_a", "spread_a", "spread_b",
        "fill_a_1usd", "fill_b_1usd",
    ]
    df = clean.merge(ask[ask_cols], on="series_id", how="left")

    y = df["won_by_team_a"].astype(int).to_numpy()
    if args.model_source == "train":
        p_fund, train_meta_fit = train_xgb_linear(df, cols)
        train_meta.update(train_meta_fit)

    have_book = (
        df["mid_a"].notna().to_numpy()
        & df["best_ask_a"].notna().to_numpy()
        & df["best_ask_b"].notna().to_numpy()
    )
    usable = df["state_ok"].to_numpy() & df["feature_ok"].to_numpy()
    deploy_ok = df["league"].astype(str).isin(DEPLOY_LEAGUES).to_numpy()
    min_games = np.minimum(
        df.get("team_a_n_games_min",
               pd.Series(0, index=df.index)).astype(float).to_numpy(),
        df.get("team_b_n_games_min",
               pd.Series(0, index=df.index)).astype(float).to_numpy(),
    )
    thick_ok = min_games >= MIN_GAMES_GATE
    hold_mask = (
        (df["date"] >= CAL_END).to_numpy()
        & have_book & usable & deploy_ok & thick_ok
    )
    p_mkt = np.clip(df["mid_a"].astype(float).to_numpy(), EPS, 1 - EPS)

    p_iso_online = np.full(len(df), np.nan)
    p_ag_online = np.full(len(df), np.nan)
    alpha_trace: list[dict] = []
    book_ix = np.where(have_book & usable)[0]
    book_ix = book_ix[np.argsort(df.iloc[book_ix]["date"].to_numpy())]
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
        p_f_prior = p_fund[prior]
        p_m_prior = p_mkt[prior]
        iso = IsotonicRegression(out_of_bounds="clip").fit(
            p_f_prior, y_prior)
        p_iso_prior = np.clip(iso.predict(p_f_prior), 1 - ISO_CAP, ISO_CAP)
        p_iso_idx = float(np.clip(
            iso.predict([p_fund[idx]])[0], 1 - ISO_CAP, ISO_CAP))
        alpha_i, gamma_i = fit_ag(p_iso_prior, p_m_prior, y_prior)
        p_iso_online[idx] = p_iso_idx
        p_ag_online[idx] = float(np.clip(
            expit(alpha_i * logit(np.clip(p_iso_idx, EPS, 1 - EPS))
                  + gamma_i * logit(np.clip(p_mkt[idx], EPS, 1 - EPS))),
            EPS, 1 - EPS,
        ))
        alpha_trace.append({
            "series_id": str(df.at[idx, "series_id"]),
            "date": str(df.at[idx, "date"]),
            "n_prior": int(len(prior)),
            "alpha": float(alpha_i),
            "gamma": float(gamma_i),
        })

    mask = hold_mask & np.isfinite(p_ag_online)
    rows = df.loc[mask].copy()
    idx = rows.index.to_numpy()
    rows["p_market"] = p_mkt[idx]
    rows["p_model_raw"] = p_fund[idx]
    rows["p_model_iso_online"] = p_iso_online[idx]
    rows["p_alpha_gamma_iso"] = p_ag_online[idx]
    rows["edge_alpha_gamma"] = rows["p_alpha_gamma_iso"] - rows["p_market"]
    rows["abs_edge_alpha_gamma"] = rows["edge_alpha_gamma"].abs()
    rows["resid_market_y_minus_p"] = (
        rows["won_by_team_a"].astype(float) - rows["p_market"])
    rows["resid_model_raw_y_minus_p"] = (
        rows["won_by_team_a"].astype(float) - rows["p_model_raw"])
    rows["resid_alpha_gamma_y_minus_p"] = (
        rows["won_by_team_a"].astype(float) - rows["p_alpha_gamma_iso"])
    rows["abs_resid_alpha_gamma"] = rows[
        "resid_alpha_gamma_y_minus_p"].abs()
    rows["ll_market"] = log_loss_vec(
        rows["won_by_team_a"].to_numpy(), rows["p_market"].to_numpy())
    rows["ll_model_raw"] = log_loss_vec(
        rows["won_by_team_a"].to_numpy(), rows["p_model_raw"].to_numpy())
    rows["ll_alpha_gamma_iso"] = log_loss_vec(
        rows["won_by_team_a"].to_numpy(),
        rows["p_alpha_gamma_iso"].to_numpy())
    rows["delta_ll_ag_vs_market"] = (
        rows["ll_alpha_gamma_iso"] - rows["ll_market"])
    rows["delta_ll_raw_vs_market"] = rows["ll_model_raw"] - rows["ll_market"]
    rows["brier_market"] = brier_vec(
        rows["won_by_team_a"].to_numpy(), rows["p_market"].to_numpy())
    rows["brier_model_raw"] = brier_vec(
        rows["won_by_team_a"].to_numpy(), rows["p_model_raw"].to_numpy())
    rows["brier_alpha_gamma_iso"] = brier_vec(
        rows["won_by_team_a"].to_numpy(),
        rows["p_alpha_gamma_iso"].to_numpy())
    rows["delta_brier_ag_vs_market"] = (
        rows["brier_alpha_gamma_iso"] - rows["brier_market"])

    edge = rows["edge_alpha_gamma"].to_numpy()
    rows["bet_side_10"] = np.where(edge >= 0.10, "A",
                                   np.where(edge <= -0.10, "B", "none"))
    rows["bet_side_12"] = np.where(edge >= 0.12, "A",
                                   np.where(edge <= -0.12, "B", "none"))
    for thr_label in ("10", "12"):
        side = rows[f"bet_side_{thr_label}"].to_numpy()
        is_bet = np.isin(side, ["A", "B"])
        fill = np.full(len(rows), np.nan)
        fill[is_bet] = np.where(
            side[is_bet] == "A",
            rows["best_ask_a"].to_numpy()[is_bet],
            rows["best_ask_b"].to_numpy()[is_bet],
        )
        win = np.full(len(rows), np.nan)
        y_rows = rows["won_by_team_a"].to_numpy()
        win[is_bet] = np.where(side[is_bet] == "A",
                               y_rows[is_bet] == 1,
                               y_rows[is_bet] == 0)
        pnl = np.full(len(rows), np.nan)
        pnl[is_bet] = np.where(win[is_bet].astype(bool),
                               (1.0 / fill[is_bet]) - 1.0, -1.0)
        rows[f"fill_{thr_label}"] = fill
        rows[f"win_{thr_label}"] = win
        rows[f"pnl_{thr_label}"] = pnl

    rows = add_bins(rows)

    selected_extra = [
        "team_elo_diff", "team_a_elo", "team_b_elo",
        "team_a_n_games_min", "team_b_n_games_min",
        "series_winrate_l10_a", "series_winrate_l10_b",
        "game_winrate_l30_a", "game_winrate_l30_b",
        "tlm_golddiffat15_diff", "tlm_dpm_diff", "tlm_gspd_diff",
        "tlm_firstdragon_diff", "tlm_firsttower_diff",
        "days_since_last_a", "days_since_last_b",
        "diff_career_dpm", "diff_career_golddiffat15",
        "diff_career_xpdiffat15", "diff_career_kp",
    ]
    out_cols = [
        "series_id", "date", "league", "slug", "team_a_name",
        "team_b_name", "won_by_team_a", "p_market", "p_model_raw",
        "p_model_iso_online", "p_alpha_gamma_iso", "edge_alpha_gamma",
        "abs_edge_alpha_gamma", "best_ask_a", "best_ask_b", "best_bid_a",
        "best_bid_b", "spread_a", "spread_b", "quoted_spread",
        "candidate_side", "candidate_team", "candidate_fill",
        "candidate_won", "resid_market_y_minus_p",
        "resid_model_raw_y_minus_p", "resid_alpha_gamma_y_minus_p",
        "abs_resid_alpha_gamma", "ll_market", "ll_model_raw",
        "ll_alpha_gamma_iso", "delta_ll_ag_vs_market",
        "delta_ll_raw_vs_market", "brier_market", "brier_model_raw",
        "brier_alpha_gamma_iso", "delta_brier_ag_vs_market",
        "bet_side_10", "fill_10", "win_10", "pnl_10",
        "bet_side_12", "fill_12", "win_12", "pnl_12",
        "month", "edge_band_signed", "abs_edge_band", "market_prob_bin",
        "candidate_fill_bin", "spread_bin", "min_games_pair",
        "min_games_bin", "elo_diff_bin",
    ] + [c for c in selected_extra if c in rows.columns]
    rows[out_cols].to_csv(out_csv, index=False)

    groups = {}
    for col in [
        "league", "month", "edge_band_signed", "abs_edge_band",
        "market_prob_bin", "candidate_fill_bin", "spread_bin",
        "min_games_bin", "elo_diff_bin", "candidate_side", "bet_side_10",
    ]:
        if col in rows.columns:
            groups[col] = summarize_groups(rows, col)

    bet10 = rows[rows["bet_side_10"].isin(["A", "B"])].copy()
    team_bets_10 = []
    if len(bet10):
        team_bets_10 = summarize_groups(bet10, "candidate_team")

    summary = {
        "spec": "v8d_xgb_linear_pmxt_residual_analysis",
        "model_source": args.model_source,
        "ask_file": str(ask_path),
        "out_csv": str(out_csv),
        "n_features": int(len(cols)),
        "train_meta": train_meta,
        "n_holdout_online": int(mask.sum()),
        "overall_metrics": {
            "market_raw": safe_metrics(
                rows["won_by_team_a"].to_numpy(),
                rows["p_market"].to_numpy()),
            "model_raw": safe_metrics(
                rows["won_by_team_a"].to_numpy(),
                rows["p_model_raw"].to_numpy()),
            "alpha_gamma_iso": safe_metrics(
                rows["won_by_team_a"].to_numpy(),
                rows["p_alpha_gamma_iso"].to_numpy()),
        },
        "overall_residuals": summarize_mask(rows, np.ones(len(rows), dtype=bool)),
        "groups": groups,
        "team_bets_10": team_bets_10,
        "worst_alpha_gamma_vs_market": row_records(
            rows.sort_values("delta_ll_ag_vs_market", ascending=False), 25),
        "best_alpha_gamma_vs_market": row_records(
            rows.sort_values("delta_ll_ag_vs_market", ascending=True), 25),
        "worst_threshold_10_bets": row_records(
            bet10.sort_values("pnl_10", ascending=True)
            .sort_values("delta_ll_ag_vs_market", ascending=False), 25),
        "feature_corr_delta_ll_ag_vs_market": feature_correlations(
            rows, cols, "delta_ll_ag_vs_market", 30),
        "feature_corr_abs_resid_alpha_gamma": feature_correlations(
            rows, cols, "abs_resid_alpha_gamma", 30),
        "alpha_gamma_trace_summary": {
            "n": int(len(alpha_trace)),
            "alpha_mean": float(np.mean([r["alpha"] for r in alpha_trace])),
            "alpha_p10": float(np.quantile([r["alpha"] for r in alpha_trace], 0.10)),
            "alpha_p90": float(np.quantile([r["alpha"] for r in alpha_trace], 0.90)),
            "gamma_mean": float(np.mean([r["gamma"] for r in alpha_trace])),
            "gamma_p10": float(np.quantile([r["gamma"] for r in alpha_trace], 0.10)),
            "gamma_p90": float(np.quantile([r["gamma"] for r in alpha_trace], 0.90)),
        },
        "runtime_s": time.time() - t0,
    }
    out_json.write_text(json.dumps(summary, indent=2, default=str))

    print("PMXT XGB-LINEAR RESIDUAL ANALYSIS")
    print(f"model_source={args.model_source}")
    print(f"online rows={int(mask.sum())} features={len(cols)} "
          f"train={train_meta['n_train']}")
    overall = summary["overall_residuals"]
    print(f"alpha_gamma logloss={overall['logloss_alpha_gamma_iso']:.4f} "
          f"market={overall['logloss_market']:.4f} "
          f"delta={overall['delta_logloss_vs_market']:+.4f}")
    print(f"threshold10 bets={overall['n_bets_10']} "
          f"pnl={overall['pnl_10']:+.3f} hit={overall['hit_10']:.3f}")
    print("\nWorst edge bands by delta logloss:")
    edge_rows = [
        r for r in groups["abs_edge_band"]
        if r["n"] >= 3 and r["delta_logloss_vs_market"] is not None
    ]
    for r in sorted(edge_rows,
                    key=lambda x: x["delta_logloss_vs_market"],
                    reverse=True)[:8]:
        print(f"  {r['abs_edge_band']:>7s} n={r['n']:3d} "
              f"dll={r['delta_logloss_vs_market']:+.4f} "
              f"pnl10={r['pnl_10'] if r['pnl_10'] is not None else 0:+.3f}")
    print(f"\nwrote {out_json}")
    print(f"wrote {out_csv}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
