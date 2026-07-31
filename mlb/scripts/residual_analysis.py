#!/usr/bin/env python3
"""Residual error analysis for MLB D2 production + ET+CB8 candidate.

For both models, compute per-game residuals (y - p_blend) over the val
period, then slice across:
  1. Calibration: predicted-vs-actual win rate, 10 buckets
  2. Market-price bucket (where edges concentrate)
  3. Per-month (catch seasonal regime changes)
  4. Per-park (home-field bias?)
  5. Pitcher quality (RAPM / xwOBA buckets)
  6. Rest situation
  7. Edge sign × magnitude bucket (where do losses concentrate)
  8. Side (home vs away bets)
  9. Big-loss games (top 20 individual misses) — manual inspection

Output:
  stdout summary tables + JSON dump for the dashboard
  data/historical/residual_analysis.json
"""
from __future__ import annotations
import json
import pickle
import sys
import time
from pathlib import Path

import catboost as cb
import numpy as np
import pandas as pd
from scipy.special import expit, logit
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.isotonic import IsotonicRegression
from sklearn.metrics import log_loss, roc_auc_score

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data" / "historical"
sys.path.insert(0, str(ROOT / "scripts"))
import benter_seasonal_eval as ev
import train_artifact as ta

EPS = 1e-9
CAP = 0.90
SEED = 42


def _pnl_at(thr, trap, p_blend, pm, y):
    edge = p_blend - pm
    bet = np.abs(edge) >= thr
    if trap:
        bet &= ~((np.abs(edge) >= trap[0]) & (np.abs(edge) < trap[1]))
    if bet.sum() == 0:
        return 0, 0.0
    side_h = edge > 0
    fill = np.where(side_h[bet], pm[bet], 1 - pm[bet])
    won = np.where(side_h[bet], y[bet] == 1, y[bet] == 0)
    pnl = np.where(won, 1.0 / fill - 1, -1)
    return int(bet.sum()), float(pnl.sum() / bet.sum())


def _bucket_table(df, group_col, n_min=20):
    """Compute per-bucket stats: n, win_rate, p_blend_mean, residual,
    pnl_per_dollar if edge > 0.02 (with trap)."""
    rows = []
    for bucket, sub in df.groupby(group_col, observed=True):
        if len(sub) < n_min:
            continue
        n_bet, pnl = _pnl_at(0.02, (0.06, 0.08),
                                sub["p_blend"].values,
                                sub["pm_p"].values, sub["y"].values)
        rows.append({
            "bucket": str(bucket),
            "n": int(len(sub)),
            "win_rate_actual": float(sub["y"].mean()),
            "p_blend_mean": float(sub["p_blend"].mean()),
            "pm_p_mean": float(sub["pm_p"].mean()),
            "residual_p_blend": float(sub["y"].mean() - sub["p_blend"].mean()),
            "residual_market": float(sub["y"].mean() - sub["pm_p"].mean()),
            "n_bets": n_bet,
            "pnl_per_dollar": pnl,
        })
    return pd.DataFrame(rows)


def main() -> int:
    print("preparing dataframes ...", file=sys.stderr)
    g = ev._prep_dataframe()
    g = ta._merge_career_splits(g.copy(), n_pa_threshold=1500)
    g_d8 = ta._merge_pbp_advanced(g.copy())
    g_d8 = ta._merge_lineup_pbp(g_d8)

    cfg_d2 = ta.VARIANTS["D2"]; cfg_d8 = ta.VARIANTS["D8"]
    feats_d2 = ev.get_features(**cfg_d2["feature_kwargs"]) + cfg_d2["extra_features"]
    feats_d8 = ev.get_features(**cfg_d8["feature_kwargs"]) + cfg_d8["extra_features"]

    train_seasons = cfg_d2.get("train_seasons", range(2019, 2025))

    train_d2 = g[g["season"].isin(train_seasons)].dropna(
        subset=["prev_pythag_winpct", "opp_prev_pythag_winpct"]).copy()
    train_d2["y"] = (train_d2["rs"] > train_d2["ra"]).astype(int)
    train_d8 = g_d8[g_d8["season"].isin(train_seasons)].dropna(
        subset=["prev_pythag_winpct", "opp_prev_pythag_winpct"]).copy()
    train_d8["y"] = (train_d8["rs"] > train_d8["ra"]).astype(int)
    val = g[g["pm_p"].notna()].dropna(subset=["rolling_rs", "rolling_ra"]).copy()
    val["y"] = (val["rs"] > val["ra"]).astype(int)
    val = val.sort_values(["game_date", "gamePk"]).reset_index(drop=True)
    val_d8 = g_d8[g_d8["pm_p"].notna()].dropna(subset=["rolling_rs", "rolling_ra"]).copy()
    val_d8 = val_d8.sort_values(["game_date", "gamePk"]).reset_index(drop=True)
    assert (val["gamePk"].values == val_d8["gamePk"].values).all()

    y = val["y"].values
    pm = val["pm_p"].clip(EPS, 1 - EPS).values

    # ---- Train D2 and ET+CB8 models ----
    print("training D2 production CB2 ...", file=sys.stderr)
    clf_d2 = cb.CatBoostClassifier(iterations=50, depth=3, learning_rate=0.05,
                                          l2_leaf_reg=3, verbose=False,
                                          random_seed=SEED)
    clf_d2.fit(train_d2[feats_d2].fillna(0).values, train_d2["y"].values)
    p_d2_raw = clf_d2.predict_proba(val[feats_d2].fillna(0).values)[:, 1]
    iso_d2 = IsotonicRegression(out_of_bounds="clip").fit(p_d2_raw, y)
    p_d2_iso = np.clip(iso_d2.predict(p_d2_raw), 1 - CAP, CAP)
    a_d2, g_d2, _, _ = ev.fit_alpha_gamma(p_d2_iso, pm, y, n_bootstrap=100)
    p_d2_blend = expit(a_d2 * logit(np.clip(p_d2_iso, EPS, 1 - EPS))
                         + g_d2 * logit(pm))

    print("training ET ...", file=sys.stderr)
    et = ExtraTreesClassifier(n_estimators=500, max_depth=6,
                                  min_samples_leaf=30, max_features="sqrt",
                                  random_state=SEED, n_jobs=-1)
    et.fit(train_d8[feats_d8].fillna(0).values, train_d8["y"].values)
    p_et_raw = et.predict_proba(val_d8[feats_d8].fillna(0).values)[:, 1]

    print("training CB8 ...", file=sys.stderr)
    cb8 = cb.CatBoostClassifier(iterations=50, depth=3, learning_rate=0.05,
                                       l2_leaf_reg=3, verbose=False,
                                       random_seed=SEED)
    cb8.fit(train_d8[feats_d8].fillna(0).values, train_d8["y"].values)
    p_cb8_raw = cb8.predict_proba(val_d8[feats_d8].fillna(0).values)[:, 1]

    # Iso each, average, then α/γ on the average
    iso_et = IsotonicRegression(out_of_bounds="clip").fit(p_et_raw, y)
    iso_cb8 = IsotonicRegression(out_of_bounds="clip").fit(p_cb8_raw, y)
    p_et_iso = np.clip(iso_et.predict(p_et_raw), 1 - CAP, CAP)
    p_cb8_iso = np.clip(iso_cb8.predict(p_cb8_raw), 1 - CAP, CAP)
    p_ens_iso = (p_et_iso + p_cb8_iso) / 2.0
    a_ens, g_ens, _, _ = ev.fit_alpha_gamma(p_ens_iso, pm, y, n_bootstrap=100)
    p_ens_blend = expit(a_ens * logit(np.clip(p_ens_iso, EPS, 1 - EPS))
                          + g_ens * logit(pm))

    print(f"\nD2:  α={a_d2:+.3f}  γ={g_d2:+.3f}", file=sys.stderr)
    print(f"ENS: α={a_ens:+.3f}  γ={g_ens:+.3f}", file=sys.stderr)

    # ---- Build analysis dataframe with all the features we want to slice ----
    df = pd.DataFrame({
        "gamePk": val["gamePk"].values,
        "game_date": pd.to_datetime(val["game_date"]).values,
        "season": val["season"].values,
        "team_abbr": val["team_abbr"].values,
        "opp_abbr": val["opp_abbr"].values,
        "y": y,
        "pm_p": pm,
        "p_d2_blend": p_d2_blend,
        "p_ens_blend": p_ens_blend,
        "resid_d2": y - p_d2_blend,
        "resid_ens": y - p_ens_blend,
        "resid_market": y - pm,
        "edge_d2": p_d2_blend - pm,
        "edge_ens": p_ens_blend - pm,
        "rest_days": val["rest_days"].values,
        "opp_rest_days": val["opp_rest_days"].values,
        "home_team_b2b": val["home_team_b2b"].values,
        "is_dh_game2": val["is_dh_game2"].values,
        "is_day_game": val["is_day_game"].values,
        "park_factor_runs_3y": val["park_factor_runs_3y"].values,
        "weather_temp_mean_f": val["weather_temp_mean_f"].values,
        "weather_is_dome": val["weather_is_dome"].values,
        "sp_prev_year_xera": val["sp_prev_year_xera"].values,
        "opp_sp_prev_year_xera": val["opp_sp_prev_year_xera"].values,
        "sp_shrunk_era": val["sp_shrunk_era"].values,
        "rolling_run_diff": val["rolling_run_diff"].values,
        "kf_strength_team": val["kf_strength_team"].values,
        "is_post_august": val["is_post_august"].values,
        "month": pd.to_datetime(val["game_date"]).dt.to_period("M").astype(str),
    })

    # Add bucket columns
    df["pm_p_bucket"] = pd.cut(df["pm_p"],
        bins=[0, 0.30, 0.40, 0.50, 0.55, 0.60, 0.70, 1.0],
        labels=["<0.30", "0.30-0.40", "0.40-0.50", "0.50-0.55",
                "0.55-0.60", "0.60-0.70", ">=0.70"])
    df["edge_d2_bucket"] = pd.cut(df["edge_d2"],
        bins=[-1, -0.10, -0.05, -0.02, 0.02, 0.05, 0.10, 1.0],
        labels=["edge<-0.10", "-0.10..-0.05", "-0.05..-0.02",
                "-0.02..+0.02", "+0.02..+0.05",
                "+0.05..+0.10", ">+0.10"])
    df["rest_bucket"] = pd.cut(df["rest_days"],
        bins=[-1, 0, 1, 2, 3, 100],
        labels=["b2b/0d", "1d", "2d", "3d", "4d+"])
    df["park_bucket"] = pd.cut(df["park_factor_runs_3y"],
        bins=[0, 0.95, 1.02, 1.10, 2.0],
        labels=["pitcher_park <0.95", "neutral 0.95-1.02",
                "hitter_park 1.02-1.10", "extreme >1.10"])

    print(f"\nbuilt df: n={len(df)}, columns={len(df.columns)}",
          file=sys.stderr)
    print(f"home_win rate = {df['y'].mean():.3f}", file=sys.stderr)
    print(f"D2 PnL/$ at thr=0.02: {_pnl_at(0.02, (0.06, 0.08), df['p_d2_blend'].values, df['pm_p'].values, df['y'].values)[1]:+.3f}",
          file=sys.stderr)
    print(f"ENS PnL/$ at thr=0.02: {_pnl_at(0.02, (0.06, 0.08), df['p_ens_blend'].values, df['pm_p'].values, df['y'].values)[1]:+.3f}",
          file=sys.stderr)

    out_summary = {}

    # ---- 1. Calibration ----
    print(f"\n=== 1. CALIBRATION (predicted vs actual win rate, 10 buckets) ===",
          file=sys.stderr)
    df["pred_decile"] = pd.qcut(df["p_d2_blend"], q=10,
                                      labels=False, duplicates="drop")
    print(f"  {'bucket':<10s}  {'n':>5s}  {'p_d2_mean':>10s}  "
          f"{'actual_rate':>11s}  {'diff':>8s}", file=sys.stderr)
    calibration = []
    for b, sub in df.groupby("pred_decile"):
        pred_mean = sub["p_d2_blend"].mean()
        actual = sub["y"].mean()
        calibration.append({
            "bucket": int(b), "n": len(sub),
            "p_d2_mean": float(pred_mean),
            "actual_rate": float(actual),
            "diff": float(actual - pred_mean),
        })
        print(f"  d{int(b):>2d}        {len(sub):>5d}  "
              f"{pred_mean:>10.3f}  {actual:>11.3f}  "
              f"{actual - pred_mean:>+8.3f}", file=sys.stderr)
    out_summary["calibration_d2"] = calibration

    # ---- 2. PM price bucket ----
    print(f"\n=== 2. BY MARKET-PRICE BUCKET (residual_p_blend D2) ===",
          file=sys.stderr)
    bk = _bucket_table(df.rename(columns={"p_d2_blend": "p_blend"}),
                            "pm_p_bucket", n_min=30)
    print(bk.to_string(index=False), file=sys.stderr)
    out_summary["pm_price_buckets"] = bk.to_dict(orient="records")

    # ---- 3. Per-month ----
    print(f"\n=== 3. PER MONTH (D2 vs ENS) ===", file=sys.stderr)
    print(f"  {'month':<10s}  {'n':>4s}  {'D2 PnL/$':>9s}  "
          f"{'ENS PnL/$':>10s}  {'Δ':>7s}", file=sys.stderr)
    per_month = []
    for month, sub in df.groupby("month"):
        n_d2, pnl_d2 = _pnl_at(0.02, (0.06, 0.08),
                                    sub["p_d2_blend"].values,
                                    sub["pm_p"].values, sub["y"].values)
        n_ens, pnl_ens = _pnl_at(0.02, (0.06, 0.08),
                                       sub["p_ens_blend"].values,
                                       sub["pm_p"].values, sub["y"].values)
        delta = (pnl_ens - pnl_d2 if not (np.isnan(pnl_d2)
                                                or np.isnan(pnl_ens)) else 0)
        per_month.append({"month": month, "n": len(sub),
                              "d2_pnl": pnl_d2, "ens_pnl": pnl_ens,
                              "delta": delta})
        print(f"  {month:<10s}  {len(sub):>4d}  {pnl_d2:>+9.3f}  "
              f"{pnl_ens:>+10.3f}  {delta:>+7.3f}", file=sys.stderr)
    out_summary["per_month"] = per_month

    # ---- 4. Per park (top 6 deviation parks) ----
    print(f"\n=== 4. PER TEAM_ABBR (the home team's park) — top 8 by |residual| ===",
          file=sys.stderr)
    park_tab = _bucket_table(df.rename(columns={"p_d2_blend": "p_blend"}),
                                  "team_abbr", n_min=50)
    park_tab["abs_resid"] = park_tab["residual_p_blend"].abs()
    park_tab_sorted = park_tab.sort_values("abs_resid", ascending=False).head(8)
    print(park_tab_sorted[["bucket", "n", "win_rate_actual",
                                "p_blend_mean", "pm_p_mean",
                                "residual_p_blend", "residual_market",
                                "n_bets", "pnl_per_dollar"]].to_string(index=False),
          file=sys.stderr)
    out_summary["top_park_residuals"] = park_tab_sorted.to_dict(orient="records")

    # ---- 5. Per-pitcher-quality bucket (sp_prev_year_xera tertiles) ----
    print(f"\n=== 5. PER SP-QUALITY (sp_prev_year_xera tertiles, OWN SP) ===",
          file=sys.stderr)
    df["sp_xera_bucket"] = pd.qcut(df["sp_prev_year_xera"].dropna(),
                                          q=3, labels=["L (ace)", "M",
                                                          "H (bad)"],
                                          duplicates="drop")
    print(_bucket_table(df.rename(columns={"p_d2_blend": "p_blend"}),
                              "sp_xera_bucket", n_min=30).to_string(index=False),
          file=sys.stderr)

    # ---- 6. Rest situation ----
    print(f"\n=== 6. PER REST BUCKET ===", file=sys.stderr)
    print(_bucket_table(df.rename(columns={"p_d2_blend": "p_blend"}),
                              "rest_bucket", n_min=30).to_string(index=False),
          file=sys.stderr)

    # ---- 7. Edge bucket × win rate (where do BETS lose) ----
    print(f"\n=== 7. EDGE BUCKET × BET HIT RATE (D2 bets at thr=0.02) ===",
          file=sys.stderr)
    bet = (df["edge_d2"].abs() >= 0.02) & ~((df["edge_d2"].abs() >= 0.06)
                                                  & (df["edge_d2"].abs() < 0.08))
    df_bets = df[bet].copy()
    df_bets["side_home"] = df_bets["edge_d2"] > 0
    df_bets["bet_won"] = np.where(df_bets["side_home"],
                                          df_bets["y"] == 1,
                                          df_bets["y"] == 0)
    df_bets["fill"] = np.where(df_bets["side_home"], df_bets["pm_p"],
                                       1 - df_bets["pm_p"])
    df_bets["pnl"] = np.where(df_bets["bet_won"],
                                       1.0 / df_bets["fill"] - 1, -1)
    print(f"  {'edge bucket':<14s}  {'n':>4s}  {'won':>4s}  {'hit%':>5s}  "
          f"{'mean PnL/$':>10s}  {'side mix (H/A)':>14s}", file=sys.stderr)
    for bucket, sub in df_bets.groupby("edge_d2_bucket", observed=True):
        if len(sub) < 10: continue
        h = (sub["side_home"]).sum()
        a = len(sub) - h
        print(f"  {str(bucket):<14s}  {len(sub):>4d}  "
              f"{int(sub['bet_won'].sum()):>4d}  "
              f"{sub['bet_won'].mean()*100:>4.0f}%  "
              f"{sub['pnl'].mean():>+10.3f}  "
              f"{h:>4d}/{a:<4d}", file=sys.stderr)

    # ---- 8. Worst individual losses (top 20) ----
    print(f"\n=== 8. WORST INDIVIDUAL D2 BETS (top 15 absolute losses) ===",
          file=sys.stderr)
    df_bets_sorted = df_bets.sort_values("pnl").head(15)
    print(f"  {'date':<11s}  {'team':>4s}  {'opp':>4s}  "
          f"{'p_d2':>5s}  {'pm':>5s}  {'edge':>6s}  "
          f"{'side':<5s}  {'won':>3s}  {'PnL':>6s}", file=sys.stderr)
    for _, r in df_bets_sorted.iterrows():
        side = "HOME" if r["side_home"] else "AWAY"
        print(f"  {str(r['game_date'])[:10]}  {r['team_abbr']:>4s}  "
              f"{r['opp_abbr']:>4s}  {r['p_d2_blend']:>.3f}  "
              f"{r['pm_p']:>.3f}  {r['edge_d2']:>+.3f}  "
              f"{side:<5s}  {'W' if r['bet_won'] else 'L':>3s}  "
              f"{r['pnl']:>+6.2f}", file=sys.stderr)

    # ---- 9. ENS vs D2: where does ensemble HELP most ----
    print(f"\n=== 9. WHERE DOES ET+CB8 DIFFER FROM D2? (top 10 by |Δ blend|) ===",
          file=sys.stderr)
    df["d_blend"] = df["p_ens_blend"] - df["p_d2_blend"]
    df["d_abs"] = df["d_blend"].abs()
    diff_top = df.sort_values("d_abs", ascending=False).head(10)
    print(f"  {'date':<11s}  {'team':>4s}@{'opp':<4s}  "
          f"{'D2':>5s}  {'ENS':>5s}  {'Δ':>6s}  "
          f"{'pm':>5s}  {'y':>2s}", file=sys.stderr)
    for _, r in diff_top.iterrows():
        print(f"  {str(r['game_date'])[:10]}  {r['team_abbr']:>4s}@{r['opp_abbr']:<4s}  "
              f"{r['p_d2_blend']:>.3f}  {r['p_ens_blend']:>.3f}  "
              f"{r['d_blend']:>+6.3f}  {r['pm_p']:>.3f}  "
              f"{int(r['y'])}", file=sys.stderr)

    # ---- 10. ENS vs D2: per-edge-bucket PnL/$ ----
    print(f"\n=== 10. ENS vs D2: per-month bet count + PnL — final view ===",
          file=sys.stderr)
    print(f"  WIN-vs-D2 by month: ", end="", file=sys.stderr)
    wins = sum(1 for r in per_month if r["delta"] > 0.01)
    losses = sum(1 for r in per_month if r["delta"] < -0.01)
    print(f"ENS wins {wins}, D2 wins {losses}, tied {len(per_month)-wins-losses}",
          file=sys.stderr)

    OUT = DATA / "residual_analysis.json"
    OUT.write_text(json.dumps(out_summary, indent=2, default=str))
    print(f"\nwrote {OUT}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
