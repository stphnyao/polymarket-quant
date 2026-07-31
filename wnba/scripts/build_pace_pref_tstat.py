#!/usr/bin/env python3
"""DP6A-style pace-preference t-stat for WNBA.

For each team, the t-statistic of "team's residual home-win performance
as a function of opponent's pace" — controlling for everything except
pace features.

Construction:
  1. Train a NO-PACE LightGBM/whatever WNBA uses, on pre-PM rows. Features
     = standard 68-feature set MINUS rolling_pace_ewma, opp_rolling_pace_ewma.
  2. Residual = y − p_no_pace per row.
  3. Per team, regress residual ~ opp_pace over their PRIOR rows.
  4. Standardize → t-stat.

Outputs:
  data/historical/pace_pref_tstat.parquet
  columns: gamePk, pace_pref_t_home, pace_pref_t_opp, pace_pref_t_diff,
           n_home_history, n_opp_history
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data" / "historical"
OUT = DATA / "pace_pref_tstat.parquet"

sys.path.insert(0, str(ROOT / "scripts"))
import benter_seasonal_eval as ev  # noqa: E402

# WNBA model class (mirrors train_artifact.py). Use the same CatBoost HPs.
MIN_HISTORY = 20  # WNBA samples are smaller; lower threshold than MLB


def fit_nopace_model(g: pd.DataFrame):
    """Train CatBoost predicting y on the standard feature set MINUS
    pace-related features."""
    import catboost as cb
    feats_all = ev.get_features()
    pace_drop = {"rolling_pace_ewma", "opp_rolling_pace_ewma"}
    feats_nopace = [f for f in feats_all if f not in pace_drop]
    # WNBA train pool: 2018-2024 (matches train_artifact.py variant A)
    train = g[(g.season < 2025) & g.won.notna()].copy()
    print(f"  no-pace train rows: {len(train)}  feats: {len(feats_nopace)}",
            file=sys.stderr)
    clf = cb.CatBoostClassifier(iterations=50, depth=3, learning_rate=0.05,
                                  loss_function="Logloss", verbose=0,
                                  random_seed=42)
    clf.fit(train[feats_nopace].fillna(0).values, train["won"].astype(int).values)
    return clf, feats_nopace


def _team_history(resid_df: pd.DataFrame, team_id: int,
                       as_of: pd.Timestamp) -> pd.DataFrame:
    mask = (resid_df["team_id"] == team_id) \
              & (resid_df["game_date"] < as_of)
    return resid_df.loc[mask, ["opp_pace", "resid"]].copy()


def _pref_tstat(hist: pd.DataFrame) -> tuple[float, int]:
    n = len(hist)
    if n < MIN_HISTORY: return float("nan"), n
    pace = hist.opp_pace.fillna(hist.opp_pace.mean()).values
    if np.std(pace) < 1e-6: return float("nan"), n
    resid = hist.resid.values
    X = np.column_stack([np.ones(n), pace - pace.mean()])
    XtX_inv = np.linalg.pinv(X.T @ X)
    beta = XtX_inv @ X.T @ resid
    yhat = X @ beta
    rss = float(np.sum((resid - yhat) ** 2))
    if n <= 2: return float("nan"), n
    sigma2 = rss / (n - 2)
    se_beta = float(np.sqrt(sigma2 * XtX_inv[1, 1])) if XtX_inv[1, 1] > 0 \
                else float("inf")
    if se_beta <= 0: return float("nan"), n
    t = float(beta[1] / se_beta)
    return float(np.clip(t, -10.0, 10.0)), n


def main() -> int:
    print("loading prepped dataframe ...", file=sys.stderr)
    g = ev._prep_dataframe()
    print(f"  rows: {len(g)}  with y: {g.won.notna().sum()}", file=sys.stderr)

    model, feats_nopace = fit_nopace_model(g)
    X = g[feats_nopace].fillna(0).values
    p_pred = model.predict_proba(X)[:, 1]
    resid_df = g[["gamePk", "game_date", "team_id", "opp_id",
                       "rolling_pace_ewma", "opp_rolling_pace_ewma", "won"]].copy()
    resid_df["game_date"] = pd.to_datetime(resid_df["game_date"])
    resid_df["resid"] = resid_df.won.astype(float) - p_pred
    # opp_pace = pace tempo of opponent in today's row
    resid_df["opp_pace"] = resid_df["opp_rolling_pace_ewma"]

    rows = []
    g = g.sort_values(["game_date", "gamePk"]).reset_index(drop=True)
    n = len(g)
    for i, r in enumerate(g.itertuples(index=False)):
        if i % 1000 == 0:
            print(f"  {i}/{n}", file=sys.stderr)
        as_of = pd.Timestamp(r.game_date)
        hist_team = _team_history(resid_df, r.team_id, as_of)
        hist_opp = _team_history(resid_df, r.opp_id, as_of)
        # opp's residual seen from the away side: negate
        if len(hist_opp):
            hist_opp = hist_opp.copy()
            hist_opp["resid"] = -hist_opp["resid"]
        t_home, n_home = _pref_tstat(hist_team)
        t_opp, n_opp = _pref_tstat(hist_opp)
        diff = (t_home - t_opp) if (np.isfinite(t_home) and np.isfinite(t_opp)) \
                  else float("nan")
        rows.append({
            "gamePk": r.gamePk,
            "pace_pref_t_home": t_home,
            "pace_pref_t_opp": t_opp,
            "pace_pref_t_diff": diff,
            "n_home_history": n_home,
            "n_opp_history": n_opp,
        })
    out = pd.DataFrame(rows)
    print(f"  computed: {len(out)} rows", file=sys.stderr)
    print(f"  pace_pref_t_diff non-null: "
            f"{out.pace_pref_t_diff.notna().sum()}/{len(out)}",
            file=sys.stderr)
    out.to_parquet(OUT, index=False)
    print(f"wrote {OUT}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
