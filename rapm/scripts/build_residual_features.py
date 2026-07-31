#!/usr/bin/env python3
"""Benter DPGA-style residual-preference features for NBA.

Pattern (paper p. 186):
    1. Train a baseline regression for game outcome with the dimension D's
       features removed.
    2. For each (team, game) compute residual = actual − baseline_predicted.
    3. For each row R = (team T, date D_today, today_D_value):
         - look up team T's prior N games (strictly before D_today)
         - regress residual_at_past_g  ~  similarity(past_D, today_D)
         - feature = slope / SE(slope)  (Benter's t-stat standardization
           shrinks low-evidence teams toward zero).

Leak prevention:
    - Sample 1 baseline: temporal k-fold by SEASON (one fold per season),
      so a row's baseline prediction is from a model that never saw that
      row's season. No within-fold leak.
    - Sample 2 + 3 baseline: train on full Sample 1, predict OOS.
    - Per-team OLS uses games strictly BEFORE the row's date — no <=, no
      same-game inclusion.
    - today_D_value is a pre-game feature (rest_diff is a schedule field
      known before tip).

First dimension implemented: REST preference.
    D = rest_diff (team rest_days − opp rest_days at that game)
    Features dropped from baseline: rest_days, opp_rest_days, is_b2b,
                                    rest_diff, home_team_b2b
"""

from __future__ import annotations

import json
import sys
import warnings
from datetime import datetime
from pathlib import Path

import catboost as cb
import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data" / "historical"
OUT = DATA / "residual_features.parquet"


# Columns dropped from baseline model when computing rest-preference residuals.
REST_COLS = ["rest_days", "opp_rest_days", "is_b2b", "rest_diff",
             "home_team_b2b"]

# Feature columns kept in baseline. Excludes ID / outcome / DK fields.
BASELINE_DROP = REST_COLS + [
    "game_id", "game_date", "side", "team_abbr", "opp_abbr", "won",
    "vegas_p", "vegas_p_raw", "spread_dk", "total_dk", "margin",
    "season", "date_dt", "_row_season", "_prev_season",
]


def _season_year(d) -> int:
    return d.year if d.month >= 10 else d.year - 1


def load_margins() -> dict[tuple[str, str], int]:
    """(game_id, team_abbr) → margin (team_pts − opp_pts) for FINAL games."""
    sb = json.loads((DATA / "scoreboards.json").read_text())
    out: dict[tuple[str, str], int] = {}
    for _date_str, events in sb.items():
        for ev in events or []:
            comp = (ev.get("competitions") or [{}])[0]
            status = ((comp.get("status") or {}).get("type") or {}).get("name")
            if status != "STATUS_FINAL":
                continue
            home = next((c for c in comp.get("competitors", [])
                         if c.get("homeAway") == "home"), None)
            away = next((c for c in comp.get("competitors", [])
                         if c.get("homeAway") == "away"), None)
            if not (home and away):
                continue
            try:
                hs = int(home.get("score") or 0)
                as_ = int(away.get("score") or 0)
            except (TypeError, ValueError):
                continue
            ha = (home.get("team") or {}).get("abbreviation")
            aa = (away.get("team") or {}).get("abbreviation")
            gid = str(ev.get("id"))
            if ha:
                out[(gid, ha)] = hs - as_
            if aa:
                out[(gid, aa)] = as_ - hs
    return out


def build_baseline_residuals(df: pd.DataFrame, baseline_features: list[str],
                             train_seasons: list[int]) -> pd.DataFrame:
    """Returns df with `baseline_pred` and `residual` columns, leak-free.

    - Rows in train_seasons get OOF predictions via leave-one-season-out CV.
    - Rows outside train_seasons get OOS predictions from a model trained on
      ALL train_seasons rows.
    """
    df = df.copy()
    df["baseline_pred"] = np.nan

    print(f"  baseline features: {len(baseline_features)}", file=sys.stderr)

    # Sample 1: leave-one-season-out OOF
    for held in train_seasons:
        train_mask = (df["season"].isin(train_seasons)
                      & (df["season"] != held))
        held_mask = (df["season"] == held)
        if not held_mask.any() or not train_mask.any():
            continue
        Xt = df.loc[train_mask, baseline_features].fillna(0).values
        yt = df.loc[train_mask, "margin"].values
        model = cb.CatBoostRegressor(
            iterations=400, learning_rate=0.05, depth=5,
            l2_leaf_reg=5, verbose=False,
        ).fit(Xt, yt)
        Xh = df.loc[held_mask, baseline_features].fillna(0).values
        df.loc[held_mask, "baseline_pred"] = model.predict(Xh)
        print(f"    OOF fold (held={held}): n_train={train_mask.sum()} "
              f"→ n_held={held_mask.sum()}  pred", file=sys.stderr)

    # Sample 2 + 3: predict from model trained on full Sample 1
    sample1_mask = df["season"].isin(train_seasons)
    out_mask = ~sample1_mask
    if out_mask.any():
        Xt = df.loc[sample1_mask, baseline_features].fillna(0).values
        yt = df.loc[sample1_mask, "margin"].values
        model_full = cb.CatBoostRegressor(
            iterations=400, learning_rate=0.05, depth=5,
            l2_leaf_reg=5, verbose=False,
        ).fit(Xt, yt)
        Xo = df.loc[out_mask, baseline_features].fillna(0).values
        df.loc[out_mask, "baseline_pred"] = model_full.predict(Xo)
        print(f"    full-Sample-1 → OOS predict: n_train={sample1_mask.sum()} "
              f"→ n_oos={out_mask.sum()}", file=sys.stderr)

    df["residual"] = df["margin"] - df["baseline_pred"]
    return df


def _ols_t_stat(xs: np.ndarray, ys: np.ndarray) -> float:
    """slope / SE(slope) for simple linear regression. Returns 0 if degenerate."""
    n = len(xs)
    if n < 8:
        return 0.0
    x_mean = xs.mean()
    y_mean = ys.mean()
    sxx = float(np.sum((xs - x_mean) ** 2))
    if sxx <= 0:
        return 0.0
    slope = float(np.sum((xs - x_mean) * (ys - y_mean)) / sxx)
    y_pred = slope * (xs - x_mean) + y_mean
    rss = float(np.sum((ys - y_pred) ** 2))
    if n <= 2 or rss <= 0:
        return 0.0
    var_slope = (rss / (n - 2)) / sxx
    se = float(np.sqrt(var_slope))
    return 0.0 if se == 0 else slope / se


def compute_team_rest_pref(df: pd.DataFrame, n_lookback: int = 30,
                           min_games: int = 8) -> pd.Series:
    """For each row, compute slope/SE of (similarity-to-today's-rest_diff,
    residual) over team's last n_lookback games strictly before this date.

    Returned series shares df's index (so callers can assign directly).
    """
    out = pd.Series(0.0, index=df.index, dtype=np.float64)
    sorted_df = df.sort_values(["team_abbr", "date_dt"])
    for team, grp in sorted_df.groupby("team_abbr", sort=False):
        rest_diff_arr = grp["rest_diff"].values
        residual_arr = grp["residual"].values
        orig_idxs = grp.index.values  # original df indices
        for i in range(len(grp)):
            if i < min_games:
                continue
            past_lo = max(0, i - n_lookback)
            xs_raw = rest_diff_arr[past_lo:i]
            ys = residual_arr[past_lo:i]
            mask = ~(np.isnan(xs_raw) | np.isnan(ys))
            if mask.sum() < min_games:
                continue
            today_D = rest_diff_arr[i]
            if np.isnan(today_D):
                continue
            xs = -np.abs(xs_raw[mask] - today_D)
            ys_v = ys[mask]
            t = _ols_t_stat(xs, ys_v)
            out.loc[orig_idxs[i]] = t
    return out


def add_residual_features(df: pd.DataFrame) -> pd.DataFrame:
    """Merge residual_features.parquet into df by (game_id, side).

    Adds columns:
      - rest_pref_team   : t-stat of team's last-30-game OLS on rest similarity
      - rest_pref_opp    : same but for opponent (lookup by opp_abbr)

    Both default to 0 when the sidecar lookup misses.
    """
    sc_path = DATA / "residual_features.parquet"
    if not sc_path.exists():
        # Feature is optional — caller decides whether to abort
        df = df.copy()
        df["rest_pref_team"] = 0.0
        df["rest_pref_opp"] = 0.0
        return df
    sc = pd.read_parquet(sc_path)
    sc["game_id"] = sc["game_id"].astype(str)

    df = df.copy()
    df["game_id"] = df["game_id"].astype(str)

    # Map (gid, team) → rest_pref_team
    pref_lookup = dict(zip(zip(sc["game_id"], sc["team_abbr"]),
                           sc["rest_pref_team"]))
    df["rest_pref_team"] = df.apply(
        lambda r: pref_lookup.get((r["game_id"], r["team_abbr"]), 0.0), axis=1)
    df["rest_pref_opp"] = df.apply(
        lambda r: pref_lookup.get((r["game_id"], r["opp_abbr"]), 0.0), axis=1)
    return df


def main() -> int:
    print("loading features_dk + scoreboards (margin lookup) ...", file=sys.stderr)
    fdk_path = DATA / "features_dk.parquet"
    df = pd.read_parquet(fdk_path)
    margins = load_margins()
    df["margin"] = df.apply(
        lambda r: margins.get((str(r["game_id"]), r["team_abbr"])), axis=1)
    df = df.dropna(subset=["margin"]).copy()
    df["margin"] = df["margin"].astype(float)
    df["date_dt"] = pd.to_datetime(df["game_date"])
    df["season"] = df["date_dt"].apply(_season_year)
    # rest_diff is the dimension D for this feature; build it if not present
    if "rest_diff" not in df.columns:
        df["rest_diff"] = df["rest_days"] - df["opp_rest_days"]
    print(f"  {len(df)} rows  (seasons {sorted(df['season'].unique())})",
          file=sys.stderr)

    baseline_features = [c for c in df.columns
                         if c not in BASELINE_DROP and df[c].dtype != "object"]
    train_seasons = [2019, 2020, 2021, 2022, 2023]

    print("\nbuilding leak-free baseline residuals ...", file=sys.stderr)
    df = build_baseline_residuals(df, baseline_features, train_seasons)

    print("\ncomputing per-row rest-preference t-stat ...", file=sys.stderr)
    df["rest_pref_team"] = compute_team_rest_pref(df)
    print(f"  rest_pref_team:  mean={df['rest_pref_team'].mean():+.3f}  "
          f"std={df['rest_pref_team'].std():.3f}  "
          f"|max|={df['rest_pref_team'].abs().max():.3f}",
          file=sys.stderr)

    # Sanity check: does OOF (Sample 1) residual std match OOS (Sample 2)?
    s1 = df[df["season"].isin(train_seasons)]
    s2 = df[df["season"] == 2024]
    if len(s1) and len(s2):
        print(f"\nleak sanity check (residual stats):", file=sys.stderr)
        print(f"  Sample 1 (OOF):  mean={s1['residual'].mean():+.2f}  "
              f"std={s1['residual'].std():.2f}", file=sys.stderr)
        print(f"  Sample 2 (OOS):  mean={s2['residual'].mean():+.2f}  "
              f"std={s2['residual'].std():.2f}", file=sys.stderr)
        if abs(s1["residual"].std() - s2["residual"].std()) > 5:
            print("  ⚠ residual std diverges materially — possible leak",
                  file=sys.stderr)

    # Output sidecar parquet — keyed by (game_id, side)
    sidecar = df[["game_id", "side", "team_abbr",
                  "residual", "rest_pref_team"]].copy()
    sidecar["game_id"] = sidecar["game_id"].astype(str)
    sidecar.to_parquet(OUT, index=False)
    print(f"\nwrote {OUT}: {OUT.stat().st_size/1024:.1f} KB  "
          f"({len(sidecar)} rows)", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
