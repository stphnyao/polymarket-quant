#!/usr/bin/env python3
"""RAPM-tennis Variant α — match-level ridge regression on serve/return skill.

Estimates per-player {serve_skill, return_skill} jointly per (tour, surface)
via walk-forward monthly ridge fits. Each match contributes TWO observations:

  row 1: y = logit(p1 serve-point-win rate)  = serve_skill[p1] − return_skill[p2]
  row 2: y = logit(p2 serve-point-win rate)  = serve_skill[p2] − return_skill[p1]

Ridge regression (L2 penalty) solves jointly across all players, surface
by surface, with leak-free walk-forward: for each month M, fit using only
matches with match_date < first-of-M, then assign features to all matches
in month M.

Output: data/historical/rapm_features.parquet
  match_id, tour, plus per-match features (NaN before enough history):
    ridge_serve_p1, ridge_serve_p2, ridge_serve_diff
    ridge_return_p1, ridge_return_p2, ridge_return_diff
    ridge_serve_adv_p1   (serve_skill[p1] − return_skill[p2])
    ridge_serve_adv_p2   (serve_skill[p2] − return_skill[p1])
    ridge_serve_adv_diff
"""
from __future__ import annotations
import sys
from collections import defaultdict
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.linear_model import Ridge

ROOT = Path("/opt/paper-tennis")
DATA = ROOT / "data" / "historical"
MATCHES_PATH = DATA / "matches.parquet"
OUT_PATH = DATA / "rapm_features.parquet"

EPS = 1e-9
RIDGE_ALPHA = 100.0  # L2 strength — higher = more shrinkage to 0 (default tuning)
MIN_SVPT = 30        # ignore match rows with too few serve points (noisy)
SURFACES = ("Hard", "Clay", "Grass")
START_MONTH = "2018-02"   # require 1 month of history before first fits


def _logit_clip(p):
    p = np.clip(p, 0.05, 0.95)
    return np.log(p / (1 - p))


def fit_ridge_one(matches_train: pd.DataFrame) -> tuple[dict, dict]:
    """Fit ridge on matches_train. Returns (serve_coef, return_coef) dicts
    keyed by player_id → float."""
    if len(matches_train) == 0:
        return {}, {}
    # Players seen in training
    players = sorted(set(matches_train["p1_id"]).union(
        set(matches_train["p2_id"])))
    pid_idx = {pid: i for i, pid in enumerate(players)}
    n_players = len(players)
    # Columns: 0..n_players-1 = serve_skill, n_players..2*n_players-1 = return_skill
    rows, cols, vals, ys = [], [], [], []
    row_i = 0
    for _, r in matches_train.iterrows():
        p1, p2 = int(r["p1_id"]), int(r["p2_id"])
        # Row 1: p1 serving
        svpt_1 = r.get("p1_svpt", 0)
        won_1 = (r.get("p1_1stWon", 0) or 0) + (r.get("p1_2ndWon", 0) or 0)
        if svpt_1 and svpt_1 >= MIN_SVPT and not pd.isna(svpt_1):
            ys.append(_logit_clip(float(won_1) / float(svpt_1)))
            rows.extend([row_i, row_i])
            cols.extend([pid_idx[p1], n_players + pid_idx[p2]])
            vals.extend([1.0, -1.0])
            row_i += 1
        # Row 2: p2 serving
        svpt_2 = r.get("p2_svpt", 0)
        won_2 = (r.get("p2_1stWon", 0) or 0) + (r.get("p2_2ndWon", 0) or 0)
        if svpt_2 and svpt_2 >= MIN_SVPT and not pd.isna(svpt_2):
            ys.append(_logit_clip(float(won_2) / float(svpt_2)))
            rows.extend([row_i, row_i])
            cols.extend([pid_idx[p2], n_players + pid_idx[p1]])
            vals.extend([1.0, -1.0])
            row_i += 1
    if row_i == 0:
        return {}, {}
    X = sparse.csr_matrix((vals, (rows, cols)),
                              shape=(row_i, 2 * n_players))
    y = np.array(ys, dtype=float)
    model = Ridge(alpha=RIDGE_ALPHA, fit_intercept=True, solver="auto")
    model.fit(X, y)
    coefs = model.coef_
    serve_coef = {pid: float(coefs[pid_idx[pid]]) for pid in players}
    return_coef = {pid: float(coefs[n_players + pid_idx[pid]]) for pid in players}
    return serve_coef, return_coef


def main() -> int:
    df = pd.read_parquet(MATCHES_PATH)
    df["match_month"] = df["match_date"].dt.strftime("%Y-%m")
    df = df.sort_values(["match_date", "tourney_id", "match_num"]).reset_index(
        drop=True)
    print(f"loaded {len(df):,} matches", file=sys.stderr)

    # Enumerate (tour, surface, month) buckets that need a fit
    out_rows = []
    months = sorted(df["match_month"].unique())
    months = [m for m in months if m >= START_MONTH]
    for tour in ("atp", "wta"):
        df_tour = df[df["tour"] == tour].copy()
        for surface in SURFACES:
            df_ts = df_tour[df_tour["surface"] == surface].copy()
            # Cache last fit reuse: refit only when month changes
            print(f"\n  fitting ridge for {tour}/{surface} "
                    f"({len(df_ts):,} matches) walk-forward by month ...",
                    file=sys.stderr)
            for m in months:
                train = df_ts[df_ts["match_month"] < m]
                pred = df_ts[df_ts["match_month"] == m]
                if len(pred) == 0:
                    continue
                if len(train) < 100:
                    # not enough data → emit NaN features
                    for _, r in pred.iterrows():
                        out_rows.append({
                            "match_id": r["match_id"], "tour": tour,
                            **{f"ridge_{k}": np.nan for k in
                                  ("serve_p1", "serve_p2", "serve_diff",
                                   "return_p1", "return_p2", "return_diff",
                                   "serve_adv_p1", "serve_adv_p2", "serve_adv_diff")},
                        })
                    continue
                serve_coef, return_coef = fit_ridge_one(train)
                for _, r in pred.iterrows():
                    p1, p2 = int(r["p1_id"]), int(r["p2_id"])
                    s1 = serve_coef.get(p1, 0.0)
                    s2 = serve_coef.get(p2, 0.0)
                    rt1 = return_coef.get(p1, 0.0)
                    rt2 = return_coef.get(p2, 0.0)
                    adv1 = s1 - rt2
                    adv2 = s2 - rt1
                    out_rows.append({
                        "match_id": r["match_id"], "tour": tour,
                        "ridge_serve_p1": s1, "ridge_serve_p2": s2,
                        "ridge_serve_diff": s1 - s2,
                        "ridge_return_p1": rt1, "ridge_return_p2": rt2,
                        "ridge_return_diff": rt1 - rt2,
                        "ridge_serve_adv_p1": adv1,
                        "ridge_serve_adv_p2": adv2,
                        "ridge_serve_adv_diff": adv1 - adv2,
                    })
            print(f"  done {tour}/{surface}", file=sys.stderr)

    out = pd.DataFrame(out_rows)
    out.to_parquet(OUT_PATH, index=False)
    print(f"\nwrote {OUT_PATH}: {OUT_PATH.stat().st_size / 1024:.1f} KB  "
            f"({len(out):,} match-rows)", file=sys.stderr)

    print("\nfeature summary (per-tour):", file=sys.stderr)
    for tour in ("atp", "wta"):
        sub = out[out["tour"] == tour]
        print(f"\n  --- {tour.upper()} (n={len(sub):,}) ---", file=sys.stderr)
        for c in ["ridge_serve_diff", "ridge_return_diff",
                    "ridge_serve_adv_diff"]:
            s = pd.to_numeric(sub[c], errors="coerce")
            nn = s.notna().sum()
            print(f"    {c:24}  n={nn:>6}  mean={s.mean():+.4f}  "
                    f"std={s.std():.4f}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
