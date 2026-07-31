#!/usr/bin/env python3
"""Benter-DP6A-style "surface preference t-stat" for tennis.

For each (player, match) row we want a SINGLE scalar that says:
"How much does this player over-/under-perform on surfaces SIMILAR to
today's surface, controlling for everything else, standardized by the
strength of evidence?"

Construction (per Benter 1994 DP6A):
  1. Fit a NO-SURFACE outcome model on a pre-PM training pool. Features
     include Elo-overall, rolling form (overall, not surface-specific),
     fatigue, H2H, serve composites — but explicitly EXCLUDE everything
     surface-related (surface flags, elo_surf, serve_*_surf, etc.).
  2. For every match in that pool, compute residual = won_by_p1 − p_pred.
  3. Per player, regress residual ~ surface_similarity_to_today over
     their PRIOR matches only (leak-free per-row).
  4. DP6A = slope / SE(slope) → t-statistic.

Outputs:
  data/historical/surface_pref_tstat.parquet
  columns: match_id, p1_id, p2_id, surf_pref_t_p1, surf_pref_t_p2,
           surf_pref_t_diff, n_p1_history, n_p2_history

Notes:
  - Surface similarity kernel: same surface = 1.0; cross-surface uses
    court-speed proximity (hard↔grass = 0.3, hard↔clay = 0.0, clay↔grass
    = 0.0). v0 simple — can swap for ITF speed-index later.
  - Per-player regression needs ≥4 prior matches with at least 2 surfaces
    represented. If thinner, returns NaN (model imputes downstream).
  - Standard error uses the classic OLS form sqrt(σ²·(X'X)⁻¹) so a player
    with 100 matches at 1 surface gets a meaningful (large) SE.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data" / "historical"
OUT = DATA / "surface_pref_tstat.parquet"

# Surface similarity kernel. Symmetric. Diagonal = 1.
SURFACE_SIMILARITY = {
    ("Hard", "Hard"): 1.0, ("Clay", "Clay"): 1.0, ("Grass", "Grass"): 1.0,
    ("Hard", "Grass"): 0.3, ("Grass", "Hard"): 0.3,
    ("Hard", "Clay"):  0.0, ("Clay", "Hard"):  0.0,
    ("Clay", "Grass"): 0.0, ("Grass", "Clay"): 0.0,
}

# Pre-PM training window for the no-surface model. PM era starts ~mid-2024
# (depending on tour); using pre-2024 is leak-free and gives a stable model.
NOSURF_TRAIN_END = pd.Timestamp("2024-01-01")

MIN_HISTORY = 4         # need ≥4 prior matches per player to fit
MIN_DISTINCT_SURF = 2   # and ≥2 distinct surfaces (otherwise X has no variance)


def _build_nosurface_features(matches: pd.DataFrame) -> pd.DataFrame:
    """Return per-match features that the no-surface model uses to predict
    P(p1 wins). Deliberately omits surface flags, elo_surf, and any
    surf-specific rolling stats."""
    df = matches.copy()
    feats = pd.DataFrame({
        "elo_diff_overall": df.get("elo_overall_p1", 1500).fillna(1500) -
                                df.get("elo_overall_p2", 1500).fillna(1500),
        "rank_log_diff": np.log1p(df.get("p1_rank", 100).fillna(100)) -
                              np.log1p(df.get("p2_rank", 100).fillna(100)),
        "age_diff": df.get("p1_age", 25) - df.get("p2_age", 25),
        "height_diff": df.get("p1_ht", 180).fillna(180) -
                            df.get("p2_ht", 180).fillna(180),
        "bestof_5": (df.get("best_of", 3) == 5).astype(int),
    })
    return feats


def _load_overall_elo() -> pd.DataFrame:
    """Read elo.parquet and surface only the OVERALL ratings."""
    elo = pd.read_parquet(DATA / "elo.parquet")
    keep = ["match_id"]
    for c in ("elo_overall_p1", "elo_overall_p2",
                  "elo_p1_overall", "elo_p2_overall"):
        if c in elo.columns:
            keep.append(c)
    return elo[keep].copy()


def fit_nosurface_model(matches: pd.DataFrame) -> tuple[
        LogisticRegression, list[str]]:
    """Fit a logistic regression P(p1 wins) on the no-surface features.
    Trained on pre-NOSURF_TRAIN_END matches with known outcomes."""
    train = matches[
        (matches["match_date"] < NOSURF_TRAIN_END)
        & matches["won_by_p1"].notna()
    ].copy()
    print(f"  no-surface train rows: {len(train)}", file=sys.stderr)
    X = _build_nosurface_features(train).fillna(0.0)
    y = train["won_by_p1"].astype(int).values
    clf = LogisticRegression(max_iter=200, C=1.0).fit(X.values, y)
    return clf, list(X.columns)


def compute_residuals(matches: pd.DataFrame,
                            clf: LogisticRegression,
                            feat_cols: list[str]) -> pd.DataFrame:
    """For every match (any era), compute residual = won_by_p1 − p_pred."""
    X = _build_nosurface_features(matches)[feat_cols].fillna(0.0).values
    p_pred = clf.predict_proba(X)[:, 1]
    df = matches[["match_id", "match_date", "tour", "surface",
                       "p1_id", "p2_id", "won_by_p1"]].copy()
    df["p_pred_nosurf"] = p_pred
    df["resid_p1"] = df["won_by_p1"].astype(float) - p_pred
    return df


def _player_history(resid: pd.DataFrame, player_id: int,
                        as_of: pd.Timestamp) -> pd.DataFrame:
    """All matches a player participated in BEFORE `as_of`, with their
    individual residual (sign-flipped if they were p2)."""
    mask = ((resid["p1_id"] == player_id) | (resid["p2_id"] == player_id)) \
              & (resid["match_date"] < as_of) \
              & resid["won_by_p1"].notna()
    sub = resid[mask].copy()
    if not len(sub):
        return sub
    # Per-player residual: if player was p1, residual_p1; else flip sign
    is_p1 = sub["p1_id"] == player_id
    sub["resid"] = np.where(is_p1, sub["resid_p1"], -sub["resid_p1"])
    sub["played_surface"] = sub["surface"]
    return sub[["match_date", "played_surface", "resid"]].reset_index(drop=True)


def _surface_pref_tstat(history: pd.DataFrame, today_surface: str
                            ) -> tuple[float, int]:
    """Fit OLS residual ~ surface_similarity over a player's history.
    Returns (t-statistic, n_history). NaN if insufficient data."""
    n = len(history)
    if n < MIN_HISTORY:
        return float("nan"), n
    sims = history["played_surface"].map(
        lambda s: SURFACE_SIMILARITY.get((s, today_surface), 0.0)).values
    if len(set(sims)) < MIN_DISTINCT_SURF:
        return float("nan"), n
    resid = history["resid"].values
    # OLS: residual = α + β · sim. We want β / SE(β).
    X = np.column_stack([np.ones(n), sims])
    XtX_inv = np.linalg.pinv(X.T @ X)
    beta = XtX_inv @ X.T @ resid
    yhat = X @ beta
    rss = float(np.sum((resid - yhat) ** 2))
    if n <= 2:
        return float("nan"), n
    sigma2 = rss / (n - 2)
    se_beta = float(np.sqrt(sigma2 * XtX_inv[1, 1])) if XtX_inv[1, 1] > 0 \
                else float("inf")
    if se_beta <= 0:
        return float("nan"), n
    t_stat = float(beta[1] / se_beta)
    # Clip extreme values so a tiny-SE outlier doesn't explode features
    t_stat = float(np.clip(t_stat, -10.0, 10.0))
    return t_stat, n


def build(matches: pd.DataFrame) -> pd.DataFrame:
    print(f"  matches loaded: {len(matches)}", file=sys.stderr)
    clf, feat_cols = fit_nosurface_model(matches)
    print(f"  no-surface coefs: {dict(zip(feat_cols, clf.coef_[0].round(3)))}",
            file=sys.stderr)
    resid = compute_residuals(matches, clf, feat_cols)

    out_rows: list[dict] = []
    # Build a date-sorted view for fast per-player slicing
    resid_sorted = resid.sort_values("match_date").reset_index(drop=True)
    n_total = len(matches)
    for i, r in enumerate(matches.itertuples(index=False)):
        if i % 5000 == 0:
            print(f"  {i}/{n_total} ({i/n_total*100:.0f}%)", file=sys.stderr)
        as_of = r.match_date
        surf = r.surface
        hist_p1 = _player_history(resid_sorted, r.p1_id, as_of)
        hist_p2 = _player_history(resid_sorted, r.p2_id, as_of)
        t1, n1 = _surface_pref_tstat(hist_p1, surf)
        t2, n2 = _surface_pref_tstat(hist_p2, surf)
        out_rows.append({
            "match_id": r.match_id,
            "surf_pref_t_p1": t1,
            "surf_pref_t_p2": t2,
            "surf_pref_t_diff": (t1 - t2) if (np.isfinite(t1) and np.isfinite(t2))
                                       else float("nan"),
            "n_p1_history": n1,
            "n_p2_history": n2,
        })
    return pd.DataFrame(out_rows)


def main() -> int:
    print("loading matches.parquet ...", file=sys.stderr)
    matches = pd.read_parquet(DATA / "matches.parquet")
    elo = _load_overall_elo()
    matches = matches.merge(elo, on="match_id", how="left")

    out = build(matches)
    print(f"  computed: {len(out)} rows", file=sys.stderr)
    print(f"  surf_pref_t_p1 dist: "
            f"mean={out.surf_pref_t_p1.mean():+.3f}  "
            f"std={out.surf_pref_t_p1.std():.3f}  "
            f"non-null={out.surf_pref_t_p1.notna().sum()}/{len(out)}",
            file=sys.stderr)
    out.to_parquet(OUT, index=False)
    print(f"wrote {OUT}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
