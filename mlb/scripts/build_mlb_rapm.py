#!/usr/bin/env python3
"""Build per-(player, season) RAPM-style ratings via per-PA ridge regression.

Analog of NBA RAPM, adapted to baseball:

  Each PA gives one observation:  wOBA_value = β_batter + β_pitcher
                                                + β_park + intercept + ε
  Ridge regression (L2 on player effects) isolates each player's
  intrinsic contribution while controlling for opponent + park.

  - β_batter = batting_rapm  (positive = adds wOBA per PA)
  - β_pitcher = pitching_rapm in "wOBA allowed" frame
    (negative β_pitcher = good pitcher; we NEGATE so positive = good
    for both metrics, like FanGraphs WAR.)

We fit one Ridge per season — this avoids forcing a player's career
to share a coefficient and matches how NBA RAPM is computed annually.

Output:
    data/historical/mlb_rapm.parquet
    columns: player_id, season, role  ['batting' | 'pitching']
             rapm  (per-PA wOBA contribution)
             n_pa  (sample size — downstream can shrink by this)

Game-level integration:
  lineup_mean_batting_rapm (mean across starting 9, prev season)
  sp_pitching_rapm (opp SP's prev season)
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix, hstack
from sklearn.linear_model import Ridge

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data" / "historical"
PBP_DIR = DATA / "statcast_pbp"
OUT_PATH = DATA / "mlb_rapm.parquet"

# wOBA constants (FG 2023; close enough)
WOBA_BY_EVENT = {
    "walk": 0.690, "hit_by_pitch": 0.720,
    "single": 0.890, "double": 1.270, "triple": 1.616,
    "home_run": 2.100,
}
OUT_EVENTS = {"strikeout", "field_out", "force_out",
               "grounded_into_double_play", "double_play",
               "fielders_choice", "fielders_choice_out",
               "sac_fly", "sac_bunt", "sac_fly_double_play",
               "strikeout_double_play"}
BIP_HIT_OR_OUT = {"single", "double", "triple", "home_run", "field_out",
                  "force_out", "grounded_into_double_play",
                  "fielders_choice", "fielders_choice_out",
                  "sac_fly", "sac_bunt"}
END_PA_EVENTS = OUT_EVENTS | set(WOBA_BY_EVENT.keys())

RIDGE_ALPHA = 1500.0   # Strong prior on player coefficients — small-n
                          # players shrink toward 0. Tuned roughly: with
                          # ~10000 PAs / season per qualified batter and
                          # wOBA scale ~0.3, alpha=1500 gives effect-SD
                          # ~0.02 wOBA pts, matching FG-published RAPM.
MIN_PA_FOR_INCLUSION = 30   # below this we don't include the player
                              # as a separate one-hot column


def _load_pa_level(years: list[int]) -> pd.DataFrame:
    """Build one row per PA from the PBP cache. We keep the LAST pitch
    of each PA (the one with the terminal event) and compute wOBA from
    `estimated_woba_using_speedangle` (for BIPs) or the event itself."""
    paths = []
    for y in years:
        paths.extend(sorted(PBP_DIR.glob(f"pbp_{y}_*.parquet")))
    cols = ["batter", "pitcher", "game_year", "game_pk", "at_bat_number",
            "events", "estimated_woba_using_speedangle",
            "home_team", "away_team", "inning_topbot"]
    dfs = []
    for p in paths:
        try:
            dfs.append(pd.read_parquet(p, columns=cols))
        except Exception as exc:
            print(f"  ! failed to load {p.name}: {exc}", file=sys.stderr)
    if not dfs:
        return pd.DataFrame()
    df = pd.concat(dfs, ignore_index=True)
    # End-of-PA rows: events is non-null and in our terminal set
    df = df[df["events"].isin(END_PA_EVENTS)].copy()
    # The park is whichever team is HOME (per ballpark, not team)
    df["park"] = df["home_team"]
    # Compute wOBA per PA
    wo = pd.Series(0.0, index=df.index)
    ev = df["events"]
    for event, val in WOBA_BY_EVENT.items():
        wo.loc[ev == event] = val
    # BIP outs already 0; replace BIP hits with xwOBA if available
    bip_mask = ev.isin(BIP_HIT_OR_OUT) & df["estimated_woba_using_speedangle"].notna()
    wo.loc[bip_mask] = df.loc[bip_mask, "estimated_woba_using_speedangle"]
    df["wo_val"] = wo
    print(f"  {len(df):,} PAs across {len(paths)} files", file=sys.stderr)
    return df


def _build_design_matrix(df: pd.DataFrame
                            ) -> tuple[csr_matrix, list, list, list]:
    """Return (X, batter_ids, pitcher_ids, park_ids) where X is a sparse
    one-hot matrix. Players with PA < MIN_PA_FOR_INCLUSION are pooled
    into a single "other" column to prevent overfitting on noise."""
    batter_counts = df["batter"].value_counts()
    pitcher_counts = df["pitcher"].value_counts()
    eligible_batters = batter_counts[batter_counts >= MIN_PA_FOR_INCLUSION].index
    eligible_pitchers = pitcher_counts[pitcher_counts >= MIN_PA_FOR_INCLUSION].index

    print(f"  eligible batters: {len(eligible_batters)} / "
          f"{len(batter_counts)}", file=sys.stderr)
    print(f"  eligible pitchers: {len(eligible_pitchers)} / "
          f"{len(pitcher_counts)}", file=sys.stderr)

    bat_idx = {b: i for i, b in enumerate(eligible_batters)}
    pit_idx = {p: i for i, p in enumerate(eligible_pitchers)}

    n_b = len(bat_idx)
    n_p = len(pit_idx)

    # Park one-hot
    parks = sorted(df["park"].dropna().unique())
    park_idx = {pk: i for i, pk in enumerate(parks)}
    n_pk = len(park_idx)

    # Map each row to indices; below-threshold players → -1 (pool column)
    bat_col = df["batter"].map(bat_idx).fillna(-1).astype(int).values
    pit_col = df["pitcher"].map(pit_idx).fillna(-1).astype(int).values
    park_col = df["park"].map(park_idx).fillna(-1).astype(int).values

    n = len(df)
    # Build sparse parts. +1 column for "other" bucket on each side.
    def sparse_oh(col, n_categories):
        rows = np.arange(n)
        # rows with col == -1 go to the LAST column
        actual_col = np.where(col == -1, n_categories, col)
        data = np.ones(n)
        return csr_matrix((data, (rows, actual_col)),
                            shape=(n, n_categories + 1))

    X_b = sparse_oh(bat_col, n_b)
    X_p = sparse_oh(pit_col, n_p)
    X_pk = sparse_oh(park_col, n_pk)
    X = hstack([X_b, X_p, X_pk]).tocsr()
    return X, list(eligible_batters), list(eligible_pitchers), parks


def _fit_season(df_season: pd.DataFrame, season: int) -> pd.DataFrame:
    """Fit ridge on one season's PAs. Return per-player coefficients."""
    print(f"\n[{season}] n_PA = {len(df_season):,}", file=sys.stderr)
    X, b_ids, p_ids, park_ids = _build_design_matrix(df_season)
    y = df_season["wo_val"].values
    print(f"  X shape {X.shape}  fitting Ridge(α={RIDGE_ALPHA}) ...",
          file=sys.stderr)
    t0 = time.time()
    model = Ridge(alpha=RIDGE_ALPHA, fit_intercept=True,
                    solver="sparse_cg", max_iter=2000)
    model.fit(X, y)
    print(f"  fit in {time.time()-t0:.1f}s", file=sys.stderr)
    coef = model.coef_
    n_b = len(b_ids)
    n_p = len(p_ids)
    b_coef = coef[:n_b]
    p_coef = coef[n_b + 1: n_b + 1 + n_p]   # +1 skips "other" bat
    # Per-player PA counts
    bat_pa = df_season["batter"].value_counts().to_dict()
    pit_pa = df_season["pitcher"].value_counts().to_dict()
    out_rows = []
    for bid, b in zip(b_ids, b_coef):
        out_rows.append({"player_id": int(bid), "season": int(season),
                          "role": "batting", "rapm": float(b),
                          "n_pa": int(bat_pa.get(bid, 0))})
    for pid, c in zip(p_ids, p_coef):
        # NEGATE so positive = good pitcher (allowed less wOBA)
        out_rows.append({"player_id": int(pid), "season": int(season),
                          "role": "pitching", "rapm": float(-c),
                          "n_pa": int(pit_pa.get(pid, 0))})
    return pd.DataFrame(out_rows)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--years", type=int, nargs="+", default=None)
    args = ap.parse_args()
    if args.years is None:
        on_disk = set()
        for p in PBP_DIR.glob("pbp_*_*.parquet"):
            on_disk.add(int(p.stem.split("_")[1]))
        args.years = sorted(on_disk)
    print(f"[build_mlb_rapm] years={args.years}", file=sys.stderr)

    df = _load_pa_level(args.years)
    if df.empty:
        print("ERROR: no PAs found", file=sys.stderr); return 1

    all_rows = []
    for s in sorted(df["game_year"].unique()):
        sub = df[df["game_year"] == s]
        if len(sub) < 1000: continue
        all_rows.append(_fit_season(sub, s))
    out = pd.concat(all_rows, ignore_index=True)
    out.to_parquet(OUT_PATH, index=False)
    print(f"\nwrote {OUT_PATH} ({OUT_PATH.stat().st_size/1e6:.1f} MB, "
          f"{len(out):,} rows)", file=sys.stderr)

    # Leaderboards
    latest = out["season"].max()
    print(f"\n  --- top 10 BATTING RAPM in {latest} (n_pa≥300) ---",
          file=sys.stderr)
    bat = out[(out["role"] == "batting") & (out["season"] == latest)
                & (out["n_pa"] >= 300)].sort_values("rapm", ascending=False).head(10)
    for _, r in bat.iterrows():
        print(f"    pid={int(r['player_id']):>7d}  "
              f"n_pa={int(r['n_pa']):>4d}  rapm={r['rapm']:+.4f} wOBA/PA",
              file=sys.stderr)
    print(f"\n  --- top 10 PITCHING RAPM in {latest} (n_pa≥150) ---",
          file=sys.stderr)
    pit = out[(out["role"] == "pitching") & (out["season"] == latest)
                & (out["n_pa"] >= 150)].sort_values("rapm", ascending=False).head(10)
    for _, r in pit.iterrows():
        print(f"    pid={int(r['player_id']):>7d}  "
              f"n_pa={int(r['n_pa']):>4d}  rapm={r['rapm']:+.4f} wOBA/PA",
              file=sys.stderr)

    # YoY stability check
    print(f"\n  --- year-over-year RAPM stability ---", file=sys.stderr)
    for role in ["batting", "pitching"]:
        for y1 in [2022, 2023, 2024]:
            y2 = y1 + 1
            sub = out[(out["role"] == role)
                        & (out["season"].isin([y1, y2]))
                        & (out["n_pa"] >= 200)]
            piv = sub.pivot_table(index="player_id", columns="season",
                                       values="rapm").dropna()
            if len(piv) < 30: continue
            r = piv[y1].corr(piv[y2])
            print(f"    {role}  {y1}→{y2}: n={len(piv):>4d}  r={r:+.3f}",
                  file=sys.stderr)

    return 0


if __name__ == "__main__":
    sys.exit(main())
