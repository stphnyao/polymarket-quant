#!/usr/bin/env python3
"""Stuff+ proxy features per (SP, game) — trailing 30-day rolling stats from
Statcast pitch-level data.

Per pitch from Statcast:
  - fastball check: pitch_type ∈ {FF, SI, FC}
  - swing check: description ∈ {swinging_strike(_blocked), foul, foul_tip,
                                  hit_into_play}
  - whiff check: description ∈ {swinging_strike, swinging_strike_blocked}

Per-pitcher per-game aggregates (raw):
  g_n_pitches, g_n_fb, g_fb_velo_sum, g_fb_spin_sum, g_n_swings, g_n_whiffs,
  g_n_strikeouts (events == 'strikeout'), g_fb_vert_break_sum, g_fb_horz_break_sum

Trailing 30-day rolling per pitcher (leak-free: shift+rolling):
  sp_l30_fb_velo, sp_l30_fb_spin, sp_l30_fb_vert_break, sp_l30_fb_horz_break,
  sp_l30_whiff_rate, sp_l30_n_pitches  — the sample-size proxy

Output: data/historical/sp_stuff_features.parquet — keyed by (gamePk, team_id)
"""
from __future__ import annotations
import sys
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path("/opt/paper-mlb")
STATCAST_DIR = ROOT / "data" / "statcast"
LINEUP_PATH = ROOT / "data" / "historical" / "lineup_features.parquet"
FEATURES_PATH = ROOT / "data" / "historical" / "features.parquet"
OUT_PATH = ROOT / "data" / "historical" / "sp_stuff_features.parquet"

WIN_DAYS = 30
FB_TYPES = {"FF", "SI", "FC"}
WHIFF_DESC = {"swinging_strike", "swinging_strike_blocked"}
SWING_DESC = WHIFF_DESC | {"foul", "foul_tip", "hit_into_play"}


def load_per_pitcher_per_game() -> pd.DataFrame:
    """Stream all season parquets → aggregate to one row per (pitcher, game_date, game_pk)."""
    rows = []
    for f in sorted(STATCAST_DIR.glob("statcast_*.parquet")):
        print(f"  loading {f.name} ...", file=sys.stderr)
        df = pd.read_parquet(f, columns=[
            "game_date", "game_pk", "pitcher", "pitch_type",
            "release_speed", "release_spin_rate", "pfx_x", "pfx_z",
            "description", "events",
        ])
        df["is_fb"] = df["pitch_type"].isin(FB_TYPES)
        df["is_swing"] = df["description"].isin(SWING_DESC)
        df["is_whiff"] = df["description"].isin(WHIFF_DESC)
        df["fb_velo"] = np.where(df["is_fb"], df["release_speed"], np.nan)
        df["fb_spin"] = np.where(df["is_fb"], df["release_spin_rate"], np.nan)
        df["fb_vert"] = np.where(df["is_fb"], df["pfx_z"], np.nan)
        df["fb_horz"] = np.where(df["is_fb"], df["pfx_x"], np.nan)
        # Aggregate to (pitcher, game_date, game_pk)
        agg = df.groupby(["pitcher", "game_date", "game_pk"]).agg(
            n_pitches=("description", "size"),
            n_fb=("is_fb", "sum"),
            n_swings=("is_swing", "sum"),
            n_whiffs=("is_whiff", "sum"),
            fb_velo_mean=("fb_velo", "mean"),
            fb_spin_mean=("fb_spin", "mean"),
            fb_vert_mean=("fb_vert", "mean"),
            fb_horz_mean=("fb_horz", "mean"),
        ).reset_index()
        rows.append(agg)
        print(f"    {len(agg):,} (pitcher,game) rows", file=sys.stderr)
    out = pd.concat(rows, ignore_index=True)
    out["game_date"] = pd.to_datetime(out["game_date"])
    print(f"  total (pitcher, game) rows: {len(out):,}", file=sys.stderr)
    return out


def main() -> int:
    print("loading Statcast pitch data ...", file=sys.stderr)
    pg = load_per_pitcher_per_game()

    print("\ncomputing trailing-30d rolling per pitcher ...", file=sys.stderr)
    pg = pg.sort_values(["pitcher", "game_date", "game_pk"]).reset_index(
        drop=True)
    pg = pg.set_index("game_date")
    grp = pg.groupby("pitcher")

    # weighted means: we want mean velocity weighted by n_fb, etc.
    # Easier: roll the SUMS, then divide. shift by 1 (exclude THIS game).
    pg["_fb_velo_x_n"] = pg["fb_velo_mean"] * pg["n_fb"]
    pg["_fb_spin_x_n"] = pg["fb_spin_mean"] * pg["n_fb"]
    pg["_fb_vert_x_n"] = pg["fb_vert_mean"] * pg["n_fb"]
    pg["_fb_horz_x_n"] = pg["fb_horz_mean"] * pg["n_fb"]

    sum_cols = ["n_pitches", "n_fb", "n_swings", "n_whiffs",
                 "_fb_velo_x_n", "_fb_spin_x_n", "_fb_vert_x_n", "_fb_horz_x_n"]
    grp = pg.groupby("pitcher")  # regrouping after index set
    for col in sum_cols:
        pg[f"l30_{col}"] = grp[col].transform(
            lambda s: s.shift(1).rolling(f"{WIN_DAYS}D").sum())
    pg = pg.reset_index()

    # derived rates (safe divisions)
    fb = pg["l30_n_fb"].replace(0, np.nan)
    sw = pg["l30_n_swings"].replace(0, np.nan)
    pg["sp_l30_fb_velo"] = pg["l30__fb_velo_x_n"] / fb
    pg["sp_l30_fb_spin"] = pg["l30__fb_spin_x_n"] / fb
    pg["sp_l30_fb_vert"] = pg["l30__fb_vert_x_n"] / fb
    pg["sp_l30_fb_horz"] = pg["l30__fb_horz_x_n"] / fb
    pg["sp_l30_whiff_rate"] = pg["l30_n_whiffs"] / sw
    pg["sp_l30_n_pitches"] = pg["l30_n_pitches"]

    keep = ["pitcher", "game_pk",
              "sp_l30_fb_velo", "sp_l30_fb_spin", "sp_l30_fb_vert",
              "sp_l30_fb_horz", "sp_l30_whiff_rate", "sp_l30_n_pitches"]
    sp_per_game = pg[keep].copy()
    sp_per_game = sp_per_game.rename(columns={"pitcher": "team_sp_id",
                                                      "game_pk": "gamePk"})

    # join with lineup_features to get (gamePk, team_id) keys
    lp = pd.read_parquet(LINEUP_PATH,
                              columns=["gamePk", "team_id", "team_sp_id"])
    lp["gamePk"] = lp["gamePk"].astype(int)
    lp["team_id"] = lp["team_id"].astype(int)
    lp["team_sp_id"] = pd.to_numeric(lp["team_sp_id"], errors="coerce")

    out = lp.merge(sp_per_game, on=["gamePk", "team_sp_id"], how="left")
    out = out.drop(columns=["team_sp_id"])
    out.to_parquet(OUT_PATH, index=False)

    print(f"\nwrote {OUT_PATH}: {OUT_PATH.stat().st_size / 1024:.1f} KB",
            file=sys.stderr)
    print("\nsp_stuff feature summary:", file=sys.stderr)
    for c in ["sp_l30_fb_velo", "sp_l30_fb_spin", "sp_l30_fb_vert",
                "sp_l30_fb_horz", "sp_l30_whiff_rate", "sp_l30_n_pitches"]:
        s = pd.to_numeric(out[c], errors="coerce")
        nn = s.notna().sum()
        print(f"  {c:24}  n={nn:>6}/{len(out):,}  "
                f"mean={s.mean():.3f}  std={s.std():.3f}  "
                f"min={s.min():.2f}  max={s.max():.2f}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
