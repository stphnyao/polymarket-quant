#!/usr/bin/env python3
"""Build per-(batter, season) xwOBA + whiff% splits by pitch group.

Pitch groups (per Tango/FG convention):
  FB:        FF (4-seam), SI (sinker), FC (cutter), FA (fastball misc)
  BREAKING:  SL, CU, KC, ST, SV, SC, CS (slider, curve, sweeper, slurve)
  OFFSPEED:  CH, FS, EP, KN (change, splitter, eephus, knuckle)

For each (batter, season, pitch_group):
  n_pa             : PA count
  n_pitches        : total pitches seen
  xwoba            : average estimated_woba_using_speedangle on BIP, else
                       fill with description-based wOBA (BB=0.69 etc.)
  whiff_per_swing  : whiffs / swings
  swstr_pct        : swinging strikes / total pitches

For pitchers we ALSO build per-(pitcher, season, pitch_group):
  usage_pct        : pitches of this group / total pitches thrown

Then game-level lookup: opposing SP's usage% × each lineup batter's
xwOBA in that group → expected xwOBA against this matchup.

Output:
    data/historical/pitch_type_splits_batter.parquet
    data/historical/pitch_type_splits_pitcher.parquet
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data" / "historical"
PBP_DIR = DATA / "statcast_pbp"
OUT_BATTER = DATA / "pitch_type_splits_batter.parquet"
OUT_PITCHER = DATA / "pitch_type_splits_pitcher.parquet"

# Pitch type → group
PT_GROUP = {
    # Fastballs
    "FF": "FB", "SI": "FB", "FC": "FB", "FA": "FB",
    # Breaking
    "SL": "BR", "CU": "BR", "KC": "BR", "ST": "BR", "SV": "BR",
    "SC": "BR", "CS": "BR", "KN": "BR",   # knuckler treated as breaking
    # Off-speed
    "CH": "OS", "FS": "OS", "EP": "OS", "FO": "OS",
}

# wOBA constants (FanGraphs 2023 standards; close enough yearly)
WOBA_BY_EVENT = {
    "walk": 0.690, "hit_by_pitch": 0.720,
    "single": 0.890, "double": 1.270, "triple": 1.616,
    "home_run": 2.100,
    # outs = 0
}
SWING_DESC = {"hit_into_play", "foul", "foul_tip",
              "swinging_strike", "swinging_strike_blocked",
              "missed_bunt", "foul_bunt"}
WHIFF_DESC = {"swinging_strike", "swinging_strike_blocked", "missed_bunt"}
SWSTR_DESC = {"swinging_strike", "swinging_strike_blocked"}
END_PA_EVENTS = {"walk", "strikeout", "hit_by_pitch", "single",
                  "double", "triple", "home_run", "field_out",
                  "force_out", "grounded_into_double_play",
                  "double_play", "fielders_choice", "fielders_choice_out",
                  "sac_fly", "sac_bunt", "sac_fly_double_play",
                  "strikeout_double_play"}


def _load_pbp(years: list[int]) -> pd.DataFrame:
    paths = []
    for y in years:
        paths.extend(sorted(PBP_DIR.glob(f"pbp_{y}_*.parquet")))
    cols = ["batter", "pitcher", "game_year", "pitch_type",
            "description", "events",
            "estimated_woba_using_speedangle"]
    dfs = []
    for p in paths:
        try:
            dfs.append(pd.read_parquet(p, columns=cols))
        except Exception as exc:
            print(f"  ! failed to load {p.name}: {exc}", file=sys.stderr)
    if not dfs:
        return pd.DataFrame()
    return pd.concat(dfs, ignore_index=True)


def _wo_assign(df: pd.DataFrame) -> pd.Series:
    """Per-PA wOBA value — use estimated_woba_using_speedangle on BIPs,
    otherwise fall back to description-based wOBA. Outs = 0."""
    wo = pd.Series(np.nan, index=df.index)
    ev = df["events"]
    # Fill from explicit events first (BBs / HBPs don't have xwOBA)
    for event, val in WOBA_BY_EVENT.items():
        wo.loc[ev == event] = val
    # Outs / strikeouts / FC etc. → 0
    out_events = {"strikeout", "field_out", "force_out",
                   "grounded_into_double_play", "double_play",
                   "fielders_choice", "fielders_choice_out",
                   "sac_fly", "sac_bunt", "sac_fly_double_play",
                   "strikeout_double_play"}
    wo.loc[ev.isin(out_events)] = 0.0
    # BIPs with estimated_woba_using_speedangle override for hits
    has_est = df["estimated_woba_using_speedangle"].notna()
    bip_events = {"single", "double", "triple", "home_run", "field_out",
                   "force_out", "grounded_into_double_play",
                   "fielders_choice", "fielders_choice_out",
                   "sac_fly", "sac_bunt"}
    bip_mask = ev.isin(bip_events) & has_est
    wo.loc[bip_mask] = df.loc[bip_mask, "estimated_woba_using_speedangle"]
    return wo


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--years", type=int, nargs="+", default=None)
    args = ap.parse_args()

    if args.years is None:
        on_disk = set()
        for p in PBP_DIR.glob("pbp_*_*.parquet"):
            on_disk.add(int(p.stem.split("_")[1]))
        args.years = sorted(on_disk)
    print(f"[build_pitch_type_splits] years={args.years}", file=sys.stderr)

    df = _load_pbp(args.years)
    if df.empty:
        print("ERROR: no data", file=sys.stderr); return 1
    df["pt_group"] = df["pitch_type"].map(PT_GROUP)
    df = df[df["pt_group"].notna()].copy()
    print(f"  pitches with group: {len(df):,}", file=sys.stderr)
    df["is_swing"] = df["description"].isin(SWING_DESC)
    df["is_whiff"] = df["description"].isin(WHIFF_DESC)
    df["is_swstr"] = df["description"].isin(SWSTR_DESC)
    df["wo_val"] = _wo_assign(df)
    # mark PA-ending rows for n_pa counts
    df["is_end_pa"] = df["events"].isin(END_PA_EVENTS)

    # ---- Per-(batter, season, group) ----
    print("  per-(batter, season, group) ...", file=sys.stderr)
    t0 = time.time()
    bat = df.groupby(["batter", "game_year", "pt_group"]).agg(
        n_pitches=("description", "size"),
        n_swings=("is_swing", "sum"),
        n_whiffs=("is_whiff", "sum"),
        n_swstr=("is_swstr", "sum"),
        n_pa=("is_end_pa", "sum"),
        sum_wo=("wo_val", "sum"),
        n_wo=("wo_val", "count"),
    ).reset_index()
    bat["xwoba"] = np.where(bat["n_wo"] > 0,
                                bat["sum_wo"] / bat["n_wo"].clip(lower=1),
                                np.nan)
    bat["whiff_per_swing"] = bat["n_whiffs"] / bat["n_swings"].clip(lower=1)
    bat["swstr_pct"] = bat["n_swstr"] / bat["n_pitches"].clip(lower=1)
    bat = bat.rename(columns={"batter": "batter_id", "game_year": "season"})
    print(f"  {len(bat):,} batter-season-group rows in {time.time()-t0:.1f}s",
          file=sys.stderr)

    keep_bat = ["batter_id", "season", "pt_group", "n_pitches", "n_pa",
                 "xwoba", "whiff_per_swing", "swstr_pct"]
    bat[keep_bat].to_parquet(OUT_BATTER, index=False)
    print(f"  wrote {OUT_BATTER}", file=sys.stderr)

    # ---- Per-(pitcher, season, group) — usage% ----
    print("  per-(pitcher, season, group) ...", file=sys.stderr)
    pit = df.groupby(["pitcher", "game_year", "pt_group"]).agg(
        n_pitches=("description", "size"),
    ).reset_index()
    total_per_pitcher = (df.groupby(["pitcher", "game_year"])
                              ["description"].size().reset_index())
    total_per_pitcher = total_per_pitcher.rename(
        columns={"description": "total_pitches"})
    pit = pit.merge(total_per_pitcher, on=["pitcher", "game_year"])
    pit["usage_pct"] = pit["n_pitches"] / pit["total_pitches"].clip(lower=1)
    pit = pit.rename(columns={"pitcher": "pitcher_id", "game_year": "season"})
    keep_pit = ["pitcher_id", "season", "pt_group",
                 "n_pitches", "total_pitches", "usage_pct"]
    pit[keep_pit].to_parquet(OUT_PITCHER, index=False)
    print(f"  wrote {OUT_PITCHER}", file=sys.stderr)

    # Sanity: 2025 leaderboard of best BR-killing batters (min 200 BR seen)
    latest = bat["season"].max()
    print(f"\n  --- top 10 batters by xwOBA vs breaking pitches in {latest} ---",
          file=sys.stderr)
    br = bat[(bat["season"] == latest) & (bat["pt_group"] == "BR")
                & (bat["n_pa"] >= 50)].sort_values(
                  "xwoba", ascending=False).head(10)
    for _, r in br.iterrows():
        print(f"    bid={int(r['batter_id']):>7d}  n_pa={int(r['n_pa']):>3d}  "
              f"xwoba_vs_BR={r['xwoba']:.3f}  swstr%={r['swstr_pct']*100:.0f}",
              file=sys.stderr)

    print(f"\n  --- top 10 SPs by FB usage% in {latest} (≥500 pitches total) ---",
          file=sys.stderr)
    fb = pit[(pit["season"] == latest) & (pit["pt_group"] == "FB")
                & (pit["total_pitches"] >= 500)].sort_values(
                  "usage_pct", ascending=False).head(10)
    for _, r in fb.iterrows():
        print(f"    pid={int(r['pitcher_id']):>7d}  "
              f"total={int(r['total_pitches']):>4d}  "
              f"FB usage={r['usage_pct']*100:.0f}%",
              file=sys.stderr)

    return 0


if __name__ == "__main__":
    sys.exit(main())
