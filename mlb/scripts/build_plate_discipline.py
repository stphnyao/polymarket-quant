#!/usr/bin/env python3
"""Build per-(pitcher, season) plate discipline rates from Statcast PBP.

These are direct rates (no model) — extracted straight from
description / zone / events columns:

  z_swing_pct      : swings on pitches in the zone / pitches in zone
  o_swing_pct      : swings on pitches out of zone / pitches out of zone (CHASE)
  z_contact_pct    : contact-on-swings / swings, in zone
  z_whiff_pct      : 1 - z_contact_pct (in-zone whiff rate)
  o_contact_pct    : contact-on-swings / swings, out of zone
  swstr_pct        : swinging-strikes / total pitches (SwStr%)
  first_pitch_strike_pct : strike on pitch 1 of PA / PAs
  csw_pct          : called + swinging strikes / total pitches (CSW%)

These are predictive of K%/BB% well before the season's K% itself
stabilizes — Stuff+ ranks PITCH QUALITY, plate discipline ranks
HOW BATTERS RESPOND. Combining the two captures both sides of the
matchup expectation.

Output:
    data/historical/plate_discipline.parquet
    columns: pitcher_id, season, player_name, n_pitches,
             z_swing_pct, o_swing_pct, z_contact_pct, z_whiff_pct,
             o_contact_pct, swstr_pct, first_pitch_strike_pct, csw_pct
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
OUT_PATH = DATA / "plate_discipline.parquet"

MIN_PITCHES_PER_SEASON = 250

# Statcast description codes → swing / contact taxonomy.
# Full list: https://baseballsavant.mlb.com/csv-docs
SWINGS = {
    "swinging_strike", "swinging_strike_blocked",
    "foul", "foul_tip", "foul_bunt",
    "hit_into_play",
    "missed_bunt",
}
CONTACTS = {  # swings that resulted in bat-on-ball
    "foul", "foul_tip", "foul_bunt",
    "hit_into_play",
}
WHIFFS = {  # swings with no contact
    "swinging_strike", "swinging_strike_blocked", "missed_bunt",
}
CALLED_STRIKES = {"called_strike"}
ALL_STRIKES = SWINGS | CALLED_STRIKES  # for CSW%


def _zone_mask(df: pd.DataFrame) -> tuple[pd.Series, pd.Series]:
    """Statcast `zone`: 1-9 are strike-zone subdivisions, 11-14 are
    outside-zone subdivisions. Returns (in_zone_mask, out_zone_mask).
    NaN zone (rare) → both False."""
    z = df["zone"]
    in_zone = z.between(1, 9, inclusive="both")
    out_zone = z.between(11, 14, inclusive="both")
    return in_zone, out_zone


def _load_pbp(years: list[int]) -> pd.DataFrame:
    """Load minimal columns needed for plate discipline metrics."""
    paths = []
    for y in years:
        paths.extend(sorted(PBP_DIR.glob(f"pbp_{y}_*.parquet")))
    cols = ["pitcher", "player_name", "game_year", "description",
            "zone", "pitch_number"]
    dfs = []
    for p in paths:
        try:
            dfs.append(pd.read_parquet(p, columns=cols))
        except Exception as exc:
            print(f"  ! failed to load {p.name}: {exc}", file=sys.stderr)
    if not dfs:
        return pd.DataFrame()
    df = pd.concat(dfs, ignore_index=True)
    print(f"  loaded {len(df):,} pitches across {len(paths)} monthly files",
          file=sys.stderr)
    return df


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--years", type=int, nargs="+", default=None,
                    help="Years to score. Default: every year on disk.")
    args = ap.parse_args()

    if args.years is None:
        on_disk = set()
        for p in PBP_DIR.glob("pbp_*_*.parquet"):
            on_disk.add(int(p.stem.split("_")[1]))
        args.years = sorted(on_disk)

    print(f"[build_plate_discipline] years={args.years}", file=sys.stderr)
    df = _load_pbp(args.years)
    if df.empty:
        print("ERROR: no data", file=sys.stderr)
        return 1

    # Vectorize the booleans
    in_zone, out_zone = _zone_mask(df)
    desc = df["description"]
    is_swing = desc.isin(SWINGS)
    is_contact = desc.isin(CONTACTS)
    is_whiff = desc.isin(WHIFFS)
    is_swstr = desc.isin({"swinging_strike", "swinging_strike_blocked"})
    is_called_strike = desc.isin(CALLED_STRIKES)
    is_strike = is_swing | is_called_strike
    is_first_pitch = df["pitch_number"] == 1

    df_work = pd.DataFrame({
        "pitcher": df["pitcher"],
        "player_name": df["player_name"],
        "season": df["game_year"],
        "in_zone": in_zone,
        "out_zone": out_zone,
        "is_swing": is_swing,
        "is_contact": is_contact,
        "is_whiff": is_whiff,
        "is_swstr": is_swstr,
        "is_strike": is_strike,
        "is_first_pitch": is_first_pitch,
    })

    print(f"  aggregating per (pitcher, season) ...", file=sys.stderr)
    t0 = time.time()
    g = df_work.groupby(["pitcher", "season"], dropna=True)
    out = g.agg(
        player_name=("player_name", "first"),
        n_pitches=("in_zone", "size"),
        in_zone_n=("in_zone", "sum"),
        out_zone_n=("out_zone", "sum"),
        z_swing_n=("is_swing", lambda s: int((s & df_work.loc[s.index, "in_zone"]).sum())),
        o_swing_n=("is_swing", lambda s: int((s & df_work.loc[s.index, "out_zone"]).sum())),
        z_contact_n=("is_contact", lambda s: int((s & df_work.loc[s.index, "in_zone"]).sum())),
        o_contact_n=("is_contact", lambda s: int((s & df_work.loc[s.index, "out_zone"]).sum())),
        swstr_n=("is_swstr", "sum"),
        strike_n=("is_strike", "sum"),
        first_pitch_n=("is_first_pitch", "sum"),
        first_pitch_strike_n=("is_strike", lambda s: int(
            (s & df_work.loc[s.index, "is_first_pitch"]).sum())),
    ).reset_index()
    print(f"  aggregated in {time.time()-t0:.1f}s, "
          f"{len(out)} (pitcher, season) rows", file=sys.stderr)

    # Compute rates safely (avoid divide-by-zero)
    def _safe_rate(num, den):
        return np.where(den > 0, num / den.replace(0, 1), np.nan)

    out["z_swing_pct"] = _safe_rate(out["z_swing_n"], out["in_zone_n"])
    out["o_swing_pct"] = _safe_rate(out["o_swing_n"], out["out_zone_n"])
    out["z_contact_pct"] = _safe_rate(out["z_contact_n"], out["z_swing_n"])
    out["z_whiff_pct"] = 1 - out["z_contact_pct"]
    out["o_contact_pct"] = _safe_rate(out["o_contact_n"], out["o_swing_n"])
    out["swstr_pct"] = _safe_rate(out["swstr_n"], out["n_pitches"])
    out["csw_pct"] = _safe_rate(
        out["strike_n"], out["n_pitches"])  # CSW% ~ called+swinging strikes / pitches
    out["first_pitch_strike_pct"] = _safe_rate(
        out["first_pitch_strike_n"], out["first_pitch_n"])

    out = out.rename(columns={"pitcher": "pitcher_id"})
    out = out[out["n_pitches"] >= MIN_PITCHES_PER_SEASON]

    # Trim to publishable columns
    keep = ["pitcher_id", "season", "player_name", "n_pitches",
            "z_swing_pct", "o_swing_pct",
            "z_contact_pct", "z_whiff_pct", "o_contact_pct",
            "swstr_pct", "csw_pct", "first_pitch_strike_pct"]
    out = out[keep]
    out.to_parquet(OUT_PATH, index=False)
    print(f"\nwrote {OUT_PATH} ({OUT_PATH.stat().st_size/1e6:.1f} MB)",
          file=sys.stderr)

    # Leaderboard
    latest = out["season"].max()
    print(f"\n  --- top 15 by SwStr% in {latest} ---", file=sys.stderr)
    top = out[(out["season"] == latest) & (out["n_pitches"] >= 500)].sort_values(
        "swstr_pct", ascending=False).head(15)
    for _, r in top.iterrows():
        print(f"    {str(r.get('player_name') or '')[:25]:<25}  "
              f"n={int(r['n_pitches']):>5d}  "
              f"swstr%={r['swstr_pct']*100:5.1f}  "
              f"csw%={r['csw_pct']*100:5.1f}  "
              f"chase%={r['o_swing_pct']*100:5.1f}  "
              f"z-whiff%={r['z_whiff_pct']*100:5.1f}",
              file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
