#!/usr/bin/env python3
"""Batter contact-quality features per (gamePk, team_id) — rolling-30d
per-batter Statcast aggregates, aggregated over the starting 9.

Per-pitch from Statcast (filtered to terminating pitches with woba_denom==1):
  - xwoba_value       (estimated_woba_using_speedangle when populated;
                        falls back to woba_value for K/BB outcomes)
  - is_barrel         (launch_speed >= 98 AND launch_angle in [25, 31])
  - is_hard_hit       (launch_speed >= 95 on contact)
  - is_sweet_spot     (launch_angle in [8, 32] on contact)
  - p_throws          ('L' or 'R' — for vs-hand splitting)

Per (batter, game_date), aggregate PAs:
  n_pa, pa_woba_sum, pa_xwoba_sum (only contact + walks/Ks),
  n_contact, n_barrel, n_hard_hit, n_sweet_spot

Per (batter, vs_hand, game_date) — split by p_throws and shift+rolling 30d:
  l30_n_pa_vs_{L,R}, l30_xwoba_vs_{L,R},
  l30_barrel_pct_vs_{L,R}, l30_hard_hit_pct_vs_{L,R}

Then per (gamePk, team_id) — for the 9 starters of THIS team, take their
l30 stats vs the OPPOSING SP's throwing hand, aggregate (mean) over starters
that have ≥50 PA in the window.

  lineup_l30_xwoba_vs_oppSP       — mean over starting 9
  lineup_l30_barrel_pct_vs_oppSP  — same
  lineup_l30_hard_hit_pct_vs_oppSP— same
  lineup_l30_n_pa_vs_oppSP        — mean sample size
  lineup_l30_n_valid              — how many of the 9 had >= MIN_PA

Output: data/historical/batter_quality_features.parquet
"""
from __future__ import annotations
import json
import sys
from pathlib import Path
import ijson
import numpy as np
import pandas as pd

ROOT = Path("/opt/paper-mlb")
DATA = ROOT / "data" / "historical"
STATCAST_DIR = ROOT / "data" / "statcast"
BOX_PATH = DATA / "boxscores.json"
FEATURES_PATH = DATA / "features.parquet"
PITCHER_HAND_PATH = DATA / "pitcher_handedness.json"
OUT_PATH = DATA / "batter_quality_features.parquet"

WIN_DAYS = 30
MIN_PA_VALID = 50  # batter needs >= 50 PA in 30d window to be "well-sampled"


def _to_int(x, d=0):
    if x is None or x == "":
        return d
    try:
        return int(x)
    except (TypeError, ValueError):
        return d


def load_pa_quality() -> pd.DataFrame:
    """Stream Statcast parquets → per-PA aggregates.

    A "PA terminating pitch" has woba_denom==1. Each such pitch carries:
      - woba_value: the actual wOBA outcome (0 for outs, 0.69 for BB, etc.)
      - estimated_woba_using_speedangle: xwOBA — only populated for hits-in-play.
      - launch_speed, launch_angle: contact quality on balls-in-play.
    """
    rows = []
    for f in sorted(STATCAST_DIR.glob("statcast_*.parquet")):
        print(f"  loading {f.name} ...", file=sys.stderr)
        cols = ["game_date", "batter", "p_throws", "events",
                  "launch_speed", "launch_angle",
                  "estimated_woba_using_speedangle",
                  "woba_value", "woba_denom"]
        df = pd.read_parquet(f, columns=cols)
        # PA terminating pitches only
        df = df[df["woba_denom"] == 1].copy()
        df["xwoba_value"] = df["estimated_woba_using_speedangle"].where(
            df["estimated_woba_using_speedangle"].notna(),
            df["woba_value"])
        df["is_contact"] = df["launch_speed"].notna()
        df["is_barrel"] = ((df["launch_speed"] >= 98)
                              & (df["launch_angle"].between(25, 31)))
        df["is_hard_hit"] = (df["launch_speed"] >= 95) & df["is_contact"]
        df["is_sweet_spot"] = (df["launch_angle"].between(8, 32)
                                    & df["is_contact"])
        df["game_date"] = pd.to_datetime(df["game_date"])
        rows.append(df[["batter", "game_date", "p_throws",
                              "woba_value", "xwoba_value",
                              "is_contact", "is_barrel",
                              "is_hard_hit", "is_sweet_spot"]])
        print(f"    {len(df):,} PA-terminating pitches", file=sys.stderr)
    pa = pd.concat(rows, ignore_index=True)
    pa["batter"] = pa["batter"].astype(int)
    print(f"  total: {len(pa):,} PA rows", file=sys.stderr)
    return pa


def main() -> int:
    print("loading Statcast PA data ...", file=sys.stderr)
    pa = load_pa_quality()

    print("\naggregating per (batter, game_date, p_throws) ...", file=sys.stderr)
    agg = pa.groupby(["batter", "game_date", "p_throws"]).agg(
        n_pa=("woba_value", "size"),
        woba_sum=("woba_value", "sum"),
        xwoba_sum=("xwoba_value", "sum"),
        n_contact=("is_contact", "sum"),
        n_barrel=("is_barrel", "sum"),
        n_hard_hit=("is_hard_hit", "sum"),
        n_sweet_spot=("is_sweet_spot", "sum"),
    ).reset_index()

    # Build per-batter daily series split by p_throws — sort, then rolling-30d
    # with shift(1) inside each (batter, vs_hand) group.
    print("computing trailing-30d per (batter, vs_hand) ...", file=sys.stderr)
    agg = agg.sort_values(["batter", "p_throws", "game_date"]).reset_index(
        drop=True)
    agg = agg.set_index("game_date")
    grp = agg.groupby(["batter", "p_throws"])
    sum_cols = ["n_pa", "woba_sum", "xwoba_sum",
                  "n_contact", "n_barrel", "n_hard_hit", "n_sweet_spot"]
    for c in sum_cols:
        agg[f"l30_{c}"] = grp[c].transform(
            lambda s: s.shift(1).rolling(f"{WIN_DAYS}D").sum())
    agg = agg.reset_index()

    # Derived per-batter rates (well-sampled only)
    pa_safe = agg["l30_n_pa"].replace(0, np.nan)
    contact_safe = agg["l30_n_contact"].replace(0, np.nan)
    agg["l30_xwoba"] = agg["l30_xwoba_sum"] / pa_safe
    agg["l30_woba"] = agg["l30_woba_sum"] / pa_safe
    agg["l30_barrel_pct"] = agg["l30_n_barrel"] / contact_safe
    agg["l30_hard_hit_pct"] = agg["l30_n_hard_hit"] / contact_safe
    agg["l30_sweet_spot_pct"] = agg["l30_n_sweet_spot"] / contact_safe

    keep = ["batter", "p_throws", "game_date",
              "l30_n_pa", "l30_xwoba", "l30_woba",
              "l30_barrel_pct", "l30_hard_hit_pct", "l30_sweet_spot_pct"]
    bq = agg[keep].copy()
    bq["game_date"] = pd.to_datetime(bq["game_date"])
    print(f"  batter quality rows: {len(bq):,}", file=sys.stderr)

    # Now identify per-(gamePk, team_id, game_date) the 9 starting batters
    # AND the opposing SP's hand. Same boxscore-stream logic as
    # build_career_splits.py.
    print("\nstreaming boxscores for starter IDs + opp SP hand ...",
            file=sys.stderr)
    pitcher_hand = json.loads(PITCHER_HAND_PATH.read_text())
    starter_rows = []
    with BOX_PATH.open("rb") as f:
        for gpk, game in ijson.kvitems(f, ""):
            gpk_i = int(gpk)
            teams = (game.get("liveData", {}) or {}).get(
                "boxscore", {}).get("teams") or {}
            if not teams:
                teams = game.get("teams") or {}
            sp_by_side = {}
            for side in ("home", "away"):
                t = teams.get(side, {}) or {}
                pitchers = t.get("pitchers") or []
                sp_by_side[side] = (int(pitchers[0])
                                          if pitchers else None)
            for side in ("home", "away"):
                t = teams.get(side, {}) or {}
                team_id_raw = (t.get("team") or {}).get("id")
                if team_id_raw is None:
                    continue
                team_id = int(team_id_raw)
                opp_side = "away" if side == "home" else "home"
                opp_sp_id = sp_by_side.get(opp_side)
                opp_sp_hand = (pitcher_hand.get(str(opp_sp_id))
                                if opp_sp_id else None)
                if opp_sp_hand not in ("L", "R"):
                    continue
                pl = t.get("players") or {}
                for _, p in pl.items():
                    bat_order = str(p.get("battingOrder") or "")
                    if not (len(bat_order) >= 3 and bat_order.endswith("00")
                              and bat_order != "0"):
                        continue
                    pid = (p.get("person") or {}).get("id")
                    if pid is None:
                        continue
                    starter_rows.append({
                        "gamePk": gpk_i,
                        "team_id": team_id,
                        "batter_id": int(pid),
                        "opp_sp_throws": opp_sp_hand,
                    })
    starters = pd.DataFrame(starter_rows)
    print(f"  starter rows: {len(starters):,}", file=sys.stderr)

    # Attach game_date
    feat = pd.read_parquet(FEATURES_PATH,
                              columns=["gamePk", "team_id", "game_date"])
    feat["gamePk"] = feat["gamePk"].astype(int)
    feat["team_id"] = feat["team_id"].astype(int)
    feat["game_date"] = pd.to_datetime(feat["game_date"])
    tg = feat.drop_duplicates(["gamePk", "team_id"])
    starters = starters.merge(tg, on=["gamePk", "team_id"], how="inner")
    print(f"  after date join: {len(starters):,}", file=sys.stderr)

    # Join each starter to their l30 vs-oppSP-hand stats. Match (batter_id,
    # p_throws=opp_sp_throws, game_date) → bq lookup.
    starters = starters.merge(
        bq, left_on=["batter_id", "opp_sp_throws", "game_date"],
        right_on=["batter", "p_throws", "game_date"], how="left")

    cov = starters["l30_xwoba"].notna().sum()
    print(f"  starter l30 quality coverage: {cov:,}/{len(starters):,} "
            f"({cov/len(starters)*100:.1f}%)", file=sys.stderr)

    # Aggregate per (gamePk, team_id)
    def _agg(grp: pd.DataFrame) -> pd.Series:
        well = grp[grp["l30_n_pa"] >= MIN_PA_VALID]
        if len(well) >= 3:
            xwoba = float(well["l30_xwoba"].mean())
            barrel = float(well["l30_barrel_pct"].mean())
            hard = float(well["l30_hard_hit_pct"].mean())
            sweet = float(well["l30_sweet_spot_pct"].mean())
            n_pa = float(well["l30_n_pa"].mean())
        else:
            xwoba = barrel = hard = sweet = n_pa = np.nan
        return pd.Series({
            "lineup_l30_xwoba_vs_oppSP": xwoba,
            "lineup_l30_barrel_pct_vs_oppSP": barrel,
            "lineup_l30_hard_hit_pct_vs_oppSP": hard,
            "lineup_l30_sweet_spot_pct_vs_oppSP": sweet,
            "lineup_l30_n_pa_vs_oppSP": n_pa,
            "lineup_l30_n_valid": len(well),
        })

    out = (starters
              .groupby(["gamePk", "team_id"], group_keys=False)
              .apply(_agg, include_groups=False)
              .reset_index())
    print(f"\n  output rows: {len(out):,}", file=sys.stderr)

    out.to_parquet(OUT_PATH, index=False)
    print(f"\nwrote {OUT_PATH}: {OUT_PATH.stat().st_size / 1024:.1f} KB",
            file=sys.stderr)

    print("\nfeature summary:", file=sys.stderr)
    for c in ["lineup_l30_xwoba_vs_oppSP",
                "lineup_l30_barrel_pct_vs_oppSP",
                "lineup_l30_hard_hit_pct_vs_oppSP",
                "lineup_l30_sweet_spot_pct_vs_oppSP",
                "lineup_l30_n_pa_vs_oppSP",
                "lineup_l30_n_valid"]:
        s = pd.to_numeric(out[c], errors="coerce")
        nn = s.notna().sum()
        print(f"  {c:40}  n={nn:>6}  "
                f"mean={s.mean():.4f}  std={s.std():.4f}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
