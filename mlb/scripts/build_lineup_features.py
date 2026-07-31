#!/usr/bin/env python3
"""Lineup-quality features for MLB — per-game starting-9 aggregates. v2.

v2 fixes:
  - batter handedness now sourced from data/historical/batter_handedness.json
    (the boxscore player.person.batSide field is empty for most players,
    which made v1 classify every batter as RHB).
  - emits `team_sp_throws` (the THIS team's SP throws hand). The eval can
    self-join on opp_team_id to get the opposing SP's hand and derive a
    proper platoon-advantage feature.

Per (gamePk, team_id), output columns:
  lineup_ops_l21d, lineup_top3_ops_l21d, lineup_k_pct_l21d,
  lineup_bb_pct_l21d, lineup_hr_rate_l21d  — rolling-21d batting aggregates
  lineup_LHB_count, lineup_RHB_count, lineup_SHB_count  — handedness counts
  lineup_n_starters, lineup_n_well_sampled
  team_sp_throws                            — 'L' / 'R' / NaN (this team's SP)

Output: data/historical/lineup_features.parquet
"""
from __future__ import annotations
import json
import sys
from pathlib import Path
import ijson
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data" / "historical"
BOX_PATH = DATA / "boxscores.json"
FEATURES_PATH = DATA / "features.parquet"
BATTER_HAND_PATH = DATA / "batter_handedness.json"
PITCHER_HAND_PATH = DATA / "pitcher_handedness.json"
OUT_PATH = DATA / "lineup_features.parquet"

WIN_DAYS = 21


def _to_int(x, default=0):
    if x is None or x == "":
        return default
    try:
        return int(x)
    except (ValueError, TypeError):
        return default


def _stream_batter_rows(box_path: Path, batter_hand: dict[str, str]):
    """Yield one record per (batter, game) — every batter who had a PA.

    Also emits a sentinel record (team_id, gamePk, role='SP', sp_id, sp_hand)
    per side so the SP-throws join can happen in the same pass.
    """
    with box_path.open("rb") as f:
        for gpk, game in ijson.kvitems(f, ""):
            gpk_i = int(gpk)
            teams = (game.get("liveData", {}) or {}).get(
                "boxscore", {}).get("teams") or {}
            if not teams:
                teams = game.get("teams") or {}
            for side in ("home", "away"):
                t = teams.get(side, {}) or {}
                team_id_raw = (t.get("team") or {}).get("id")
                if team_id_raw is None:
                    continue
                team_id = int(team_id_raw)
                pl = t.get("players") or {}

                # ---- SP id (first pitcher) ----
                pitchers = t.get("pitchers") or []
                sp_id = int(pitchers[0]) if pitchers else None

                # ---- batter rows ----
                for _, p in pl.items():
                    stats = (p.get("stats") or {}).get("batting") or {}
                    pa = _to_int(stats.get("plateAppearances"))
                    if pa == 0:
                        continue
                    person = p.get("person") or {}
                    pid = person.get("id")
                    if pid is None:
                        continue
                    bat_order = str(p.get("battingOrder") or "")
                    is_starter = (len(bat_order) >= 3
                                    and bat_order.endswith("00")
                                    and bat_order != "0")
                    # ---- FIXED: handedness from JSON lookup ----
                    bat_side = batter_hand.get(str(int(pid)), "R")
                    h = _to_int(stats.get("hits"))
                    d = _to_int(stats.get("doubles"))
                    tr = _to_int(stats.get("triples"))
                    hr = _to_int(stats.get("homeRuns"))
                    ab = _to_int(stats.get("atBats"))
                    bb = _to_int(stats.get("baseOnBalls"))
                    k = _to_int(stats.get("strikeOuts"))
                    hbp = _to_int(stats.get("hitByPitch"))
                    sf = _to_int(stats.get("sacFlies"))
                    tb = h + d + 2 * tr + 3 * hr
                    yield {
                        "_kind": "bat",
                        "gamePk": gpk_i,
                        "team_id": team_id,
                        "batter_id": int(pid),
                        "is_starter": is_starter,
                        "bat_pos": (int(bat_order[:-2])
                                      if is_starter else 0),
                        "bat_side": bat_side,
                        "pa": pa, "ab": ab, "h": h, "tb": tb,
                        "bb": bb, "k": k, "hr": hr, "hbp": hbp, "sf": sf,
                    }
                # ---- one SP record per (gamePk, team_id) ----
                yield {"_kind": "sp", "gamePk": gpk_i, "team_id": team_id,
                       "sp_id": sp_id}


def main() -> int:
    if not BOX_PATH.exists():
        print(f"ERROR: {BOX_PATH} not found", file=sys.stderr)
        return 1
    if not BATTER_HAND_PATH.exists():
        print(f"ERROR: {BATTER_HAND_PATH} not found — run "
                f"mlb_batter_handedness_build.py first", file=sys.stderr)
        return 1

    batter_hand = json.loads(BATTER_HAND_PATH.read_text())
    pitcher_hand = json.loads(PITCHER_HAND_PATH.read_text()) \
        if PITCHER_HAND_PATH.exists() else {}
    print(f"  batter_handedness.json: {len(batter_hand):,} batters",
            file=sys.stderr)
    print(f"  pitcher_handedness.json: {len(pitcher_hand):,} pitchers",
            file=sys.stderr)

    print(f"streaming {BOX_PATH} ({BOX_PATH.stat().st_size / 1e9:.1f} GB) ...",
            file=sys.stderr, flush=True)
    bat_records = []
    sp_records = []
    for i, r in enumerate(_stream_batter_rows(BOX_PATH, batter_hand), 1):
        if r["_kind"] == "bat":
            r.pop("_kind"); bat_records.append(r)
        else:
            r.pop("_kind"); sp_records.append(r)
        if i % 200_000 == 0:
            print(f"  {i:,} rows  (bat={len(bat_records):,}  sp={len(sp_records):,})",
                    file=sys.stderr, flush=True)
    pa = pd.DataFrame(bat_records)
    sp = pd.DataFrame(sp_records)
    sp["sp_throws"] = sp["sp_id"].map(
        lambda pid: pitcher_hand.get(str(int(pid)), None) if pid else None)
    print(f"  total: {len(pa):,} batter rows · {len(sp):,} sp rows · "
            f"starters: {pa['is_starter'].sum():,}", file=sys.stderr)

    # Handedness distribution sanity
    hd = pa[pa["is_starter"]]["bat_side"].value_counts(normalize=True)
    print(f"  starter handedness: {dict(hd.round(3))}", file=sys.stderr)

    # Join game_date
    feat = pd.read_parquet(FEATURES_PATH,
                              columns=["gamePk", "team_id", "game_date"])
    feat["gamePk"] = feat["gamePk"].astype(int)
    feat["team_id"] = feat["team_id"].astype(int)
    feat["game_date"] = pd.to_datetime(feat["game_date"])
    tg = feat.drop_duplicates(["gamePk", "team_id"])
    pa = pa.merge(tg, on=["gamePk", "team_id"], how="inner")
    print(f"  after game_date join: {len(pa):,} batter rows",
            file=sys.stderr)

    # ---- per-batter rolling 21d (leak-free: shift then time-rolling) ----
    print("  computing per-batter rolling 21d stats ...", file=sys.stderr)
    pa = pa.sort_values(["batter_id", "game_date", "gamePk"]).reset_index(
        drop=True)
    pa = pa.set_index("game_date")
    g = pa.groupby("batter_id")
    for col in ("pa", "ab", "h", "tb", "bb", "k", "hr", "hbp", "sf"):
        pa[f"l21_{col}"] = g[col].transform(
            lambda s: s.shift(1).rolling(f"{WIN_DAYS}D").sum())
    pa = pa.reset_index()
    safe_pa = pa["l21_pa"].replace(0, np.nan)
    safe_ab = pa["l21_ab"].replace(0, np.nan)
    pa["l21_obp"] = (pa["l21_h"] + pa["l21_bb"] + pa["l21_hbp"]) / (
        pa["l21_ab"] + pa["l21_bb"] + pa["l21_hbp"]
        + pa["l21_sf"]).replace(0, np.nan)
    pa["l21_slg"] = pa["l21_tb"] / safe_ab
    pa["l21_ops"] = pa["l21_obp"] + pa["l21_slg"]
    pa["l21_k_pct"] = pa["l21_k"] / safe_pa
    pa["l21_bb_pct"] = pa["l21_bb"] / safe_pa
    pa["l21_hr_rate"] = pa["l21_hr"] / safe_pa

    # ---- per-(gamePk, team_id) lineup aggregates ----
    print("  aggregating per-game lineup features ...", file=sys.stderr)
    starters = pa[pa["is_starter"]].copy()

    def _agg(grp: pd.DataFrame) -> pd.Series:
        well_sampled = grp[grp["l21_pa"] >= 30]
        if len(well_sampled) >= 3:
            ops_mean = float(well_sampled["l21_ops"].mean())
            top3_ops = float(well_sampled["l21_ops"].nlargest(3).mean())
            k_pct = float(well_sampled["l21_k_pct"].mean())
            bb_pct = float(well_sampled["l21_bb_pct"].mean())
            hr_rate = float(well_sampled["l21_hr_rate"].mean())
        else:
            ops_mean = top3_ops = k_pct = bb_pct = hr_rate = np.nan
        return pd.Series({
            "lineup_ops_l21d": ops_mean,
            "lineup_top3_ops_l21d": top3_ops,
            "lineup_k_pct_l21d": k_pct,
            "lineup_bb_pct_l21d": bb_pct,
            "lineup_hr_rate_l21d": hr_rate,
            "lineup_LHB_count": int((grp["bat_side"] == "L").sum()),
            "lineup_RHB_count": int((grp["bat_side"] == "R").sum()),
            "lineup_SHB_count": int((grp["bat_side"] == "S").sum()),
            "lineup_n_starters": len(grp),
            "lineup_n_well_sampled": len(well_sampled),
        })
    lineup = (starters
                .groupby(["gamePk", "team_id"], group_keys=False)
                .apply(_agg, include_groups=False)
                .reset_index())

    # ---- merge SP info ----
    sp_keep = sp[["gamePk", "team_id", "sp_id", "sp_throws"]].copy()
    sp_keep = sp_keep.rename(columns={"sp_throws": "team_sp_throws",
                                              "sp_id": "team_sp_id"})
    lineup = lineup.merge(sp_keep, on=["gamePk", "team_id"], how="left")
    print(f"  computed {len(lineup):,} lineup rows · "
            f"team_sp_throws non-null: {lineup['team_sp_throws'].notna().sum():,}",
            file=sys.stderr)

    lineup.to_parquet(OUT_PATH, index=False)
    print(f"\nwrote {OUT_PATH}: {OUT_PATH.stat().st_size / 1024:.1f} KB  "
            f"({len(lineup):,} rows)", file=sys.stderr)

    # Sanity check distributions — handedness should now show real spread
    print("\nlineup feature summary:", file=sys.stderr)
    for c in ("lineup_ops_l21d", "lineup_top3_ops_l21d",
                "lineup_LHB_count", "lineup_RHB_count", "lineup_SHB_count",
                "lineup_n_starters", "lineup_n_well_sampled"):
        s = pd.to_numeric(lineup[c], errors="coerce")
        nn = s.notna().sum()
        if nn == 0:
            continue
        print(f"  {c:28}  n={nn:>6}  mean={s.mean():.3f}  "
                f"med={s.median():.3f}  std={s.std():.3f}",
                file=sys.stderr)
    sp_dist = lineup["team_sp_throws"].value_counts(dropna=False)
    print(f"\nteam_sp_throws distribution: {dict(sp_dist)}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
