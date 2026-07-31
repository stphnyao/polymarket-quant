#!/usr/bin/env python3
"""Per-batter career L/R splits — cumulative wOBA/K%/BB% vs LHP and vs RHP.

For each (batter, game) PA, we attribute it to vs_LHP or vs_RHP based on the
opposing team's STARTING pitcher handedness. This is an approximation (some
PAs are vs relievers of different hand) but starters throw ~60% of MLB
innings, so the approximation is acceptable for a first-pass feature.

Output: data/historical/career_splits_features.parquet
  per (gamePk, team_id) — the OWN team's lineup-aggregate, computed leak-free
  (cumulative-through-PRIOR-games, shift+cumsum):

  lineup_career_ops_vs_oppSP    — mean over starting 9 of career OPS vs opp-SP-hand
  lineup_career_k_pct_vs_oppSP  — same for K%
  lineup_career_bb_pct_vs_oppSP — same for BB%
  lineup_career_hr_rate_vs_oppSP— same for HR/PA
  lineup_career_n_pa_vs_oppSP   — mean career PA sample size (proxy for confidence)
  lineup_career_n_valid         — how many of the 9 had ≥100 prior PAs vs that hand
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
BOX_PATH = DATA / "boxscores.json"
FEATURES_PATH = DATA / "features.parquet"
PITCHER_HAND_PATH = DATA / "pitcher_handedness.json"
LINEUP_PATH = DATA / "lineup_features.parquet"  # for SP-throws lookup
OUT_PATH = DATA / "career_splits_features.parquet"

MIN_PA_VALID = 100  # batter needs ≥100 prior PAs vs that hand to be "well-sampled"


def _to_int(x, d=0):
    if x is None or x == "":
        return d
    try:
        return int(x)
    except (TypeError, ValueError):
        return d


def _stream_batter_pa(box_path: Path):
    """Yield one record per (batter, game) — every batter who had a PA.
    Each record includes opp_sp_id so we can later look up opp_sp_throws.
    """
    with box_path.open("rb") as f:
        for gpk, game in ijson.kvitems(f, ""):
            gpk_i = int(gpk)
            teams = (game.get("liveData", {}) or {}).get(
                "boxscore", {}).get("teams") or {}
            if not teams:
                teams = game.get("teams") or {}
            # Get SP per side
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
                # The OPPOSING SP — that's what determines the matchup
                opp_side = "away" if side == "home" else "home"
                opp_sp_id = sp_by_side.get(opp_side)
                pl = t.get("players") or {}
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
                        "gamePk": gpk_i,
                        "team_id": team_id,
                        "batter_id": int(pid),
                        "is_starter": is_starter,
                        "opp_sp_id": opp_sp_id,
                        "pa": pa, "ab": ab, "h": h, "tb": tb,
                        "bb": bb, "k": k, "hr": hr, "hbp": hbp, "sf": sf,
                    }


def _safe_div(num, den):
    return np.where(den > 0, num / np.where(den > 0, den, 1), np.nan)


def main() -> int:
    pitcher_hand = json.loads(PITCHER_HAND_PATH.read_text())
    print(f"loaded {len(pitcher_hand):,} pitcher handedness entries",
            file=sys.stderr)

    print(f"streaming {BOX_PATH} ({BOX_PATH.stat().st_size / 1e9:.1f} GB) ...",
            file=sys.stderr, flush=True)
    rows = []
    for i, r in enumerate(_stream_batter_pa(BOX_PATH), 1):
        rows.append(r)
        if i % 200_000 == 0:
            print(f"  {i:,} batter rows", file=sys.stderr, flush=True)
    pa = pd.DataFrame(rows)
    print(f"  total: {len(pa):,} batter rows", file=sys.stderr)

    # Map opp_sp_id → opp_sp_throws
    pa["opp_sp_throws"] = pa["opp_sp_id"].map(
        lambda pid: pitcher_hand.get(str(int(pid)), None)
        if pid is not None and not pd.isna(pid) else None)
    cov = pa["opp_sp_throws"].notna().sum()
    print(f"  opp_sp_throws coverage: {cov:,}/{len(pa):,} "
            f"({cov/len(pa)*100:.1f}%)", file=sys.stderr)
    pa = pa[pa["opp_sp_throws"].isin(["L", "R"])].copy()
    print(f"  after filter: {len(pa):,} batter rows", file=sys.stderr)

    # Attach game_date
    feat = pd.read_parquet(FEATURES_PATH,
                              columns=["gamePk", "team_id", "game_date"])
    feat["gamePk"] = feat["gamePk"].astype(int)
    feat["team_id"] = feat["team_id"].astype(int)
    feat["game_date"] = pd.to_datetime(feat["game_date"])
    tg = feat.drop_duplicates(["gamePk", "team_id"])
    pa = pa.merge(tg, on=["gamePk", "team_id"], how="inner")
    print(f"  after date join: {len(pa):,} rows", file=sys.stderr)

    # ---- per-batter cumulative split stats (leak-free: shift then cumsum) ----
    print("  computing cumulative split-aware stats ...", file=sys.stderr)
    pa = pa.sort_values(["batter_id", "game_date", "gamePk"]).reset_index(drop=True)
    for hand in ("L", "R"):
        m = (pa["opp_sp_throws"] == hand)
        for col in ("pa", "ab", "h", "tb", "bb", "k", "hr", "hbp", "sf"):
            # mask the contribution: only count this row if vs that hand
            pa[f"_{hand}_{col}"] = pa[col] * m
        # cumulate per batter, shifted by 1 to exclude current game
        grp = pa.groupby("batter_id")
        for col in ("pa", "ab", "h", "tb", "bb", "k", "hr", "hbp", "sf"):
            pa[f"prior_{hand}_{col}"] = (grp[f"_{hand}_{col}"]
                                                 .cumsum()
                                                 .shift(1)
                                                 .fillna(0))
            pa = pa.drop(columns=[f"_{hand}_{col}"])

    # Pick the appropriate split based on the OPP_SP_THROWS for this game
    for stat in ("pa", "ab", "h", "tb", "bb", "k", "hr", "hbp", "sf"):
        pa[f"prior_vsHand_{stat}"] = np.where(
            pa["opp_sp_throws"] == "L",
            pa[f"prior_L_{stat}"], pa[f"prior_R_{stat}"]).astype(float)
        # drop the L/R splits now to save memory
        pa = pa.drop(columns=[f"prior_L_{stat}", f"prior_R_{stat}"])

    # Derive rates (using prior_vsHand_*)
    safe_pa = np.where(pa["prior_vsHand_pa"] > 0, pa["prior_vsHand_pa"], np.nan)
    safe_ab = np.where(pa["prior_vsHand_ab"] > 0, pa["prior_vsHand_ab"], np.nan)
    obp_num = pa["prior_vsHand_h"] + pa["prior_vsHand_bb"] + pa["prior_vsHand_hbp"]
    obp_den = (pa["prior_vsHand_ab"] + pa["prior_vsHand_bb"]
                  + pa["prior_vsHand_hbp"] + pa["prior_vsHand_sf"])
    pa["career_obp_vs_oppSP"] = np.where(obp_den > 0, obp_num / obp_den, np.nan)
    pa["career_slg_vs_oppSP"] = pa["prior_vsHand_tb"] / safe_ab
    pa["career_ops_vs_oppSP"] = pa["career_obp_vs_oppSP"] + pa["career_slg_vs_oppSP"]
    pa["career_k_pct_vs_oppSP"] = pa["prior_vsHand_k"] / safe_pa
    pa["career_bb_pct_vs_oppSP"] = pa["prior_vsHand_bb"] / safe_pa
    pa["career_hr_rate_vs_oppSP"] = pa["prior_vsHand_hr"] / safe_pa
    pa["career_n_pa_vs_oppSP"] = pa["prior_vsHand_pa"]

    # ---- aggregate per (gamePk, team_id) starting 9 ----
    print("  aggregating per-game lineup splits ...", file=sys.stderr)
    starters = pa[pa["is_starter"]].copy()

    def _agg(grp: pd.DataFrame) -> pd.Series:
        well = grp[grp["career_n_pa_vs_oppSP"] >= MIN_PA_VALID]
        if len(well) >= 3:
            ops = float(well["career_ops_vs_oppSP"].mean())
            k_pct = float(well["career_k_pct_vs_oppSP"].mean())
            bb_pct = float(well["career_bb_pct_vs_oppSP"].mean())
            hr_rate = float(well["career_hr_rate_vs_oppSP"].mean())
            n_pa = float(well["career_n_pa_vs_oppSP"].mean())
        else:
            ops = k_pct = bb_pct = hr_rate = n_pa = np.nan
        return pd.Series({
            "lineup_career_ops_vs_oppSP": ops,
            "lineup_career_k_pct_vs_oppSP": k_pct,
            "lineup_career_bb_pct_vs_oppSP": bb_pct,
            "lineup_career_hr_rate_vs_oppSP": hr_rate,
            "lineup_career_n_pa_vs_oppSP": n_pa,
            "lineup_career_n_valid": len(well),
        })

    out = (starters
              .groupby(["gamePk", "team_id"], group_keys=False)
              .apply(_agg, include_groups=False)
              .reset_index())
    print(f"  {len(out):,} (gamePk, team_id) rows", file=sys.stderr)

    out.to_parquet(OUT_PATH, index=False)
    print(f"\nwrote {OUT_PATH}: {OUT_PATH.stat().st_size / 1024:.1f} KB",
            file=sys.stderr)
    print("\ncareer_splits feature summary:", file=sys.stderr)
    for c in ["lineup_career_ops_vs_oppSP",
                "lineup_career_k_pct_vs_oppSP",
                "lineup_career_bb_pct_vs_oppSP",
                "lineup_career_hr_rate_vs_oppSP",
                "lineup_career_n_pa_vs_oppSP",
                "lineup_career_n_valid"]:
        s = pd.to_numeric(out[c], errors="coerce")
        nn = s.notna().sum()
        print(f"  {c:36}  n={nn:>6}  mean={s.mean():.4f}  "
                f"std={s.std():.4f}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
