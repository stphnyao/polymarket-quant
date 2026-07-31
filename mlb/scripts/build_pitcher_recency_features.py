#!/usr/bin/env python3
"""Pitcher recency features (Option A: SIERA-style + Option B: Bayesian shrunk).

Address the "underdog starter has a career game" failure mode (e.g., Jose
Soriano's historic April 2026). Two complementary approaches:

  Option A — TIGHT-WINDOW SIERA-style features (last 3 starts in-season)
    - sp_recent_era_l3            : ERA over last 3 prior starts
    - sp_recent_kbb_per_bf_l3     : K% − BB% over last 3 prior starts
                                     (FIP/SIERA's most predictive component)
    - sp_recent_kpct_l3            : K% alone (orthogonal signal)
    - sp_recent_n_starts_l3        : how many actual prior starts contributed
                                     (capped at 3; flags small-sample noise)

  Option B — BAYESIAN-SHRUNK current-season metrics (regularized to
  league mean)
    - sp_shrunk_era                : current-season ERA shrunk toward 4.20
    - sp_shrunk_kbb_per_bf         : current-season K-BB% shrunk toward 0.15
    Shrinkage: weight_prior = α / (α + bf_so_far)
               where α = 50 (≈ 2 typical starts worth)
    For early-season tiny samples, shrinkage pulls toward league mean
    (avoiding the "rookie with one good start = 0.00 ERA" artifact).
    For mid/late season with many BF, shrinkage gives the actual rate.

Both approaches use ONLY prior starts within the same season (leak-free).
Same-season-only because pitcher year-over-year correlation was already
in canonical via Statcast prev-year (sp_prev_year_xera, etc.).

Output: mlb/data/historical/pitcher_recency_features.parquet
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data" / "historical"
OUT_PATH = DATA / "pitcher_recency_features.parquet"

# League means as priors for Bayesian shrinkage
LEAGUE_ERA = 4.20
LEAGUE_KBB_PER_BF = 0.150  # K% - BB% ≈ 0.225 - 0.075
LEAGUE_KPCT = 0.225

ALPHA_SHRUNK = 50.0  # ≈ 2 starts worth of BF


def _to_int(x, d=0):
    if x is None:
        return d
    try:
        return int(x)
    except (TypeError, ValueError):
        return d


def main() -> int:
    # We need per-(starter, game) line data. The starter_features.parquet
    # already extracted this from boxscores.json. Reuse it.
    sf_path = DATA / "starter_features.parquet"
    if not sf_path.exists():
        print("ERROR: starter_features.parquet not found. Run "
              "build_starter_features.py first.", file=sys.stderr)
        return 1
    # We need access to the underlying per-game starter line (g_ip_outs,
    # g_er, g_k, g_bb, g_bf). build_starter_features.py outputs only
    # cumulative pre-game stats, not raw per-game lines. So we need to
    # re-stream the boxscores OR use the raw box_cache.
    # Simpler: re-stream boxscores once, just collect per-(starter, game).
    import ijson

    box_path = DATA / "boxscores.json"
    if not box_path.exists():
        print(f"ERROR: {box_path} not found", file=sys.stderr)
        return 1

    print(f"streaming {box_path} ({box_path.stat().st_size / 1e9:.1f} GB) ...",
          file=sys.stderr, flush=True)
    rows = []
    n = 0
    with box_path.open("rb") as f:
        for pk, v in ijson.kvitems(f, ""):
            if not v or "teams" not in v:
                continue
            for side in ("home", "away"):
                t = v["teams"].get(side) or {}
                team = t.get("team") or {}
                team_id = team.get("id")
                pitchers = t.get("pitchers") or []
                if not pitchers or not team_id:
                    continue
                sp_id = pitchers[0]
                pdata = (t.get("players") or {}).get(f"ID{sp_id}") or {}
                game = (pdata.get("stats") or {}).get("pitching") or {}
                if not game.get("gamesStarted"):
                    continue
                # IP -> outs
                ip_str = str(game.get("inningsPitched") or "0")
                if "." in ip_str:
                    whole, frac = ip_str.split(".", 1)
                    try:
                        outs = int(whole) * 3 + int(frac[:1])
                    except ValueError:
                        outs = 0
                else:
                    try:
                        outs = int(ip_str) * 3
                    except ValueError:
                        outs = 0
                rows.append({
                    "gamePk": int(pk),
                    "team_id": team_id,
                    "sp_id": sp_id,
                    "g_ip_outs": outs,
                    "g_er": _to_int(game.get("earnedRuns")),
                    "g_k": _to_int(game.get("strikeOuts")),
                    "g_bb": _to_int(game.get("baseOnBalls")),
                    "g_bf": _to_int(game.get("battersFaced")),
                })
            n += 1
            if n % 5000 == 0:
                print(f"  {n} games streamed", file=sys.stderr, flush=True)
    print(f"  {n} total games", file=sys.stderr)

    sl = pd.DataFrame(rows)
    feat = pd.read_parquet(DATA / "features.parquet")
    dates = feat[["gamePk", "game_date"]].drop_duplicates()
    sl = sl.merge(dates, on="gamePk", how="inner")
    sl["season"] = pd.to_datetime(sl["game_date"]).dt.year
    sl = sl.sort_values(["sp_id", "season", "game_date", "gamePk"]).reset_index(drop=True)

    # =========================================================================
    # Option A — last-3-start window (rolling, shifted to be leak-free)
    # =========================================================================
    grp = sl.groupby(["sp_id", "season"])
    window = 3
    for col in ["g_ip_outs", "g_er", "g_k", "g_bb", "g_bf"]:
        # rolling sum on shifted values: sum of last `window` starts
        # STRICTLY before this row
        sl[f"prior_{col}_l{window}"] = (
            grp[col]
              .transform(lambda s: s.shift(1).rolling(window=window,
                                                       min_periods=1).sum()))
    sl["prior_n_starts_l3"] = grp.cumcount().clip(upper=window)

    # Compute rates from rolling sums
    sl["sp_recent_era_l3"] = (
        sl["prior_g_er_l3"] * 27.0 /
        sl["prior_g_ip_outs_l3"].replace(0, np.nan))
    sl["sp_recent_kbb_per_bf_l3"] = (
        (sl["prior_g_k_l3"] - sl["prior_g_bb_l3"]) /
        sl["prior_g_bf_l3"].replace(0, np.nan))
    sl["sp_recent_kpct_l3"] = (
        sl["prior_g_k_l3"] / sl["prior_g_bf_l3"].replace(0, np.nan))
    sl["sp_recent_n_starts_l3"] = sl["prior_n_starts_l3"]

    # T4.18 — opener detection: avg IP per start over last 3. Low value
    # (< 3 IP) flags openers / bullpen games where the starter is being
    # used out of role.
    sl["sp_avg_ip_l3"] = (
        sl["prior_g_ip_outs_l3"] /
        sl["prior_n_starts_l3"].replace(0, np.nan) / 3.0)

    # =========================================================================
    # Option B — Bayesian-shrunk current-season cumulative stats
    # =========================================================================
    # Cumulative pre-game ER, K, BB, BF, IP for the season
    for col in ["g_ip_outs", "g_er", "g_k", "g_bb", "g_bf"]:
        sl[f"season_pre_{col}"] = grp[col].transform(
            lambda s: s.shift(1).cumsum().fillna(0))
    sl["season_pre_n_starts"] = grp.cumcount()

    # Shrunk ERA: weight_prior = α / (α + season_pre_bf)
    bf = sl["season_pre_g_bf"]
    weight_prior = ALPHA_SHRUNK / (ALPHA_SHRUNK + bf)
    raw_era = sl["season_pre_g_er"] * 27.0 / sl["season_pre_g_ip_outs"].replace(0, np.nan)
    sl["sp_shrunk_era"] = (
        weight_prior * LEAGUE_ERA + (1 - weight_prior) * raw_era.fillna(LEAGUE_ERA))

    # Shrunk K-BB%
    raw_kbb = (sl["season_pre_g_k"] - sl["season_pre_g_bb"]) / bf.replace(0, np.nan)
    sl["sp_shrunk_kbb_per_bf"] = (
        weight_prior * LEAGUE_KBB_PER_BF + (1 - weight_prior) * raw_kbb.fillna(LEAGUE_KBB_PER_BF))

    # Shrunk K%
    raw_k = sl["season_pre_g_k"] / bf.replace(0, np.nan)
    sl["sp_shrunk_kpct"] = (
        weight_prior * LEAGUE_KPCT + (1 - weight_prior) * raw_k.fillna(LEAGUE_KPCT))

    # =========================================================================
    # Output
    # =========================================================================
    keep = ["gamePk", "team_id",
            "sp_recent_era_l3", "sp_recent_kbb_per_bf_l3",
            "sp_recent_kpct_l3", "sp_recent_n_starts_l3",
            "sp_avg_ip_l3",
            "sp_shrunk_era", "sp_shrunk_kbb_per_bf", "sp_shrunk_kpct",
            "season_pre_n_starts"]
    out = sl[keep].copy()
    out = out.rename(columns={"season_pre_n_starts": "sp_season_n_starts"})
    # Coerce float64
    for c in keep[2:]:
        c = c if c != "season_pre_n_starts" else "sp_season_n_starts"
        if c in out.columns:
            out[c] = pd.to_numeric(out[c], errors="coerce").astype("float64")
    out.to_parquet(OUT_PATH, index=False)
    print(f"\nwrote {OUT_PATH}: {len(out)} rows", file=sys.stderr)

    print(f"\nfeature distributions (filter sp_recent_n_starts_l3 >= 2):",
          file=sys.stderr)
    fil = out[out["sp_recent_n_starts_l3"] >= 2]
    for c in ["sp_recent_era_l3", "sp_recent_kbb_per_bf_l3", "sp_recent_kpct_l3",
              "sp_shrunk_era", "sp_shrunk_kbb_per_bf", "sp_shrunk_kpct"]:
        s = fil[c]
        print(f"  {c:<32} mean={s.mean():.3f}  std={s.std():.3f}  "
              f"NaN={s.isna().sum()}", file=sys.stderr)

    return 0


def add_pitcher_recency_features(df: pd.DataFrame) -> pd.DataFrame:
    if not OUT_PATH.exists():
        cols = ("sp_recent_era_l3", "sp_recent_kbb_per_bf_l3",
                "sp_recent_kpct_l3", "sp_recent_n_starts_l3",
                "sp_shrunk_era", "sp_shrunk_kbb_per_bf", "sp_shrunk_kpct",
                "sp_season_n_starts")
        out = df.copy()
        for c in cols:
            out[c] = float("nan")
            out[f"opp_{c}"] = float("nan")
        return out
    pr = pd.read_parquet(OUT_PATH)
    team_view = pr
    opp_view = pr.rename(columns={"team_id": "opp_id",
                                   **{c: f"opp_{c}" for c in pr.columns
                                      if c not in ("gamePk", "team_id")}})
    out = df.merge(team_view, on=["gamePk", "team_id"], how="left")
    out = out.merge(opp_view, on=["gamePk", "opp_id"], how="left")
    return out


if __name__ == "__main__":
    sys.exit(main())
