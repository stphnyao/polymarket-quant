#!/usr/bin/env python3
"""D11 Monte Carlo prediction wrapper.

For each game in the val slice:
  1. Look up home/away starting 9 batters from boxscores
  2. Get each batter's prev-season PA rates (with shrinkage if low PA)
  3. Get home/away SP rates from prev season
  4. Use league-average bullpen aggregate for both (v1 simplification)
  5. Run 1000 sims via mc_game_sim.simulate_game
  6. Output P(home wins)

Output:
    data/historical/predictions_mc_d11.parquet
    columns: gamePk, game_date, season, p_mc_raw, p_mc_iso, p_mc_blend,
             home_runs_mean, away_runs_mean, total_runs_mean
"""
from __future__ import annotations
import json
import sys
import time
from pathlib import Path

import ijson
import numpy as np
import pandas as pd
from scipy.special import expit, logit
from sklearn.isotonic import IsotonicRegression

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data" / "historical"
sys.path.insert(0, str(ROOT / "scripts"))
import mc_game_sim as mcs
import benter_seasonal_eval as ev

EPS = 1e-9
CAP = 0.90
OUTCOMES = ("K", "BB", "HBP", "single", "double", "triple", "HR", "out")
N_OUTCOMES = len(OUTCOMES)

# Shrinkage prior: for batters with PA < SHRINK_PA_THRESHOLD, blend
# toward league at full weight. Above, no shrinkage.
SHRINK_PA_BATTER = 200
SHRINK_PA_PITCHER = 300


def _to_probs(row, n_pa_col="n_pa", min_pa=10) -> np.ndarray:
    if row is None or row.get(n_pa_col, 0) < min_pa:
        return None
    return np.array([row[f"{o.lower()}_rate"] for o in OUTCOMES])


def _shrink_to_league(player_probs: np.ndarray,
                          player_n_pa: int,
                          league_probs: np.ndarray,
                          shrink_threshold: int) -> np.ndarray:
    """Beta-binomial-style shrinkage. weight = n_pa / (n_pa + shrink_threshold).
    Effective n_pa above threshold → mostly player; below → mostly league."""
    weight = player_n_pa / (player_n_pa + shrink_threshold)
    return weight * player_probs + (1 - weight) * league_probs


def _stream_starting_lineups(box_path: Path) -> pd.DataFrame:
    """Read boxscores.json and yield (gamePk, side, batter_id, batting_order)
    for the starting 9 of each game."""
    rows = []
    with box_path.open("rb") as f:
        for gpk, gobj in ijson.kvitems(f, ""):
            try:
                gpk_i = int(gpk)
            except (TypeError, ValueError):
                continue
            teams = (gobj or {}).get("teams") or {}
            for side in ("home", "away"):
                t = teams.get(side) or {}
                pl = t.get("players") or {}
                for _, p in pl.items():
                    bat_order = str(p.get("battingOrder") or "")
                    if not (len(bat_order) >= 3 and bat_order.endswith("00")
                              and bat_order != "0"):
                        continue
                    person = p.get("person") or {}
                    pid = person.get("id")
                    if pid is None: continue
                    rows.append({"gamePk": gpk_i, "side": side,
                                       "batter_id": int(pid),
                                       "lineup_pos": int(bat_order[:1] or 0)})
    return pd.DataFrame(rows)


def main() -> int:
    print("=== D11 Monte Carlo predictions ===", file=sys.stderr)

    # Load val (PM-covered games)
    g = ev._prep_dataframe()
    val = g[g["pm_p"].notna()].dropna(subset=["rolling_rs", "rolling_ra"]).copy()
    val["y"] = (val["rs"] > val["ra"]).astype(int)
    val = val.sort_values(["game_date", "gamePk"]).reset_index(drop=True)
    val["game_date"] = pd.to_datetime(val["game_date"])
    print(f"  val n = {len(val)}", file=sys.stderr)

    # Load PA-rate tables
    bat_rates = pd.read_parquet(DATA / "pa_rates_batter.parquet")
    pit_rates = pd.read_parquet(DATA / "pa_rates_pitcher.parquet")
    league_rates = pd.read_parquet(DATA / "pa_rates_league.parquet")
    print(f"  loaded PA rates: {len(bat_rates):,} batter rows, "
          f"{len(pit_rates):,} pitcher rows", file=sys.stderr)

    # Build lookup dicts: (player_id, season) → row
    rate_cols = ["n_pa"] + [f"{o.lower()}_rate" for o in OUTCOMES]
    bat_dict = bat_rates.set_index(["player_id", "season"])[rate_cols].to_dict(orient="index")
    pit_dict = pit_rates.set_index(["player_id", "season"])[rate_cols].to_dict(orient="index")
    lg_dict = league_rates.set_index("season")[
        [f"{o.lower()}_rate" for o in OUTCOMES]].to_dict(orient="index")

    # Get starting lineups from boxscores
    box_path = DATA / "boxscores.json"
    print(f"  streaming starting lineups from {box_path.name} "
          f"({box_path.stat().st_size/1e9:.1f} GB) ...", file=sys.stderr)
    starters = _stream_starting_lineups(box_path)
    print(f"  loaded {len(starters):,} starter rows across "
          f"{starters['gamePk'].nunique():,} games", file=sys.stderr)

    # Get SP IDs from starter_features.parquet
    sf = pd.read_parquet(DATA / "starter_features.parquet",
                              columns=["gamePk", "team_id", "sp_id"])
    sf["gamePk"] = sf["gamePk"].astype(int)
    sf["team_id"] = sf["team_id"].astype(int)
    # We need (gamePk, side) → sp_id where side = home/away
    # Lookup team_id per (gamePk, side) from val frame
    feat_cols = ev._prep_dataframe.__name__ if False else None  # not used
    g_meta = pd.read_parquet(DATA / "features.parquet",
                                  columns=["gamePk", "team_id", "is_home"])
    g_meta["gamePk"] = g_meta["gamePk"].astype(int)
    g_meta["team_id"] = g_meta["team_id"].astype(int)
    home_tm = g_meta[g_meta["is_home"] == 1][["gamePk", "team_id"]].rename(
        columns={"team_id": "home_team_id"})
    away_tm = g_meta[g_meta["is_home"] == 0][["gamePk", "team_id"]].rename(
        columns={"team_id": "away_team_id"})

    # Map (gamePk, side) → sp_id
    sp_home = sf.merge(home_tm, left_on=["gamePk", "team_id"],
                            right_on=["gamePk", "home_team_id"], how="inner")
    sp_home = sp_home[["gamePk", "sp_id"]].rename(columns={"sp_id": "sp_home_id"})
    sp_away = sf.merge(away_tm, left_on=["gamePk", "team_id"],
                            right_on=["gamePk", "away_team_id"], how="inner")
    sp_away = sp_away[["gamePk", "sp_id"]].rename(columns={"sp_id": "sp_away_id"})
    val = val.merge(sp_home, on="gamePk", how="left")
    val = val.merge(sp_away, on="gamePk", how="left")
    print(f"  SP coverage: home {val['sp_home_id'].notna().sum()}/{len(val)}, "
          f"away {val['sp_away_id'].notna().sum()}/{len(val)}",
          file=sys.stderr)

    # Pre-index starting lineups for fast lookup
    lineups_by_game = {}
    for (gpk, side), sub in starters.groupby(["gamePk", "side"]):
        sub = sub.sort_values("lineup_pos")
        lineups_by_game[(int(gpk), side)] = list(sub["batter_id"].astype(int).values)

    def get_probs(player_id, season, table, default, shrink_threshold):
        """Look up prev-year (season-1) rates with shrinkage. Falls back to
        league rates if player unknown."""
        row = table.get((player_id, season - 1))
        if row is None or row.get("n_pa", 0) < 10:
            return default
        probs = np.array([row[f"{o.lower()}_rate"] for o in OUTCOMES])
        n = row.get("n_pa", 0)
        return _shrink_to_league(probs, n, default, shrink_threshold)

    # Run sims
    n_games = len(val)
    p_mc = np.full(n_games, np.nan)
    hr_mean = np.full(n_games, np.nan)
    ar_mean = np.full(n_games, np.nan)
    n_skipped = 0
    t0 = time.time()
    for i, row in enumerate(val.itertuples(index=False)):
        gpk = int(row.gamePk)
        season = int(row.season)
        home_batters = lineups_by_game.get((gpk, "home"))
        away_batters = lineups_by_game.get((gpk, "away"))
        if not home_batters or not away_batters \
            or len(home_batters) < 9 or len(away_batters) < 9 \
            or pd.isna(row.sp_home_id) or pd.isna(row.sp_away_id):
            n_skipped += 1
            continue
        # Prev-season league rates
        lg_row = lg_dict.get(season - 1) or lg_dict.get(season)
        if lg_row is None:
            n_skipped += 1
            continue
        lg_probs = np.array([lg_row[f"{o.lower()}_rate"] for o in OUTCOMES])

        # Build lineups (9, 8)
        home_lineup = np.array([
            get_probs(int(b), season, bat_dict, lg_probs, SHRINK_PA_BATTER)
            for b in home_batters[:9]])
        away_lineup = np.array([
            get_probs(int(b), season, bat_dict, lg_probs, SHRINK_PA_BATTER)
            for b in away_batters[:9]])

        # SP probs
        sp_h = get_probs(int(row.sp_home_id), season, pit_dict, lg_probs,
                            SHRINK_PA_PITCHER)
        sp_a = get_probs(int(row.sp_away_id), season, pit_dict, lg_probs,
                            SHRINK_PA_PITCHER)
        # Bullpen aggregate: league average for v1 (we don't have per-team
        # BP aggregates in pa_rates format).
        bp_h = lg_probs.copy()
        bp_a = lg_probs.copy()

        sims = mcs.simulate_game(home_lineup, away_lineup, sp_h, sp_a,
                                       bp_h, bp_a, lg_probs, n_sims=500,
                                       seed=42 + i)
        p_mc[i] = mcs.p_home_wins(sims)
        hr_mean[i] = sims[:, 0].mean()
        ar_mean[i] = sims[:, 1].mean()
        if (i + 1) % 100 == 0:
            elapsed = time.time() - t0
            rate = (i + 1) / elapsed
            eta_min = (n_games - i - 1) / rate / 60
            print(f"  {i+1}/{n_games}  ({rate:.0f} games/s, "
                  f"ETA {eta_min:.1f} min, skipped {n_skipped})",
                  file=sys.stderr)
    print(f"\n  done in {time.time()-t0:.0f}s, skipped {n_skipped} games",
          file=sys.stderr)

    # Iso + α/γ on val (in-sample, like other ablations)
    val["p_mc_raw"] = p_mc
    val["home_runs_mean"] = hr_mean
    val["away_runs_mean"] = ar_mean
    valid = val["p_mc_raw"].notna()
    y = val.loc[valid, "y"].values
    pm = val.loc[valid, "pm_p"].clip(EPS, 1 - EPS).values
    p_raw_valid = val.loc[valid, "p_mc_raw"].values

    iso = IsotonicRegression(out_of_bounds="clip").fit(p_raw_valid, y)
    p_iso = np.clip(iso.predict(p_raw_valid), 1 - CAP, CAP)
    a, gm, a_lo, a_hi = ev.fit_alpha_gamma(p_iso, pm, y, n_bootstrap=200)
    p_blend = expit(a * logit(np.clip(p_iso, EPS, 1 - EPS))
                       + gm * logit(pm))

    print(f"\n=== D11 MC results on val (n={int(valid.sum())}) ===",
          file=sys.stderr)
    print(f"  raw P(home wins) mean: {p_raw_valid.mean():.4f}  "
          f"(actual: {y.mean():.4f})", file=sys.stderr)
    print(f"  α = {a:+.3f}  γ = {gm:+.3f}  CI [{a_lo:+.3f}, {a_hi:+.3f}]",
          file=sys.stderr)
    from sklearn.metrics import log_loss, roc_auc_score, brier_score_loss
    print(f"  AUC raw:   {roc_auc_score(y, p_raw_valid):.4f}", file=sys.stderr)
    print(f"  AUC iso:   {roc_auc_score(y, p_iso):.4f}", file=sys.stderr)
    print(f"  AUC blend: {roc_auc_score(y, p_blend):.4f}", file=sys.stderr)
    print(f"  Brier blend: {brier_score_loss(y, p_blend):.4f}",
          file=sys.stderr)
    print(f"  logloss blend: {log_loss(y, p_blend):.4f}", file=sys.stderr)
    print(f"  market logloss: {log_loss(y, pm):.4f}", file=sys.stderr)

    val.loc[valid, "p_mc_iso"] = p_iso
    val.loc[valid, "p_mc_blend"] = p_blend
    out_cols = ["gamePk", "game_date", "season", "p_mc_raw", "p_mc_iso",
                 "p_mc_blend", "home_runs_mean", "away_runs_mean",
                 "pm_p", "y"]
    out = val[out_cols].copy()
    out_path = DATA / "predictions_mc_d11.parquet"
    out.to_parquet(out_path, index=False)
    print(f"\nwrote {out_path}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
