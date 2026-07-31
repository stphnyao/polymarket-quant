#!/usr/bin/env python3
"""Monte Carlo MC v2 prediction wrapper.

For each game in the PM-covered val slice:
  1. Read starting 9 from boxscores.json (the same lookup D11 used).
  2. Get each batter's prev-season PA rates (shrunken to league).
  3. Get home/away SP rates from prev-season pa_rates_pitcher.
  4. League-average bullpen aggregate (v2 simplification — bullpen-tier
     model is on the v3 roadmap).
  5. Apply park_factor_runs_3y for the game's venue.
  6. Run N_SIMS sims via mc_game_sim_v2.simulate_game (PA-weighted
     prior + park-factor-on-matchup-probs).
  7. Output P(home wins).

Output:
    data/historical/predictions_mc_v2.parquet
    columns: gamePk, game_date, season, p_mc_v2_raw, p_mc_v2_iso,
             p_mc_v2_blend, home_runs_mean, away_runs_mean,
             total_runs_mean, total_runs_std, park_factor, pm_p, y

Run:
    python3 mlb/scripts/predict_mc_v2.py
"""
from __future__ import annotations
import sys
import time
from pathlib import Path

import ijson
import numpy as np
import pandas as pd
from scipy.special import expit, logit
from sklearn.isotonic import IsotonicRegression
from sklearn.metrics import log_loss, roc_auc_score, brier_score_loss

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data" / "historical"
sys.path.insert(0, str(ROOT / "scripts"))
import mc_game_sim_v2 as mcs   # NEW v2 sim
import benter_seasonal_eval as ev

EPS = 1e-9
CAP = 0.90
OUTCOMES = ("K", "BB", "HBP", "single", "double", "triple", "HR", "out")
N_OUTCOMES = len(OUTCOMES)
N_SIMS = 1000

# Shrinkage prior: weight = n_pa / (n_pa + shrink_threshold). Higher
# threshold = more shrinkage toward league.
SHRINK_PA_BATTER = 200
SHRINK_PA_PITCHER = 300


def _shrink_to_league(player_probs: np.ndarray,
                          player_n_pa: int,
                          league_probs: np.ndarray,
                          shrink_threshold: int) -> np.ndarray:
    """Beta-binomial-style shrinkage."""
    weight = player_n_pa / (player_n_pa + shrink_threshold)
    return weight * player_probs + (1 - weight) * league_probs


def _stream_starting_lineups(box_path: Path) -> pd.DataFrame:
    """Read boxscores.json and yield (gamePk, side, batter_id, lineup_pos)
    for the starting 9 of each game. Same logic as predict_mc_d11."""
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
    print("=== MC sim v2 predictions ===", file=sys.stderr)

    # Val panel: PM-covered games
    g = ev._prep_dataframe()
    val = g[g["pm_p"].notna()].dropna(
        subset=["rolling_rs", "rolling_ra"]).copy()
    val["y"] = (val["rs"] > val["ra"]).astype(int)
    val = val.sort_values(["game_date", "gamePk"]).reset_index(drop=True)
    val["game_date"] = pd.to_datetime(val["game_date"])
    print(f"  val n = {len(val)}", file=sys.stderr)

    # PA rate tables
    bat_rates = pd.read_parquet(DATA / "pa_rates_batter.parquet")
    pit_rates = pd.read_parquet(DATA / "pa_rates_pitcher.parquet")
    print(f"  loaded PA rates: {len(bat_rates):,} batter rows, "
              f"{len(pit_rates):,} pitcher rows", file=sys.stderr)

    rate_cols = ["n_pa"] + [f"{o.lower()}_rate" for o in OUTCOMES]
    bat_dict = bat_rates.set_index(
        ["player_id", "season"])[rate_cols].to_dict(orient="index")
    pit_dict = pit_rates.set_index(
        ["player_id", "season"])[rate_cols].to_dict(orient="index")

    # PA-weighted league prior — one per season (v2 fix vs v1).
    # Pre-compute for each season we'll need (the season BEFORE each game).
    seasons_needed = sorted(val["season"].unique())
    lg_priors: dict[int, np.ndarray] = {}
    for s in seasons_needed:
        prev = s - 1
        try:
            lg_priors[prev] = mcs.pa_weighted_league_prior(prev, min_pa=100)
        except ValueError:
            print(f"  WARN: no PA-weighted prior for season {prev}",
                       file=sys.stderr)
    print(f"  PA-weighted league priors built for seasons "
              f"{sorted(lg_priors.keys())}", file=sys.stderr)

    # Park factor per gamePk
    parks = pd.read_parquet(DATA / "park_features.parquet")
    park_lookup = dict(zip(parks["gamePk"].astype(int),
                                    parks["park_factor_runs_3y"]))
    print(f"  park-factor lookup: {len(park_lookup):,} games",
              file=sys.stderr)

    # Boxscore lineups
    box_path = DATA / "boxscores.json"
    if not box_path.exists():
        print(f"FATAL: {box_path} missing", file=sys.stderr)
        return 2
    print(f"  streaming starting lineups from {box_path.name} "
              f"({box_path.stat().st_size/1e9:.1f} GB) ...", file=sys.stderr)
    t0 = time.time()
    starters = _stream_starting_lineups(box_path)
    print(f"  loaded {len(starters):,} starter rows across "
              f"{starters['gamePk'].nunique():,} games "
              f"in {time.time()-t0:.0f}s",
              file=sys.stderr)

    # Map (gamePk, side) → SP player_id via starter_features
    sf = pd.read_parquet(DATA / "starter_features.parquet",
                                  columns=["gamePk", "team_id", "sp_id"])
    sf["gamePk"] = sf["gamePk"].astype(int)
    sf["team_id"] = sf["team_id"].astype(int)
    g_meta = pd.read_parquet(DATA / "features.parquet",
                                          columns=["gamePk", "team_id", "is_home"])
    g_meta["gamePk"] = g_meta["gamePk"].astype(int)
    g_meta["team_id"] = g_meta["team_id"].astype(int)
    home_tm = g_meta[g_meta["is_home"] == 1][
        ["gamePk", "team_id"]].rename(columns={"team_id": "home_team_id"})
    away_tm = g_meta[g_meta["is_home"] == 0][
        ["gamePk", "team_id"]].rename(columns={"team_id": "away_team_id"})
    sp_home = sf.merge(home_tm, left_on=["gamePk", "team_id"],
                              right_on=["gamePk", "home_team_id"], how="inner")
    sp_home = sp_home[["gamePk", "sp_id"]].rename(
        columns={"sp_id": "sp_home_id"})
    sp_away = sf.merge(away_tm, left_on=["gamePk", "team_id"],
                              right_on=["gamePk", "away_team_id"], how="inner")
    sp_away = sp_away[["gamePk", "sp_id"]].rename(
        columns={"sp_id": "sp_away_id"})
    val = val.merge(sp_home, on="gamePk", how="left")
    val = val.merge(sp_away, on="gamePk", how="left")
    print(f"  SP coverage: home {val['sp_home_id'].notna().sum()}/{len(val)}, "
              f"away {val['sp_away_id'].notna().sum()}/{len(val)}",
              file=sys.stderr)

    # Pre-index lineups by (gamePk, side)
    lineups_by_game = {}
    for (gpk, side), sub in starters.groupby(["gamePk", "side"]):
        sub = sub.sort_values("lineup_pos")
        lineups_by_game[(int(gpk), side)] = list(
            sub["batter_id"].astype(int).values)

    def get_probs(player_id, season, table, default, shrink_threshold):
        """Look up prev-year rates with shrinkage."""
        row = table.get((player_id, season - 1))
        if row is None or row.get("n_pa", 0) < 10:
            return default
        probs = np.array([row[f"{o.lower()}_rate"] for o in OUTCOMES])
        n = row.get("n_pa", 0)
        return _shrink_to_league(probs, n, default, shrink_threshold)

    # ----- run sims -----
    n_games = len(val)
    p_mc = np.full(n_games, np.nan)
    hr_mean = np.full(n_games, np.nan)
    ar_mean = np.full(n_games, np.nan)
    total_std = np.full(n_games, np.nan)
    pf_used = np.full(n_games, np.nan)
    n_skipped = 0
    print(f"\n  starting sims (N_SIMS={N_SIMS} per game) ...", file=sys.stderr)
    t0 = time.time()
    for i, row in enumerate(val.itertuples(index=False)):
        gpk = int(row.gamePk)
        season = int(row.season)
        home_b = lineups_by_game.get((gpk, "home"))
        away_b = lineups_by_game.get((gpk, "away"))
        if (not home_b or not away_b
                or len(home_b) < 9 or len(away_b) < 9
                or pd.isna(row.sp_home_id) or pd.isna(row.sp_away_id)):
            n_skipped += 1
            continue
        lg_probs = lg_priors.get(season - 1)
        if lg_probs is None:
            lg_probs = lg_priors.get(season)
        if lg_probs is None:
            n_skipped += 1
            continue
        park_factor = float(park_lookup.get(gpk, 1.0) or 1.0)
        if not np.isfinite(park_factor) or park_factor <= 0:
            park_factor = 1.0
        pf_used[i] = park_factor

        home_lineup = np.array([
            get_probs(int(b), season, bat_dict, lg_probs, SHRINK_PA_BATTER)
            for b in home_b[:9]])
        away_lineup = np.array([
            get_probs(int(b), season, bat_dict, lg_probs, SHRINK_PA_BATTER)
            for b in away_b[:9]])
        sp_h = get_probs(int(row.sp_home_id), season, pit_dict,
                              lg_probs, SHRINK_PA_PITCHER)
        sp_a = get_probs(int(row.sp_away_id), season, pit_dict,
                              lg_probs, SHRINK_PA_PITCHER)
        # v2 keeps the league-avg BP simplification — bullpen-tier
        # model is on the v3 roadmap. Worth flagging that this is one
        # source of remaining mean-undershoot.
        bp_h = lg_probs.copy()
        bp_a = lg_probs.copy()

        sims = mcs.simulate_game(home_lineup, away_lineup,
                                          sp_h, sp_a, bp_h, bp_a,
                                          lg_probs,
                                          park_factor=park_factor,
                                          n_sims=N_SIMS, seed=42 + i)
        p_mc[i] = mcs.p_home_wins(sims)
        hr_mean[i] = sims[:, 0].mean()
        ar_mean[i] = sims[:, 1].mean()
        total_std[i] = (sims[:, 0] + sims[:, 1]).std()

        if (i + 1) % 200 == 0:
            elapsed = time.time() - t0
            rate = (i + 1) / elapsed
            eta_min = (n_games - i - 1) / rate / 60
            print(f"  {i+1}/{n_games}  ({rate:.0f} games/s, "
                      f"ETA {eta_min:.1f} min, skipped {n_skipped})",
                      file=sys.stderr)
    elapsed = time.time() - t0
    print(f"\n  done in {elapsed:.0f}s, skipped {n_skipped} games",
              file=sys.stderr)

    # ----- iso + α/γ (in-sample, will be CV'd separately) -----
    val["p_mc_v2_raw"] = p_mc
    val["home_runs_mean"] = hr_mean
    val["away_runs_mean"] = ar_mean
    val["total_runs_mean"] = hr_mean + ar_mean
    val["total_runs_std"] = total_std
    val["park_factor"] = pf_used
    valid = val["p_mc_v2_raw"].notna()
    y = val.loc[valid, "y"].values
    pm = val.loc[valid, "pm_p"].clip(EPS, 1 - EPS).values
    p_raw_valid = val.loc[valid, "p_mc_v2_raw"].values

    iso = IsotonicRegression(out_of_bounds="clip").fit(p_raw_valid, y)
    p_iso = np.clip(iso.predict(p_raw_valid), 1 - CAP, CAP)
    a, gm, a_lo, a_hi = ev.fit_alpha_gamma(p_iso, pm, y, n_bootstrap=200)
    p_blend = expit(a * logit(np.clip(p_iso, EPS, 1 - EPS))
                              + gm * logit(pm))

    print(f"\n=== MC v2 in-sample results on val (n={int(valid.sum())}) ===",
              file=sys.stderr)
    print(f"  raw P(home wins) mean: {p_raw_valid.mean():.4f}  "
              f"(actual: {y.mean():.4f})", file=sys.stderr)
    print(f"  total_runs mean across val: "
              f"{val.loc[valid, 'total_runs_mean'].mean():.2f}  "
              f"(actual ~9.0)", file=sys.stderr)
    print(f"  α = {a:+.3f}  γ = {gm:+.3f}  CI [{a_lo:+.3f}, {a_hi:+.3f}]",
              file=sys.stderr)
    print(f"  AUC raw:   {roc_auc_score(y, p_raw_valid):.4f}", file=sys.stderr)
    print(f"  AUC iso:   {roc_auc_score(y, p_iso):.4f}", file=sys.stderr)
    print(f"  AUC blend: {roc_auc_score(y, p_blend):.4f}", file=sys.stderr)
    print(f"  Brier blend:    {brier_score_loss(y, p_blend):.4f}",
              file=sys.stderr)
    print(f"  logloss blend:  {log_loss(y, p_blend):.4f}", file=sys.stderr)
    print(f"  market logloss: {log_loss(y, pm):.4f}", file=sys.stderr)

    val.loc[valid, "p_mc_v2_iso"] = p_iso
    val.loc[valid, "p_mc_v2_blend"] = p_blend
    out = val.loc[valid, [
        "gamePk", "game_date", "season",
        "p_mc_v2_raw", "p_mc_v2_iso", "p_mc_v2_blend",
        "home_runs_mean", "away_runs_mean",
        "total_runs_mean", "total_runs_std",
        "park_factor", "pm_p", "y",
    ]].copy()
    out_path = DATA / "predictions_mc_v2.parquet"
    out.to_parquet(out_path, index=False)
    print(f"\nwrote {out_path}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
