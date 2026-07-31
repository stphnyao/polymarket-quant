#!/usr/bin/env python3
"""Walk-forward per-player Elo + roster-weighted team rating.

For each game in chronological order (NOT series order — Elo updates
should reflect intra-series Fearless dynamics game by game):

  1. Look up current Elo for all 10 starters.
  2. Team-pre-game rating = mean of 5 starters' Elo.
  3. Expected p(blue wins) = 1 / (1 + 10^((R_red - R_blue) / SCALE)).
  4. Update each starter's Elo by K * (actual - expected).

Outputs:
  data/historical/player_elo.parquet  (per-game per-player snapshots)
  data/historical/series_elo.parquet  (per-series pre-Elo features
    joined to series.parquet — `team_elo_diff`, raw ratings, uncertainty,
    n_matches_min, etc.)

Run:
    python3 lol/scripts/build_player_rating.py
    python3 lol/scripts/build_player_rating.py --k 32 --scale 400
"""

from __future__ import annotations

import argparse
import sys
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from statistics import pvariance

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data" / "historical"
LOG_PATH = DATA / "build_player_elo.log"

K_DEFAULT = 32.0
SCALE_DEFAULT = 400.0
INITIAL_ELO = 1500.0


def log(msg: str) -> None:
    line = f"{datetime.now(timezone.utc).isoformat(timespec='seconds')} {msg}"
    print(line, flush=True)
    with LOG_PATH.open("a") as f:
        f.write(line + "\n")


def run_elo(games: pd.DataFrame, *, k: float, scale: float) -> pd.DataFrame:
    """Walk forward and emit per-game player-Elo snapshots."""
    games = games.sort_values(["date", "gameid"]).reset_index(drop=True)

    rating: dict[str, float] = defaultdict(lambda: INITIAL_ELO)
    n_games: dict[str, int] = defaultdict(int)

    snaps: list[dict] = []
    for i, g in games.iterrows():
        starters_blue = g["blue_starters"]
        starters_red = g["red_starters"]
        if not isinstance(starters_blue, (list, np.ndarray)) or len(starters_blue) != 5:
            continue
        if not isinstance(starters_red, (list, np.ndarray)) or len(starters_red) != 5:
            continue

        blue_pre = [rating[p] for p in starters_blue]
        red_pre = [rating[p] for p in starters_red]
        blue_team_pre = float(np.mean(blue_pre))
        red_team_pre = float(np.mean(red_pre))
        blue_n = min(n_games[p] for p in starters_blue)
        red_n = min(n_games[p] for p in starters_red)

        # Expected p(blue wins)
        exp_blue = 1.0 / (1.0 + 10 ** ((red_team_pre - blue_team_pre) / scale))
        actual_blue = 1.0 if g["blue_result"] == 1 else 0.0
        delta_blue = k * (actual_blue - exp_blue)
        delta_red = -delta_blue  # zero-sum at team level

        snaps.append({
            "gameid": g["gameid"],
            "date": g["date"],
            "blue_team_elo_pre": blue_team_pre,
            "red_team_elo_pre": red_team_pre,
            "blue_team_elo_var": float(pvariance(blue_pre)) if len(blue_pre) > 1 else 0.0,
            "red_team_elo_var": float(pvariance(red_pre)) if len(red_pre) > 1 else 0.0,
            "blue_n_games_min": int(blue_n),
            "red_n_games_min": int(red_n),
            "expected_blue": exp_blue,
        })

        # Apply update (per-player K, even distribution).
        for p in starters_blue:
            rating[p] += delta_blue
            n_games[p] += 1
        for p in starters_red:
            rating[p] += delta_red
            n_games[p] += 1

        if (i + 1) % 5000 == 0:
            log(f"  processed {i + 1:,} games  unique players={len(rating):,}")

    out = pd.DataFrame(snaps)
    log(f"  final: {len(rating):,} unique players rated; "
        f"max={max(rating.values()):.0f}  min={min(rating.values()):.0f}  "
        f"games_processed={len(out):,}")
    return out


def join_to_series(series: pd.DataFrame, elo: pd.DataFrame,
                   games_clean: pd.DataFrame) -> pd.DataFrame:
    """Pre-series Elo = Elo entering game 1 of each series, mapped to
    canonical (team_a, team_b) ordering."""
    # Find game-1 of each series. We already grouped, so first game per
    # series (smallest date_day + game_num) carries pre-Elo.
    g = games_clean.copy()
    g["date_day"] = pd.to_datetime(g["date"]).dt.normalize()
    g["team_lo"] = g[["blue_teamid", "red_teamid"]].min(axis=1)
    g["team_hi"] = g[["blue_teamid", "red_teamid"]].max(axis=1)
    g["series_key"] = (
        g["date_day"].dt.strftime("%Y-%m-%d")
        + "|" + g["league"].astype(str)
        + "|" + g["team_lo"]
        + "|" + g["team_hi"]
    )
    g = g.sort_values(["series_key", "date", "game_num"])
    g1 = g.groupby("series_key", sort=False).head(1).copy()
    g1 = g1.merge(elo, on="gameid", how="left")

    # Canonical re-map: which side held team_a (the canonical-low team).
    g1["a_is_blue"] = (g1["blue_teamid"] == g1["team_lo"])
    g1["team_a_elo"] = np.where(g1["a_is_blue"], g1["blue_team_elo_pre"], g1["red_team_elo_pre"])
    g1["team_b_elo"] = np.where(g1["a_is_blue"], g1["red_team_elo_pre"], g1["blue_team_elo_pre"])
    g1["team_a_elo_var"] = np.where(g1["a_is_blue"], g1["blue_team_elo_var"], g1["red_team_elo_var"])
    g1["team_b_elo_var"] = np.where(g1["a_is_blue"], g1["red_team_elo_var"], g1["blue_team_elo_var"])
    g1["team_a_n_games_min"] = np.where(g1["a_is_blue"], g1["blue_n_games_min"], g1["red_n_games_min"])
    g1["team_b_n_games_min"] = np.where(g1["a_is_blue"], g1["red_n_games_min"], g1["blue_n_games_min"])
    g1["team_elo_diff"] = g1["team_a_elo"] - g1["team_b_elo"]

    keep = [
        "series_key", "team_a_elo", "team_b_elo", "team_elo_diff",
        "team_a_elo_var", "team_b_elo_var",
        "team_a_n_games_min", "team_b_n_games_min",
    ]
    g1_compact = g1[keep].rename(columns={"series_key": "series_id"})

    merged = series.merge(g1_compact, on="series_id", how="left")
    n_missing = merged["team_a_elo"].isna().sum()
    log(f"  joined to series: {len(merged):,} rows  missing_elo={n_missing}")
    return merged


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--k", type=float, default=K_DEFAULT)
    ap.add_argument("--scale", type=float, default=SCALE_DEFAULT)
    args = ap.parse_args()

    log(f"=== build_player_rating START k={args.k} scale={args.scale} ===")

    games = pd.read_parquet(DATA / "oe_games_clean.parquet")
    series = pd.read_parquet(DATA / "series.parquet")
    log(f"loaded {len(games):,} games  {len(series):,} series")

    log("running Elo walk-forward...")
    elo = run_elo(games, k=args.k, scale=args.scale)
    elo_out = DATA / "player_elo.parquet"
    elo.to_parquet(elo_out, index=False)
    log(f"wrote {elo_out.name}")

    log("joining pre-series Elo to canonical series rows...")
    enriched = join_to_series(series, elo, games)
    out = DATA / "series_elo.parquet"
    enriched.to_parquet(out, index=False)
    log(f"wrote {out.name}")

    # Quick sanity report.
    rated = enriched.dropna(subset=["team_elo_diff"])
    if len(rated) > 0:
        rated = rated.copy()
        rated["pred_a"] = 1.0 / (1.0 + 10 ** (-rated["team_elo_diff"] / args.scale))
        # Hit rate of Elo favorite, on the post-2024 slice (where rosters stabilize).
        recent = rated[rated["date"] >= "2024-01-01"]
        if len(recent) > 0:
            pred_winner_a = (recent["pred_a"] >= 0.5).astype(int)
            hit = (pred_winner_a == recent["won_by_team_a"]).mean()
            log(f"  sanity: Elo-favorite hit rate (2024+, n={len(recent):,}): {hit:.3f}")

    log("=== build_player_rating DONE ===")
    return 0


if __name__ == "__main__":
    sys.exit(main())
