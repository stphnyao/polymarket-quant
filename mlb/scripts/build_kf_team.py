#!/usr/bin/env python3
"""Kalman filter team-strength latent state for MLB.

Mirrors nba/scripts/build_kf_features.py with MLB-tuned hyperparameters.
Each team has a scalar latent strength that evolves as a random walk
between games, with bigger process noise across season boundaries
(trades, free agency, draft).

Per game (home, away, run_diff):
    predicted = strength_home - strength_away
    innovation = observed_run_diff - predicted
    innovation_var = var_home + var_away + R
    K_home = var_home / innovation_var
    strength_home_post = strength_home + K_home * innovation
    strength_away_post = strength_away - K_away * innovation
    var_*_post = var_* * (1 - K_*)

Hyperparameters (vs NBA in parens):
    Q_IN_SEASON  = 0.005   per-game variance during season (NBA: 0.05)
    Q_OFFSEASON  = 0.5     variance bump at season boundary (NBA: 5.0)
    R_RUNDIFF    = 20.4    empirical per-game run-diff variance (NBA R=196)
    INITIAL_VAR  = 4.0     std=2.0 (NBA: 25, std=5)

Q/R ratio matches NBA's (≈0.00025). Run-diff scale is ~12× smaller than NBA
margin, so Q values scale down accordingly.

LEAK CONTROL: state is updated AFTER observing the game. Pre-game lookup
(by gamePk + team) returns the strictly-prior state. Filter runs once
chronologically; each game's recorded pre-game state is leak-free.

Output: mlb/data/historical/kf_team.parquet
"""

from __future__ import annotations

import json
import sys
from collections import defaultdict
from datetime import date as date_cls
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data" / "historical"
OUT = DATA / "kf_team.parquet"

Q_IN_SEASON = 0.005
Q_OFFSEASON = 0.5
R_RUNDIFF = 20.4
INITIAL_MEAN = 0.0
INITIAL_VAR = 4.0


def _load_games() -> list[dict]:
    """Load (date, gamePk, home_team_id, away_team_id, run_diff) tuples
    from the cached features.parquet (which already filtered to FINAL +
    regular-season + 30-team allowlist + dedup'd postponements)."""
    g = pd.read_parquet(DATA / "features.parquet")
    home = g[g["is_home"] == 1].copy()
    home = home[["game_date", "gamePk", "team_id", "opp_id", "team_abbr",
                 "opp_abbr", "rs", "ra"]].copy()
    home["run_diff"] = home["rs"] - home["ra"]
    home = home.sort_values(["game_date", "gamePk"]).reset_index(drop=True)
    return home.to_dict("records")


def main() -> int:
    games = _load_games()
    print(f"loaded {len(games)} games", file=sys.stderr)

    state: dict[int, dict[str, float]] = defaultdict(
        lambda: {"mean": INITIAL_MEAN, "var": INITIAL_VAR,
                 "last_seen_season": None})

    rows = []
    for g in games:
        d = g["game_date"]
        sy = d.year if hasattr(d, "year") else int(str(d)[:4])
        ha, aa = g["team_id"], g["opp_id"]

        # Pre-game process-noise step
        for tid in (ha, aa):
            s = state[tid]
            if s["last_seen_season"] is None:
                pass  # first observation; keep prior
            elif s["last_seen_season"] != sy:
                s["var"] += Q_OFFSEASON
            else:
                s["var"] += Q_IN_SEASON
            s["last_seen_season"] = sy

        # Record PRE-game state for both teams
        rows.append({
            "gamePk": g["gamePk"], "team_id": ha,
            "team_abbr": g["team_abbr"], "is_home": 1,
            "kf_strength_pre": state[ha]["mean"],
            "kf_uncertainty_pre": state[ha]["var"],
        })
        rows.append({
            "gamePk": g["gamePk"], "team_id": aa,
            "team_abbr": g["opp_abbr"], "is_home": 0,
            "kf_strength_pre": state[aa]["mean"],
            "kf_uncertainty_pre": state[aa]["var"],
        })

        # Kalman update
        m_h, v_h = state[ha]["mean"], state[ha]["var"]
        m_a, v_a = state[aa]["mean"], state[aa]["var"]
        predicted = m_h - m_a
        innovation = float(g["run_diff"]) - predicted
        S = v_h + v_a + R_RUNDIFF
        K_h = v_h / S
        K_a = v_a / S
        state[ha]["mean"] = m_h + K_h * innovation
        state[ha]["var"] = v_h * (1 - K_h)
        state[aa]["mean"] = m_a - K_a * innovation
        state[aa]["var"] = v_a * (1 - K_a)

    df = pd.DataFrame(rows)
    df["gamePk"] = df["gamePk"].astype(int)
    df.to_parquet(OUT, index=False)
    print(f"wrote {OUT}: {OUT.stat().st_size/1024:.1f} KB  "
          f"({len(df)} (game, team) rows)", file=sys.stderr)

    # Sanity print
    final = (df.sort_values("gamePk")
               .groupby("team_abbr").last().reset_index()
               .sort_values("kf_strength_pre", ascending=False))
    print("\nTop 5 teams by KF strength (latest pre-game state):",
          file=sys.stderr)
    for _, r in final.head(5).iterrows():
        print(f"  {r['team_abbr']:<5} strength={r['kf_strength_pre']:+.3f}  "
              f"unc={r['kf_uncertainty_pre']:.3f}", file=sys.stderr)
    print("\nBottom 5:", file=sys.stderr)
    for _, r in final.tail(5).iterrows():
        print(f"  {r['team_abbr']:<5} strength={r['kf_strength_pre']:+.3f}  "
              f"unc={r['kf_uncertainty_pre']:.3f}", file=sys.stderr)
    return 0


def add_kf_features(df: pd.DataFrame) -> pd.DataFrame:
    """Merge kf_team.parquet onto a feature DataFrame keyed on (gamePk,
    team_id) and (gamePk, opp_id). Adds:
        kf_strength_team / kf_strength_opp / kf_strength_diff
        kf_uncertainty_team / kf_uncertainty_opp / kf_uncertainty_sum
    """
    if not OUT.exists():
        out = df.copy()
        for c in ("kf_strength_team", "kf_strength_opp", "kf_strength_diff",
                  "kf_uncertainty_team", "kf_uncertainty_opp",
                  "kf_uncertainty_sum"):
            out[c] = 0.0
        return out
    kf = pd.read_parquet(OUT)
    team_view = kf[["gamePk", "team_id", "kf_strength_pre",
                    "kf_uncertainty_pre"]].rename(columns={
        "kf_strength_pre": "kf_strength_team",
        "kf_uncertainty_pre": "kf_uncertainty_team",
    })
    opp_view = kf[["gamePk", "team_id", "kf_strength_pre",
                   "kf_uncertainty_pre"]].rename(columns={
        "team_id": "opp_id",
        "kf_strength_pre": "kf_strength_opp",
        "kf_uncertainty_pre": "kf_uncertainty_opp",
    })
    out = df.merge(team_view, on=["gamePk", "team_id"], how="left")
    out = out.merge(opp_view, on=["gamePk", "opp_id"], how="left")
    out["kf_strength_diff"] = out["kf_strength_team"] - out["kf_strength_opp"]
    out["kf_uncertainty_sum"] = out["kf_uncertainty_team"] + out["kf_uncertainty_opp"]
    return out


if __name__ == "__main__":
    sys.exit(main())
