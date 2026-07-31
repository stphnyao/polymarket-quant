#!/usr/bin/env python3
"""Kalman filter team-strength latent state for WNBA.

Mirrors mlb/scripts/build_kf_team.py with WNBA-tuned hyperparameters.
Each team has a scalar latent strength that evolves as a random walk
between games. Bigger process noise across season boundaries reflects
roster turnover from free agency, expansion drafts, and CBA changes.

Per game (home, away, margin = home_score - away_score):
    predicted = strength_home - strength_away + HCA
    innovation = observed_margin - predicted
    innovation_var = var_home + var_away + R
    K_home = var_home / innovation_var
    strength_home_post = strength_home + K_home * innovation
    strength_away_post = strength_away - K_away * innovation
    var_*_post = var_* * (1 - K_*)

Hyperparameters:
    Q_IN_SEASON  = 0.10    per-game process variance (NBA: 0.05, MLB: 0.005)
                            Higher than NBA — WNBA's 12-player rosters mean
                            single-player impact moves strength faster.
    Q_OFFSEASON  = 8.0     variance bump at season boundary (NBA: 5.0)
                            Bigger due to CBA reset + expansion drafts.
    R_MARGIN     = 165.0   per-game margin observation variance
                            (WNBA point margin std ≈ 12.8 → var ≈ 165)
                            Computed empirically from 2018-2024 games.
    HCA          = 3.5     home-court advantage in points (RotoWire 2026: ~4)
    INITIAL_VAR  = 25.0    std=5 — wide prior for unseen teams

LEAK CONTROL: pre-game state recorded BEFORE Kalman update for each game.

Output: wnba/data/historical/kf_team.parquet
"""
from __future__ import annotations

import sys
from collections import defaultdict
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data" / "historical"
IN_PATH = DATA / "games.parquet"
OUT = DATA / "kf_team.parquet"

Q_IN_SEASON = 0.10
Q_OFFSEASON = 8.0
R_MARGIN = 165.0
HCA = 3.5
INITIAL_MEAN = 0.0
INITIAL_VAR = 25.0


def _load_home_rows() -> list[dict]:
    """One row per game (home perspective) sorted chronologically.
    Includes opp_id and the margin to update the filter on."""
    g = pd.read_parquet(IN_PATH)
    home = g[g["is_home"] == 1].copy()
    home["margin"] = home["team_score"] - home["opp_score"]
    home = home[["game_date", "gamePk", "season", "team_id", "opp_id",
                      "team_abbr", "opp_abbr", "margin"]].copy()
    home["game_date"] = pd.to_datetime(home["game_date"])
    home = home.sort_values(["game_date", "gamePk"]).reset_index(drop=True)
    return home.to_dict("records")


def main() -> int:
    games = _load_home_rows()
    print(f"loaded {len(games)} home-row games", file=sys.stderr)

    state: dict[int, dict] = defaultdict(
        lambda: {"mean": INITIAL_MEAN, "var": INITIAL_VAR,
                    "last_seen_season": None})

    rows = []
    for g in games:
        sy = g["season"]
        ht, at = g["team_id"], g["opp_id"]

        # Pre-game process-noise step (in-season vs offseason)
        for tid in (ht, at):
            s = state[tid]
            if s["last_seen_season"] is None:
                pass  # first observation; keep prior
            elif s["last_seen_season"] != sy:
                s["var"] += Q_OFFSEASON
            else:
                s["var"] += Q_IN_SEASON
            s["last_seen_season"] = sy

        # Record PRE-game state for both teams (leak-free)
        rows.append({
            "gamePk": g["gamePk"], "team_id": ht,
            "team_abbr": g["team_abbr"], "is_home": 1,
            "kf_strength_pre": state[ht]["mean"],
            "kf_uncertainty_pre": state[ht]["var"],
        })
        rows.append({
            "gamePk": g["gamePk"], "team_id": at,
            "team_abbr": g["opp_abbr"], "is_home": 0,
            "kf_strength_pre": state[at]["mean"],
            "kf_uncertainty_pre": state[at]["var"],
        })

        # Kalman update — skip when margin is NaN (postponed or
        # not-yet-played games). The PRE-state was already recorded
        # above so today's predictions still get a valid value; we
        # just don't update with a missing observation. Without this
        # guard, a single NaN propagates the state to NaN forever.
        margin = g["margin"]
        if pd.isna(margin):
            continue
        # Subtract HCA before computing innovation — observed margin
        # includes HCA bonus but our latent is pure team strength
        m_h, v_h = state[ht]["mean"], state[ht]["var"]
        m_a, v_a = state[at]["mean"], state[at]["var"]
        predicted = m_h - m_a + HCA
        innovation = float(margin) - predicted
        S = v_h + v_a + R_MARGIN
        K_h = v_h / S
        K_a = v_a / S
        state[ht]["mean"] = m_h + K_h * innovation
        state[ht]["var"] = v_h * (1 - K_h)
        state[at]["mean"] = m_a - K_a * innovation
        state[at]["var"] = v_a * (1 - K_a)

    df = pd.DataFrame(rows)
    df["gamePk"] = df["gamePk"].astype(str)
    df.to_parquet(OUT, index=False)
    print(f"wrote {OUT}: {OUT.stat().st_size/1024:.1f} KB  "
              f"({len(df)} (game, team) rows)", file=sys.stderr)

    # Sanity: leaderboard
    final = (df.sort_values("gamePk")
                .groupby("team_abbr").last().reset_index()
                .sort_values("kf_strength_pre", ascending=False))
    print("\nTop 5 teams by KF strength (latest pre-game state):", file=sys.stderr)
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
    kf["gamePk"] = kf["gamePk"].astype(str)
    df = df.copy()
    df["gamePk"] = df["gamePk"].astype(str)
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
    out["kf_uncertainty_sum"] = (
        out["kf_uncertainty_team"] + out["kf_uncertainty_opp"])
    return out


if __name__ == "__main__":
    sys.exit(main())
