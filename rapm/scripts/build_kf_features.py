#!/usr/bin/env python3
"""Kalman filter team-strength latent state (C.16 from EXPERIMENTS_ROADMAP).

Replaces (or supplements) prev_net_rating + rolling-margin features with one
principled state-space estimator. Each team has a scalar latent strength
that evolves as a random walk between games, with bigger process noise in
the offseason (captures trades / draft).

Per game (home, away, margin):
    predicted = strength_home - strength_away
    innovation = observed_margin - predicted
    innovation_var = var_home + var_away + R
    K_home = var_home / innovation_var
    strength_home_post = strength_home + K_home * innovation
    var_home_post = var_home * (1 - K_home)
    (and similar for away, with sign flip on K)

Hyperparameters:
    Q_in_season  : per-game process variance during the season (~0.05)
    Q_offseason  : variance injected at season boundary (~5.0)
    R            : single-game observation noise (margin std ~14, R = 14² ≈ 196)
    initial_var  : uninformative prior (~25 = std 5)

Outputs per (date, team):
    kf_strength      — point estimate of team's strength
    kf_uncertainty   — posterior variance (confidence proxy)

Used downstream:
    kf_strength_diff      = home_strength − away_strength
    kf_uncertainty_sum    = home_var + away_var
    kf_strength_team / kf_strength_opp (raw values)

LEAK CONTROL: state is updated AFTER observing the game. Lookup by date
strictly less than the row's game_date returns the pre-game state. The
build runs sequentially over games chronologically — for game G, both
teams' states reflect only games strictly before G. So even though the
full filter is run end-to-end once, each game's recorded pre-game state
is leak-free.
"""

from __future__ import annotations

import json
import sys
from collections import defaultdict
from datetime import date as date_cls
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data" / "historical"
OUT = DATA / "kf_features.parquet"

# Hyperparameters — picked from first principles + light tuning
Q_IN_SEASON = 0.05  # per-game variance during the season
Q_OFFSEASON = 5.0   # variance jumped at season boundary
R_MARGIN = 196.0    # single-game margin observation noise (std ~14)
INITIAL_MEAN = 0.0
INITIAL_VAR = 25.0


def _season_year(d) -> int:
    return d.year if d.month >= 10 else d.year - 1


def _load_games() -> list[dict]:
    """Load all FINAL games from scoreboards.json, sorted by date."""
    sb = json.loads((DATA / "scoreboards.json").read_text())
    games = []
    for date_str, events in sb.items():
        try:
            d = date_cls.fromisoformat(date_str)
        except ValueError:
            continue
        for ev in events or []:
            comp = (ev.get("competitions") or [{}])[0]
            status = (comp.get("status") or {}).get("type", {}).get("name")
            if status != "STATUS_FINAL":
                continue
            home = next((c for c in comp.get("competitors", [])
                         if c.get("homeAway") == "home"), None)
            away = next((c for c in comp.get("competitors", [])
                         if c.get("homeAway") == "away"), None)
            if not (home and away):
                continue
            try:
                hs = int(home.get("score") or 0)
                as_ = int(away.get("score") or 0)
            except (TypeError, ValueError):
                continue
            ha = (home.get("team") or {}).get("abbreviation")
            aa = (away.get("team") or {}).get("abbreviation")
            gid = str(ev.get("id"))
            if not (ha and aa) or hs == as_:
                continue
            games.append({
                "date": d, "gid": gid,
                "home": ha, "away": aa,
                "margin": hs - as_,  # home - away (matches our convention)
            })
    games.sort(key=lambda g: (g["date"], g["gid"]))
    return games


def main() -> int:
    games = _load_games()
    print(f"loaded {len(games)} FINAL games", file=sys.stderr)

    state: dict[str, dict[str, float]] = defaultdict(
        lambda: {"mean": INITIAL_MEAN, "var": INITIAL_VAR,
                 "last_seen_date": None, "last_seen_season": None})

    rows = []
    for g in games:
        d = g["date"]
        sy = _season_year(d)
        ha, aa = g["home"], g["away"]

        # Process noise: pre-game step. Inflate at season boundary.
        for team in (ha, aa):
            s = state[team]
            if s["last_seen_season"] is None:
                pass  # first observation — keep INITIAL prior
            elif s["last_seen_season"] != sy:
                s["var"] += Q_OFFSEASON
            else:
                s["var"] += Q_IN_SEASON
            s["last_seen_date"] = d
            s["last_seen_season"] = sy

        # Record PRE-game state for each team (what we'd see at prediction time)
        rows.append({
            "date": d, "gid": g["gid"],
            "team": ha,
            "is_home": 1,
            "kf_strength_pre": state[ha]["mean"],
            "kf_uncertainty_pre": state[ha]["var"],
        })
        rows.append({
            "date": d, "gid": g["gid"],
            "team": aa,
            "is_home": 0,
            "kf_strength_pre": state[aa]["mean"],
            "kf_uncertainty_pre": state[aa]["var"],
        })

        # Kalman update with this game's margin
        m_h = state[ha]["mean"]; v_h = state[ha]["var"]
        m_a = state[aa]["mean"]; v_a = state[aa]["var"]
        predicted = m_h - m_a
        innovation = g["margin"] - predicted
        S = v_h + v_a + R_MARGIN  # innovation variance
        K_h = v_h / S
        K_a = v_a / S
        # Home updated: gain of K_h pulls toward "innovation as if I'm responsible"
        state[ha]["mean"] = m_h + K_h * innovation
        state[ha]["var"] = v_h * (1 - K_h)
        # Away updated with opposite sign (its strength explains margin negatively)
        state[aa]["mean"] = m_a - K_a * innovation
        state[aa]["var"] = v_a * (1 - K_a)

    df = pd.DataFrame(rows)
    df.to_parquet(OUT, index=False)
    print(f"\nwrote {OUT}: {OUT.stat().st_size/1024:.1f} KB  "
          f"({len(df)} (game, team) rows)", file=sys.stderr)

    # Print final-season strengths as sanity check (top + bottom 5)
    final = (df.sort_values("date").groupby("team").last().reset_index())
    final = final.sort_values("kf_strength_pre", ascending=False)
    print("\nTop 5 teams by KF strength (latest pre-game state):", file=sys.stderr)
    for _, r in final.head(5).iterrows():
        print(f"  {r['team']:<5} strength={r['kf_strength_pre']:+.3f}  "
              f"unc={r['kf_uncertainty_pre']:.3f}", file=sys.stderr)
    print("\nBottom 5:", file=sys.stderr)
    for _, r in final.tail(5).iterrows():
        print(f"  {r['team']:<5} strength={r['kf_strength_pre']:+.3f}  "
              f"unc={r['kf_uncertainty_pre']:.3f}", file=sys.stderr)
    return 0


def add_kf_features(df: pd.DataFrame) -> pd.DataFrame:
    """Merge kf_features.parquet by (game_id, team) → adds:
        kf_strength_team, kf_strength_opp, kf_strength_diff,
        kf_uncertainty_team, kf_uncertainty_opp, kf_uncertainty_sum.
    """
    sc = OUT
    if not sc.exists():
        out = df.copy()
        for c in ("kf_strength_team", "kf_strength_opp", "kf_strength_diff",
                  "kf_uncertainty_team", "kf_uncertainty_opp",
                  "kf_uncertainty_sum"):
            out[c] = 0.0
        return out
    kf = pd.read_parquet(sc)
    kf["gid"] = kf["gid"].astype(str)
    pre_lookup = dict(zip(zip(kf["gid"], kf["team"]),
                          zip(kf["kf_strength_pre"], kf["kf_uncertainty_pre"])))
    out = df.copy()
    out["game_id"] = out["game_id"].astype(str)

    def _lookup(gid: str, team: str, idx: int) -> float:
        rec = pre_lookup.get((gid, team))
        return float(rec[idx]) if rec else 0.0

    out["kf_strength_team"] = out.apply(
        lambda r: _lookup(r["game_id"], r["team_abbr"], 0), axis=1)
    out["kf_strength_opp"] = out.apply(
        lambda r: _lookup(r["game_id"], r["opp_abbr"], 0), axis=1)
    out["kf_strength_diff"] = out["kf_strength_team"] - out["kf_strength_opp"]
    out["kf_uncertainty_team"] = out.apply(
        lambda r: _lookup(r["game_id"], r["team_abbr"], 1), axis=1)
    out["kf_uncertainty_opp"] = out.apply(
        lambda r: _lookup(r["game_id"], r["opp_abbr"], 1), axis=1)
    out["kf_uncertainty_sum"] = out["kf_uncertainty_team"] + out["kf_uncertainty_opp"]
    return out


if __name__ == "__main__":
    sys.exit(main())
