#!/usr/bin/env python3
"""DARKO-based lineup-impact features for NBA games.

Replaces (or augments) our home-built rapm_lineup_impact with DARKO DPM.
DARKO publishes daily-updated player ratings (RMSE-validated as the best
public predictive metric per darko.app); using DPM as-of-prev-game-date
gives us a current-form-aware lineup feature without the multi-year-
smoothing problem of our ridge-RAPM aggregate.

For each (game, team) pair, computes:
    darko_lineup_impact = sum over active players of (rolling_min × dpm)
    darko_n_active      = count of non-DNP players we have DPM for
    darko_o_lineup_impact / darko_d_lineup_impact analogously for o_dpm/d_dpm

Leak control: DPM lookup uses date STRICTLY less than the row's game_date.
DARKO publishes its ratings overnight before each game day, so dpm[D-1]
corresponds to "ratings as of morning of game-day D" — pre-game info only.

Inputs:
    data/historical/darko_history.parquet   (built by fetch_darko.py)
    data/historical/plog_cache.parquet      (built by cache_summaries.py)

Provides:
    add_darko_lineup_features(df) → df with darko_* columns merged in.
"""

from __future__ import annotations

from collections import defaultdict
from datetime import timedelta
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data" / "historical"


def _load_darko_lookups() -> dict[str, dict]:
    """Per-espn_id, sorted (date, dpm, o_dpm, d_dpm) arrays for binary search."""
    darko = pd.read_parquet(DATA / "darko_history.parquet")
    darko["date"] = pd.to_datetime(darko["date"]).dt.date
    darko = darko.sort_values(["espn_id", "date"])
    out: dict[str, dict] = {}
    for pid, grp in darko.groupby("espn_id"):
        out[str(pid)] = {
            "dates": grp["date"].values,
            "dpm": grp["dpm"].values.astype(float),
            "o_dpm": grp["o_dpm"].values.astype(float),
            "d_dpm": grp["d_dpm"].values.astype(float),
        }
    return out


def _build_rolling_min(plog: pd.DataFrame) -> dict[tuple[str, object], float]:
    """Same as walk_forward.add_rapm_lineup_features's rolling-10-game min.
    Uses prior=grp.iloc[:i] strictly to avoid future-of-row leak."""
    rolling: dict[tuple[str, object], float] = {}
    for pid, grp in plog.groupby("pid"):
        grp = grp.sort_values("date").reset_index(drop=True)
        for i in range(len(grp)):
            if i < 3:
                rolling[(pid, grp.iloc[i]["date"])] = 0.0
                continue
            prior = grp.iloc[max(0, i - 10):i]
            rolling[(pid, grp.iloc[i]["date"])] = float(prior["min"].mean())
    return rolling


def _lookup_dpm(lookups: dict, pid: str, game_date) -> tuple[float, float, float]:
    """Return (dpm, o_dpm, d_dpm) using DARKO record from largest date
    STRICTLY before game_date. Returns (0, 0, 0) when no valid prior date."""
    sub = lookups.get(str(pid))
    if sub is None:
        return 0.0, 0.0, 0.0
    dates = sub["dates"]
    if isinstance(game_date, pd.Timestamp):
        game_date = game_date.date()
    # Search for largest date < game_date
    idx = np.searchsorted(dates, game_date, side="left") - 1
    if idx < 0:
        return 0.0, 0.0, 0.0
    return (float(sub["dpm"][idx]),
            float(sub["o_dpm"][idx]),
            float(sub["d_dpm"][idx]))


def add_darko_lineup_features(df: pd.DataFrame) -> pd.DataFrame:
    """Mirrors add_rapm_lineup_features but uses DARKO DPM. Leak-free
    lookup uses strictly-prior dates."""
    plog_path = DATA / "plog_cache.parquet"
    darko_path = DATA / "darko_history.parquet"
    if not (plog_path.exists() and darko_path.exists()):
        df = df.copy()
        df["darko_lineup_impact"] = 0.0
        df["opp_darko_lineup_impact"] = 0.0
        df["darko_lineup_diff"] = 0.0
        df["darko_n_active"] = 0
        df["opp_darko_n_active"] = 0
        return df

    plog = pd.read_parquet(plog_path,
                           columns=["gid", "date", "pid", "team", "min", "dnp"])
    plog = plog.sort_values(["pid", "date"]).reset_index(drop=True)
    rolling_min = _build_rolling_min(plog)
    darko_lookups = _load_darko_lookups()

    # Minute-weighted aggregation (A.3): normalize Σ(min × DPM) / 48 so
    # rotation depth doesn't distort the feature scale.
    team_impact: dict[tuple[str, str], dict] = defaultdict(
        lambda: {"dpm_min": 0.0, "o_dpm_min": 0.0, "d_dpm_min": 0.0,
                 "min_total": 0.0, "n_active": 0})

    for r in plog.itertuples(index=False):
        if r.dnp:
            continue
        proj_min = rolling_min.get((r.pid, r.date), 0.0)
        dpm, o_dpm, d_dpm = _lookup_dpm(darko_lookups, r.pid, r.date)
        slot = team_impact[(r.gid, r.team)]
        slot["dpm_min"] += dpm * proj_min
        slot["o_dpm_min"] += o_dpm * proj_min
        slot["d_dpm_min"] += d_dpm * proj_min
        slot["min_total"] += proj_min
        slot["n_active"] += 1

    def get(gid: str, team: str, key: str, default=0.0):
        slot = team_impact.get((str(gid), team))
        if not slot:
            return default
        if key in ("dpm_min", "o_dpm_min", "d_dpm_min"):
            if slot["min_total"] < 24:
                return 0.0
            return slot[key] / 48.0
        return slot.get(key, default)

    df = df.copy()
    df["game_id"] = df["game_id"].astype(str)
    df["darko_lineup_impact"] = df.apply(
        lambda r: get(r["game_id"], r["team_abbr"], "dpm_min"), axis=1)
    df["opp_darko_lineup_impact"] = df.apply(
        lambda r: get(r["game_id"], r["opp_abbr"], "dpm_min"), axis=1)
    df["darko_lineup_diff"] = (df["darko_lineup_impact"]
                                - df["opp_darko_lineup_impact"])
    df["darko_o_lineup_impact"] = df.apply(
        lambda r: get(r["game_id"], r["team_abbr"], "o_dpm_min"), axis=1)
    df["opp_darko_o_lineup_impact"] = df.apply(
        lambda r: get(r["game_id"], r["opp_abbr"], "o_dpm_min"), axis=1)
    df["darko_d_lineup_impact"] = df.apply(
        lambda r: get(r["game_id"], r["team_abbr"], "d_dpm_min"), axis=1)
    df["opp_darko_d_lineup_impact"] = df.apply(
        lambda r: get(r["game_id"], r["opp_abbr"], "d_dpm_min"), axis=1)
    df["darko_n_active"] = df.apply(
        lambda r: get(r["game_id"], r["team_abbr"], "n_active", 0), axis=1)
    df["opp_darko_n_active"] = df.apply(
        lambda r: get(r["game_id"], r["opp_abbr"], "n_active", 0), axis=1)
    return df
