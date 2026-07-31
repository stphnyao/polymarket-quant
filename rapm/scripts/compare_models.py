#!/usr/bin/env python3
"""Feature builder shared by walk_forward + train_artifact.

Originally hosted a head-to-head comparison across CatBoost, LightGBM,
XGBoost, RandomForest, LogReg, and MLP — all trimmed on 2026-05-07
(see git history) once CatBoost was confirmed the production model.
What remains is `build_dataframe()`, which:

  1. Walks espn_summaries.json to compute legacy box-score-derived
     lineup-impact (kept as a backstop for older artifacts).
  2. Computes per-season prev-season anchors (net rating, win pct) and
     looks them up per row by season-year (2024-25 row → 2023-24 anchors,
     2025-26 row → 2024-25 anchors). Was previously hardcoded to 2024-25,
     which leaked into 2024-25 training rows.
  3. Reads features_dk.parquet (DK gate removed 2026-05-07; many rows
     have NaN vegas_p — that's expected).
  4. Returns the joined dataframe + the legacy 'features' list.

Production callers (walk_forward, train_artifact) only consume the
DataFrame; they pull rapm/lineup features via add_rapm_lineup_features
and add_pm_prices in walk_forward.py.
"""

from __future__ import annotations

import json
import warnings
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data" / "historical"


def to_int(s, d: int = 0) -> int:
    if s is None or s in ("", "-"):
        return d
    try:
        return int(s)
    except (TypeError, ValueError):
        try:
            return float(s)  # type: ignore[return-value]
        except (TypeError, ValueError):
            return d


def parse_ma(s):
    """Parse 'made-attempted' style stats (e.g. '5-12')."""
    if not s or "-" not in str(s):
        return 0, 0
    a, b = str(s).split("-", 1)
    return to_int(a), to_int(b)


def _season_year(d) -> int:
    """NBA season-year convention: month >=10 starts that calendar year;
    month <10 began the prior year (Oct-Jul = same season)."""
    return d.year if d.month >= 10 else d.year - 1


def build_dataframe() -> tuple[pd.DataFrame, list[str]]:
    """Build the feature-enriched dataframe used by the prediction pipeline."""
    # Read pre-cached plog (built by scripts/cache_summaries.py).
    # Replaces the prior `json.loads(espn_summaries.json)` which OOM'd at 13+
    # GB on the 4 GB summaries cache. The cache parquet has all the per-player
    # box fields needed for game-score / BPM-style lineup_impact.
    plog_path = DATA / "plog_cache.parquet"
    if not plog_path.exists():
        raise SystemExit(
            "plog_cache.parquet missing — run scripts/cache_summaries.py")
    plog = pd.read_parquet(plog_path)

    # Box-score game-score (legacy lineup-impact backstop)
    plog["gs"] = (plog["points"]
                  + 0.4 * plog["fgm"] - 0.7 * plog["fga"]
                  - 0.4 * (plog["fta"] - plog["ftm"])
                  + 0.7 * plog["rebounds"] + 0.7 * plog["assists"]
                  + plog["steals"] + 0.7 * plog["blocks"]
                  - 0.4 * plog["turnovers"])
    plog["gs_per_min"] = np.where(plog["min"] > 0, plog["gs"] / plog["min"], 0)

    # Per-player rolling 20-game impact (uses only prior games to avoid leak)
    played = plog[~plog["dnp"]].sort_values(["pid", "date"]).reset_index(drop=True)
    plookup: dict[tuple[str, object], float] = {}
    for pid, grp in played.groupby("pid"):
        grp = grp.sort_values("date").reset_index(drop=True)
        for i, row in grp.iterrows():
            prior = grp.iloc[:i]
            if len(prior) < 5:
                continue
            last20 = prior.tail(20)
            plookup[(pid, row["date"])] = last20["min"].mean() * last20["gs_per_min"].mean()
    plog["impact"] = plog.apply(
        lambda r: plookup.get((r["pid"], r["date"]), 0) if not r["dnp"] else 0, axis=1)
    team_impact = plog.groupby(["gid", "team"]).agg(
        li=("impact", "sum"),
        nact=("dnp", lambda s: (~s).sum()),
    ).reset_index()

    # --- Per-season prev-anchors lookup ---
    sb = json.loads((DATA / "scoreboards.json").read_text())
    season_logs: dict[int, list] = {}
    for date_str, events in sb.items():
        d = pd.Timestamp(date_str).date()
        sy = _season_year(d)
        for ev in events or []:
            comp = (ev.get("competitions") or [{}])[0]
            if (comp.get("status") or {}).get("type", {}).get("name") != "STATUS_FINAL":
                continue
            home = next((c for c in comp.get("competitors", []) if c.get("homeAway") == "home"), None)
            away = next((c for c in comp.get("competitors", []) if c.get("homeAway") == "away"), None)
            if not (home and away):
                continue
            try:
                hs, as_ = int(home["score"] or 0), int(away["score"] or 0)
            except (TypeError, ValueError):
                continue
            ha = (home.get("team") or {}).get("abbreviation")
            aa = (away.get("team") or {}).get("abbreviation")
            if not (ha and aa):
                continue
            season_logs.setdefault(sy, []).extend([
                {"team": ha, "m": hs - as_, "won": int(hs > as_)},
                {"team": aa, "m": as_ - hs, "won": int(as_ > hs)},
            ])
    prev_agg_by_season: dict[int, pd.DataFrame] = {}
    for sy, rows_log in season_logs.items():
        prev_agg_by_season[sy] = (pd.DataFrame(rows_log)
                                  .groupby("team")
                                  .agg(prev_net_rating=("m", "mean"),
                                       prev_winpct=("won", "mean")))

    # --- Join everything onto features_dk.parquet ---
    df = pd.read_parquet(DATA / "features_dk.parquet")
    # A.1+A.2 consolidation: derive margin_velocity = m10 - m20 (level + velocity
    # decomposition). The original [winpct_20, winpct_10, margin_20, margin_10]
    # set was 4 highly-correlated features all proxying recent form; trees would
    # get 4× weight on form. Now the model sees one level (m20) + one velocity
    # (delta) — same info, no inflation.
    df["rolling_margin_velocity"] = (df["rolling_margin_10"]
                                       - df["rolling_margin_20"])
    df["opp_rolling_margin_velocity"] = (df["opp_rolling_margin_10"]
                                            - df["opp_rolling_margin_20"])
    df["game_id"] = df["game_id"].astype(str)
    df = df.merge(team_impact.rename(columns={
        "gid": "game_id", "team": "team_abbr",
        "li": "lineup_impact", "nact": "team_n_active"}),
        on=["game_id", "team_abbr"], how="left")
    df = df.merge(team_impact.rename(columns={
        "gid": "game_id", "team": "opp_abbr",
        "li": "opp_lineup_impact", "nact": "opp_n_active"}),
        on=["game_id", "opp_abbr"], how="left")
    df["lineup_impact_diff"] = df["lineup_impact"] - df["opp_lineup_impact"]
    df["n_active_diff"] = df["team_n_active"] - df["opp_n_active"]

    # Per-row prev-season lookup
    df["_row_season"] = pd.to_datetime(df["game_date"]).apply(
        lambda t: _season_year(t.date()))
    df["_prev_season"] = df["_row_season"] - 1

    def _lookup(team_col: str, stat: str) -> list[float]:
        out: list[float] = []
        for _, r in df.iterrows():
            agg = prev_agg_by_season.get(int(r["_prev_season"]))
            if agg is None or r[team_col] not in agg.index:
                out.append(np.nan)
            else:
                out.append(float(agg.loc[r[team_col], stat]))
        return out

    df["prev_net_rating"]     = _lookup("team_abbr", "prev_net_rating")
    df["prev_winpct"]         = _lookup("team_abbr", "prev_winpct")
    df["opp_prev_net_rating"] = _lookup("opp_abbr",  "prev_net_rating")
    df["opp_prev_winpct"]     = _lookup("opp_abbr",  "prev_winpct")
    df["prev_net_rating_diff"] = df["prev_net_rating"] - df["opp_prev_net_rating"]
    df["prev_winpct_diff"]    = df["prev_winpct"] - df["opp_prev_winpct"]
    df = df.drop(columns=["_row_season", "_prev_season"])

    df["rest_diff"] = df["rest_days"] - df["opp_rest_days"]
    home_b2b = df[df["side"] == "home"].set_index("game_id")["is_b2b"]
    df["home_team_b2b"] = df["game_id"].map(home_b2b)

    # Drop rows where lineup_impact couldn't be computed (no plog match) or
    # outcome is missing. vegas_p is allowed to be NaN since DK is no longer
    # required (we use pm_p as the comparator in walk_forward).
    df = df.dropna(subset=["lineup_impact", "won"]).copy()
    df["y"] = df["won"].astype(int)
    df["date_dt"] = pd.to_datetime(df["game_date"])
    df = df.sort_values("date_dt").reset_index(drop=True)

    # Legacy feature list (BPM-style lineup impact + box features). The
    # production pipeline replaces lineup_impact* with rapm_lineup_*
    # via walk_forward.add_rapm_lineup_features; this list is mostly a
    # back-compat anchor for older callers.
    features = [
        "is_home", "rest_days", "opp_rest_days", "is_b2b",
        "rolling_ppg_off", "rolling_ppg_def", "rolling_efg",
        "rolling_winpct_20", "rolling_winpct_10",
        "rolling_margin_20", "rolling_margin_10",
        "opp_rolling_ppg_off", "opp_rolling_ppg_def", "opp_rolling_efg",
        "opp_rolling_winpct_20", "opp_rolling_winpct_10",
        "opp_rolling_margin_20", "opp_rolling_margin_10",
        "n_prior", "opp_n_prior",
        "prev_net_rating", "prev_winpct", "opp_prev_net_rating", "opp_prev_winpct",
        "prev_net_rating_diff", "prev_winpct_diff", "rest_diff", "home_team_b2b",
        "lineup_impact", "opp_lineup_impact", "lineup_impact_diff",
        "team_n_active", "opp_n_active", "n_active_diff",
    ]
    return df, features
