#!/usr/bin/env python3
"""Build a point-in-time feature parquet for the Stage-1 fundamental model.

Per (game, side) row, computes:
  Team rolling features (uses ONLY games < game_date for that team):
    rolling_ppg_off, rolling_ppg_def, rolling_eFG%,
    rolling_winpct_20, rolling_winpct_10,
    rolling_margin_20,  rolling_margin_10,
    rolling_pace
  Schedule features:
    rest_days, is_b2b, opp_rest_days, is_home,
    days_into_season
  Roster features:
    inactives_count, starter_dnps,
  Opponent versions of all team-rolling features (with prefix opp_)

Joins to:
  PM tip price (target context) and Vegas (held back from Stage-1 — used in
  Phase 4 blend only). DK spread/total are exposed as `dk_spread` /
  `dk_total` BUT marked clearly as MARKET features so callers can drop them
  before Stage-1 training.

Output: data/historical/features.parquet
"""

from __future__ import annotations

import json
import sys
from collections import Counter, defaultdict, deque
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data" / "historical"
OUT = DATA / "features.parquet"

# Reuse the existing training set parquet (which has PM price + DK + outcome
# joined per game) and ENRICH it with team-rolling features built from the
# box-score cache.
BASE = DATA / "training_set.parquet"


def parse_iso_date(s):
    if not s: return None
    try: return datetime.fromisoformat(str(s).replace("Z","+00:00")).date()
    except Exception: return None


def main() -> int:
    print("loading caches...", file=sys.stderr)
    summaries  = json.loads((DATA / "espn_summaries.json").read_text())
    scoreboards = json.loads((DATA / "scoreboards.json").read_text())
    base = pd.read_parquet(BASE)

    # ── Build per-team chronological game log from scoreboards ────────────
    # row: (date, team, opp_abbr, is_home, team_score, opp_score, gid)
    # We use scoreboard final scores (post-game). For our point-in-time
    # rolling features, we look up only games with date < target game_date.
    print("building per-team game log...", file=sys.stderr)
    log = []
    for date_str, events in scoreboards.items():
        for ev in events or []:
            comp = (ev.get("competitions") or [{}])[0]
            status = (comp.get("status") or {}).get("type", {}).get("name", "")
            # Only completed games provide rolling-feature input
            if status != "STATUS_FINAL":
                continue
            home = next((c for c in comp.get("competitors", []) if c.get("homeAway") == "home"), None)
            away = next((c for c in comp.get("competitors", []) if c.get("homeAway") == "away"), None)
            if not (home and away): continue
            try:
                hs = int(home.get("score") or 0)
                as_ = int(away.get("score") or 0)
            except ValueError:
                continue
            ha = (home.get("team") or {}).get("abbreviation")
            aa = (away.get("team") or {}).get("abbreviation")
            if not (ha and aa): continue
            gid = str(ev.get("id"))
            log.append((date_str, ha, aa, 1, hs, as_, gid))   # home perspective
            log.append((date_str, aa, ha, 0, as_, hs, gid))   # away perspective
    glog = pd.DataFrame(log, columns=["date","team","opp","is_home","team_pts","opp_pts","gid"])
    glog["date"] = pd.to_datetime(glog["date"]).dt.date
    glog = glog.sort_values(["team","date","gid"]).reset_index(drop=True)
    glog["margin"] = glog["team_pts"] - glog["opp_pts"]
    glog["won"] = (glog["margin"] > 0).astype(int)
    print(f"  {len(glog):,} team-game rows from {glog['date'].min()} to {glog['date'].max()}", file=sys.stderr)

    # ── eFG% per team-game from box scores (best-effort) ──────────────────
    # eFG% = (FGM + 0.5 * 3PM) / FGA  per team
    # Box score totals are typically in stats[].keys with "fieldGoalsMade-fieldGoalsAttempted"
    print("extracting eFG% per team-game...", file=sys.stderr)
    efg_by_team_gid = {}
    for gid, data in summaries.items():
        if not data: continue
        for tb in (data.get("boxscore", {}) or {}).get("teams", []) or []:
            t = (tb.get("team") or {}).get("abbreviation")
            if not t: continue
            stats = tb.get("statistics") or []
            fgm = fga = tpm = None
            for s in stats:
                name = s.get("name") or s.get("label") or ""
                val  = s.get("displayValue") or ""
                # ESPN names: "fieldGoalsMade-fieldGoalsAttempted", "threePointFieldGoalsMade-threePointFieldGoalsAttempted"
                if name in ("fieldGoalsMade-fieldGoalsAttempted","fieldGoalsMade") and "-" in str(val):
                    try:
                        a, b = str(val).split("-")
                        fgm, fga = int(a), int(b)
                    except Exception: pass
                elif name in ("threePointFieldGoalsMade-threePointFieldGoalsAttempted",) and "-" in str(val):
                    try:
                        a, _ = str(val).split("-")
                        tpm = int(a)
                    except Exception: pass
            if fga and fgm is not None and tpm is not None and fga > 0:
                efg = (fgm + 0.5 * tpm) / fga
                efg_by_team_gid[(t, str(gid))] = efg
    glog["efg"] = glog.apply(lambda r: efg_by_team_gid.get((r["team"], r["gid"])), axis=1)

    # ── Build rolling-feature lookup: for each (team, date) -> dict of stats from all PRIOR games ──
    print("computing rolling features per (team, date)...", file=sys.stderr)
    # Group by team, walk chronologically with deque windows
    rolling = {}  # (team, date) -> dict
    for team, grp in glog.groupby("team"):
        grp = grp.sort_values(["date","gid"]).reset_index(drop=True)
        # State: prior stats accumulator
        for i, row in grp.iterrows():
            prior = grp.iloc[:i]
            if len(prior) == 0:
                rolling[(team, row["date"])] = {
                    "rolling_ppg_off": np.nan, "rolling_ppg_def": np.nan,
                    "rolling_margin_20": np.nan, "rolling_margin_10": np.nan,
                    "rolling_winpct_20": np.nan, "rolling_winpct_10": np.nan,
                    "rolling_efg": np.nan,
                    "n_prior": 0,
                }
                continue
            last20 = prior.tail(20)
            last10 = prior.tail(10)
            rolling[(team, row["date"])] = {
                "rolling_ppg_off":    float(last20["team_pts"].mean()),
                "rolling_ppg_def":    float(last20["opp_pts"].mean()),
                "rolling_margin_20":  float(last20["margin"].mean()),
                "rolling_margin_10":  float(last10["margin"].mean()),
                "rolling_winpct_20":  float(last20["won"].mean()),
                "rolling_winpct_10":  float(last10["won"].mean()),
                "rolling_efg":        float(last20["efg"].mean()) if last20["efg"].notna().any() else np.nan,
                "n_prior":            int(len(prior)),
            }

    # ── Days-into-season helper ────────────────────────────────────────────
    glog["season_start"] = glog["date"].apply(
        lambda d: pd.Timestamp(d.year if d.month >= 8 else d.year - 1, 10, 1).date())
    glog["days_into_season"] = (pd.to_datetime(glog["date"]) - pd.to_datetime(glog["season_start"])).dt.days

    season_lookup = dict(zip(zip(glog["team"], glog["date"]), glog["days_into_season"]))

    # ── Enrich the existing training_set with rolling features ────────────
    print(f"enriching base training set ({len(base)} rows)...", file=sys.stderr)
    base["date"] = pd.to_datetime(base["game_date"]).dt.date

    rolling_cols = ["rolling_ppg_off","rolling_ppg_def","rolling_margin_20","rolling_margin_10",
                    "rolling_winpct_20","rolling_winpct_10","rolling_efg","n_prior"]

    def rec(team, date, prefix):
        d = rolling.get((team, date)) or {k: np.nan for k in rolling_cols}
        return {f"{prefix}{k}": d.get(k, np.nan) for k in rolling_cols}

    rows = []
    for _, r in base.iterrows():
        team = r["team_abbr"]; opp = r["opp_abbr"]; d = r["date"]
        feats = {**rec(team, d, ""), **rec(opp, d, "opp_")}
        feats["days_into_season"] = season_lookup.get((team, d), np.nan)
        rows.append(feats)
    feat_df = pd.DataFrame(rows)
    out = pd.concat([base.reset_index(drop=True), feat_df.reset_index(drop=True)], axis=1)

    # Keep only rows with non-null target + at least 5 prior games for both teams
    out = out[out["won"].notna()].copy()
    out = out[(out["n_prior"] >= 5) & (out["opp_n_prior"] >= 5)].copy()

    # Reorder columns nicely
    base_cols = ["game_id","pm_slug","game_date","tip_unix","side","team_abbr","opp_abbr","is_home"]
    market_cols = ["vegas_p","vegas_p_raw","spread_dk","total_dk",
                   "pm_price_tip","pm_price_60min","pm_price_30min","pm_price_5min"]
    schedule_cols = ["rest_days","is_b2b","opp_rest_days","days_into_season",
                     "inactives_count","starter_dnps"]
    fund_cols = ["rolling_ppg_off","rolling_ppg_def","rolling_efg",
                 "rolling_winpct_20","rolling_winpct_10","rolling_margin_20","rolling_margin_10",
                 "opp_rolling_ppg_off","opp_rolling_ppg_def","opp_rolling_efg",
                 "opp_rolling_winpct_20","opp_rolling_winpct_10",
                 "opp_rolling_margin_20","opp_rolling_margin_10",
                 "n_prior","opp_n_prior"]
    target_cols = ["won"]

    keep = [c for c in (base_cols + market_cols + schedule_cols + fund_cols + target_cols) if c in out.columns]
    out = out[keep]

    print(f"\nfinal: {len(out)} rows × {len(out.columns)} cols", file=sys.stderr)
    print(f"non-null per column:", file=sys.stderr)
    for c in fund_cols + schedule_cols:
        if c in out.columns:
            print(f"  {c:30s} {out[c].notna().sum()}", file=sys.stderr)

    out.to_parquet(OUT, index=False)
    print(f"\nwrote {OUT} ({OUT.stat().st_size/1024:.1f} KB)", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
