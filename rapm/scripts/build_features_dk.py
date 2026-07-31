#!/usr/bin/env python3
"""DK-target variant of build_features.py.

Same intrinsic feature set, but the row universe is every game with DK
closing odds + a final score in the box-score cache (NOT filtered to PM
coverage). This gives us the full 2.5k-game training pool needed for the
methodology's higher-data variant.

Outputs `data/historical/features_dk.parquet`.
"""

from __future__ import annotations

import json
import sys
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data" / "historical"
OUT = DATA / "features_dk.parquet"


def ml_to_prob(ml):
    if ml is None: return None
    ml = float(ml)
    return -ml / (-ml + 100) if ml < 0 else 100 / (ml + 100)


def main() -> int:
    print("loading caches...", file=sys.stderr)
    scoreboards = json.loads((DATA / "scoreboards.json").read_text())
    print(f"  scoreboards: {len(scoreboards)} dates", file=sys.stderr)
    box_team_path = DATA / "box_team_cache.parquet"
    if not box_team_path.exists():
        raise SystemExit(
            "box_team_cache.parquet missing — run scripts/cache_summaries.py")
    box_team = pd.read_parquet(box_team_path)
    print(f"  box-team:    {len(box_team):,} (gid, team) rows", file=sys.stderr)

    # ── Per-team chronological game log (final games only) ────────────────
    log = []
    for date_str, events in scoreboards.items():
        for ev in events or []:
            comp = (ev.get("competitions") or [{}])[0]
            status = (comp.get("status") or {}).get("type", {}).get("name", "")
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
            log.append((date_str, ha, aa, 1, hs, as_, gid))
            log.append((date_str, aa, ha, 0, as_, hs, gid))
    glog = pd.DataFrame(log, columns=["date","team","opp","is_home","team_pts","opp_pts","gid"])
    glog["date"] = pd.to_datetime(glog["date"]).dt.date
    glog = glog.sort_values(["team","date","gid"]).reset_index(drop=True)
    glog["margin"] = glog["team_pts"] - glog["opp_pts"]
    glog["won"] = (glog["margin"] > 0).astype(int)

    # eFG% per team-game from cached box-team parquet (built by
    # scripts/cache_summaries.py via ijson — replaces the prior in-memory
    # walk over the 4 GB summaries cache).
    efg_by_team_gid = dict(zip(zip(box_team["team"], box_team["gid"]),
                               box_team["efg"]))
    glog["efg"] = glog.apply(
        lambda r: efg_by_team_gid.get((r["team"], r["gid"])), axis=1)

    # ── Rolling per (team, date) ──────────────────────────────────────────
    print("computing rolling features...", file=sys.stderr)
    rolling = {}
    for team, grp in glog.groupby("team"):
        grp = grp.sort_values(["date","gid"]).reset_index(drop=True)
        for i, row in grp.iterrows():
            prior = grp.iloc[:i]
            if len(prior) == 0:
                rolling[(team, row["date"])] = None
                continue
            last20 = prior.tail(20); last10 = prior.tail(10)
            # C.23: EWMA over the long window — recent games count more.
            # half_life=8 means a game from 8 games ago has half the weight
            # of the most recent. Recent form drives the level estimate
            # while still benefiting from a 20-game sample for stability.
            def _ewma(series, half_life=8):
                vals = series.dropna().values
                if len(vals) == 0:
                    return np.nan
                w = np.exp(-np.log(2) * np.arange(len(vals))[::-1] / half_life)
                w = w / w.sum()
                return float((vals * w).sum())
            rolling[(team, row["date"])] = {
                "rolling_ppg_off":   _ewma(last20["team_pts"]),
                "rolling_ppg_def":   _ewma(last20["opp_pts"]),
                "rolling_margin_20": _ewma(last20["margin"]),
                "rolling_margin_10": float(last10["margin"].mean()),
                "rolling_winpct_20": _ewma(last20["won"]),
                "rolling_winpct_10": float(last10["won"].mean()),
                "rolling_efg":       _ewma(last20["efg"]),
                "n_prior":           int(len(prior)),
            }

    # ── Rest days lookup ──────────────────────────────────────────────────
    rest_lookup = {}
    for team, grp in glog.groupby("team"):
        grp = grp.sort_values(["date","gid"]).reset_index(drop=True)
        for i in range(1, len(grp)):
            cur = grp.iloc[i]; prev = grp.iloc[i-1]
            rest = (cur["date"] - prev["date"]).days
            rest_lookup[(cur["gid"], team)] = (rest, int(rest <= 1))

    # ── Build per-(game, side) rows for every game with DK closing odds ───
    print("building per-(game, side) rows with DK odds...", file=sys.stderr)
    rows = []
    skipped = defaultdict(int)
    n_games_seen = 0
    n_data_present = 0
    # Stream summaries via ijson — replaces json.loads of the 4 GB cache.
    import ijson
    _summ_fh = (DATA / "espn_summaries.json").open("rb")
    for gid, data in ijson.kvitems(_summ_fh, ""):
        n_games_seen += 1
        if data:
            n_data_present += 1
        if not data:
            skipped["no_data"] += 1
            continue
        # DK closing odds — kept for back-compat / historical comparator analyses
        # but no longer required. The model doesn't use vegas_p as a feature;
        # PM is the comparator. Set DK fields to NaN if missing.
        pc = data.get("pickcenter") or []
        dk = None
        pH_raw = pA_raw = None
        if pc:
            dk = next((p for p in pc if "draftkings" in p.get("provider", {})
                        .get("name", "").lower().replace(" ", "")), pc[0])
            home_odds = dk.get("homeTeamOdds") or {}
            away_odds = dk.get("awayTeamOdds") or {}
            pH_raw = ml_to_prob(home_odds.get("moneyLine"))
            pA_raw = ml_to_prob(away_odds.get("moneyLine"))
        if pH_raw is not None and pA_raw is not None:
            s = pH_raw + pA_raw
            pH_fair, pA_fair = pH_raw / s, pA_raw / s
        else:
            pH_fair = pA_fair = None
            skipped["no_dk_ml_pass_through"] += 1

        # Resolve teams + final scores from the boxscore.teams list
        teams = (data.get("boxscore", {}) or {}).get("teams") or []
        if len(teams) < 2:
            skipped["no_teams"] += 1
            continue
        home_t = next((t for t in teams if t.get("homeAway") == "home"), None)
        away_t = next((t for t in teams if t.get("homeAway") == "away"), None)
        if not (home_t and away_t):
            skipped["no_home_away"] += 1
            continue
        home_abbr = (home_t.get("team") or {}).get("abbreviation")
        away_abbr = (away_t.get("team") or {}).get("abbreviation")

        # Pull final score from box-score statistics or game header
        hdr = data.get("header") or {}
        cmp_arr = (hdr.get("competitions") or [{}])[0].get("competitors") or []
        try:
            home_score = int(next(c["score"] for c in cmp_arr if c.get("homeAway") == "home"))
            away_score = int(next(c["score"] for c in cmp_arr if c.get("homeAway") == "away"))
        except Exception:
            skipped["no_score"] += 1
            continue

        date_iso = (hdr.get("competitions") or [{}])[0].get("date")
        if not date_iso:
            skipped["no_date"] += 1
            continue
        game_date = datetime.fromisoformat(str(date_iso).replace("Z", "+00:00")).date()

        # DNPs and starter-DNP counts
        h_inactives = h_starter_dnps = 0
        a_inactives = a_starter_dnps = 0
        # (build typical-starter set from history if needed; for simplicity use raw DNP counts only)
        for tb in (data.get("boxscore", {}) or {}).get("players", []) or []:
            t = (tb.get("team") or {}).get("abbreviation")
            if not t: continue
            for sg in tb.get("statistics") or []:
                for ath in sg.get("athletes") or []:
                    if ath.get("didNotPlay"):
                        if t == home_abbr: h_inactives += 1
                        elif t == away_abbr: a_inactives += 1

        # Rest days
        h_rest, h_b2b = rest_lookup.get((str(gid), home_abbr), (None, None))
        a_rest, a_b2b = rest_lookup.get((str(gid), away_abbr), (None, None))

        # Rolling features
        h_roll = rolling.get((home_abbr, game_date))
        a_roll = rolling.get((away_abbr, game_date))
        if not h_roll or not a_roll:
            skipped["no_rolling"] += 1
            continue
        if h_roll["n_prior"] < 5 or a_roll["n_prior"] < 5:
            skipped["too_few_prior"] += 1
            continue

        spread_dk = dk.get("spread") if dk else None
        total_dk  = dk.get("overUnder") if dk else None
        won_home = int(home_score > away_score)
        rows.append({
            "game_id": str(gid), "game_date": game_date.isoformat(),
            "side": "home", "team_abbr": home_abbr, "opp_abbr": away_abbr,
            "is_home": 1, "won": won_home,
            "vegas_p": pH_fair, "vegas_p_raw": pH_raw,
            "spread_dk": spread_dk, "total_dk": total_dk,
            "rest_days": h_rest, "is_b2b": h_b2b, "opp_rest_days": a_rest,
            "inactives_count": h_inactives,
            **{k: h_roll[k] for k in h_roll},
            **{f"opp_{k}": a_roll[k] for k in a_roll},
        })
        rows.append({
            "game_id": str(gid), "game_date": game_date.isoformat(),
            "side": "away", "team_abbr": away_abbr, "opp_abbr": home_abbr,
            "is_home": 0, "won": 1 - won_home,
            "vegas_p": pA_fair, "vegas_p_raw": pA_raw,
            "spread_dk": spread_dk, "total_dk": total_dk,
            "rest_days": a_rest, "is_b2b": a_b2b, "opp_rest_days": h_rest,
            "inactives_count": a_inactives,
            **{k: a_roll[k] for k in a_roll},
            **{f"opp_{k}": h_roll[k] for k in h_roll},
        })

    _summ_fh.close()
    df = pd.DataFrame(rows)
    print(f"\nrows: {len(df)} (target: ~{2 * n_data_present})", file=sys.stderr)
    print(f"skipped:", file=sys.stderr)
    for k, v in sorted(skipped.items(), key=lambda x: -x[1]):
        print(f"  {k:20s} {v}", file=sys.stderr)

    df.to_parquet(OUT, index=False)
    print(f"\nwrote {OUT} ({OUT.stat().st_size/1024:.1f} KB)", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
