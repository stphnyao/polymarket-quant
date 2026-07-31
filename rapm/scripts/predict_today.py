#!/usr/bin/env python3
"""Generate paper-trade signals for NBA games on a given date.

Pipeline:
  1. Refresh ESPN scoreboard for the date (overwrites that day's slot in
     scoreboards.json so we pick up newly-scheduled games).
  2. For each upcoming game, build the same feature row that the trainer saw:
       - rolling team stats from prior completed games (up to date d-1)
       - prev-season anchors from 2024-25 scoreboards
       - RAPM-weighted lineup-impact from each team's recent rotation
  3. Load artifact (CatBoost + isotonic + alpha/gamma).
  4. Predict raw → calibrate → log-pool blend with live Polymarket price.
  5. Compute edge + 0.25-Kelly stake at $100 bankroll. Log to paper_trades.csv.

CLI:
    python3 scripts/predict_today.py                       # uses today
    python3 scripts/predict_today.py --date 2026-05-07
    python3 scripts/predict_today.py --no-refresh          # skip ESPN refetch
    python3 scripts/predict_today.py --bankroll 250
"""

from __future__ import annotations

import argparse
import json
import pickle
import sys
import time
import warnings
from collections import defaultdict
from datetime import date as date_cls, datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import requests
from scipy.special import expit, logit

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data" / "historical"
PAPER_LOG = ROOT / "data" / "paper_trades.csv"

sys.path.insert(0, str(ROOT / "scripts"))         # sibling imports
sys.path.insert(0, str(ROOT.parent / "shared"))   # cross-sport helpers
# Also try /opt/shared (production deploy path)
if Path("/opt/shared").exists() and "/opt/shared" not in sys.path:
    sys.path.insert(0, "/opt/shared")
import _discord  # noqa: E402
try:
    import primary_bets as _primary_bets  # type: ignore
    import pm_event_lookup as _pm_lookup  # type: ignore
except ImportError:
    _primary_bets = None
    _pm_lookup = None
import _injuries  # noqa: E402

warnings.filterwarnings("ignore")

ESPN_SCOREBOARD = "https://site.api.espn.com/apis/site/v2/sports/basketball/nba/scoreboard"
ESPN_SUMMARY = "https://site.api.espn.com/apis/site/v2/sports/basketball/nba/summary"
GAMMA_EVENTS = "https://gamma-api.polymarket.com/events"
CLOB_PRICE = "https://clob.polymarket.com/price"

PM_TO_ESPN = {
    "gsw": "GS", "sas": "SA", "nop": "NO", "nyk": "NY", "was": "WSH",
    "uta": "UTAH", "phx": "PHX", "phi": "PHI", "sac": "SAC", "tor": "TOR",
    "det": "DET", "lac": "LAC", "mil": "MIL", "mem": "MEM", "min": "MIN",
    "orl": "ORL", "ind": "IND", "okc": "OKC", "por": "POR", "chi": "CHI",
    "atl": "ATL", "bos": "BOS", "dal": "DAL", "den": "DEN", "hou": "HOU",
    "mia": "MIA", "cle": "CLE", "bkn": "BKN", "cha": "CHA", "lal": "LAL",
}
ESPN_TO_PM = {v: k for k, v in PM_TO_ESPN.items()}

ABBR_TO_NAME = {
    "LAL": "lakers", "GS": "warriors", "BOS": "celtics", "NY": "knicks",
    "MIA": "heat", "PHX": "suns", "DEN": "nuggets", "DAL": "mavericks",
    "DET": "pistons", "TOR": "raptors", "CLE": "cavaliers", "HOU": "rockets",
    "SA": "spurs", "PHI": "76ers", "MIL": "bucks", "MEM": "grizzlies",
    "CHA": "hornets", "MIN": "timberwolves", "NO": "pelicans", "ORL": "magic",
    "IND": "pacers", "OKC": "thunder", "UTAH": "jazz", "POR": "trail blazers",
    "LAC": "clippers", "WSH": "wizards", "BKN": "nets", "CHI": "bulls",
    "ATL": "hawks", "SAC": "kings",
}


# ---------------------------------------------------------------------------
# ESPN refresh
# ---------------------------------------------------------------------------


def _load_summaries_streaming(path):
    """Stream-parse espn_summaries.json with ijson, keeping only the fields
    predict_today actually reads. Without this, json.loads() of the 4.7 GB
    file consumes ~15 GB resident and OOM-kills on the 11 GB VPS.

    Added 2026-05-17 after the May-16 corruption + swap-thrash OOM blocked
    NBA predictions for ~36h.

    Kept fields per game:
      - boxscore.teams[].team.abbreviation
      - boxscore.teams[].statistics filtered to fieldGoals* + 3pt* (for eFG)
      - boxscore.players[].team.abbreviation
      - boxscore.players[].statistics[].athletes[].athlete.id
      - boxscore.players[].statistics[].athletes[].stats[0]  (minutes)
      - boxscore.players[].statistics[].athletes[].didNotPlay
      - header.competitions[0].date
    Anything else (play-by-play, season stats, leaders, ...) is dropped at
    parse time so peak resident stays bounded.
    """
    import ijson
    _EFG_STAT_NAMES = {
        "fieldGoalsMade-fieldGoalsAttempted",
        "threePointFieldGoalsMade-threePointFieldGoalsAttempted",
    }

    def _slim_team_box(tb):
        team_abbr = (tb.get("team") or {}).get("abbreviation")
        if not team_abbr:
            return None
        stats = [{"name": s.get("name"), "displayValue": s.get("displayValue")}
                  for s in (tb.get("statistics") or [])
                  if s.get("name") in _EFG_STAT_NAMES]
        return {"team": {"abbreviation": team_abbr}, "statistics": stats}

    def _slim_player_box(tb):
        team_abbr = (tb.get("team") or {}).get("abbreviation")
        if not team_abbr:
            return None
        out_groups = []
        for sg in (tb.get("statistics") or []):
            athletes_out = []
            for ath in (sg.get("athletes") or []):
                a = ath.get("athlete") or {}
                pid = a.get("id")
                if not pid:
                    continue
                stats_list = ath.get("stats") or []
                athletes_out.append({
                    "athlete": {"id": str(pid)},
                    "stats": [stats_list[0]] if stats_list else [],
                    "didNotPlay": bool(ath.get("didNotPlay")),
                })
            if athletes_out:
                out_groups.append({"athletes": athletes_out})
        return {"team": {"abbreviation": team_abbr},
                "statistics": out_groups}

    summaries = {}
    n = 0
    with open(path, "rb") as fh:
        for gid, data in ijson.kvitems(fh, ""):
            n += 1
            if not data:
                summaries[gid] = data
                continue
            box = data.get("boxscore") or {}
            hdr = data.get("header") or {}
            comps = hdr.get("competitions") or [{}]
            teams_in = box.get("teams") or []
            players_in = box.get("players") or []
            teams_out = [t for t in (_slim_team_box(x) for x in teams_in) if t]
            players_out = [t for t in (_slim_player_box(x) for x in players_in) if t]
            summaries[gid] = {
                "boxscore": {"teams": teams_out, "players": players_out},
                "header": {"competitions": [{"date": comps[0].get("date") if comps else None}]},
            }
    print(f"  streamed {n} games, kept slim dict in memory", file=sys.stderr)
    return summaries


def refresh_scoreboard(d: date_cls) -> list[dict]:
    """Fetch ESPN scoreboard for date d and update scoreboards.json."""
    yyyymmdd = d.strftime("%Y%m%d")
    r = requests.get(ESPN_SCOREBOARD, params={"dates": yyyymmdd}, timeout=15)
    r.raise_for_status()
    events = (r.json() or {}).get("events") or []
    sb_path = DATA / "scoreboards.json"
    sb = json.loads(sb_path.read_text())
    sb[d.isoformat()] = events
    sb_path.write_text(json.dumps(sb))
    return events


# ---------------------------------------------------------------------------
# Build per-team game log + rolling features (from completed games only)
# ---------------------------------------------------------------------------

def build_glog_through(cutoff: date_cls,
                       summaries: dict | None = None,
                       scoreboards: dict | None = None) -> pd.DataFrame:
    """Per-team chronological game log of FINAL games up to (but not incl) cutoff."""
    if summaries is None:
        summaries = _load_summaries_streaming(DATA / "espn_summaries.json")
    if scoreboards is None:
        scoreboards = json.loads((DATA / "scoreboards.json").read_text())

    # Final games from scoreboards
    log = []
    for date_str, events in scoreboards.items():
        d = pd.Timestamp(date_str).date()
        if d >= cutoff:
            continue
        for ev in events or []:
            comp = (ev.get("competitions") or [{}])[0]
            status = (comp.get("status") or {}).get("type", {}).get("name", "")
            if status != "STATUS_FINAL":
                continue
            home = next((c for c in comp.get("competitors", []) if c.get("homeAway") == "home"), None)
            away = next((c for c in comp.get("competitors", []) if c.get("homeAway") == "away"), None)
            if not (home and away):
                continue
            try:
                hs = int(home.get("score") or 0)
                as_ = int(away.get("score") or 0)
            except ValueError:
                continue
            ha = (home.get("team") or {}).get("abbreviation")
            aa = (away.get("team") or {}).get("abbreviation")
            if not (ha and aa):
                continue
            gid = str(ev.get("id"))
            log.append((d, ha, aa, 1, hs, as_, gid))
            log.append((d, aa, ha, 0, as_, hs, gid))
    glog = pd.DataFrame(log, columns=["date", "team", "opp", "is_home", "team_pts", "opp_pts", "gid"])
    glog = glog.sort_values(["team", "date", "gid"]).reset_index(drop=True)
    glog["margin"] = glog["team_pts"] - glog["opp_pts"]
    glog["won"] = (glog["margin"] > 0).astype(int)

    # eFG per team-game from box scores
    efg_by_team_gid = {}
    for gid, data in summaries.items():
        if not data:
            continue
        for tb in (data.get("boxscore", {}) or {}).get("teams", []) or []:
            t = (tb.get("team") or {}).get("abbreviation")
            if not t:
                continue
            stats = tb.get("statistics") or []
            fgm = fga = tpm = None
            for s in stats:
                name = s.get("name") or ""
                val = s.get("displayValue") or ""
                if name == "fieldGoalsMade-fieldGoalsAttempted" and "-" in str(val):
                    try:
                        a, b = str(val).split("-"); fgm, fga = int(a), int(b)
                    except Exception:
                        pass
                elif name == "threePointFieldGoalsMade-threePointFieldGoalsAttempted" and "-" in str(val):
                    try:
                        a, _ = str(val).split("-"); tpm = int(a)
                    except Exception:
                        pass
            if fga and fgm is not None and tpm is not None and fga > 0:
                efg_by_team_gid[(t, str(gid))] = (fgm + 0.5 * tpm) / fga
    glog["efg"] = glog.apply(lambda r: efg_by_team_gid.get((r["team"], r["gid"])), axis=1)
    return glog


def rolling_for_team_at(glog: pd.DataFrame, team: str, on_date: date_cls) -> dict | None:
    g = glog[(glog["team"] == team) & (glog["date"] < on_date)].sort_values(["date", "gid"])
    if len(g) < 5:
        return None
    last20 = g.tail(20)
    last10 = g.tail(10)
    last_date = g["date"].iloc[-1]
    rest = (on_date - last_date).days
    return {
        "rolling_ppg_off": float(last20["team_pts"].mean()),
        "rolling_ppg_def": float(last20["opp_pts"].mean()),
        "rolling_margin_20": float(last20["margin"].mean()),
        "rolling_margin_10": float(last10["margin"].mean()),
        "rolling_winpct_20": float(last20["won"].mean()),
        "rolling_winpct_10": float(last10["won"].mean()),
        "rolling_efg": float(last20["efg"].mean()) if last20["efg"].notna().any() else np.nan,
        "n_prior": int(len(g)),
        "rest_days": int(min(max(rest, 0), 14)),
        "is_b2b": int(rest <= 1),
    }


# ---------------------------------------------------------------------------
# Prev-season aggregates (2024-25)
# ---------------------------------------------------------------------------

def prev_season_agg(scoreboards: dict | None = None) -> pd.DataFrame:
    sb = scoreboards if scoreboards is not None else json.loads((DATA / "scoreboards.json").read_text())
    rows = []
    for date_str, events in sb.items():
        d = pd.Timestamp(date_str).date()
        if d < pd.Timestamp("2024-10-01").date() or d >= pd.Timestamp("2025-07-01").date():
            continue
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
            rows.append({"team": ha, "m": hs - as_, "won": int(hs > as_)})
            rows.append({"team": aa, "m": as_ - hs, "won": int(as_ > hs)})
    return (pd.DataFrame(rows).groupby("team")
            .agg(prev_net_rating=("m", "mean"), prev_winpct=("won", "mean")))


# ---------------------------------------------------------------------------
# RAPM lineup impact (from recent rotation, since DNP unknown pre-game)
# ---------------------------------------------------------------------------

def precompute_recent_lineups(summaries: dict, on_date: date_cls
                              ) -> dict[str, dict[str, list[int]]]:
    """One-pass walk of summaries → {team: {pid: [minutes_last_N]}}.

    Each team's last 5 completed games preceding `on_date` are aggregated
    so build_rapm_lineup() becomes O(1) per team.
    """
    by_team: dict[str, list[dict]] = defaultdict(list)
    for gid, data in summaries.items():
        if not data:
            continue
        hdr = data.get("header") or {}
        date_iso = (hdr.get("competitions") or [{}])[0].get("date")
        if not date_iso:
            continue
        try:
            d = datetime.fromisoformat(str(date_iso).replace("Z", "+00:00")).date()
        except ValueError:
            continue
        if d >= on_date:
            continue
        for tb in (data.get("boxscore", {}) or {}).get("players", []) or []:
            t = (tb.get("team") or {}).get("abbreviation")
            if not t:
                continue
            players = []
            for sg in tb.get("statistics") or []:
                for ath in sg.get("athletes") or []:
                    a = ath.get("athlete") or {}
                    pid = a.get("id")
                    if not pid:
                        continue
                    stats = ath.get("stats") or []
                    try:
                        minutes = int(stats[0]) if stats and stats[0] not in ("", "-") else 0
                    except (TypeError, ValueError):
                        minutes = 0
                    players.append({"pid": str(pid), "min": minutes,
                                    "dnp": bool(ath.get("didNotPlay"))})
            if players:
                by_team[t].append({"date": d, "players": players})

    out: dict[str, dict[str, list[int]]] = {}
    for team, games in by_team.items():
        recent = sorted(games, key=lambda x: x["date"])[-5:]
        pmins: dict[str, list[int]] = defaultdict(list)
        for g in recent:
            for p in g["players"]:
                if p["dnp"]:
                    continue
                pmins[p["pid"]].append(p["min"])
        out[team] = dict(pmins)
    return out


def build_rapm_lineup(team: str, recent_lineups: dict[str, dict[str, list[int]]],
                      rapm_lookup: dict[str, float],
                      out_pids: set[str] | None = None
                      ) -> tuple[float, int, float]:
    """Sum (rapm × avg_minutes_last_5) / 48 for each rotation player on `team`.

    The /48 normalization (A.3 / variant #14) matches training-time
    walk_forward.add_rapm_lineup_features, which produces
    Σ(min × RAPM) / 48. Without this, inference values were 48× too
    large vs training distribution.

    Returns (impact, n_active, impact_lost_to_injuries). impact and
    impact_lost are normalized; the lost-impact figure represents the
    drop in min-weighted lineup quality due to OUT injuries (in the
    same units as the feature itself).
    """
    pmins = recent_lineups.get(team) or {}
    out_pids = out_pids or set()
    impact_sum = 0.0
    min_total = 0.0
    n_active = 0
    impact_lost = 0.0
    for pid, mins in pmins.items():
        if not mins:
            continue
        avg_min = float(np.mean(mins))
        if avg_min < 5:  # filter out garbage-time-only players
            continue
        contribution = rapm_lookup.get(pid, 0) * avg_min
        if pid in out_pids:
            impact_lost += contribution / 48.0
            continue
        n_active += 1
        impact_sum += contribution
        min_total += avg_min
    if min_total < 24:
        return 0.0, n_active, impact_lost
    return impact_sum / 48.0, n_active, impact_lost


def build_darko_lineup(team: str, recent_lineups: dict[str, dict[str, list[int]]],
                       darko_lookup: dict[str, dict[str, float]],
                       out_pids: set[str] | None = None
                       ) -> tuple[float, float, float, int]:
    """Sum (DPM × avg_minutes_last_5) for each rotation player on `team`.

    darko_lookup maps espn_id → {"dpm": float, "o_dpm": float, "d_dpm": float}
    using the most recent DPM strictly before today's game.
    Returns (dpm_impact, o_dpm_impact, d_dpm_impact, n_active).
    """
    pmins = recent_lineups.get(team) or {}
    out_pids = out_pids or set()
    dpm_imp = o_imp = d_imp = 0.0
    n_active = 0
    for pid, mins in pmins.items():
        if not mins:
            continue
        avg_min = float(np.mean(mins))
        if avg_min < 5:
            continue
        if pid in out_pids:
            continue
        rec = darko_lookup.get(pid)
        if not rec:
            continue
        dpm_imp += rec["dpm"] * avg_min
        o_imp += rec["o_dpm"] * avg_min
        d_imp += rec["d_dpm"] * avg_min
        n_active += 1
    return dpm_imp, o_imp, d_imp, n_active


# ---------------------------------------------------------------------------
# Polymarket live price lookup
# ---------------------------------------------------------------------------

def find_pm_market(d: date_cls, away: str, home: str) -> dict | None:
    """Return Gamma market dict for the moneyline of `away @ home` on date d."""
    away_pm = ESPN_TO_PM.get(away, away.lower())
    home_pm = ESPN_TO_PM.get(home, home.lower())
    slug = f"nba-{away_pm}-{home_pm}-{d.isoformat()}"
    # Look up event by slug (Gamma allows ?slug=...)
    try:
        r = requests.get(GAMMA_EVENTS, params={"slug": slug}, timeout=10)
        r.raise_for_status()
        events = r.json() or []
    except Exception as exc:
        print(f"  ! gamma error {exc}", file=sys.stderr)
        return None
    if not events:
        return None
    ev = events[0]
    # Find the moneyline market (the "Team A vs. Team B" question, no "spread" / "O/U" / "will the")
    for m in (ev.get("markets") or []):
        q = (m.get("question") or "")
        if not (" vs." in q or " vs " in q):
            continue
        if "Spread" in q or "O/U" in q or "Will the" in q or "Total" in q:
            continue
        return m
    return None


def fetch_clob_price(token_id: str, side: str = "BUY") -> float | None:
    """Fetch CLOB midpoint-ish price (best ask for BUY, best bid for SELL)."""
    try:
        r = requests.get(CLOB_PRICE, params={"token_id": token_id, "side": side}, timeout=10)
        r.raise_for_status()
        return float(r.json().get("price"))
    except Exception as exc:
        print(f"  ! clob error {exc}", file=sys.stderr)
        return None


def get_pm_team_prob(market: dict, team_abbr: str) -> tuple[float | None, str | None]:
    """Return (live yes-side price for team, token_id) or (None, None)."""
    name = ABBR_TO_NAME.get(team_abbr, "").lower()
    if not name:
        return None, None
    try:
        tokens = json.loads(market.get("clobTokenIds") or "[]")
        outcomes = json.loads(market.get("outcomes") or "[]")
    except (TypeError, json.JSONDecodeError):
        return None, None
    for tid, oc in zip(tokens, outcomes):
        oc_low = oc.lower().strip()
        if name in oc_low or oc_low in name:
            # BUY price = ask = what we'd pay = (mid + half-spread)
            bid = fetch_clob_price(tid, side="SELL")
            ask = fetch_clob_price(tid, side="BUY")
            if bid is None and ask is None:
                return None, tid
            if bid is None:
                return ask, tid
            if ask is None:
                return bid, tid
            return (bid + ask) / 2, tid  # mid
    return None, None


# ---------------------------------------------------------------------------
# Kelly sizing
# ---------------------------------------------------------------------------

def kelly_fraction(p_blend: float, p_market: float) -> float:
    if p_market <= 0 or p_market >= 1:
        return 0.0
    return max(0.0, (1 / p_market * p_blend - 1) / (1 / p_market - 1))


# ---------------------------------------------------------------------------
# Build a single feature row (matching training schema)
# ---------------------------------------------------------------------------

def build_feature_row(home: str, away: str, on_date: date_cls,
                      glog: pd.DataFrame, prev_agg: pd.DataFrame, side: str,
                      recent_lineups: dict, rapm_lookup: dict,
                      darko_lookup: dict | None = None,
                      roster_lookup: dict | None = None,
                      kf_lookup: dict | None = None,
                      injuries_by_team: dict[str, list[dict]] | None = None,
                      ) -> dict | None:
    team = home if side == "home" else away
    opp  = away if side == "home" else home
    t_roll = rolling_for_team_at(glog, team, on_date)
    o_roll = rolling_for_team_at(glog, opp, on_date)
    if not t_roll or not o_roll:
        return None
    inj = injuries_by_team or {}
    from _injuries import out_pids as _out_pids  # noqa: E402
    out_team = _out_pids(inj.get(team, []))
    out_opp  = _out_pids(inj.get(opp,  []))
    rapm_team, n_team_active, lost_team = build_rapm_lineup(
        team, recent_lineups, rapm_lookup, out_team)
    rapm_opp,  n_opp_active,  lost_opp  = build_rapm_lineup(
        opp,  recent_lineups, rapm_lookup, out_opp)
    darko_lookup = darko_lookup or {}
    d_team, d_o_team, d_d_team, n_d_team = build_darko_lineup(
        team, recent_lineups, darko_lookup, out_team)
    d_opp, d_o_opp, d_d_opp, n_d_opp = build_darko_lineup(
        opp, recent_lineups, darko_lookup, out_opp)
    roster_lookup = roster_lookup or {}
    sy = on_date.year if on_date.month >= 10 else on_date.year - 1
    rost_team = roster_lookup.get((sy, team), {})
    rost_opp = roster_lookup.get((sy, opp), {})
    kf_lookup = kf_lookup or {}
    kf_team = kf_lookup.get(team, {})
    kf_opp = kf_lookup.get(opp, {})
    kf_strength_team = kf_team.get("kf_strength", 0.0)
    kf_strength_opp = kf_opp.get("kf_strength", 0.0)
    kf_unc_team = kf_team.get("kf_uncertainty", 0.0)
    kf_unc_opp = kf_opp.get("kf_uncertainty", 0.0)
    pn = prev_agg.loc[team] if team in prev_agg.index else pd.Series({"prev_net_rating": np.nan, "prev_winpct": np.nan})
    on = prev_agg.loc[opp]  if opp  in prev_agg.index else pd.Series({"prev_net_rating": np.nan, "prev_winpct": np.nan})
    home_b2b = (rolling_for_team_at(glog, home, on_date) or {}).get("is_b2b", 0)
    return {
        "team_abbr": team, "opp_abbr": opp, "side": side,
        "is_home": int(side == "home"),
        "rest_days": t_roll["rest_days"], "opp_rest_days": o_roll["rest_days"],
        "is_b2b": t_roll["is_b2b"],
        "rolling_ppg_off": t_roll["rolling_ppg_off"], "rolling_ppg_def": t_roll["rolling_ppg_def"],
        "rolling_efg": t_roll["rolling_efg"],
        # A.1+A.2: keep raw [winpct_20, winpct_10, margin_10] for back-compat
        # with older artifacts; new artifact uses margin_velocity instead.
        "rolling_winpct_20": t_roll["rolling_winpct_20"], "rolling_winpct_10": t_roll["rolling_winpct_10"],
        "rolling_margin_20": t_roll["rolling_margin_20"], "rolling_margin_10": t_roll["rolling_margin_10"],
        "rolling_margin_velocity": (t_roll["rolling_margin_10"]
                                       - t_roll["rolling_margin_20"]),
        "opp_rolling_ppg_off": o_roll["rolling_ppg_off"], "opp_rolling_ppg_def": o_roll["rolling_ppg_def"],
        "opp_rolling_efg": o_roll["rolling_efg"],
        "opp_rolling_winpct_20": o_roll["rolling_winpct_20"], "opp_rolling_winpct_10": o_roll["rolling_winpct_10"],
        "opp_rolling_margin_20": o_roll["rolling_margin_20"], "opp_rolling_margin_10": o_roll["rolling_margin_10"],
        "opp_rolling_margin_velocity": (o_roll["rolling_margin_10"]
                                           - o_roll["rolling_margin_20"]),
        "n_prior": t_roll["n_prior"], "opp_n_prior": o_roll["n_prior"],
        "prev_net_rating": pn["prev_net_rating"], "prev_winpct": pn["prev_winpct"],
        "opp_prev_net_rating": on["prev_net_rating"], "opp_prev_winpct": on["prev_winpct"],
        "prev_net_rating_diff": pn["prev_net_rating"] - on["prev_net_rating"],
        "prev_winpct_diff": pn["prev_winpct"] - on["prev_winpct"],
        "rest_diff": t_roll["rest_days"] - o_roll["rest_days"],
        "home_team_b2b": home_b2b,
        "rapm_lineup_impact": rapm_team, "opp_rapm_lineup_impact": rapm_opp,
        "rapm_lineup_diff": rapm_team - rapm_opp,
        "rapm_n_active": n_team_active, "opp_rapm_n_active": n_opp_active,
        # DARKO DPM (daily-updated, leak-safe with strict-prior date lookup)
        "darko_lineup_impact": d_team, "opp_darko_lineup_impact": d_opp,
        "darko_lineup_diff": d_team - d_opp,
        "darko_o_lineup_impact": d_o_team, "opp_darko_o_lineup_impact": d_o_opp,
        "darko_d_lineup_impact": d_d_team, "opp_darko_d_lineup_impact": d_d_opp,
        "darko_n_active": n_d_team, "opp_darko_n_active": n_d_opp,
        # Roster continuity vs prior season + roster strength change
        "roster_continuity": rost_team.get("roster_continuity", 0.0),
        "roster_strength_change": rost_team.get("roster_strength_change", 0.0),
        "opp_roster_continuity": rost_opp.get("roster_continuity", 0.0),
        "opp_roster_strength_change": rost_opp.get("roster_strength_change", 0.0),
        # Kalman team-strength latent state (C.16 / variant #18+)
        "kf_strength_team": kf_strength_team,
        "kf_strength_opp": kf_strength_opp,
        "kf_strength_diff": kf_strength_team - kf_strength_opp,
        "kf_uncertainty_team": kf_unc_team,
        "kf_uncertainty_opp": kf_unc_opp,
        "kf_uncertainty_sum": kf_unc_team + kf_unc_opp,
        # Reporting-only (not used as model features): how much
        # rapm_lineup_impact was zeroed out due to OUT injuries.
        "rapm_lost_team": lost_team, "rapm_lost_opp": lost_opp,
        "team_outs": [r["name"] for r in inj.get(team, []) if r["kind"] == "OUT"],
        "opp_outs":  [r["name"] for r in inj.get(opp,  []) if r["kind"] == "OUT"],
        "team_uncertain": [r["name"] for r in inj.get(team, []) if r["kind"] == "UNCERTAIN"],
        "opp_uncertain":  [r["name"] for r in inj.get(opp,  []) if r["kind"] == "UNCERTAIN"],
    }


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--date", default=None, help="ISO date YYYY-MM-DD; default = today (UTC)")
    ap.add_argument("--bankroll", type=float, default=100.0)
    ap.add_argument("--kelly-frac", type=float, default=0.15,
                    help="fractional Kelly multiplier. Lowered from 0.25 to "
                         "0.15 on 2026-05-07 after expanded dataset (1356 rows) "
                         "showed true Sharpe ~0.4-1.0 (not the over-optimistic "
                         "1.79 measured on 526 rows). 0.15-Kelly maintains the "
                         "same risk-of-ruin profile when edge is ~1/3 of what "
                         "we previously thought.")
    ap.add_argument("--edge-threshold", type=float, default=0.06,
                    help="minimum edge (p_blend - p_market_mid) to log a paper "
                         "trade. Raised from 0.01 to 0.06 on 2026-05-08 after "
                         "edge-distribution analysis showed [0.01, 0.06) "
                         "trades were collectively net-losing. New default "
                         "improves cross-season Sharpe 0.71 → 0.97 and win "
                         "rate 62.5% → 66.2%.")
    ap.add_argument("--taker-cost", type=float, default=0.01,
                    help="taker cost added to mid to model fill (matches walk-forward)")
    ap.add_argument("--no-refresh", action="store_true",
                    help="don't re-fetch ESPN scoreboard for the date")
    ap.add_argument("--artifact", default=str(DATA / "artifact.pkl"))
    ap.add_argument("--snapshot",
                    default="manual",
                    choices=["overnight", "morning", "pretip", "final", "manual"],
                    help="label for this run; lets dedupe distinguish "
                         "intra-day re-runs so we capture price evolution. "
                         "'final' = tip-5min, captures any last-minute "
                         "lineup changes the pretip snapshot might miss.")
    ap.add_argument("--game-id", default=None,
                    help="restrict prediction to one ESPN game id (e.g. 401871334)")
    args = ap.parse_args()

    target_date = (date_cls.fromisoformat(args.date) if args.date
                   else datetime.utcnow().date())
    print(f"[predict_today] date = {target_date}", file=sys.stderr)

    # Load artifact
    with open(args.artifact, "rb") as f:
        bundle = pickle.load(f)
    print(f"  artifact: feature_set={bundle['feature_set']}  "
          f"alpha={bundle['alpha']:+.3f} gamma={bundle['gamma']:+.3f}  "
          f"trained-thru {bundle['cal_max_date']}", file=sys.stderr)

    # Refresh scoreboard
    if not args.no_refresh:
        events = refresh_scoreboard(target_date)
    else:
        sb = json.loads((DATA / "scoreboards.json").read_text())
        events = sb.get(target_date.isoformat(), [])

    if not events:
        print("  no NBA events scheduled — exiting", file=sys.stderr)
        return 0

    # Load big caches ONCE per run
    print("  loading espn_summaries.json ...", file=sys.stderr)
    summaries = _load_summaries_streaming(DATA / "espn_summaries.json")
    print("  loading scoreboards.json ...", file=sys.stderr)
    scoreboards = json.loads((DATA / "scoreboards.json").read_text())
    # Use season-vintage rapm_2025_26.parquet (strict convention — only
    # 2024-25 and earlier stints; matches the training feature distribution).
    # Falls back to legacy rapm.parquet if season-vintage missing.
    rapm_path = DATA / "rapm_2025_26.parquet"
    if not rapm_path.exists():
        rapm_path = DATA / "rapm.parquet"
    rapm_df = pd.read_parquet(rapm_path)
    rapm_lookup = dict(zip(rapm_df["player_id"].astype(str), rapm_df["rapm"]))

    # Kalman team-strength — latest pre-game state per team (date < target).
    kf_path = DATA / "kf_features.parquet"
    kf_lookup: dict[str, dict[str, float]] = {}
    if kf_path.exists():
        kf_df = pd.read_parquet(kf_path)
        kf_df["date"] = pd.to_datetime(kf_df["date"]).dt.date
        kf_pre = kf_df[kf_df["date"] < target_date].sort_values(
            ["team", "date"])
        for team_abbr, grp in kf_pre.groupby("team"):
            tail = grp.iloc[-1]
            kf_lookup[team_abbr] = {
                "kf_strength": float(tail["kf_strength_pre"]),
                "kf_uncertainty": float(tail["kf_uncertainty_pre"]),
            }
        print(f"  loaded KF state for {len(kf_lookup)} teams "
              f"(latest as-of < {target_date})", file=sys.stderr)

    # Roster features — per (season, team_abbr) → continuity + strength_change.
    # Refreshed by build_roster_features.py in Sunday cron.
    roster_path = DATA / "roster_features.parquet"
    roster_lookup: dict[tuple[int, str], dict[str, float]] = {}
    if roster_path.exists():
        rf = pd.read_parquet(roster_path)
        for _, r in rf.iterrows():
            roster_lookup[(int(r["season"]), r["team_abbr"])] = {
                "roster_continuity": float(r["roster_continuity"]),
                "roster_strength_change": float(r["roster_strength_change"]),
            }
        print(f"  loaded roster features for {len(roster_lookup)} (season, team)",
              file=sys.stderr)

    # DARKO DPM lookup — keyed by espn_id, value is the LATEST DPM/oDPM/dDPM
    # strictly before target_date (no same-day leak; DARKO publishes morning-of
    # so DPM[D-1] reflects post-D-2 / pre-D-1 ratings — used as the most
    # recent pre-game info we have for date D).
    darko_path = DATA / "darko_history.parquet"
    darko_lookup: dict[str, dict[str, float]] = {}
    if darko_path.exists():
        ddf = pd.read_parquet(darko_path,
                              columns=["espn_id", "date", "dpm", "o_dpm", "d_dpm"])
        ddf["date"] = pd.to_datetime(ddf["date"]).dt.date
        ddf = ddf[ddf["date"] < target_date].sort_values(["espn_id", "date"])
        for pid, grp in ddf.groupby("espn_id"):
            tail = grp.iloc[-1]
            darko_lookup[str(pid)] = {
                "dpm": float(tail["dpm"]),
                "o_dpm": float(tail["o_dpm"]),
                "d_dpm": float(tail["d_dpm"]),
            }
        print(f"  loaded DARKO ratings for {len(darko_lookup)} players "
              f"(latest as-of < {target_date})", file=sys.stderr)
    else:
        print("  WARN: darko_history.parquet missing — darko_* features = 0",
              file=sys.stderr)

    print("  building glog + prev-season agg + recent lineups ...", file=sys.stderr)
    glog = build_glog_through(target_date, summaries=summaries, scoreboards=scoreboards)
    prev = prev_season_agg(scoreboards=scoreboards)
    recent_lineups = precompute_recent_lineups(summaries, target_date)

    # Pre-load existing log keys so we don't re-ping Discord on duplicate runs.
    # The snapshot field lets the same (game, side) be logged multiple times
    # per day when re-run as overnight / morning / pretip.
    existing_keys: set[tuple[str, str, str, str]] = set()
    last_pm: dict[tuple[str, str, str], tuple[str, float, float]] = {}
    if PAPER_LOG.exists():
        existing = pd.read_csv(PAPER_LOG)
        if "snapshot" not in existing.columns:
            existing["snapshot"] = "manual"
        existing_keys = set(zip(
            existing["game_id"].astype(str), existing["side"],
            existing["game_date"], existing["snapshot"].astype(str),
        ))
        # For each (gid,side,date) keep the most recent prior snapshot's
        # PM mid + blend so we can show evolution in the embed.
        for _, r in existing.sort_values("logged_at").iterrows():
            last_pm[(str(r["game_id"]), r["side"], r["game_date"])] = (
                str(r["snapshot"]), float(r.get("p_pm", 0.0)),
                float(r.get("p_blend", 0.0)),
            )

    # Per-game prediction
    rows = []
    for ev in events:
        comp = (ev.get("competitions") or [{}])[0]
        status = (comp.get("status") or {}).get("type", {}).get("name", "")
        if status not in ("STATUS_SCHEDULED", "STATUS_PRE", "STATUS_PRE_GAME"):
            continue
        home = next((c for c in comp.get("competitors", []) if c.get("homeAway") == "home"), None)
        away = next((c for c in comp.get("competitors", []) if c.get("homeAway") == "away"), None)
        if not (home and away):
            continue
        ha = (home.get("team") or {}).get("abbreviation")
        aa = (away.get("team") or {}).get("abbreviation")
        gid = str(ev.get("id"))
        if args.game_id and gid != str(args.game_id):
            continue
        print(f"\n  game {aa} @ {ha}  (id={gid})  [{args.snapshot}]",
              file=sys.stderr)

        market = find_pm_market(target_date, aa, ha)
        if not market:
            print("    no PM moneyline — skipping", file=sys.stderr)
            continue

        # Pre-game injury feed (per-game ESPN call).
        injuries = _injuries.fetch_pregame_injuries(gid)
        for tm, lst in injuries.items():
            outs = [r["name"] for r in lst if r["kind"] == "OUT"]
            unc  = [r["name"] for r in lst if r["kind"] == "UNCERTAIN"]
            if outs or unc:
                print(f"    injuries[{tm}]  OUT: {outs or '—'}   "
                      f"flagged: {unc or '—'}", file=sys.stderr)

        # Benter principle: predict P(home wins) once. Derive away-side as 1-p
        # so probabilities sum to 1 by construction (no both-sides-BET pathology).
        row = build_feature_row(ha, aa, target_date, glog, prev, "home",
                                recent_lineups, rapm_lookup,
                                darko_lookup=darko_lookup,
                                roster_lookup=roster_lookup,
                                kf_lookup=kf_lookup,
                                injuries_by_team=injuries)
        if row is None:
            print(f"    feature build failed", file=sys.stderr)
            continue
        X = np.array([[row[f] if pd.notna(row.get(f)) else 0
                       for f in bundle["features"]]])
        p_raw_home = float(bundle["booster"].predict_proba(X)[:, 1][0])
        cap = float(bundle.get("cap", 0.999))
        p_cal_home = float(np.clip(bundle["isotonic"].predict([p_raw_home])[0],
                                     1 - cap, cap))
        p_pm_home, token_home = get_pm_team_prob(market, ha)
        p_pm_away, token_away = get_pm_team_prob(market, aa)
        if p_pm_home is None or not (0 < p_pm_home < 1):
            print(f"    no PM price for home", file=sys.stderr)
            continue
        p_blend_home = float(np.clip(
            expit(bundle["alpha"] * logit(p_cal_home)
                  + bundle["gamma"] * logit(p_pm_home)),
            1e-3, 1 - 1e-3))
        edge_home = p_blend_home - p_pm_home
        edge_away = -edge_home  # by construction; both-side decision is single

        # Required-features gate (added 2026-05-18, parallel to tennis fix).
        # Strict mode: if any required feature is NaN/sentinel on EITHER team,
        # force PASS. Triggered by the CLE vs NY embed where NY had eFG=NaN +
        # rapm_n_active=0 + is_b2b=NaN, yet a $5.60 bet still fired on CLE.
        # The model fillna(0) was masking missing-data rows from the
        # decision-time safety check.
        gate_reason_missing: list[str] = []
        for f_ in ("rolling_efg", "opp_rolling_efg",
                   "rolling_ppg_off", "opp_rolling_ppg_off"):
            v = row.get(f_)
            if v is None or (isinstance(v, float) and pd.isna(v)):
                gate_reason_missing.append(f_)
        # rapm_n_active = 0 is the sentinel for "no rotation known"
        # (real rotations have 7-10 active players). Treat 0 as missing.
        if int(row.get("rapm_n_active", 0) or 0) == 0:
            gate_reason_missing.append("rapm_n_active=0")
        if int(row.get("opp_rapm_n_active", 0) or 0) == 0:
            gate_reason_missing.append("opp_rapm_n_active=0")
        missing_inputs = bool(gate_reason_missing)

        # Pick the +edge side (one bet per game). Tie/no-edge → log home as PASS.
        if edge_home >= args.edge_threshold:
            chosen = "home"
        elif edge_away >= args.edge_threshold:
            chosen = "away"
        else:
            chosen = "home" if edge_home >= edge_away else "away"

        if chosen == "home":
            side, team_abbr, opp_abbr = "home", ha, aa
            p_pm = p_pm_home; p_blend = p_blend_home; edge = edge_home
            token = token_home or ""
            p_cal = p_cal_home; p_raw = p_raw_home
        else:
            side, team_abbr, opp_abbr = "away", aa, ha
            p_pm = (p_pm_away if (p_pm_away is not None and 0 < p_pm_away < 1)
                    else 1 - p_pm_home)
            p_blend = 1 - p_blend_home; edge = edge_away
            token = token_away or ""
            p_cal = 1 - p_cal_home; p_raw = 1 - p_raw_home

        fill = p_pm + args.taker_cost
        kf = (args.kelly_frac * kelly_fraction(p_blend, fill)
              if edge >= args.edge_threshold and fill < 0.99 else 0.0)
        stake = args.bankroll * kf
        decision = "BET" if stake >= 0.50 else "PASS"
        # Hard gate: missing-data PASS overrides any BET, regardless of edge.
        if missing_inputs and decision == "BET":
            print(f"    [missing-inputs gate] PASS: "
                  f"{','.join(gate_reason_missing)}", file=sys.stderr)
            decision = "PASS"
            stake = 0.0
            kf = 0.0

        # Note: when 'side' is away, the row's feature_row was built for the
        # home side. We pass it to Discord with the chosen-side framing —
        # the comparison table reads correctly because feature_row uses
        # team_abbr=home, opp_abbr=away. For the embed we override.
        if side == "away":
            row_for_embed = build_feature_row(ha, aa, target_date, glog, prev,
                                              "away", recent_lineups, rapm_lookup,
                                              darko_lookup=darko_lookup,
                                              roster_lookup=roster_lookup,
                                              kf_lookup=kf_lookup,
                                              injuries_by_team=injuries) or row
        else:
            row_for_embed = row

        print(f"    {side:<4} {team_abbr:<4}  p_raw={p_raw:.3f}  p_cal={p_cal:.3f}  "
              f"p_pm={p_pm:.3f}  fill={fill:.3f}  p_blend={p_blend:.3f}  edge={edge:+.3f}  "
              f"kelly={kf:.3f}  stake=${stake:.2f}  -> {decision}",
              file=sys.stderr)

        rows.append({
            "logged_at": datetime.utcnow().isoformat(timespec="seconds"),
            "game_date": target_date.isoformat(), "game_id": gid,
            "snapshot": args.snapshot,
            "side": side, "team_abbr": team_abbr, "opp_abbr": opp_abbr,
            "p_raw": p_raw, "p_cal": p_cal, "p_pm": p_pm, "fill": fill, "p_blend": p_blend,
            "edge": edge, "kelly_frac": kf,
            "decision": decision, "stake": stake,
            "bankroll": args.bankroll, "token_id": token,
            "outcome": "", "pnl": "",  # filled by settle_paper
        })

        already_logged = (gid, side, target_date.isoformat(),
                          args.snapshot) in existing_keys
        should_ping = decision == "BET" or edge > 0  # skip neg-edge PASS pings
        if not already_logged and should_ping:
            if decision == "PASS":
                if 0 < edge < args.edge_threshold:
                    pass_reason = (f"edge `{edge:+.3f}` below "
                                   f"`{args.edge_threshold:.2f}` threshold")
                elif fill >= 0.99:
                    pass_reason = f"fill `{fill:.3f}` ≥ 0.99 (no upside)"
                else:
                    pass_reason = f"stake `${stake:.2f}` < $0.50 floor"
            else:
                pass_reason = None
            prior = last_pm.get((gid, side, target_date.isoformat()))
            _discord.post("", embeds=[_discord.bet_embed(
                side=side, team=team_abbr, opp=opp_abbr,
                p_blend=p_blend, p_pm=p_pm, fill=fill, edge=edge,
                kelly_frac=kf, stake=stake,
                p_raw=p_raw, p_cal=p_cal,
                game_date=target_date.isoformat(),
                feature_row=row_for_embed,
                snapshot=args.snapshot, prior=prior,
                pass_reason=pass_reason,
            )])

        # Primary BETs-only channel — every NBA BET (single variant)
        if _primary_bets is not None and decision == "BET":
            pm_event = {}
            if _pm_lookup is not None:
                # Apply ESPN_TO_PM to handle abbreviation mismatches
                # (e.g. ESPN uses NOP but Polymarket uses 'no' for the
                # New Orleans Pelicans). Same pattern as MLB_TO_PM.
                pm_event = _pm_lookup.lookup_event(
                    sport="nba",
                    away_abbr=ESPN_TO_PM.get(aa, aa.lower()),
                    home_abbr=ESPN_TO_PM.get(ha, ha.lower()),
                    game_date=target_date.isoformat(),
                    gamma_path=str(DATA / "gamma_events.json"))
            # Fallback when gamma cache hasn't picked up today yet:
            # construct the slug locally from the same map find_pm_market
            # uses for the live Gamma fetch.
            if not pm_event.get("slug"):
                pm_event = {**pm_event,
                                "slug": (f"nba-{ESPN_TO_PM.get(aa, aa.lower())}"
                                            f"-{ESPN_TO_PM.get(ha, ha.lower())}"
                                            f"-{target_date.isoformat()}")}
            _primary_bets.post_primary_bet(
                sport="nba", team=team_abbr, opp=opp_abbr,
                p_blend=p_blend, p_market=p_pm, edge=edge,
                stake=stake, fill=fill, side=side,
                kelly_frac=kf,
                pm_event_slug=pm_event.get("slug"),
                pm_image_url=pm_event.get("image_url"),
                feature_block=_discord.format_feature_block(
                    team_abbr, opp_abbr, row_for_embed),
                refit_at=(Path(args.artifact)
                              if Path(args.artifact).exists() else None),
                n_rows=bundle.get("n_cal") or bundle.get("n_train"),
                footer_extra=f"snapshot={args.snapshot}")

    if not rows:
        print("  no rows logged", file=sys.stderr)
        _discord.post(f"no signals on {target_date.isoformat()} — "
                      f"{sum(1 for ev in events if (ev.get('competitions') or [{}])[0].get('status', {}).get('type', {}).get('name', '') in ('STATUS_SCHEDULED', 'STATUS_PRE'))} games scanned")
        return 0

    new_df = pd.DataFrame(rows)
    new_df = new_df[~new_df.apply(
        lambda r: (str(r["game_id"]), r["side"], r["game_date"],
                   r["snapshot"]) in existing_keys, axis=1)]
    if PAPER_LOG.exists():
        existing = pd.read_csv(PAPER_LOG)
        out = pd.concat([existing, new_df], ignore_index=True)
    else:
        out = new_df
    PAPER_LOG.parent.mkdir(exist_ok=True)
    out.to_csv(PAPER_LOG, index=False)
    print(f"\n  wrote {len(new_df)} new rows to {PAPER_LOG} (total {len(out)})", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
