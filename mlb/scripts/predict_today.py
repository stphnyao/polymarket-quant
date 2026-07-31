#!/usr/bin/env python3
"""Daily MLB inference + paper-trade logger + Discord poster.

For each MLB regular-season game on the target date:
  1. Fetch metadata (probable starter, venue, time) from MLB Stats API
  2. Fetch Polymarket gamma + tip-time price for the moneyline
  3. Build feature vector for both home and away perspectives
  4. Run CatBoost → iso → α/γ blend
  5. Decide BET/PASS at edge_threshold (default 0.06)
  6. Log row to paper_trades.csv
  7. Post Discord embed

Usage:
    python3 mlb/scripts/predict_today.py
    python3 mlb/scripts/predict_today.py --date 2026-05-09
    python3 mlb/scripts/predict_today.py --no-discord    # dry-run
    python3 mlb/scripts/predict_today.py --snapshot pretip

Approximation note: this MVP uses each team's MOST-RECENT cached feature
row as a proxy for tonight's pre-game state. The drift is ~one game in
~100-160, so feature values are off by at most ~1-3% (EWMA half-life=15
gives last game ~4.5% influence). For production v2 we should rebuild
features with synthetic-future-row injection. For paper-trade MVP this
is acceptable.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import pickle
import sys
from datetime import date, datetime, timezone, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import requests

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data" / "historical"
PAPER_CSV = ROOT / "data" / "paper_trades.csv"

sys.path.insert(0, str(ROOT / "scripts"))
# shared/ for primary_bets + pm_event_lookup
for _candidate in (ROOT.parent / "shared", Path("/opt/shared")):
    if _candidate.exists() and str(_candidate) not in sys.path:
        sys.path.insert(0, str(_candidate))
        break

# Reuse shared MLB→PM slug map
from fetch_polymarket import MLB_TO_PM, MLB_TEAM_IDS  # noqa: E402
try:
    import primary_bets as _primary_bets  # type: ignore
    import pm_event_lookup as _pm_lookup  # type: ignore
except ImportError:
    _primary_bets = None
    _pm_lookup = None

STATS_BASE = "https://statsapi.mlb.com/api/v1"
GAMMA = "https://gamma-api.polymarket.com"
CLOB = "https://clob.polymarket.com"
UA = {"User-Agent": "polymarket-more-research/0.1"}
TIMEOUT = 15

# Game statuses we can still trade pre-first-pitch at the pretip price.
# Anything else (In Progress, Final, Game Over, Suspended, Postponed,
# Cancelled) is skipped by predict_today's main loop.
TRADEABLE_STATUSES = frozenset({"Scheduled", "Pre-Game", "Warmup", "Delayed Start"})

# Extreme moneyline mids are often stale or badly mapped on PM. Keeping them
# out of BET rows prevents one bad penny fill from dominating paper PnL.
MIN_BET_FILL = 0.05
MAX_BET_FILL = 0.95

# Discord caps: 6000 chars per message across all embeds, 10 embeds max.
# Budget at 4500 (not 5500) — on 2026-05-11 a 14-embed slate hit
# "Embed size exceeds maximum size of 6000" even though our local
# _embed_chars stayed under 5500. Discord seems to count something
# we don't (JSON wrapping per field, UTF-16 widths for emoji, etc),
# so we add a 1500-char safety margin instead of debugging their counter.
DISCORD_CHAR_BUDGET = 4500
DISCORD_EMBED_CAP = 10


def _embed_chars(e: dict) -> int:
    """Sum of all text fields in a Discord embed (for budget chunking)."""
    n = len(e.get("title", "")) + len(e.get("description", ""))
    for f in e.get("fields", []) or []:
        n += len(f.get("name", "")) + len(f.get("value", ""))
    n += len((e.get("footer") or {}).get("text", ""))
    return n


def chunk_embeds_for_discord(embeds: list[dict],
                                char_budget: int = DISCORD_CHAR_BUDGET,
                                embed_cap: int = DISCORD_EMBED_CAP) -> list[list[dict]]:
    """Pack embeds into batches that respect Discord's char + count caps.
    Greedy: each batch fills until next embed would exceed either limit."""
    out: list[list[dict]] = []
    batch: list = []; batch_chars = 0
    for e in embeds:
        ec = _embed_chars(e)
        if batch and (batch_chars + ec > char_budget
                        or len(batch) >= embed_cap):
            out.append(batch); batch, batch_chars = [], 0
        batch.append(e); batch_chars += ec
    if batch:
        out.append(batch)
    return out


# A/B variant configuration. Each variant has its own frozen artifact +
# Discord channel. The same paper_trades.csv records both with a
# `variant` column. See train_artifact.py for the locked HPs per variant.
VARIANT_CONFIGS = {
    "A": {
        "artifact": "artifact_A.pkl",
        "webhook_env": "MLB_DISCORD_WEBHOOK_A",
        "prefix_env": "MLB_DISCORD_PREFIX_A",
        "default_prefix": "[paper-mlb-A]",
    },
    "B": {
        "artifact": "artifact_B.pkl",
        "webhook_env": "MLB_DISCORD_WEBHOOK_B",
        "prefix_env": "MLB_DISCORD_PREFIX_B",
        "default_prefix": "[paper-mlb-B]",
    },
    # Variant C — Extra Trees 72-config ensemble + walk-forward panel α/γ
    # + 4 SP luck residual features. Δρ²(2026)=+0.0020, bk +$22.11, Sharpe
    # +2.61 on 2026 OOS (vs A's $9.21, Sharpe +0.64). Variant C is the
    # PRIMARY signal source — MLB_DISCORD_WEBHOOK (legacy unsuffixed env)
    # is reserved for variant C so it sends to the production channel.
    "C": {
        "artifact": "artifact_C.pkl",
        "webhook_env": "MLB_DISCORD_WEBHOOK_C",
        "prefix_env": "MLB_DISCORD_PREFIX",
        "default_prefix": "[paper-mlb-C]",
    },
    # Variant D — CatBoost (50/3/0.05) + iso + α/γ fit on ALL prior settled
    # PM data (online-walk-forward analog). Sim showed +12.4% PnL/$ /
    # Sharpe +1.48 / MaxDD -14% at thr=0.06 (vs C's prod baseline). Posts
    # to MLB_DISCORD_WEBHOOK_D if set, else falls back to MLB_DISCORD_WEBHOOK
    # so D's pings land alongside C's in the same channel by default.
    "D": {
        "artifact": "artifact_D.pkl",
        "webhook_env": "MLB_DISCORD_WEBHOOK",
        "webhook_fallback_env": "MLB_DISCORD_WEBHOOK",
        "prefix_env": "MLB_DISCORD_PREFIX_D",
        "default_prefix": "[paper-mlb-D]",
    },
    # Variant D1 — D + 5 lineup-career-vs-oppSP-hand features (D1 winner).
    # k-fold validated 2026-05-16: Δρ² +0.0010, PnL/$ +1.2pp, bk +$80 vs H3
    # over n=2,230 aggregated CV test predictions. Promoted from shadow
    # 2026-05-16 after passing all 3 validations (season-wise, 2026 OOS,
    # k-fold). Requires lookups: batter_career_splits.json (built
    # nightly by build_batter_career_splits_lookup.py) + today's lineups
    # from MLB Stats API hydrate=lineups.
    "D1": {
        "artifact": "artifact_D1.pkl",
        "webhook_env": "MLB_DISCORD_WEBHOOK_D1",
        "webhook_fallback_env": "MLB_DISCORD_WEBHOOK",
        "prefix_env": "MLB_DISCORD_PREFIX_D1",
        "default_prefix": "[paper-mlb-D1]",
    },
    # Variant D2 — D hyperparameters + lineup features with n_pa>=1500
    # shrinkage. PROMOTED 2026-05-17 PM after robust multi-seed p=0.016
    # on PnL/$ and strictly monotonic threshold sweep (7/7). Replaced D
    # as the production primary. See project_mlb_d2_promoted memory.
    # Webhook is the unsuffixed MLB_DISCORD_WEBHOOK (shared channel with
    # C); prefix MLB_DISCORD_PREFIX_D2=[paper-mlb-D2] keeps posts
    # visually distinct from C's [paper-mlb-C].
    "D2": {
        "artifact": "artifact_D2.pkl",
        "webhook_env": "MLB_DISCORD_WEBHOOK",
        "webhook_fallback_env": "MLB_DISCORD_WEBHOOK",
        "prefix_env": "MLB_DISCORD_PREFIX_D2",
        "default_prefix": "[paper-mlb-D2]",
    },
    # Variant D12 — 3-arch MLP ensemble on D2's 93 features.
    # PROMOTED 2026-05-19 after passing 5-fold time-series CV:
    #   - won 3/5 PnL folds + 3/5 AUC folds vs D2
    #   - stacked AUC blend +0.0029 vs D2 (0.5750 vs 0.5721)
    #   - log-loss blend -0.0006 vs D2 (0.6801 vs 0.6807)
    #   - PnL/$ at thr=0.02: +0.072 vs D2 +0.056 (Δ +0.016)
    #   - PnL/$ at thr=0.06: +0.210 vs D2 -0.004 (Δ +0.214!)
    #   - PnL/$ at thr=0.10: +0.338 vs D2 +0.066 (Δ +0.272!)
    #   - α/γ ≈ 0.80/0.25 (same blend regime as D2 — not market-leaning)
    # Bootstrap CI on Δ-logloss still crosses zero ([-0.003, +0.004]),
    # so it's a directional win, not statistically clean. Auto-trader
    # stays on D2 (real-money safety) until 30+ days forward
    # observation.
    # Uses MLB_DISCORD_WEBHOOK (primary channel) — D2 demoted to shadow.
    "D12": {
        "artifact": "artifact_D12.pkl",
        "webhook_env": "MLB_DISCORD_WEBHOOK",
        "webhook_fallback_env": "MLB_DISCORD_WEBHOOK",
        "prefix_env": "MLB_DISCORD_PREFIX_D12",
        "default_prefix": "[paper-mlb-D12]",
    },
}


ABBR_TO_NAME = {
    "ARI": "diamondbacks", "AZ": "diamondbacks",
    "ATH": "athletics", "OAK": "athletics",
    "ATL": "braves", "BAL": "orioles", "BOS": "red sox",
    "CHC": "cubs", "CIN": "reds", "CLE": "guardians",
    "COL": "rockies", "CWS": "white sox", "DET": "tigers",
    "HOU": "astros", "KC": "royals", "LAA": "angels",
    "LAD": "dodgers", "MIA": "marlins", "MIL": "brewers",
    "MIN": "twins", "NYM": "mets", "NYY": "yankees",
    "PHI": "phillies", "PIT": "pirates", "SD": "padres",
    "SEA": "mariners", "SF": "giants", "STL": "cardinals",
    "TB": "rays", "TEX": "rangers", "TOR": "blue jays",
    "WSH": "nationals",
}


def haversine_km(lat1, lon1, lat2, lon2):
    R = 6371.0
    p1 = math.radians(lat1); p2 = math.radians(lat2)
    dp = math.radians(lat2 - lat1); dl = math.radians(lon2 - lon1)
    a = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2 * R * math.asin(math.sqrt(a))


def load_env():
    """Read .env file from mlb/ directory if present."""
    env_path = ROOT / ".env"
    if env_path.exists():
        for line in env_path.read_text().splitlines():
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            k, v = line.split("=", 1)
            os.environ.setdefault(k.strip(), v.strip())


def discord_post(content: str, embeds: list = None, *,
                  webhook: str | None = None, prefix: str | None = None):
    """Post to Discord with 429 retry-with-backoff.

    webhook/prefix optional — fall back to variant A's legacy env vars
    (MLB_DISCORD_WEBHOOK / MLB_DISCORD_PREFIX) for back-compat.

    Uses shared.discord_post.post() which handles 429 (rate limit) +
    5xx (server error) with exponential backoff. Earlier inline
    implementation silently dropped embeds on 429."""
    if webhook is None:
        webhook = os.environ.get("MLB_DISCORD_WEBHOOK", "")
    if not webhook:
        return
    if prefix is None:
        prefix = os.environ.get("MLB_DISCORD_PREFIX", "[paper-mlb]")
    body = {"content": f"{prefix} {content}"[:2000]}
    if embeds:
        body["embeds"] = embeds[:10]
    try:
        sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent
                                / "shared"))
        sys.path.insert(0, "/opt/shared")
        from discord_post import post as _dp
        _dp(webhook, body, timeout=10)
    except Exception as exc:
        print(f"  discord post failed: {exc}", file=sys.stderr)


def fetch_today_schedule(target: date) -> list[dict]:
    """Fetch MLB regular-season games for target date with hydrated metadata."""
    # `lineups` hydrate returns starting batting order when announced
    # (~1-3 hours before first pitch). Used by variant D1 features.
    r = requests.get(
        f"{STATS_BASE}/schedule",
        params={
            "sportId": 1, "date": target.isoformat(),
            "hydrate": "probablePitcher,team,linescore,venue,lineups",
        }, headers=UA, timeout=TIMEOUT,
    )
    if not r.ok:
        return []
    games = []
    for d in r.json().get("dates", []):
        for g in d.get("games", []) or []:
            if g.get("gameType") != "R":
                continue
            home = (g.get("teams") or {}).get("home", {})
            away = (g.get("teams") or {}).get("away", {})
            if (home.get("team", {}).get("id") not in MLB_TEAM_IDS or
                    away.get("team", {}).get("id") not in MLB_TEAM_IDS):
                continue
            games.append({
                "gamePk": int(g.get("gamePk")),
                "official_date": g.get("officialDate") or target.isoformat(),
                "game_dt_utc": g.get("gameDate"),
                "home_id": home.get("team", {}).get("id"),
                "home_abbr": (home.get("team", {}).get("abbreviation") or "").upper(),
                "away_id": away.get("team", {}).get("id"),
                "away_abbr": (away.get("team", {}).get("abbreviation") or "").upper(),
                "venue_id": (g.get("venue") or {}).get("id"),
                "venue_name": (g.get("venue") or {}).get("name", ""),
                "status": (g.get("status") or {}).get("detailedState", ""),
                "day_night": (g.get("dayNight") or "").lower(),
                "series_game_num": int(g.get("seriesGameNumber") or 1),
                "games_in_series": int(g.get("gamesInSeries") or 3),
                "is_dh_game2": int((g.get("gameNumber") or 1) >= 2),
                "home_sp_id": ((home.get("probablePitcher") or {}).get("id")),
                "away_sp_id": ((away.get("probablePitcher") or {}).get("id")),
                "home_sp_name": ((home.get("probablePitcher") or {}).get("fullName") or "TBD"),
                "away_sp_name": ((away.get("probablePitcher") or {}).get("fullName") or "TBD"),
                # Starting lineups when announced (D1 variant uses these).
                # Returns list of batter IDs in batting order. Empty if not
                # announced yet. Bare `id` here is fine — full ints.
                "home_lineup": [int(p.get("id")) for p in
                                  ((g.get("lineups") or {}).get("homePlayers") or [])
                                  if p.get("id") is not None],
                "away_lineup": [int(p.get("id")) for p in
                                  ((g.get("lineups") or {}).get("awayPlayers") or [])
                                  if p.get("id") is not None],
            })
    return games


def fetch_pm_price(home_abbr: str, away_abbr: str, target_date: str) -> dict | None:
    """Get current PM mid + tip-time price for the moneyline. Returns
    {p_home, p_away, tokens, gst_unix} or None."""
    h_pm = MLB_TO_PM.get(home_abbr); a_pm = MLB_TO_PM.get(away_abbr)
    if not (h_pm and a_pm):
        return None
    slug = f"mlb-{a_pm}-{h_pm}-{target_date}"
    try:
        r = requests.get(f"{GAMMA}/events", params={"slug": slug},
                          headers=UA, timeout=TIMEOUT)
        data = r.json() if r.ok else None
        ev = (data[0] if isinstance(data, list) and data else data)
    except Exception:
        return None
    if not ev:
        return None
    for m in (ev.get("markets") or []):
        q = m.get("question") or ""
        if "Spread" in q or "O/U" in q or "Will the" in q:
            continue
        if not (" vs." in q or " vs " in q):
            continue
        gst = m.get("gameStartTime")
        if not gst:
            continue
        try:
            gst_unix = int(datetime.fromisoformat(
                str(gst).replace("Z", "+00:00")).astimezone(
                    timezone.utc).timestamp())
            tokens = json.loads(m.get("clobTokenIds") or "[]")
            outcomes = json.loads(m.get("outcomes") or "[]")
        except Exception:
            continue
        if len(tokens) < 2:
            continue
        home_name = ABBR_TO_NAME.get(home_abbr, "").lower()
        prices = {}
        # CLOB /midpoint endpoint returns the true book midpoint directly.
        # Don't use /book[0] — it returns penny throwaways, not best bid/ask.
        # Track each token alongside its outcome so we can map token→side.
        token_by_outcome: dict[str, str] = {}
        for tid, oc in zip(tokens, outcomes):
            try:
                rm = requests.get(f"{CLOB}/midpoint",
                                    params={"token_id": tid},
                                    headers=UA, timeout=10)
                if rm.ok:
                    prices[oc.lower()] = float(rm.json().get("mid", 0.5))
                    token_by_outcome[oc.lower()] = str(tid)
            except Exception:
                pass
        # Map to home/away — match outcome NAME to team abbreviation. Track
        # which token goes with home and which with away. PM does NOT
        # guarantee tokens list order matches team perspective — empirically
        # observed [AWAY, HOME] order, which is the OPPOSITE of what an
        # earlier `tokens[0 if home else 1]` index assumed (bug fixed
        # 2026-05-16 after live trades landed on wrong side).
        p_home = None; p_away = None
        token_home: str | None = None
        token_away: str | None = None
        for oc, p in prices.items():
            tid_for_oc = token_by_outcome.get(oc, "")
            if home_name and (home_name in oc or oc in home_name):
                p_home = p
                token_home = tid_for_oc
            else:
                p_away = p
                token_away = tid_for_oc
        if p_home is None or p_away is None or not token_home or not token_away:
            continue
        return {"p_home": p_home, "p_away": p_away,
                "tokens": tokens, "token_home": token_home,
                "token_away": token_away,
                "gst_unix": gst_unix, "slug": slug}
    return None


def _ip_to_outs(ip_str) -> int:
    """Convert MLB innings-pitched string ('5.2' = 5 2/3) to total outs."""
    if ip_str is None:
        return 0
    try:
        whole, _, frac = str(ip_str).partition(".")
        return int(whole or 0) * 3 + int(frac or 0)
    except Exception:
        return 0


def _venue_tz_offset_hours(lon: float | None) -> float:
    """Mirror build_extra_features.venue_tz_offset_hours — UTC offset
    derived from longitude (15° = 1h)."""
    if lon is None:
        return 0.0
    return round(lon / 15.0)


def fetch_recent_team_games(team_id: int, target: date,
                              days_back: int = 10) -> list[dict]:
    """Return a team's completed regular-season games in the [target-days, target-1]
    window, oldest-first. Each entry: gamePk, official_date, venue_id, is_home,
    opp_id, team_score, opp_score, won."""
    start = (target - timedelta(days=days_back)).isoformat()
    end = (target - timedelta(days=1)).isoformat()
    try:
        r = requests.get(f"{STATS_BASE}/schedule",
                          params={"sportId": 1, "teamId": team_id,
                                   "startDate": start, "endDate": end},
                          headers=UA, timeout=TIMEOUT)
        if not r.ok:
            return []
    except Exception:
        return []
    out = []
    for d in r.json().get("dates", []):
        for g in d.get("games", []) or []:
            if g.get("gameType") != "R":
                continue
            status = (g.get("status") or {}).get("detailedState", "")
            if status not in ("Final", "Game Over", "Completed Early"):
                continue
            home = (g.get("teams") or {}).get("home", {})
            away = (g.get("teams") or {}).get("away", {})
            home_id = (home.get("team") or {}).get("id")
            away_id = (away.get("team") or {}).get("id")
            is_home = int(home_id == team_id)
            opp_id = away_id if is_home else home_id
            try:
                team_score = int((home if is_home else away).get("score") or 0)
                opp_score = int((away if is_home else home).get("score") or 0)
            except (TypeError, ValueError):
                team_score = opp_score = 0
            out.append({
                "gamePk": g.get("gamePk"),
                "official_date": g.get("officialDate"),
                "venue_id": (g.get("venue") or {}).get("id"),
                "is_home": is_home,
                "opp_id": opp_id,
                "team_score": team_score,
                "opp_score": opp_score,
                "won": int(team_score > opp_score),
            })
    out.sort(key=lambda x: x["official_date"] or "")
    return out


def compute_team_context(team_id: int, today: date, today_venue_id: int,
                           today_is_home: int, today_opp_id: int,
                           venues: dict) -> dict:
    """Recompute the per-game-context features fresh from MLB API.
    Mirrors build_extra_features (M4 streaks, M5 travel, M11 series wins,
    M13 TZ shift) but takes the team's actual last-10-days schedule
    instead of the cached parquet's stale 'most-recent state.'"""
    history = fetch_recent_team_games(team_id, today, days_back=10)
    today_v = venues.get(str(today_venue_id), {}) or {}
    today_lat = today_v.get("lat"); today_lon = today_v.get("lon")

    # Streak entering today: walk backward, count consecutive same-side games.
    streak = 0
    for g in reversed(history):
        if g["is_home"] == today_is_home:
            streak += 1
        else:
            break
    home_streak = streak if today_is_home else 0
    road_streak = streak if not today_is_home else 0

    # Travel km from most-recent game's venue to today's venue.
    travel_km = 0.0
    if history and today_lat is not None and today_lon is not None:
        prev_v = venues.get(str(history[-1]["venue_id"]), {}) or {}
        pl, po = prev_v.get("lat"), prev_v.get("lon")
        if pl is not None and po is not None:
            travel_km = haversine_km(pl, po, today_lat, today_lon)

    # travel_km_l3: sum of incoming-travel for last 3 historical games
    # (mirrors training shift(1).rolling(3).sum() — the 3 travels
    # immediately PRIOR to today's game).
    travel_km_l3 = 0.0
    incoming = []
    for i, g in enumerate(history):
        if i == 0:
            incoming.append(0.0)
            continue
        v_now = venues.get(str(g["venue_id"]), {}) or {}
        v_prev = venues.get(str(history[i-1]["venue_id"]), {}) or {}
        la, lo = v_now.get("lat"), v_now.get("lon")
        pa, po = v_prev.get("lat"), v_prev.get("lon")
        if all(x is not None for x in (la, lo, pa, po)):
            incoming.append(haversine_km(pa, po, la, lo))
        else:
            incoming.append(0.0)
    travel_km_l3 = sum(incoming[-3:])

    # TZ shift from yesterday (proxy via longitude).
    tz_shift = 0.0
    if history:
        prev_v = venues.get(str(history[-1]["venue_id"]), {}) or {}
        tz_shift = _venue_tz_offset_hours(today_lon) - _venue_tz_offset_hours(
            prev_v.get("lon"))

    # Series wins so far: walk back over consecutive same-opponent games,
    # count team's wins.
    series_wins = 0
    for g in reversed(history):
        if g["opp_id"] != today_opp_id:
            break
        if g["won"]:
            series_wins += 1

    return {
        "team_home_streak": float(home_streak),
        "team_road_streak": float(road_streak),
        "team_travel_km": float(travel_km),
        "team_travel_km_l3": float(travel_km_l3),
        "team_tz_shift_yesterday": float(tz_shift),
        "team_series_wins_so_far": float(series_wins),
    }


def fetch_yesterday_bullpen_pitches(target: date) -> dict[int, int]:
    """For each team that played yesterday, return total bullpen pitches
    (sum over relievers w/ ≥ 1 out). Mirrors build_bullpen_features._bullpen_lines.

    The cached `bp_yesterday_pitches` in the parquet lags by one game (it
    stores pitches from THE GAME BEFORE each cached row). For tonight's
    prediction we want the actual workload from the team's most recent
    completed game — which is what this returns."""
    yesterday = target - timedelta(days=1)
    try:
        r = requests.get(f"{STATS_BASE}/schedule",
                          params={"sportId": 1, "date": yesterday.isoformat()},
                          headers=UA, timeout=TIMEOUT)
        if not r.ok:
            return {}
    except Exception:
        return {}
    out: dict[int, int] = {}
    for d in r.json().get("dates", []):
        for g in d.get("games", []) or []:
            if g.get("gameType") != "R":
                continue
            status = (g.get("status") or {}).get("detailedState", "")
            if status not in ("Final", "Game Over", "Completed Early"):
                continue
            pk = g.get("gamePk")
            if not pk:
                continue
            try:
                rb = requests.get(f"{STATS_BASE}/game/{pk}/boxscore",
                                   headers=UA, timeout=10)
                if not rb.ok:
                    continue
                box = rb.json() or {}
            except Exception:
                continue
            for side in ("home", "away"):
                t = (box.get("teams") or {}).get(side) or {}
                team_id = (t.get("team") or {}).get("id")
                pitchers = t.get("pitchers") or []
                if not team_id or len(pitchers) < 2:
                    continue
                bp_pitches = 0
                for pid in pitchers[1:]:  # pitchers[0] is the SP
                    pdata = (t.get("players") or {}).get(f"ID{pid}") or {}
                    gs = (pdata.get("stats") or {}).get("pitching") or {}
                    if _ip_to_outs(gs.get("inningsPitched")) == 0:
                        continue  # warmed but didn't enter
                    try:
                        bp_pitches += int(gs.get("numberOfPitches") or 0)
                    except (TypeError, ValueError):
                        pass
                out[int(team_id)] = bp_pitches
    return out


def fetch_weather(lat: float, lon: float, date_str: str) -> dict:
    """Fetch single-day weather from Open-Meteo for a venue."""
    if lat is None or lon is None:
        return {}
    try:
        r = requests.get(
            "https://archive-api.open-meteo.com/v1/archive",
            params={
                "latitude": lat, "longitude": lon,
                "start_date": date_str, "end_date": date_str,
                "daily": "temperature_2m_mean,wind_speed_10m_max,"
                          "wind_direction_10m_dominant,precipitation_sum",
                "timezone": "America/New_York",
                "temperature_unit": "fahrenheit",
                "wind_speed_unit": "mph",
                "precipitation_unit": "inch",
            }, headers=UA, timeout=15)
        if not r.ok:
            return {}
        d = r.json().get("daily", {})
        return {
            "temp_mean_f": (d.get("temperature_2m_mean") or [None])[0],
            "wind_speed_max_mph": (d.get("wind_speed_10m_max") or [None])[0],
            "wind_dir_deg": (d.get("wind_direction_10m_dominant") or [None])[0],
            "precip_sum_in": (d.get("precipitation_sum") or [None])[0],
        }
    except Exception:
        return {}


def latest_team_state(team_id: int, season: int, source_df: pd.DataFrame,
                       date_col: str = "game_date"):
    """Most recent row in source_df for (team_id, season) — falls back to
    most recent of any season when current is empty."""
    if "team_id" not in source_df.columns:
        return None
    sub = source_df[source_df["team_id"] == team_id]
    if "season" in source_df.columns:
        sub_s = sub[sub["season"] == season]
        if len(sub_s) == 0:
            sub_s = sub
    else:
        sub_s = sub
    if len(sub_s) == 0:
        return None
    if date_col in sub_s.columns:
        return sub_s.sort_values(date_col).iloc[-1].to_dict()
    return sub_s.sort_values("gamePk").iloc[-1].to_dict()


# Halflife matches EWMA_HL in build_features.py — keep in lockstep.
ROLLING_EWMA_HL = 15


def latest_rolling_state(team_id: int, target_date: date,
                            feat: pd.DataFrame,
                            halflife: int = ROLLING_EWMA_HL) -> dict | None:
    """Team's current EWMA rolling state as of just before target_date.

    Unlike latest_team_state, which returns a per-row pre-game snapshot
    (shift(1) leak-free, lags by 1 game), this includes the team's most
    recent COMPLETED games. Used at inference so the model sees a state
    that's actually current as of the predict run, not the team's last
    feature row's pre-game state.

    Computes EWMA over rs / ra / run_diff / ops_for from features.parquet
    (which already has the per-game raw values). Same halflife as build.
    """
    if "team_id" not in feat.columns or "rs" not in feat.columns:
        return None
    sub = feat[feat["team_id"] == team_id]
    if "game_date" in sub.columns:
        sub = sub[pd.to_datetime(sub["game_date"]).dt.date
                    < pd.Timestamp(target_date).date()]
    sub = sub.sort_values(["game_date", "gamePk"])
    if len(sub) == 0:
        return None
    out: dict = {"n_prior": int(len(sub))}
    for src, dst in [("rs", "rolling_rs"),
                       ("ra", "rolling_ra"),
                       ("run_diff", "rolling_run_diff"),
                       ("ops_for", "rolling_ops")]:
        if src not in sub.columns:
            continue
        ewma = sub[src].ewm(halflife=halflife, min_periods=1).mean()
        if len(ewma):
            out[dst] = float(ewma.iloc[-1])
    return out


def latest_ytd_state(team_id: int, target_date: date,
                        feat: pd.DataFrame) -> dict | None:
    """Team's current-season W-L record + run differential as of just
    before target_date.

    Mirrors build_motivation_features.team_winpct_ytd but computed for
    the LATEST state (no shift(1) lag). Returns the values that would
    appear in the team's NEXT game's row.
    """
    if "team_id" not in feat.columns:
        return None
    sub = feat[feat["team_id"] == team_id]
    if "season" not in sub.columns or "won" not in sub.columns:
        return None
    season = pd.Timestamp(target_date).year
    sub = sub[(sub["season"] == season)
                & (pd.to_datetime(sub["game_date"]).dt.date
                    < pd.Timestamp(target_date).date())]
    if len(sub) == 0:
        return {"team_winpct_ytd": 0.5, "team_run_diff_ytd": 0.0,
                "team_wins_ytd": 0, "team_losses_ytd": 0,
                "team_games_played_ytd": 0}
    wins = int(sub["won"].sum())
    games = int(len(sub))
    losses = games - wins
    run_diff = float((sub.get("rs", 0).sum() - sub.get("ra", 0).sum()))
    return {
        "team_wins_ytd": wins,
        "team_losses_ytd": losses,
        "team_games_played_ytd": games,
        "team_winpct_ytd": (wins / games) if games > 0 else 0.5,
        "team_run_diff_ytd": run_diff,
    }


def build_sp_lookups(starter_df: pd.DataFrame, pr_df: pd.DataFrame
                       ) -> tuple[dict, dict]:
    """Pre-build sp_id → latest_row maps. pitcher_recency_features doesn't
    carry sp_id, so we join through starter_features (same key)."""
    sf = starter_df.sort_values("gamePk").reset_index(drop=True)
    pr = pr_df.sort_values("gamePk").reset_index(drop=True)
    sp_starter: dict[int, dict] = {}
    for _, row in sf.iterrows():
        sid = row.get("sp_id")
        if pd.isna(sid):
            continue
        sp_starter[int(sid)] = row.to_dict()
    pr_joined = pr.merge(sf[["gamePk", "team_id", "sp_id"]],
                          on=["gamePk", "team_id"], how="left")
    sp_recency: dict[int, dict] = {}
    for _, row in pr_joined.iterrows():
        sid = row.get("sp_id")
        if pd.isna(sid):
            continue
        sp_recency[int(sid)] = row.to_dict()
    return sp_starter, sp_recency


def build_feature_row(game: dict, home: bool, lookups: dict, today: date) -> dict:
    """Construct feature dict for one side (home or away) of a game."""
    season = today.year
    if home:
        team_id = game["home_id"]; opp_id = game["away_id"]
        team_abbr = game["home_abbr"]; opp_abbr = game["away_abbr"]
        sp_id = game.get("home_sp_id"); opp_sp_id = game.get("away_sp_id")
    else:
        team_id = game["away_id"]; opp_id = game["home_id"]
        team_abbr = game["away_abbr"]; opp_abbr = game["home_abbr"]
        sp_id = game.get("away_sp_id"); opp_sp_id = game.get("home_sp_id")

    f = {"is_home": 1 if home else 0,
         "team_id": team_id, "opp_id": opp_id,
         "team_abbr": team_abbr, "opp_abbr": opp_abbr,
         "season": season,
         "gamePk": game["gamePk"],
         "game_date": pd.Timestamp(today).normalize(),
         "game_date_str": today.isoformat()}

    # ---- Phase B: features.parquet (most recent) ----
    feat = lookups["features"]
    last_team_row = latest_team_state(team_id, season, feat)
    last_opp_row = latest_team_state(opp_id, season, feat)
    # Schedule: rest_days = today - last game date
    last_team_date = (pd.Timestamp(last_team_row["game_date"])
                      if last_team_row else None)
    last_opp_date = (pd.Timestamp(last_opp_row["game_date"])
                      if last_opp_row else None)
    f["rest_days"] = ((today - last_team_date.date()).days
                       if last_team_date else 99)
    f["opp_rest_days"] = ((today - last_opp_date.date()).days
                           if last_opp_date else 99)
    f["rest_diff"] = f["rest_days"] - f["opp_rest_days"]
    f["is_dh_game2"] = game.get("is_dh_game2", 0)
    f["home_team_b2b"] = (1 if (home and f["rest_days"] == 0) else 0)

    # Rolling team form — recompute as of just before today so we see
    # the team's POST-latest-game state, not the latest row's pre-game
    # state (which is shift(1) leak-free and lags by 1 game). Falls
    # back to the static row lookup if recompute returns nothing.
    roll_team = latest_rolling_state(team_id, today, feat)
    roll_opp = latest_rolling_state(opp_id, today, feat)
    for col in ["rolling_rs", "rolling_ra", "rolling_run_diff", "rolling_ops"]:
        if roll_team and col in roll_team:
            f[col] = roll_team[col]
        else:
            f[col] = last_team_row.get(col, 4.5) if last_team_row else 4.5
    for col in ["rolling_rs", "rolling_ra", "rolling_ops"]:
        if roll_opp and col in roll_opp:
            f[f"opp_{col}"] = roll_opp[col]
        else:
            f[f"opp_{col}"] = (last_opp_row.get(col, 4.5)
                                 if last_opp_row else 4.5)
    # Note: opp_rolling_run_diff was DROPPED in cleaned canonical

    # Residual-derived: opp_ra_high_flag = (opp_rolling_ra > 5.0). Added
    # 2026-05-12 after OOS residual analysis flagged Q4 over-confidence.
    f["opp_ra_high_flag"] = int(f["opp_rolling_ra"] > 5.0)

    # Prev-season anchors
    f["prev_pythag_winpct"] = (last_team_row or {}).get("prev_pythag_winpct", 0.500)
    f["prev_run_diff_pg"] = (last_team_row or {}).get("prev_run_diff_pg", 0.0)
    f["opp_prev_pythag_winpct"] = (last_opp_row or {}).get("prev_pythag_winpct", 0.500)
    f["opp_prev_run_diff_pg"] = (last_opp_row or {}).get("prev_run_diff_pg", 0.0)
    f["prev_pythag_diff"] = f["prev_pythag_winpct"] - f["opp_prev_pythag_winpct"]
    f["prev_run_diff_pg_diff"] = f["prev_run_diff_pg"] - f["opp_prev_run_diff_pg"]

    # Counters
    f["n_prior"] = (last_team_row or {}).get("n_prior", 0)
    f["opp_n_prior"] = (last_opp_row or {}).get("n_prior", 0)

    # Kalman team strength (lookup latest by team_id)
    kf = lookups["kf"]
    kf_team = kf[kf.team_id == team_id].sort_values("gamePk").tail(1)
    kf_opp = kf[kf.team_id == opp_id].sort_values("gamePk").tail(1)
    f["kf_strength_team"] = float(kf_team["kf_strength_pre"].iloc[0]) if len(kf_team) else 0.0
    f["kf_uncertainty_team"] = float(kf_team["kf_uncertainty_pre"].iloc[0]) if len(kf_team) else 4.0
    f["kf_uncertainty_sum"] = (
        f["kf_uncertainty_team"] +
        (float(kf_opp["kf_uncertainty_pre"].iloc[0]) if len(kf_opp) else 4.0))
    # Display-only: opp KF strength (not used by the model — artifact was trained
    # with only home-perspective KF — but useful for the Discord embed)
    f["_disp_kf_strength_opp"] = (
        float(kf_opp["kf_strength_pre"].iloc[0]) if len(kf_opp) else 0.0)

    # Bullpen
    bp = lookups["bullpen"]
    bp_team = bp[bp.team_id == team_id].tail(1)
    bp_opp = bp[bp.team_id == opp_id].tail(1)
    for src, prefix in [(bp_team, ""), (bp_opp, "opp_")]:
        for col in ["bp_recent_era_l14d", "bp_recent_k_per_bf_l14d",
                    "bp_recent_bb_per_bf_l14d", "bp_yesterday_pitches",
                    "bp_active_arms_l3"]:
            f[f"{prefix}{col}"] = (
                float(src[col].iloc[0]) if len(src) and not pd.isna(src[col].iloc[0])
                else (4.0 if "era" in col else 0.0))
    # Override bp_yesterday_pitches with fresh value from MLB API if available.
    # The cached value lags one game — see fetch_yesterday_bullpen_pitches.
    bp_y = lookups.get("bp_yesterday", {})
    if team_id in bp_y:
        f["bp_yesterday_pitches"] = float(bp_y[team_id])
    if opp_id in bp_y:
        f["opp_bp_yesterday_pitches"] = float(bp_y[opp_id])

    # Statcast prev-year SP — lookup via prebuilt sp_id map
    sp_starter = lookups["sp_starter"]
    sp_row = sp_starter.get(int(sp_id)) if sp_id else None
    opp_sp_row = sp_starter.get(int(opp_sp_id)) if opp_sp_id else None
    for src, prefix in [(sp_row, ""), (opp_sp_row, "opp_")]:
        if src is not None:
            v = src.get("sp_prev_year_xera")
            f[f"{prefix}sp_prev_year_xera"] = float(v) if not pd.isna(v) else 4.20
            v = src.get("sp_prev_year_xwoba")
            f[f"{prefix}sp_prev_year_xwoba"] = float(v) if not pd.isna(v) else 0.32
            v = src.get("sp_has_prev_year_statcast")
            f[f"{prefix}sp_has_prev_year_statcast"] = (
                int(v) if not pd.isna(v) else 0)
            # SP luck residuals (variant C features). Default to 0 (mean-zero
            # by construction) when missing.
            v = src.get("sp_prev_year_era_minus_xera")
            f[f"{prefix}sp_prev_year_era_minus_xera"] = (
                float(v) if not pd.isna(v) else 0.0)
            v = src.get("sp_prev_year_woba_minus_xwoba")
            f[f"{prefix}sp_prev_year_woba_minus_xwoba"] = (
                float(v) if not pd.isna(v) else 0.0)
        else:
            f[f"{prefix}sp_prev_year_xera"] = 4.20
            f[f"{prefix}sp_prev_year_xwoba"] = 0.32
            f[f"{prefix}sp_has_prev_year_statcast"] = 0
            f[f"{prefix}sp_prev_year_era_minus_xera"] = 0.0
            f[f"{prefix}sp_prev_year_woba_minus_xwoba"] = 0.0

    # Park factor — historical gamePk lookup, fall back to venue median
    pf = lookups["park"]
    pk_row = pf[pf.gamePk == game["gamePk"]].head(1)
    if len(pk_row):
        f["park_factor_runs_3y"] = float(pk_row["park_factor_runs_3y"].iloc[0])
    else:
        v_id = game.get("venue_id")
        venue_pf = lookups["venue_park_factor"].get(int(v_id)) if v_id else None
        f["park_factor_runs_3y"] = float(venue_pf) if venue_pf else 1.0

    # Schedule extras
    sg = int(game.get("series_game_num") or 1)
    gis = int(game.get("games_in_series") or 3)
    f["series_game_num"] = sg
    f["is_series_opener"] = 1 if sg == 1 else 0
    f["is_series_finale"] = 1 if sg == gis else 0
    f["is_day_game"] = 1 if game.get("day_night") == "day" else 0

    # Weather (fetched fresh)
    w = lookups["weather_today"].get(game["gamePk"], {})
    f["weather_temp_mean_f"] = w.get("temp_mean_f", 70.0)
    f["weather_wind_speed_max_mph"] = w.get("wind_speed_max_mph", 10.0)
    f["weather_wind_dir_deg"] = w.get("wind_dir_deg", 0.0)
    f["weather_is_dome"] = w.get("is_dome", 0)
    f["weather_temp_dev_from_60"] = abs((f["weather_temp_mean_f"] or 70) - 60)

    # Umpire (lookup latest by hp_ump_id today)
    uf = lookups["umpire"]
    hp_ump_id = game.get("hp_ump_id")
    if hp_ump_id and len(uf):
        ump_row = uf[uf.hp_ump_id == hp_ump_id].tail(1)
        if len(ump_row):
            f["hp_ump_k_per_bf_l30"] = float(ump_row["hp_ump_k_per_bf_l30"].iloc[0])
            f["hp_ump_bb_per_bf_l30"] = float(ump_row["hp_ump_bb_per_bf_l30"].iloc[0])
            f["hp_ump_n_prior_games"] = int(ump_row["hp_ump_n_prior_games"].iloc[0])
        else:
            f["hp_ump_k_per_bf_l30"] = 0.225; f["hp_ump_bb_per_bf_l30"] = 0.080
            f["hp_ump_n_prior_games"] = 0
    else:
        f["hp_ump_k_per_bf_l30"] = 0.225; f["hp_ump_bb_per_bf_l30"] = 0.080
        f["hp_ump_n_prior_games"] = 0

    # Motivation — team_winpct_ytd / team_run_diff_ytd recomputed live
    # so they reflect the team's POST-latest-game record. team_is_eliminated
    # still comes from motivation_features.parquet (depends on full
    # standings + games-back which we don't recompute here).
    mf = lookups["motivation"]
    m_team = mf[mf.team_id == team_id].tail(1)
    m_opp = mf[mf.team_id == opp_id].tail(1)
    ytd_team = latest_ytd_state(team_id, today, feat) or {}
    ytd_opp = latest_ytd_state(opp_id, today, feat) or {}
    for src, prefix, ytd in [(m_team, "", ytd_team),
                                  (m_opp, "opp_", ytd_opp)]:
        # team_is_eliminated: keep latest-row lookup (no live recompute)
        col = "team_is_eliminated"
        f[f"{prefix}{col}"] = (
            float(src[col].iloc[0])
                if len(src) and col in src.columns
                    and not pd.isna(src[col].iloc[0])
            else 0.0)
        # team_winpct_ytd / team_run_diff_ytd: prefer live recompute
        for col in ["team_winpct_ytd", "team_run_diff_ytd"]:
            if col in ytd:
                f[f"{prefix}{col}"] = float(ytd[col])
            elif len(src) and col in src.columns and not pd.isna(src[col].iloc[0]):
                f[f"{prefix}{col}"] = float(src[col].iloc[0])
            else:
                f[f"{prefix}{col}"] = 0.5 if "winpct" in col else 0.0

    # Pitcher recency — via prebuilt sp_id map
    sp_recency = lookups["sp_recency"]
    pr_row = sp_recency.get(int(sp_id)) if sp_id else None
    opp_pr_row = sp_recency.get(int(opp_sp_id)) if opp_sp_id else None
    for src, prefix in [(pr_row, ""), (opp_pr_row, "opp_")]:
        if src is not None:
            v = src.get("sp_recent_kbb_per_bf_l3")
            f[f"{prefix}sp_recent_kbb_per_bf_l3"] = (
                float(v) if not pd.isna(v) else 0.150)
            v = src.get("sp_shrunk_era")
            f[f"{prefix}sp_shrunk_era"] = float(v) if not pd.isna(v) else 4.20
        else:
            f[f"{prefix}sp_recent_kbb_per_bf_l3"] = 0.150
            f[f"{prefix}sp_shrunk_era"] = 4.20

    # Extras (latest per team)
    ef = lookups["extra"]
    e_team = ef[ef.team_id == team_id].tail(1)
    e_opp = ef[ef.team_id == opp_id].tail(1)
    for src, prefix in [(e_team, ""), (e_opp, "opp_")]:
        for col in ["rolling_team_pit_era", "rolling_team_pit_k_per_bf",
                    "rolling_team_pit_bb_per_bf",
                    "team_pace_vs_500_ytd", "team_pythag_residual_ytd",
                    "team_home_streak", "team_road_streak",
                    "team_travel_km", "team_travel_km_l3",
                    "team_tz_shift_yesterday",
                    "team_series_wins_so_far"]:
            if col in src.columns and len(src):
                v = src[col].iloc[0]
                f[f"{prefix}{col}"] = float(v) if not pd.isna(v) else 0.0
            else:
                f[f"{prefix}{col}"] = 0.0
    f["is_post_august"] = 1 if today.month >= 9 else 0
    f["is_pre_2020"] = 1 if today.year < 2020 else 0
    f["has_sept_callups"] = (1 if (f["is_post_august"] and f["is_pre_2020"])
                              else 0)

    # Override per-game-context features with fresh MLB-API computation.
    # Cached extras lag by one game; these need to reflect tonight's game.
    ctx_team = lookups.get("team_ctx", {}).get(team_id)
    ctx_opp = lookups.get("team_ctx", {}).get(opp_id)
    if ctx_team:
        for k, v in ctx_team.items():
            f[k] = v
    if ctx_opp:
        for k, v in ctx_opp.items():
            f[f"opp_{k}"] = v

    # ---- D1 variant features ----
    # 5 lineup-aggregated career-vs-oppSP-hand features. Computed from:
    #   - today's starting lineup (home_lineup / away_lineup from MLB API
    #     schedule hydrate=lineups; empty list if not yet announced)
    #   - opposing SP's id → pitcher_handedness lookup → 'L'/'R'/None
    #   - each starter's career split stats from batter_career_splits.json
    # If lineup unavailable or opp SP hand unknown, features stay NaN
    # and CatBoost handles natively via missing-value branches.
    f.update(_compute_d1_lineup_features(
        game=game, home=home, lookups=lookups))

    return f


def _compute_d1_lineup_features(*, game: dict, home: bool,
                                       lookups: dict) -> dict:
    """Compute the 5 lineup_career_*_vs_oppSP features for this team-side.

    Returns dict with keys:
      lineup_career_ops_vs_oppSP
      lineup_career_k_pct_vs_oppSP
      lineup_career_bb_pct_vs_oppSP
      lineup_career_hr_rate_vs_oppSP
      lineup_career_n_pa_vs_oppSP
    All values default to NaN if lineup or opp hand can't be resolved.
    Mirrors the aggregation logic in build_career_splits.py: average
    over starters who have ≥100 PAs vs this hand.
    """
    import math
    out = {
        "lineup_career_ops_vs_oppSP": float("nan"),
        "lineup_career_k_pct_vs_oppSP": float("nan"),
        "lineup_career_bb_pct_vs_oppSP": float("nan"),
        "lineup_career_hr_rate_vs_oppSP": float("nan"),
        "lineup_career_n_pa_vs_oppSP": float("nan"),
    }
    # Pick THIS team's lineup (the team we're predicting from)
    if home:
        lineup = game.get("home_lineup") or []
        team_id = game.get("home_id")
        opp_sp_id = game.get("away_sp_id")
    else:
        lineup = game.get("away_lineup") or []
        team_id = game.get("away_id")
        opp_sp_id = game.get("home_sp_id")
    # FALLBACK: today's lineup not yet announced (most evening games miss it
    # at pretip). Use this team's most-recent starting 9 from
    # latest_lineup_per_team.json. Stale by 1-2 days typically but ~90%+
    # accurate vs the next-day lineup in practice.
    if not lineup and team_id is not None:
        fb = (lookups.get("latest_lineup_per_team", {})
                .get(str(team_id), {}))
        lineup = fb.get("starters") or []
    if not lineup or opp_sp_id is None:
        return out
    pitcher_hand = lookups.get("pitcher_handedness", {})
    opp_hand = pitcher_hand.get(str(opp_sp_id))
    if opp_hand not in ("L", "R"):
        return out
    splits = lookups.get("batter_career_splits", {})
    key = f"vs{opp_hand}"
    well = []  # list of dicts of (ops, k_pct, bb_pct, hr_rate, n_pa)
    for batter_id in lineup:
        rec = splits.get(str(batter_id))
        if rec is None:
            continue
        s = rec.get(key) or {}
        n_pa = s.get("n_pa") or 0
        if n_pa < 100:
            continue  # match build_career_splits.py threshold
        n_ab = s.get("n_ab") or 0
        n_h = s.get("n_h") or 0
        n_tb = s.get("n_tb") or 0
        n_bb = s.get("n_bb") or 0
        n_k = s.get("n_k") or 0
        n_hr = s.get("n_hr") or 0
        n_hbp = s.get("n_hbp") or 0
        n_sf = s.get("n_sf") or 0
        obp_den = n_ab + n_bb + n_hbp + n_sf
        obp = (n_h + n_bb + n_hbp) / obp_den if obp_den else float("nan")
        slg = n_tb / n_ab if n_ab else float("nan")
        ops = obp + slg if not (math.isnan(obp) or math.isnan(slg)) else float("nan")
        k_pct = n_k / n_pa if n_pa else float("nan")
        bb_pct = n_bb / n_pa if n_pa else float("nan")
        hr_rate = n_hr / n_pa if n_pa else float("nan")
        well.append((ops, k_pct, bb_pct, hr_rate, n_pa))
    if len(well) < 3:
        return out  # too few well-sampled starters to aggregate
    # Mean over well-sampled starters (skip NaN components defensively)
    import statistics as stats
    def _mean(idx):
        vals = [w[idx] for w in well if not math.isnan(w[idx])]
        return stats.fmean(vals) if vals else float("nan")
    out["lineup_career_ops_vs_oppSP"] = _mean(0)
    out["lineup_career_k_pct_vs_oppSP"] = _mean(1)
    out["lineup_career_bb_pct_vs_oppSP"] = _mean(2)
    out["lineup_career_hr_rate_vs_oppSP"] = _mean(3)
    out["lineup_career_n_pa_vs_oppSP"] = _mean(4)
    return out


def kelly_fraction(p, q):
    if q >= 0.99 or q <= 0.01:
        return 0.0
    return max(0.0, min(1.0, (p - q) / (1 - q)))


def _fmt(v, spec=".2f"):
    """Format a possibly-None/NaN value compactly."""
    try:
        if v is None:
            return "—"
        x = float(v)
        if x != x:
            return "—"
        return format(x, spec)
    except (TypeError, ValueError):
        return "—"


def _model_inputs_block(f_home: dict, side: str, game: dict) -> str:
    """Format a code-block comparing the BET team to the FADE team across
    the most-load-bearing features. f_home is the home-perspective feature
    dict; we relabel columns so the BET side is the left column."""
    if side == "home":
        t_lab = game["home_abbr"]; o_lab = game["away_abbr"]
        def t(k): return f_home.get(k)
        def o(k): return f_home.get(f"opp_{k}")
    else:
        t_lab = game["away_abbr"]; o_lab = game["home_abbr"]
        def t(k): return f_home.get(f"opp_{k}")
        def o(k): return f_home.get(k)
    rows = [
        ("rolling RS",     _fmt(t("rolling_rs"), ".2f"),     _fmt(o("rolling_rs"), ".2f")),
        ("rolling RA",     _fmt(t("rolling_ra"), ".2f"),     _fmt(o("rolling_ra"), ".2f")),
        ("prev pythag",    _fmt(t("prev_pythag_winpct"), ".3f"),
                              _fmt(o("prev_pythag_winpct"), ".3f")),
        ("WP%  ytd",       _fmt(t("team_winpct_ytd"), ".3f"),
                              _fmt(o("team_winpct_ytd"), ".3f")),
        ("SP xERA",        _fmt(t("sp_prev_year_xera"), ".2f"),
                              _fmt(o("sp_prev_year_xera"), ".2f")),
        ("SP shrunk ERA",  _fmt(t("sp_shrunk_era"), ".2f"),
                              _fmt(o("sp_shrunk_era"), ".2f")),
        ("SP rec K-BB%",   _fmt(t("sp_recent_kbb_per_bf_l3"), ".3f"),
                              _fmt(o("sp_recent_kbb_per_bf_l3"), ".3f")),
        ("BP era l14d",    _fmt(t("bp_recent_era_l14d"), ".2f"),
                              _fmt(o("bp_recent_era_l14d"), ".2f")),
        ("BP yest pchs",   _fmt(t("bp_yesterday_pitches"), ".0f"),
                              _fmt(o("bp_yesterday_pitches"), ".0f")),
        ("rest (d)",       _fmt(t("rest_days"), ".0f"),
                              _fmt(o("rest_days"), ".0f")),
    ]
    # KF strength: artifact only uses home-perspective, but kf_team.parquet
    # has both teams; display-only lookup is in `_disp_kf_strength_opp`.
    kf_home = f_home.get("kf_strength_team")
    kf_away = f_home.get("_disp_kf_strength_opp")
    if side == "home":
        kf_t = _fmt(kf_home, "+.2f"); kf_o = _fmt(kf_away, "+.2f")
    else:
        kf_t = _fmt(kf_away, "+.2f"); kf_o = _fmt(kf_home, "+.2f")
    rows.append(("KF strength", kf_t, kf_o))
    # Park factor is venue-shared: same value applies to both teams tonight.
    pf = _fmt(f_home.get("park_factor_runs_3y"), ".3f")
    rows.append(("park 3y", pf, pf))
    lines = ["```",
             f"{'':14}{t_lab:>7}  {o_lab:>7}"]
    for label, tv, ov in rows:
        lines.append(f"{label:<14}{tv:>7}  {ov:>7}")
    lines.append("```")
    return "\n".join(lines)


def _load_artifact(variant: str) -> dict:
    """Load artifact bundle for the given variant. Falls back to artifact.pkl
    when artifact_{variant}.pkl doesn't exist (back-compat)."""
    path = DATA / VARIANT_CONFIGS[variant]["artifact"]
    if not path.exists():
        path = DATA / "artifact.pkl"
    if not path.exists():
        raise FileNotFoundError(
            f"Neither artifact_{variant}.pkl nor artifact.pkl found in "
            f"{DATA}. Run train_artifact.py first.")
    with path.open("rb") as f:
        return pickle.load(f)


def run_variant(variant: str, args, target: date,
                  games: list[dict], lookups: dict) -> tuple[list[dict], list[dict]]:
    """Run one variant end-to-end on today's slate. Returns (rows, embeds).

    Caller writes rows to paper_trades.csv (single shared CSV across
    variants — `variant` column distinguishes) and posts embeds to the
    variant's webhook.
    """
    cfg = VARIANT_CONFIGS[variant]
    bundle = _load_artifact(variant)
    feats = bundle["feature_set"]
    model_type = bundle.get("model_type", "single")

    # Regime gate per-variant (added 2026-05-25 after tennis gamma-cache
    # wipe taught us to never trust freshly-fitted artifacts blindly).
    # If the regime monitor warns, EVERY bet for this variant becomes
    # PASS with gate_reason=regime_warning. Only variants registered in
    # shared/regime_monitor.SPORTS get the check; unknown variants pass
    # through (e.g. A/B/C don't have a sport key yet).
    regime_warn = False
    regime_reason = ""
    try:
        sys.path.insert(0, "/opt/shared")
        sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent
                                          / "shared"))
        from regime_monitor import check_regime, SPORTS as _RM_SPORTS
        sport_key = f"mlb-{variant.lower()}"
        if sport_key in _RM_SPORTS:
            res = check_regime(sport_key)
            if not res.get("ok", True):
                regime_warn = True
                regime_reason = res.get("summary", "")[:120]
                print(f"  ⚠ REGIME WARNING [{variant}]: {regime_reason}",
                          file=sys.stderr)
    except Exception as exc:
        print(f"  regime check failed (non-fatal): {exc}", file=sys.stderr)
    # ET ensemble path: bundle["models"] is a list of 72 ET classifiers.
    # Single-model path (variant A/B): bundle["model"] is one CatBoost.
    if model_type == "et_ensemble":
        models = bundle["models"]; model = None; iso = bundle.get("iso")
    else:
        model = bundle["model"]; iso = bundle["iso"]; models = None
    a = bundle["alpha"]; g = bundle["gamma"]; cap = bundle["cap"]
    edge_threshold = bundle.get("edge_threshold", 0.06)
    kelly_frac = bundle.get("kelly_frac", 0.10)
    # use_iso defaults True for back-compat with older artifacts
    use_iso = bundle.get("use_iso", True)
    print(f"\n[variant {variant}] α={a:+.3f}  γ={g:+.3f}  "
          f"thr={edge_threshold}  kelly_frac={kelly_frac}  "
          f"n_feats={len(feats)}  use_iso={use_iso}  "
          f"model_type={model_type}"
          + (f" (n_models={len(models)})" if models else ""),
          file=sys.stderr)

    embeds: list[dict] = []
    rows: list[dict] = []
    skip_counts = {"non_tradeable": 0, "no_pm": 0}

    def _skip_embed(g: dict, reason: str, detail: str = "") -> dict:
        """SKIP embed so the operator sees every game in the slate, not
        just BET/PASS games. Fixes the 'only 1 of N games visible' problem
        when some games lack PM markets or fail status checks."""
        return {
            "title": f"{g['away_abbr']} @ {g['home_abbr']}  •  SKIPPED",
            "description": f"**Reason:** {reason}" + (f"\n{detail}" if detail else ""),
            "color": 0xb71c1c,
            "fields": [
                {"name": "Status", "value": g.get("status", "?"), "inline": True},
                {"name": "gamePk", "value": str(g.get("gamePk", "?")), "inline": True},
            ],
        }

    for game in games:
        if game["status"] not in TRADEABLE_STATUSES:
            skip_counts["non_tradeable"] += 1
            embeds.append(_skip_embed(
                game, reason=f"Status `{game['status']}` not tradeable",
                detail="(only Scheduled / Pre-Game games are bet)"))
            continue
        f_home = build_feature_row(game, home=True, lookups=lookups,
                                     today=target)
        x = np.array([[f_home.get(c, 0.0) if not pd.isna(f_home.get(c, 0.0))
                        else 0.0 for c in feats]])
        if models is not None:
            # ET ensemble: arithmetic mean of all 72 models' P(home wins).
            p_raws = [float(m.predict_proba(x)[0, 1]) for m in models]
            p_raw = float(np.mean(p_raws))
        else:
            p_raw = float(model.predict_proba(x)[0, 1])
        if use_iso:
            p_cal = float(np.clip(iso.predict([p_raw])[0], 1 - cap, cap))
        else:
            # Skip iso — raw probability (clipped) feeds α/γ directly.
            # Locked 2026-05-11 for variant A; same for variant C.
            p_cal = float(np.clip(p_raw, 1e-2, 1 - 1e-2))

        pm = fetch_pm_price(game["home_abbr"], game["away_abbr"],
                              target.isoformat())
        if not pm:
            print(f"  [{variant}][SKIP] {game['away_abbr']}@{game['home_abbr']}  "
                  f"no PM market", file=sys.stderr)
            skip_counts["no_pm"] += 1
            embeds.append(_skip_embed(
                game,
                reason="No Polymarket moneyline market yet",
                detail=f"p_fund (model only) = {p_cal:.3f}. "
                          "Polymarket creates markets progressively; rerun "
                          "closer to first pitch if a market appears."))
            continue
        p_pm_home = float(np.clip(pm["p_home"], 1e-3, 1 - 1e-3))
        from scipy.special import expit, logit
        p_blend_home = float(np.clip(
            expit(a * logit(p_cal) + g * logit(p_pm_home)), 1e-3, 1 - 1e-3))
        edge_home = p_blend_home - p_pm_home
        edge_away = -edge_home

        if edge_home >= edge_threshold:
            side = "home"; bet_team = game["home_abbr"]; fade_team = game["away_abbr"]
            edge = edge_home; fill = pm["p_home"] + 0.01
            bl_for_kelly = p_blend_home
        elif edge_away >= edge_threshold:
            side = "away"; bet_team = game["away_abbr"]; fade_team = game["home_abbr"]
            edge = edge_away; fill = pm["p_away"] + 0.01
            bl_for_kelly = 1 - p_blend_home
        else:
            side = None; edge = max(edge_home, edge_away)

        row_gate_reason = ""
        kelly_pct = 0.0
        if side:
            if not (MIN_BET_FILL <= fill <= MAX_BET_FILL):
                row_gate_reason = f"fill_outside_band:{fill:.4f}"
                stake = 0.0
                decision = "PASS"
            elif fill < 0.99:
                kelly_pct = kelly_frac * kelly_fraction(bl_for_kelly, fill)
                stake = round(args.bankroll * kelly_pct, 2)
                decision = "BET" if stake >= 0.50 else "PASS"
            else:
                stake = 0.0
                decision = "PASS"
        else:
            stake = 0.0
            decision = "PASS"

        # Regime gate — force PASS regardless of edge if monitor warns.
        # Done AFTER decision so the row still records what would have
        # been bet (useful for shadow comparison).
        if regime_warn and decision == "BET":
            row_gate_reason = (
                f"{row_gate_reason};" if row_gate_reason else ""
            ) + f"regime_warning:{regime_reason}"
            decision = "PASS"
            stake = 0.0

        rows.append({
            "logged_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "game_date": target.isoformat(),
            "gamePk": game["gamePk"],
            "snapshot": args.snapshot,
            "variant": variant,
            "side": side or "none",
            "home_abbr": game["home_abbr"], "away_abbr": game["away_abbr"],
            "home_sp": game["home_sp_name"], "away_sp": game["away_sp_name"],
            "p_raw": p_raw, "p_cal": p_cal,
            "p_pm_home": p_pm_home, "p_blend_home": p_blend_home,
            "edge_home": edge_home, "edge_away": edge_away,
            "fill": fill if side else float("nan"),
            "kelly_frac": kelly_pct,
            "stake": stake, "bankroll": args.bankroll,
            "token_id": (pm.get("token_home") if side == "home"
                          else pm.get("token_away")) if side else "",
            "outcome": "", "pnl": "", "closing_pm": "", "clv": "",
            "decision": decision,
            "gate_reason": row_gate_reason,
        })
        side_str = side.upper() if side else "PASS"
        print(f"  [{variant}] {game['away_abbr']:>4} @ {game['home_abbr']:<4}  "
              f"p_cal={p_cal:.3f}  p_pm={p_pm_home:.3f}  "
              f"p_blend={p_blend_home:.3f}  edge={edge:+.3f}  "
              f"-> {side_str:>5}  stake=${stake:.2f}", file=sys.stderr)

        # Primary BETs-only channel — D2 (single-model on 93 feats).
        # Gate history:
        #   pre-D2 (legacy): variant == "D"
        #   D2 promotion 5/17: variant == "D2"
        #   D12 promotion 5/19: variant == "D12"
        #   D12 demotion 5/26: variant == "D2" (see
        #     feedback_d12_ensemble_overtilts_vs_d2: D2 hit 64.7% vs
        #     D12 41.2% on identical 17 games last 14d; D12's 3-arch
        #     MLP ensemble over-confidently bets home favorites where
        #     D2 correctly trims; bootstrap p≈0.001 vs holdout)
        if (_primary_bets is not None and variant == "D2"
                and decision == "BET" and not args.no_discord):
            p_bet = (p_blend_home if side == "home"
                       else 1 - p_blend_home)
            p_mk_bet = (p_pm_home if side == "home"
                          else 1 - p_pm_home)
            pm_event = {}
            if _pm_lookup is not None:
                # Polymarket slugs use legacy abbreviations for some
                # franchises (e.g. 'oak' for ATH). Translate via the
                # MLB_TO_PM map so the lookup hits the right slug.
                away_pm = MLB_TO_PM.get(game["away_abbr"],
                                              game["away_abbr"]).lower()
                home_pm = MLB_TO_PM.get(game["home_abbr"],
                                              game["home_abbr"]).lower()
                pm_event = _pm_lookup.lookup_event(
                    sport="mlb",
                    away_abbr=away_pm, home_abbr=home_pm,
                    game_date=target.isoformat(),
                    gamma_path=str(DATA / "gamma_events.json"))
            _meta = bundle.get("meta", {}) if isinstance(bundle, dict) else {}
            _art_path = DATA / VARIANT_CONFIGS[variant]["artifact"]
            _primary_bets.post_primary_bet(
                sport="mlb", team=bet_team, opp=fade_team,
                p_blend=p_bet, p_market=p_mk_bet, edge=edge,
                stake=stake, fill=fill, side=side,
                variant_tag=variant,
                kelly_frac=rows[-1]["kelly_frac"],
                pm_event_slug=pm_event.get("slug"),
                pm_image_url=pm_event.get("image_url"),
                feature_block=_model_inputs_block(f_home, side, game),
                refit_at=(_meta.get("trained_at_utc")
                              or (_art_path if _art_path.exists() else None)),
                n_rows=(_meta.get("n_val")
                            or _meta.get("n_panel")
                            or _meta.get("n_train")),
                footer_extra=(f"{game['away_sp_name']} @ "
                                  f"{game['home_sp_name']}"))

        is_bet = (decision == "BET")
        color = 0x2ECC71 if is_bet else 0x95A5A6
        title = (f"{decision}  {bet_team if side else game['home_abbr']} "
                  f"({'home' if side == 'home' else 'away' if side == 'away' else 'no-bet'})"
                  f"  vs {fade_team if side else game['away_abbr']}"
                  if side else
                  f"PASS  {game['away_abbr']} @ {game['home_abbr']}")
        desc = (f"**edge** `{edge:+.3f}`  ·  "
                 f"**stake** `${stake:.2f}`  ·  "
                 f"**Kelly frac** `{rows[-1]['kelly_frac']:.3f}`  ·  "
                 f"**variant** `{variant}`")
        fields = [
            {"name": "p_market (home)", "value": f"`{p_pm_home:.3f}`", "inline": True},
            {"name": "p_blend (home)", "value": f"`{p_blend_home:.3f}`", "inline": True},
            {"name": "raw → cal", "value": f"`{p_raw:.3f}` → `{p_cal:.3f}`", "inline": True},
            {"name": "starters",
             "value": f"away `{game['away_sp_name']}` vs home `{game['home_sp_name']}`",
             "inline": False},
            {"name": "fill (mid + 1¢ taker)",
             "value": f"`{fill if side else 0.0:.3f}`", "inline": True},
        ]
        if side:
            fields.append({
                "name": "Bet side" if is_bet else "Signal side",
                "value": f"`BUY {bet_team}` · `{side}` token",
                "inline": True,
            })
        else:
            fields.append({
                "name": "Bet side",
                "value": "`PASS`",
                "inline": True,
            })
        if is_bet:
            fields.append({"name": "model inputs (team / opp)",
                            "value": _model_inputs_block(f_home, side, game),
                            "inline": False})
        pm_url = (f"https://polymarket.com/event/{pm.get('slug')}"
                    if pm.get("slug") else None)
        if pm_url:
            fields.append({"name": "Polymarket",
                            "value": f"[open market]({pm_url})",
                            "inline": False})
        embed = {
            "title": title, "color": color, "description": desc,
            "fields": fields,
            "footer": {"text": f"variant {variant} · game {target.isoformat()} · {game['venue_name']}"},
        }
        if pm_url:
            embed["url"] = pm_url
        embeds.append(embed)

    # Slate summary embed (prepended) so operator sees full coverage at
    # a glance — addresses the "only 1 game pinged of N" issue when some
    # games lack PM markets or fail status checks.
    n_total = len(games)
    n_bet = sum(1 for r in rows if r.get("decision") == "BET")
    n_pass = sum(1 for r in rows if r.get("decision") == "PASS")
    n_skip = sum(skip_counts.values())
    summary_lines = []
    if n_skip:
        breakdown = ", ".join(f"{v} {k.replace('_', ' ')}"
                                          for k, v in skip_counts.items() if v)
        summary_lines.append(f"⚠ **{n_skip} skipped** — {breakdown}")
    summary_lines.append(
        f"Scored: **{n_bet} BET · {n_pass} PASS · {n_skip} SKIP** "
        f"of {n_total} total games")
    summary_color = 0x757575 if n_skip == 0 else 0xef6c00
    embeds.insert(0, {
        "title": f"MLB slate · variant {variant} · {n_total} games",
        "description": "\n".join(summary_lines),
        "color": summary_color,
    })
    print(f"  [{variant}] slate summary: {n_bet} BET, {n_pass} PASS, "
              f"{n_skip} SKIP of {n_total}", file=sys.stderr)
    return rows, embeds


def main() -> int:
    load_env()
    ap = argparse.ArgumentParser()
    ap.add_argument("--date", default=None,
                     help="ISO date YYYY-MM-DD (default: today UTC)")
    ap.add_argument("--bankroll", type=float, default=100.0)
    ap.add_argument("--snapshot", default="manual")
    ap.add_argument("--no-discord", action="store_true")
    ap.add_argument("--game-id", default=None)
    ap.add_argument("--variant",
                     choices=["A", "B", "C", "D", "D1", "D2", "D12",
                               "prod", "all", "all_d1", "all_d2",
                               "shadow", "all_d12"],
                     default="prod",
                     help="'prod' (default) = D12 — locked production "
                          "since 2026-05-19 (replaced D2 after 5-fold CV). "
                          "'shadow' = D12 + D2 (compare forward). "
                          "'all_d12' = A+B+C+D+D2+D12 (full debug). "
                          "'D12' = 3-arch MLP ensemble on D2's 93 features. "
                          "'D2' = D HPs + lineup features (legacy/shadow). "
                          "'D1' = D + career-vs-oppSP-hand lineup features "
                          "(legacy, rolled back 2026-05-17). "
                          "'D' = legacy H3 (88 features). 'C' = ET ensemble.")
    args = ap.parse_args()

    target = (date.fromisoformat(args.date) if args.date
               else datetime.now(timezone.utc).date())
    if args.variant == "all":
        variants_to_run = ["A", "B", "C", "D"]
    elif args.variant == "all_d1":
        variants_to_run = ["A", "B", "C", "D", "D1"]
    elif args.variant == "all_d2":
        variants_to_run = ["A", "B", "C", "D", "D2"]
    elif args.variant == "all_d12":
        variants_to_run = ["A", "B", "C", "D", "D2", "D12"]
    elif args.variant == "shadow":
        # D12 (live-traded prod), D2 (legacy shadow / d2_auto_trade
        # bridge — currently disabled but kept logging), plus D1
        # added as a fresh shadow on 2026-05-22 per operator request
        # to forward-compare D + 5 lineup-career-vs-oppSP-hand features
        # against the live model. All three predict; D12 alerts to
        # MLB_DISCORD_WEBHOOK with [paper-mlb-D12] prefix, D2 with
        # [paper-mlb-D2], D1 with [paper-mlb-D1].
        variants_to_run = ["D12", "D2", "D1"]
    elif args.variant == "prod":
        # D12 = locked PROD signal source since 2026-05-19 (CV-validated
        # 3-arch MLP ensemble on D2's 93 features). D12's Discord posts
        # land on MLB_DISCORD_WEBHOOK with [paper-mlb-D12] prefix.
        # D2 KEEPS RUNNING ALONGSIDE — required because d2_auto_trade.py
        # reads paper_trades.csv looking for (variant=D2, snapshot=pretip)
        # rows to execute real-money $1 trades. Auto-trader stays on D2
        # for real-money safety until D12 has 30+ days of forward
        # paper-trade history. Both variants write to paper_trades.csv;
        # `variant` column distinguishes them.
        variants_to_run = ["D12", "D2"]
    else:
        variants_to_run = [args.variant]
    print(f"[predict_today] date = {target}  variants = {variants_to_run}",
          file=sys.stderr)

    # Verify artifacts present
    for v in variants_to_run:
        try:
            _load_artifact(v)
        except FileNotFoundError as exc:
            print(f"ERROR: {exc}", file=sys.stderr)
            return 1

    # Load all per-feature parquets
    print("loading lookups ...", file=sys.stderr)
    starter_df = pd.read_parquet(DATA / "starter_features.parquet")
    pr_df = pd.read_parquet(DATA / "pitcher_recency_features.parquet")
    sp_starter, sp_recency = build_sp_lookups(starter_df, pr_df)
    park_df = pd.read_parquet(DATA / "park_features.parquet")
    # Build venue_id → park_factor median for fallback when gamePk is new.
    venue_park_factor: dict[int, float] = {}
    sched_path = DATA / "schedules.json"
    if sched_path.exists():
        sched = json.loads(sched_path.read_text())
        pk_to_venue: dict[int, int] = {}
        for _d, glist in sched.items():
            for gg in (glist or []):
                pk = gg.get("gamePk")
                v = (gg.get("venue") or {}).get("id")
                if pk and v:
                    pk_to_venue[int(pk)] = int(v)
        if pk_to_venue:
            tmp = park_df.copy()
            tmp["venue_id"] = tmp["gamePk"].map(pk_to_venue)
            tmp = tmp.dropna(subset=["venue_id"])
            tmp["venue_id"] = tmp["venue_id"].astype(int)
            for v_id, sub in tmp.groupby("venue_id"):
                venue_park_factor[int(v_id)] = float(
                    sub["park_factor_runs_3y"].median())
    # D1 variant lookups: batter career splits + pitcher handedness +
    # latest-lineup-per-team fallback. JSON files built by nightly refresh.
    batter_career_path = DATA / "batter_career_splits.json"
    pitcher_hand_path = DATA / "pitcher_handedness.json"
    fallback_lineup_path = DATA / "latest_lineup_per_team.json"
    batter_career_splits = (json.loads(batter_career_path.read_text())
                                  if batter_career_path.exists() else {})
    pitcher_handedness = (json.loads(pitcher_hand_path.read_text())
                                if pitcher_hand_path.exists() else {})
    latest_lineup_per_team = (json.loads(fallback_lineup_path.read_text())
                                       if fallback_lineup_path.exists() else {})
    if batter_career_splits:
        print(f"  batter_career_splits.json: {len(batter_career_splits):,} batters",
                file=sys.stderr)
    if pitcher_handedness:
        print(f"  pitcher_handedness.json: {len(pitcher_handedness):,} pitchers",
                file=sys.stderr)
    if latest_lineup_per_team:
        print(f"  latest_lineup_per_team.json: {len(latest_lineup_per_team):,} teams",
                file=sys.stderr)

    lookups = {
        "features": pd.read_parquet(DATA / "features.parquet"),
        "kf": pd.read_parquet(DATA / "kf_team.parquet"),
        "bullpen": pd.read_parquet(DATA / "bullpen_features.parquet"),
        "starter": starter_df,
        "park": park_df,
        "venue_park_factor": venue_park_factor,
        "umpire": pd.read_parquet(DATA / "umpire_features.parquet"),
        "motivation": pd.read_parquet(DATA / "motivation_features.parquet"),
        "pitcher_recency": pr_df,
        "extra": pd.read_parquet(DATA / "extra_features.parquet"),
        "sp_starter": sp_starter,
        "sp_recency": sp_recency,
        "weather_today": {},
        "batter_career_splits": batter_career_splits,
        "pitcher_handedness": pitcher_handedness,
        "latest_lineup_per_team": latest_lineup_per_team,
    }
    venues = json.loads((DATA / "venue_locations.json").read_text())

    # Fresh bullpen-fatigue from MLB API (overrides cached one-game lag)
    print("fetching yesterday's bullpen workloads ...", file=sys.stderr)
    lookups["bp_yesterday"] = fetch_yesterday_bullpen_pitches(target)
    print(f"  bullpen overrides for {len(lookups['bp_yesterday'])} teams",
          file=sys.stderr)

    # Fetch today's schedule
    games = fetch_today_schedule(target)
    print(f"  found {len(games)} regular-season MLB games for {target}",
          file=sys.stderr)

    # Fresh per-game-context features (streak/travel/TZ/series wins) — these
    # are computed at training time as "values entering the game" but the
    # cached parquet's most-recent-row proxy is one game stale. Compute fresh
    # from MLB API for tonight's actual context.
    print("computing fresh per-game contexts ...", file=sys.stderr)
    team_ctx: dict[int, dict] = {}
    games_by_team: dict[int, dict] = {}
    for gm in games:
        games_by_team[gm["home_id"]] = {
            "venue_id": gm["venue_id"], "is_home": 1, "opp_id": gm["away_id"]}
        games_by_team[gm["away_id"]] = {
            "venue_id": gm["venue_id"], "is_home": 0, "opp_id": gm["home_id"]}
    for tid, info in games_by_team.items():
        team_ctx[tid] = compute_team_context(
            tid, target, info["venue_id"], info["is_home"],
            info["opp_id"], venues)
    lookups["team_ctx"] = team_ctx
    print(f"  context overrides for {len(team_ctx)} teams", file=sys.stderr)

    # Optional: filter to single game
    if args.game_id:
        games = [g for g in games if str(g["gamePk"]) == args.game_id]

    # Doubleheader gate (added 2026-05-25 after the DET@BAL 5/24 phantom-
    # win incident). PM creates one market per (away, home, date) and
    # resolves on gameNumber=1 only. If we predict against gameNumber>=2,
    # the bet maps to a market that's already settled on Game 1's
    # outcome — and our settlement pipeline would credit/debit against
    # the wrong game. SKIP all Game-2-of-doubleheader rows.
    dh_skipped = [g for g in games if g.get("is_dh_game2", 0)]
    for g in dh_skipped:
        print(f"  [SKIP-DH] {g['away_abbr']}@{g['home_abbr']}  "
              f"gameNumber>=2; PM resolves on Game 1 (gpk {g['gamePk']})",
              file=sys.stderr)
    games = [g for g in games if not g.get("is_dh_game2", 0)]

    # Fetch fresh weather per venue
    for game in games:
        v = venues.get(str(game["venue_id"])) or {}
        if v.get("lat") is not None:
            w = fetch_weather(v["lat"], v["lon"], target.isoformat())
            w["is_dome"] = 1 if game["venue_id"] in {
                14, 2392, 2680, 2602, 3289, 4969, 5325, 32} else 0
            lookups["weather_today"][game["gamePk"]] = w

    # Run each variant — both share the same lookups + games slate.
    # Discord embeds + CSV rows are accumulated per variant.
    skipped = [g for g in games if g["status"] not in TRADEABLE_STATUSES]
    for g in skipped:
        print(f"  [SKIP] {g['away_abbr']}@{g['home_abbr']}  "
              f"status={g['status']!r} (not tradeable at pretip)",
              file=sys.stderr)

    all_rows: list[dict] = []
    variant_embeds: dict[str, list[dict]] = {}
    for v in variants_to_run:
        rows_v, embeds_v = run_variant(v, args, target, games, lookups)
        all_rows.extend(rows_v)
        variant_embeds[v] = embeds_v

    # Append rows to paper_trades.csv (single shared CSV, variant column tags)
    if all_rows:
        PAPER_CSV.parent.mkdir(parents=True, exist_ok=True)
        new_fields = list(all_rows[0].keys())
        write_header = not PAPER_CSV.exists()
        if not write_header:
            # Schema-drift guard: read existing header and migrate the file
            # if the new row schema has extra columns. Silent col mismatch
            # corrupted the regime gate on 2026-05-26 — this prevents recur.
            with PAPER_CSV.open("r", newline="") as fh:
                first_line = fh.readline().rstrip("\n\r")
            existing_fields = first_line.split(",") if first_line else []
            added = [f for f in new_fields if f not in existing_fields]
            if added:
                import shutil, tempfile
                bak = PAPER_CSV.with_suffix(".pre_migrate.bak")
                shutil.copy2(PAPER_CSV, bak)
                migrated_fields = existing_fields + added
                with PAPER_CSV.open("r", newline="") as src, \
                          tempfile.NamedTemporaryFile(
                              "w", newline="", delete=False,
                              dir=str(PAPER_CSV.parent)) as tmp:
                    rdr = csv.DictReader(src)
                    wtr = csv.DictWriter(
                        tmp, fieldnames=migrated_fields, restval="")
                    wtr.writeheader()
                    for old_row in rdr:
                        wtr.writerow(old_row)
                    Path(tmp.name).replace(PAPER_CSV)
                print(f"  migrated CSV header: added cols={added} "
                      f"(backup at {bak.name})", file=sys.stderr)
                new_fields = migrated_fields
        with PAPER_CSV.open("a", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=new_fields, restval="")
            if write_header:
                w.writeheader()
            for r in all_rows:
                w.writerow(r)
        print(f"\n  wrote {len(all_rows)} rows to {PAPER_CSV}",
              file=sys.stderr)

    # Post embeds to per-variant webhooks
    if not args.no_discord:
        for v, embeds_v in variant_embeds.items():
            cfg = VARIANT_CONFIGS[v]
            if not embeds_v:
                # Trigger feedback (added 2026-05-19): post a status when 0
                # embeds so dashboard trigger button shows a confirmation.
                webhook = os.environ.get(cfg["webhook_env"], "")
                if not webhook and cfg.get("webhook_fallback_env"):
                    webhook = os.environ.get(cfg["webhook_fallback_env"], "")
                prefix = os.environ.get(cfg["prefix_env"], cfg["default_prefix"])
                if webhook:
                    discord_post(
                        content=(f"🟢 {target.isoformat()} predictions "
                                  f"(variant {v}) — 0 games to post"),
                        embeds=None, webhook=webhook, prefix=prefix)
                continue
            cfg = VARIANT_CONFIGS[v]
            webhook = os.environ.get(cfg["webhook_env"], "")
            if not webhook and cfg.get("webhook_fallback_env"):
                webhook = os.environ.get(cfg["webhook_fallback_env"], "")
            prefix = os.environ.get(cfg["prefix_env"], cfg["default_prefix"])
            if not webhook:
                envs = cfg["webhook_env"]
                if cfg.get("webhook_fallback_env"):
                    envs += f"/{cfg['webhook_fallback_env']}"
                print(f"  [variant {v}] no webhook in env {envs!r}; "
                      f"skipping Discord", file=sys.stderr)
                continue
            # One embed per Discord message — each game gets its own
            # ping + timestamp + can't bust the 6000-char message cap.
            # 0.15s gap keeps us under Discord's 30/min webhook limit.
            import time as _time
            discord_post(
                content=f"{target.isoformat()} predictions (variant {v}) — "
                          f"{len(embeds_v)} game(s)",
                embeds=None, webhook=webhook, prefix=prefix)
            for emb in embeds_v:
                discord_post(content="", embeds=[emb],
                                  webhook=webhook, prefix=prefix)
                _time.sleep(0.15)
    return 0


if __name__ == "__main__":
    sys.exit(main())
