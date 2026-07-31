#!/usr/bin/env python3
"""Build the modeling training set from the historical caches.

Joins the four caches produced by fetch_historical.py into a single parquet
keyed by (game_id, side) where side ∈ {home, away}. One row per side per game
gives the model a clean target: the Polymarket implied probability of that
side winning at tip-time.

Output: data/historical/training_set.parquet

Columns:
  game_id              — ESPN game id
  pm_slug              — nba-AAA-BBB-YYYY-MM-DD
  game_date            — YYYY-MM-DD (UTC)
  tip_unix             — unix seconds at gameStartTime
  side                 — 'home' or 'away'
  team_abbr            — ESPN abbreviation
  opp_abbr             — ESPN abbreviation
  is_home              — 0/1
  vegas_p              — DK closing implied prob, vig-removed
  vegas_p_raw          — DK closing implied prob, with vig
  spread_dk            — DK closing point spread (signed: negative for home favorite)
  total_dk             — DK closing total (over/under)
  pm_price_tip         — Polymarket tip-time price (mid) for THIS side's token
  pm_price_60min       — Polymarket price 60min before tip (if available)
  pm_price_30min       — Polymarket price 30min before tip
  pm_price_5min        — Polymarket price 5min before tip
  won                  — 0/1 if this side won the game (target for accuracy)
  rest_days            — days since this team's previous game
  is_b2b               — 0/1, team played yesterday
  opp_rest_days        — same for opponent
  inactives_count      — number of DNP players for this team
  starter_dnps         — number of typical-starters who DNP'd

This is a single-shot script — re-run it after the historical fetch completes
or after you fetch more recent data.
"""

from __future__ import annotations

import json
import re
import sys
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data" / "historical"
OUT = DATA / "training_set.parquet"

ESPN_TO_PM = {
    "GS": "gsw", "SA": "sas", "NO": "nop", "NY": "nyk", "WSH": "was",
    "UTAH": "uta", "PHX": "phx", "PHI": "phi", "SAC": "sac", "TOR": "tor",
    "DET": "det", "LAC": "lac", "MIL": "mil", "MEM": "mem", "MIN": "min",
    "ORL": "orl", "IND": "ind", "OKC": "okc", "POR": "por", "CHI": "chi",
    "ATL": "atl", "BOS": "bos", "DAL": "dal", "DEN": "den", "HOU": "hou",
    "MIA": "mia", "CLE": "cle", "BKN": "bkn", "CHA": "cha", "LAL": "lal",
}


def ml_to_prob(ml):
    if ml is None:
        return None
    ml = float(ml)
    return -ml / (-ml + 100) if ml < 0 else 100 / (ml + 100)


def parse_iso(s):
    if not s:
        return None
    try:
        return datetime.fromisoformat(str(s).replace("Z", "+00:00")).astimezone(timezone.utc)
    except ValueError:
        return None


def main() -> int:
    print("loading caches...", file=sys.stderr)
    scoreboards   = json.loads((DATA / "scoreboards.json").read_text())
    summaries     = json.loads((DATA / "espn_summaries.json").read_text())
    gamma_events  = json.loads((DATA / "gamma_events.json").read_text())
    pm_prices     = json.loads((DATA / "pm_prices.json").read_text())

    print(f"  scoreboards: {len(scoreboards)} dates", file=sys.stderr)
    print(f"  summaries:   {len(summaries)} games", file=sys.stderr)
    print(f"  gamma:       {len(gamma_events)} slugs ({sum(1 for v in gamma_events.values() if v)} matched)", file=sys.stderr)
    print(f"  pm prices:   {len(pm_prices)} (token, tip) pairs", file=sys.stderr)

    # Build "team typical starters" lookup from box scores
    team_start_count = defaultdict(Counter)
    team_total_games = defaultdict(int)
    for gid, data in summaries.items():
        if not data:
            continue
        for tb in (data.get("boxscore", {}) or {}).get("players", []) or []:
            team = (tb.get("team") or {}).get("abbreviation")
            if not team:
                continue
            team_total_games[team] += 1
            for sg in tb.get("statistics", []) or []:
                for ath in sg.get("athletes", []) or []:
                    if ath.get("starter"):
                        pid = (ath.get("athlete") or {}).get("id")
                        if pid:
                            team_start_count[team][pid] += 1
    typical_starters = {team: {pid for pid, _ in ctr.most_common(5)}
                        for team, ctr in team_start_count.items()}

    # Build game-by-team chronological list for rest-days
    team_games = defaultdict(list)  # team -> [(date, gid)]
    for date_str, events in scoreboards.items():
        for ev in events or []:
            comp = (ev.get("competitions") or [{}])[0]
            for c in comp.get("competitors") or []:
                t = (c.get("team") or {}).get("abbreviation")
                if t:
                    team_games[t].append((date_str, str(ev.get("id"))))
    for t in team_games:
        team_games[t].sort()
    # gid -> {team -> rest_days, is_b2b}
    rest_lookup = {}
    for team, games in team_games.items():
        for i, (d, gid) in enumerate(games):
            if i == 0:
                continue
            prev_date = datetime.fromisoformat(games[i - 1][0]).date()
            cur_date  = datetime.fromisoformat(d).date()
            rest = (cur_date - prev_date).days
            rest_lookup.setdefault(gid, {})[team] = (rest, int(rest <= 1))

    # Build (slug -> moneyline market metadata) from gamma
    slug_to_ml = {}
    for slug, ev in gamma_events.items():
        if not ev:
            continue
        for m in (ev.get("markets") or []):
            q = (m.get("question") or "")
            if "Spread" in q or "O/U" in q or "Will the" in q:
                continue
            if not (" vs." in q or " vs " in q):
                continue
            try:
                tokens   = json.loads(m.get("clobTokenIds") or "[]")
                outcomes = json.loads(m.get("outcomes") or "[]")
                op       = json.loads(m.get("outcomePrices") or "[]")
            except Exception:
                continue
            if len(tokens) < 2 or len(outcomes) < 2:
                continue
            gst = parse_iso(m.get("gameStartTime"))
            if not gst:
                continue
            slug_to_ml[slug] = {
                "tokens":   tokens,
                "outcomes": outcomes,
                "op":       [float(x) for x in op] if op and all(
                    isinstance(x, str) and x.replace(".", "", 1).replace("-", "", 1).isdigit()
                    for x in op) else None,
                "tip_unix": int(gst.timestamp()),
                "condition_id": m.get("conditionId"),
            }
            break
    print(f"  slugs with moneyline market: {len(slug_to_ml)}", file=sys.stderr)

    # Helper: extract Polymarket price at a target time from price-history
    def price_at(token_id: str, tip_unix: int, offset_min: int) -> float | None:
        target = tip_unix - offset_min * 60
        hist = pm_prices.get(f"{token_id}@{tip_unix}", [])
        if not hist:
            return None
        # closest pt with t <= target+30s tolerance
        best = None; best_dt = None
        for pt in hist:
            t = pt.get("t")
            if t is None:
                continue
            if t > target + 30:
                continue
            dt = abs(t - target)
            if best_dt is None or dt < best_dt:
                best, best_dt = pt, dt
        return best["p"] if best else None

    rows = []
    skipped = Counter()
    for date_str, events in scoreboards.items():
        for ev in events or []:
            comp = (ev.get("competitions") or [{}])[0]
            competitors = comp.get("competitors") or []
            home = next((c for c in competitors if c.get("homeAway") == "home"), None)
            away = next((c for c in competitors if c.get("homeAway") == "away"), None)
            if not (home and away):
                skipped["no_competitors"] += 1
                continue
            home_abbr = (home.get("team") or {}).get("abbreviation")
            away_abbr = (away.get("team") or {}).get("abbreviation")
            home_pm = ESPN_TO_PM.get(home_abbr, (home_abbr or "").lower())
            away_pm = ESPN_TO_PM.get(away_abbr, (away_abbr or "").lower())
            slug = f"nba-{away_pm}-{home_pm}-{date_str}"
            ml = slug_to_ml.get(slug)
            if not ml:
                skipped["no_pm_market"] += 1
                continue

            gid = str(ev.get("id"))
            summary = summaries.get(gid) or {}
            pc = (summary.get("pickcenter") or [])
            dk = next((p for p in pc if "draftkings" in p.get("provider", {}).get(
                "name", "").lower().replace(" ", "")), pc[0] if pc else None)
            if not dk:
                skipped["no_dk_odds"] += 1
                continue
            home_odds = dk.get("homeTeamOdds") or {}
            away_odds = dk.get("awayTeamOdds") or {}
            pH_raw = ml_to_prob(home_odds.get("moneyLine"))
            pA_raw = ml_to_prob(away_odds.get("moneyLine"))
            if pH_raw is None or pA_raw is None:
                skipped["no_dk_ml"] += 1
                continue
            sum_raw = pH_raw + pA_raw
            pH_fair = pH_raw / sum_raw
            pA_fair = pA_raw / sum_raw

            spread_dk = dk.get("spread")
            total_dk  = dk.get("overUnder")

            # Map Polymarket outcome → side. Outcomes are usually [home, away] or
            # [away, home]; match each to the team abbreviation.
            outcomes = ml["outcomes"]
            tokens = ml["tokens"]
            tip_unix = ml["tip_unix"]
            won_by_token = None
            if ml["op"] and max(ml["op"]) >= 0.99:
                won_by_token = tokens[int(np.argmax(ml["op"]))]

            # Determine which token corresponds to home/away by matching the team
            # name in the outcome string against the team abbr / display name
            home_name = (home.get("team") or {}).get("displayName", "").lower()
            away_name = (away.get("team") or {}).get("displayName", "").lower()
            home_token = away_token = None
            for tid, oc in zip(tokens, outcomes):
                ocl = (oc or "").lower().strip()
                if any(part in home_name for part in ocl.split()):
                    home_token = tid
                elif any(part in away_name for part in ocl.split()):
                    away_token = tid
            if home_token is None or away_token is None:
                skipped["unclear_tokens"] += 1
                continue

            # Inactives counts
            home_inactives_total = 0; home_starter_dnps = 0
            away_inactives_total = 0; away_starter_dnps = 0
            for tb in (summary.get("boxscore", {}) or {}).get("players", []) or []:
                team = (tb.get("team") or {}).get("abbreviation")
            if not team:
                continue
                ts_set = typical_starters.get(team, set())
                for sg in tb.get("statistics", []) or []:
                    for ath in sg.get("athletes", []) or []:
                        if not ath.get("didNotPlay"):
                            continue
                        pid = (ath.get("athlete") or {}).get("id")
                        if team == home_abbr:
                            home_inactives_total += 1
                            if pid in ts_set:
                                home_starter_dnps += 1
                        elif team == away_abbr:
                            away_inactives_total += 1
                            if pid in ts_set:
                                away_starter_dnps += 1

            # Rest days
            home_rest, home_b2b = rest_lookup.get(gid, {}).get(home_abbr, (None, None))
            away_rest, away_b2b = rest_lookup.get(gid, {}).get(away_abbr, (None, None))

            for side, side_label, abbr, opp_abbr, token, pm_p_implied, vegas_p, vegas_p_raw, \
                inactives, starter_dnps, rest, b2b, opp_rest in [
                ("home", 1, home_abbr, away_abbr, home_token, None,
                 pH_fair, pH_raw,
                 home_inactives_total, home_starter_dnps,
                 home_rest, home_b2b, away_rest),
                ("away", 0, away_abbr, home_abbr, away_token, None,
                 pA_fair, pA_raw,
                 away_inactives_total, away_starter_dnps,
                 away_rest, away_b2b, home_rest),
            ]:
                pm_tip   = price_at(token, tip_unix, 0)
                pm_60    = price_at(token, tip_unix, 60)
                pm_30    = price_at(token, tip_unix, 30)
                pm_5     = price_at(token, tip_unix, 5)
                won = (token == won_by_token) if won_by_token else None
                rows.append({
                    "game_id":         gid,
                    "pm_slug":         slug,
                    "game_date":       date_str,
                    "tip_unix":        tip_unix,
                    "side":            side,
                    "team_abbr":       abbr,
                    "opp_abbr":        opp_abbr,
                    "is_home":         side_label,
                    "vegas_p":         vegas_p,
                    "vegas_p_raw":     vegas_p_raw,
                    "spread_dk":       spread_dk,
                    "total_dk":        total_dk,
                    "pm_price_tip":    pm_tip,
                    "pm_price_60min":  pm_60,
                    "pm_price_30min":  pm_30,
                    "pm_price_5min":   pm_5,
                    "won":             won,
                    "rest_days":       rest,
                    "is_b2b":          b2b,
                    "opp_rest_days":   opp_rest,
                    "inactives_count": inactives,
                    "starter_dnps":    starter_dnps,
                })

    df = pd.DataFrame(rows)
    df["won"] = df["won"].astype("boolean")
    print(f"\nrows: {len(df)}", file=sys.stderr)
    print(f"games: {df['game_id'].nunique()}", file=sys.stderr)
    print(f"with PM tip price: {df['pm_price_tip'].notna().sum()}", file=sys.stderr)
    print(f"with resolved outcome: {df['won'].notna().sum()}", file=sys.stderr)
    print(f"\nskipped reasons:", file=sys.stderr)
    for k, v in skipped.most_common():
        print(f"  {k}: {v}", file=sys.stderr)

    df.to_parquet(OUT, index=False)
    print(f"\nwrote {OUT} ({OUT.stat().st_size / 1024:.1f} KB)", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
