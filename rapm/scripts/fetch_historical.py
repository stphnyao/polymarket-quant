#!/usr/bin/env python3
"""Idempotently fetch historical NBA data for model training.

Phases (run all by default; use --phase to pick one):
  1. ESPN scoreboards by date  -> data/historical/scoreboards.json
  2. ESPN summaries per game   -> data/historical/espn_summaries.json
                                  (DK closing odds, box scores, inactives)
  3. Polymarket Gamma events   -> data/historical/gamma_events.json
                                  (clobTokenIds, gameStartTime, conditionIds)
  4. Polymarket CLOB prices    -> data/historical/pm_prices.json
                                  (60-min pre-tip price history per token)

Cached to disk. Re-runnable: skips already-cached items. Saves periodically
so a crash loses at most ~50 entries of work.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import time
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

import requests

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data" / "historical"
DATA.mkdir(parents=True, exist_ok=True)
LOG_PATH = DATA / "fetch.log"

ESPN_SB  = "https://site.api.espn.com/apis/site/v2/sports/basketball/nba/scoreboard"
ESPN_SUM = "https://site.api.espn.com/apis/site/v2/sports/basketball/nba/summary"
GAMMA    = "https://gamma-api.polymarket.com"
CLOB     = "https://clob.polymarket.com"

UA = {"User-Agent": "polymarket-more-research/0.1 (research)"}
TIMEOUT = 15

# Default window — extended back to 2018-10-01 on 2026-05-08 for a Benter-
# style 5-year fundamental-model training window. Multi-year breakdown:
#   2018-19: prev-anchor + RAPM stint source for 2019-20 train rows
#   2019-20: train (COVID-bubble end — distribution outlier; included for
#            volume but expect noise)
#   2020-21: train (72-game season, no/limited fans — also outlier)
#   2021-22: train
#   2022-23: train
#   2023-24: train
#   2024-25: validation (iso + α/γ fit)
#   2025-26: test (live)
# Polymarket NBA coverage starts mid-2024, so phases 3-4 are no-ops for any
# pre-2024 year. Fundamental model training uses these years too — the PM
# gate applies only at the iso+blend step, not at CatBoost/TabPFN fit.
START_DATE = date(2018, 10, 1)


def log(msg: str) -> None:
    line = f"{datetime.now(timezone.utc).isoformat(timespec='seconds')} {msg}"
    print(line, flush=True)
    with LOG_PATH.open("a") as f:
        f.write(line + "\n")


def load_cache(path: Path) -> dict:
    if path.exists():
        try:
            return json.loads(path.read_text())
        except Exception as exc:
            log(f"WARN: couldn't load {path.name}: {exc}; starting fresh")
    return {}


def save_cache(path: Path, cache: dict) -> None:
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(cache))
    tmp.replace(path)


def date_iter(start: date, end: date):
    d = start
    while d <= end:
        yield d
        d += timedelta(days=1)


# ---------------------------------------------------------------------------
# Phase 1 — scoreboards
# ---------------------------------------------------------------------------

def phase1_scoreboards(end_date: date) -> dict[str, list]:
    path = DATA / "scoreboards.json"
    cache = load_cache(path)
    dates = list(date_iter(START_DATE, end_date))
    todo = [d for d in dates if d.isoformat() not in cache]
    log(f"phase 1 (scoreboards): {len(todo)} new dates / {len(dates)} total")
    sess = requests.Session()
    for i, d in enumerate(todo, 1):
        try:
            r = sess.get(ESPN_SB, params={"dates": d.strftime("%Y%m%d")},
                         headers=UA, timeout=TIMEOUT)
            cache[d.isoformat()] = r.json().get("events", []) if r.ok else []
        except Exception as exc:
            log(f"  scoreboard fail {d}: {exc}")
            cache[d.isoformat()] = []
        if i % 25 == 0:
            save_cache(path, cache)
            log(f"  scoreboards {i}/{len(todo)}")
        time.sleep(0.04)
    save_cache(path, cache)
    total_games = sum(len(g) for g in cache.values())
    log(f"phase 1 done: {len(cache)} dates cached, {total_games} games seen")
    return cache


# ---------------------------------------------------------------------------
# Phase 2 — ESPN summaries
# ---------------------------------------------------------------------------

def phase2_summaries(scoreboards: dict[str, list]) -> dict[str, dict]:
    path = DATA / "espn_summaries.json"
    cache = load_cache(path)

    # Collect all unique game IDs from the scoreboards
    gids = []
    for events in scoreboards.values():
        for ev in events or []:
            gid = str(ev.get("id") or "")
            if gid and gid not in cache:
                gids.append(gid)
    todo = sorted(set(gids))
    log(f"phase 2 (summaries): {len(todo)} new games / {len(cache) + len(todo)} total")

    sess = requests.Session()
    for i, gid in enumerate(todo, 1):
        try:
            r = sess.get(ESPN_SUM, params={"event": gid},
                         headers=UA, timeout=TIMEOUT)
            cache[gid] = r.json() if r.ok else None
        except Exception as exc:
            log(f"  summary fail {gid}: {exc}")
            cache[gid] = None
        if i % 50 == 0:
            save_cache(path, cache)
            log(f"  summaries {i}/{len(todo)}")
        time.sleep(0.04)
    save_cache(path, cache)
    log(f"phase 2 done: {len(cache)} summaries cached")
    return cache


# ---------------------------------------------------------------------------
# Phase 3 — Polymarket Gamma events
# ---------------------------------------------------------------------------

# ESPN abbreviation → Polymarket abbreviation. Most match lowercase; the
# exceptions are listed explicitly.
ESPN_TO_PM = {
    "GS": "gsw", "SA": "sas", "NO": "nop", "NY": "nyk", "WSH": "was",
    "UTAH": "uta", "PHX": "phx", "PHI": "phi", "SAC": "sac", "TOR": "tor",
    "DET": "det", "LAC": "lac", "MIL": "mil", "MEM": "mem", "MIN": "min",
    "ORL": "orl", "IND": "ind", "OKC": "okc", "POR": "por", "CHI": "chi",
    "ATL": "atl", "BOS": "bos", "DAL": "dal", "DEN": "den", "HOU": "hou",
    "MIA": "mia", "CLE": "cle", "BKN": "bkn", "CHA": "cha", "LAL": "lal",
}


def derive_pm_slug(event: dict) -> str | None:
    """Build the Polymarket per-game slug from an ESPN scoreboard event."""
    comp = (event.get("competitions") or [{}])[0]
    competitors = comp.get("competitors") or []
    away = next((c for c in competitors if c.get("homeAway") == "away"), None)
    home = next((c for c in competitors if c.get("homeAway") == "home"), None)
    if not (away and home):
        return None
    aabbr = (away.get("team") or {}).get("abbreviation")
    habbr = (home.get("team") or {}).get("abbreviation")
    apm = ESPN_TO_PM.get(aabbr, (aabbr or "").lower())
    hpm = ESPN_TO_PM.get(habbr, (habbr or "").lower())
    if not (apm and hpm):
        return None
    start = comp.get("startDate") or event.get("date")
    if not start:
        return None
    try:
        d = datetime.fromisoformat(start.replace("Z", "+00:00")).date()
    except ValueError:
        return None
    return f"nba-{apm}-{hpm}-{d.isoformat()}"


def phase3_gamma(scoreboards: dict[str, list]) -> dict[str, dict]:
    path = DATA / "gamma_events.json"
    cache = load_cache(path)

    slugs = set()
    for events in scoreboards.values():
        for ev in events or []:
            slug = derive_pm_slug(ev)
            if slug:
                slugs.add(slug)
    todo = sorted(s for s in slugs if s not in cache)
    log(f"phase 3 (gamma events): {len(todo)} new slugs / {len(slugs)} total")

    sess = requests.Session()
    for i, slug in enumerate(todo, 1):
        try:
            r = sess.get(f"{GAMMA}/events", params={"slug": slug},
                         headers=UA, timeout=TIMEOUT)
            data = r.json() if r.ok else None
            cache[slug] = (data[0] if data else None) if isinstance(data, list) else data
        except Exception as exc:
            log(f"  gamma fail {slug}: {exc}")
            cache[slug] = None
        if i % 50 == 0:
            save_cache(path, cache)
            log(f"  gamma {i}/{len(todo)}")
        time.sleep(0.04)
    save_cache(path, cache)
    found = sum(1 for v in cache.values() if v)
    log(f"phase 3 done: {len(cache)} slugs cached, {found} matched a Polymarket event")
    return cache


# ---------------------------------------------------------------------------
# Phase 4 — CLOB price history (tip-time + 60min lookback)
# ---------------------------------------------------------------------------

def phase4_pm_prices(gamma_events: dict[str, dict]) -> dict[str, list]:
    path = DATA / "pm_prices.json"
    cache = load_cache(path)

    # Collect (token_id, gst_unix) jobs from each event's moneyline market
    jobs: list[tuple[str, int]] = []
    for slug, ev in gamma_events.items():
        if not ev:
            continue
        for m in (ev.get("markets") or []):
            q = (m.get("question") or "")
            if "Spread" in q or "O/U" in q or "Will the" in q:
                continue
            if not (" vs." in q or " vs " in q):
                continue
            gst = m.get("gameStartTime")
            if not gst:
                continue
            try:
                gst_unix = int(datetime.fromisoformat(
                    str(gst).replace("Z", "+00:00")).astimezone(timezone.utc).timestamp())
            except Exception:
                continue
            try:
                tokens = json.loads(m.get("clobTokenIds") or "[]")
            except Exception:
                continue
            for tid in tokens:
                key = f"{tid}@{gst_unix}"
                if key not in cache:
                    jobs.append((tid, gst_unix))
            break  # one moneyline market per event

    todo = sorted(set(jobs))
    log(f"phase 4 (clob prices): {len(todo)} new (token, tip) pairs / "
        f"{len(cache) + len(todo)} total")

    sess = requests.Session()
    for i, (tid, gst) in enumerate(todo, 1):
        try:
            r = sess.get(f"{CLOB}/prices-history",
                         params={"market": tid,
                                 "startTs": gst - 65 * 60,
                                 "endTs":   gst + 60,
                                 "fidelity": 1},
                         headers=UA, timeout=TIMEOUT)
            cache[f"{tid}@{gst}"] = r.json().get("history", []) if r.ok else []
        except Exception as exc:
            log(f"  clob fail {tid[:16]}@{gst}: {exc}")
            cache[f"{tid}@{gst}"] = []
        if i % 50 == 0:
            save_cache(path, cache)
            log(f"  clob {i}/{len(todo)}")
        time.sleep(0.05)
    save_cache(path, cache)
    nonempty = sum(1 for v in cache.values() if v)
    log(f"phase 4 done: {len(cache)} pairs cached, {nonempty} have price points")
    return cache


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--phase", default="all",
                        choices=["all", "1", "2", "3", "4"],
                        help="run only this phase (default: all)")
    parser.add_argument("--end-date", default=date.today().isoformat(),
                        help="last date to fetch (YYYY-MM-DD); default today")
    args = parser.parse_args()
    end_date = date.fromisoformat(args.end_date)

    log(f"=== fetch_historical START phase={args.phase} window={START_DATE}..{end_date} ===")

    sb_cache: dict[str, list] = {}
    gm_cache: dict[str, dict] = {}

    if args.phase in ("all", "1"):
        sb_cache = phase1_scoreboards(end_date)
    if args.phase in ("all", "2"):
        if not sb_cache:
            sb_cache = load_cache(DATA / "scoreboards.json")
        sm_cache = phase2_summaries(sb_cache)
    if args.phase in ("all", "3"):
        if not sb_cache:
            sb_cache = load_cache(DATA / "scoreboards.json")
        gm_cache = phase3_gamma(sb_cache)
    if args.phase in ("all", "4"):
        if not gm_cache:
            gm_cache = load_cache(DATA / "gamma_events.json")
        phase4_pm_prices(gm_cache)

    log("=== fetch_historical DONE ===")
    return 0


if __name__ == "__main__":
    sys.exit(main())
