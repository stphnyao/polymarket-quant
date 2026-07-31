#!/usr/bin/env python3
"""Idempotently fetch historical WNBA data for model training.

Phases (run all by default; use --phase to pick one):
  1. ESPN scoreboards by date   -> data/historical/scoreboards.json
  2. ESPN summaries per game    -> data/historical/espn_summaries.json
                                   (boxscores, status, inactives)
  3. Polymarket Gamma events    -> data/historical/gamma_events.json
                                   (clobTokenIds, gameStartTime, conditionIds)
  4. Polymarket CLOB prices     -> data/historical/pm_prices.json
                                   (60-min pre-tip price history per token)

Polymarket WNBA coverage starts ~2025 — phases 3-4 are no-ops for any
pre-2025 game. Fundamental model training uses 2018-2024 (no PM data
required at that stage); PM enters only at the α/γ blend.

Cached to disk. Re-runnable: skips already-cached items.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

import requests

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data" / "historical"
DATA.mkdir(parents=True, exist_ok=True)
LOG_PATH = DATA / "fetch.log"

ESPN_SB  = "https://site.api.espn.com/apis/site/v2/sports/basketball/wnba/scoreboard"
ESPN_SUM = "https://site.api.espn.com/apis/site/v2/sports/basketball/wnba/summary"
GAMMA    = "https://gamma-api.polymarket.com"
CLOB     = "https://clob.polymarket.com"

UA = {"User-Agent": "polymarket-more-research/0.1 (research)"}
TIMEOUT = 15

# Default window. WNBA seasons run mid-May to late September. Pre-2018
# excluded per MODEL_FRAMEWORK.md §3 (pace/rule shifts degrade signal).
# 2018: train. 2019-2024: train. 2025: walk-forward panel cal. 2026: test/forward.
# We only fetch May-October dates to skip the obvious offseason — saves
# ~8K useless calls (210 offseason days × 8 years).
START_DATE = date(2018, 5, 1)
WNBA_MONTHS = {5, 6, 7, 8, 9, 10}  # incl Oct for late playoffs


# ESPN abbreviation → Polymarket abbreviation. Confirmed via probing:
#   - wnba-phx-gsv-2026-05-10 (PHX = Phoenix, GS=GSV Valkyries)
#   - wnba-dal-ind-2026-05-09 (DAL, IND)
#   - wnba-chi-por-2026-05-09 (CHI, POR)
#   - wnba-atl-min-2026-05-09 (ATL, MIN)
# Remaining (NY, LV, SEA, CON, LA, WSH, TOR) follow same lowercase ESPN
# pattern; will be resolved automatically by phase 3 (no match → skipped,
# logged). When new mismatches are found, add them here.
ESPN_TO_PM = {
    "GS": "gsv",    # Golden State Valkyries
    "NY": "nyl",    # NY Liberty
    "WSH": "wsh",   # Washington Mystics
    "LV": "las",    # Las Vegas Aces
    "CON": "conn",  # Connecticut Sun
    # rest default to lowercase ESPN abbr (atl, chi, dal, ind, la, min,
    # phx, por, sea, tor)
}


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
        if d.month in WNBA_MONTHS:
            yield d
        d += timedelta(days=1)


# ---------------------------------------------------------------------------
# Phase 1 — scoreboards
# ---------------------------------------------------------------------------

# Re-fetch window for unsettled dates. Without this, a date cached
# BEFORE its evening games started locks every game in as
# STATUS_SCHEDULED forever — same MLB bug surfaced 2026-05-13.
RECENT_REFETCH_DAYS = 14
TERMINAL_STATUSES = frozenset({
    "STATUS_FINAL", "STATUS_FINAL_PEN", "STATUS_CANCELED",
    "STATUS_POSTPONED", "STATUS_FORFEIT",
})


def _date_is_settled(events: list) -> bool:
    """A cached scoreboard date is settled once every event has a
    terminal ESPN status. Empty days (off-days) count as settled."""
    if not events:
        return True
    for ev in events:
        st = (ev.get("status") or {}).get("type", {}).get("name", "")
        if st not in TERMINAL_STATUSES:
            return False
    return True


def phase1_scoreboards(end_date: date) -> dict[str, list]:
    path = DATA / "scoreboards.json"
    cache = load_cache(path)
    dates = list(date_iter(START_DATE, end_date))
    cutoff = end_date - timedelta(days=RECENT_REFETCH_DAYS)
    new_dates = sum(1 for d in dates if d.isoformat() not in cache)
    todo = [d for d in dates
              if d.isoformat() not in cache
                  or (d >= cutoff
                        and not _date_is_settled(
                            cache.get(d.isoformat(), [])))]
    refetch = len(todo) - new_dates
    log(f"phase 1 (scoreboards): {len(todo)} todo  "
        f"({new_dates} new + {refetch} refetch-unsettled within "
        f"{RECENT_REFETCH_DAYS}d) / {len(dates)} total")
    sess = requests.Session()
    for i, d in enumerate(todo, 1):
        try:
            r = sess.get(ESPN_SB, params={"dates": d.strftime("%Y%m%d")},
                          headers=UA, timeout=TIMEOUT)
            cache[d.isoformat()] = r.json().get("events", []) if r.ok else []
        except Exception as exc:
            log(f"  scoreboard fail {d}: {exc}")
            cache[d.isoformat()] = []
        if i % 50 == 0:
            save_cache(path, cache)
            log(f"  scoreboards {i}/{len(todo)}")
        time.sleep(0.04)
    save_cache(path, cache)
    total_games = sum(len(g) for g in cache.values())
    log(f"phase 1 done: {len(cache)} dates cached, {total_games} games seen")
    return cache


# ---------------------------------------------------------------------------
# Phase 2 — ESPN summaries (boxscores)
# ---------------------------------------------------------------------------

def phase2_summaries(scoreboards: dict[str, list]) -> dict[str, dict]:
    path = DATA / "espn_summaries.json"
    cache = load_cache(path)

    gids = []
    for events in scoreboards.values():
        for ev in events or []:
            gid = str(ev.get("id") or "")
            if gid and gid not in cache:
                gids.append(gid)
    todo = sorted(set(gids))
    log(f"phase 2 (summaries): {len(todo)} new games / "
          f"{len(cache) + len(todo)} total")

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

# Polymarket WNBA per-game ML coverage began ~April 2025. Probing earlier
# slugs is guaranteed to return None and just burns ~15 min of API time.
PM_COVERAGE_START = date(2025, 4, 1)


def derive_pm_slug(event: dict, bucket_date: str | None = None) -> str | None:
    """Build the Polymarket per-game slug from an ESPN scoreboard event.

    bucket_date is the YYYY-MM-DD key the event was filed under in the
    scoreboards.json dict — i.e., the LOCAL (ET) game date that both ESPN
    and Polymarket use. We prefer this over parsing event["startDate"]
    because that field is in UTC and rolls over to the next day for evening
    games (e.g. 8pm ET 7/15 → 00:00 UTC 7/16). PM's slug uses ET date.
    """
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
    if bucket_date:
        return f"wnba-{apm}-{hpm}-{bucket_date}"
    # Fallback: parse startDate and convert UTC→ET (-4 during WNBA season)
    start = comp.get("startDate") or event.get("date")
    if not start:
        return None
    try:
        dt_utc = datetime.fromisoformat(start.replace("Z", "+00:00"))
        et = timezone(timedelta(hours=-4))
        d = dt_utc.astimezone(et).date()
    except ValueError:
        return None
    return f"wnba-{apm}-{hpm}-{d.isoformat()}"


def phase3_gamma(scoreboards: dict[str, list]) -> dict[str, dict]:
    path = DATA / "gamma_events.json"
    cache = load_cache(path)

    slugs = set()
    skipped_pre_coverage = 0
    for bucket_date, events in scoreboards.items():
        # Skip pre-coverage dates entirely (cheaper than slug-level filter)
        try:
            d_obj = date.fromisoformat(bucket_date)
        except ValueError:
            d_obj = None
        if d_obj and d_obj < PM_COVERAGE_START:
            skipped_pre_coverage += len(events or [])
            continue
        for ev in events or []:
            slug = derive_pm_slug(ev, bucket_date=bucket_date)
            if slug:
                slugs.add(slug)
    todo = sorted(s for s in slugs if s not in cache)
    log(f"phase 3 (gamma events): {len(todo)} new slugs / {len(slugs)} total "
          f"(skipped {skipped_pre_coverage} pre-{PM_COVERAGE_START} games)")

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

    jobs: list[tuple[str, int]] = []
    for slug, ev in gamma_events.items():
        if not ev:
            continue
        for m in (ev.get("markets") or []):
            q = (m.get("question") or "")
            # WNBA per-game markets have title "<Away> vs. <Home>"; skip
            # series/futures markets which have different shapes
            if "Spread" in q or "O/U" in q or "Will the" in q or "Series" in q:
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

    log(f"=== fetch_historical START phase={args.phase} "
          f"window={START_DATE}..{end_date} ===")

    sb_cache = load_cache(DATA / "scoreboards.json")
    sm_cache = load_cache(DATA / "espn_summaries.json")
    gm_cache = load_cache(DATA / "gamma_events.json")

    if args.phase in ("all", "1"):
        sb_cache = phase1_scoreboards(end_date)
    if args.phase in ("all", "2"):
        sm_cache = phase2_summaries(sb_cache)
    if args.phase in ("all", "3"):
        gm_cache = phase3_gamma(sb_cache)
    if args.phase in ("all", "4"):
        phase4_pm_prices(gm_cache)

    log("=== fetch_historical DONE ===")
    return 0


if __name__ == "__main__":
    sys.exit(main())
