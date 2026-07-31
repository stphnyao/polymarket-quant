#!/usr/bin/env python3
"""Idempotently fetch historical MLB data for the Benter-style model.

Mirrors the structure of nba/scripts/fetch_historical.py. Phases:

  1. MLB schedules per date  -> data/historical/schedules.json
                                 (final scores, teams, probable pitchers,
                                  linescore, status — single endpoint)
  2. MLB boxscores per gamePk -> data/historical/boxscores.json
                                 (per-player batting + pitching stats,
                                  team batting/pitching aggregates)
  3. Polymarket gamma events  -> data/historical/gamma_events.json
                                 (mlb-* slugs, conditionIds)         [TBD]
  4. Polymarket CLOB prices   -> data/historical/pm_prices.json
                                 (60-min pre-tip price history)      [TBD]

Cached to disk; re-runnable, skips already-cached items. Periodic save
every ~50 entries so a crash loses bounded work.

Default window: 2019-04-01 onwards. That gives ~7 full seasons + the
in-progress current season for the Benter 5-year-train experiment.
2020 (COVID-shortened, 60-game season) included for completeness but
flagged as a distribution outlier in modeling notes.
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

STATS_BASE = "https://statsapi.mlb.com/api/v1"
SCHEDULE_HYDRATE = "probablePitcher,team,linescore"

UA = {"User-Agent": "polymarket-more-research/0.1 (research)"}
TIMEOUT = 15

# Default window — Apr 2019 through today.
#   2019:   normal 162-game season
#   2020:   COVID-shortened 60-game season (distribution outlier)
#   2021-25: normal 162-game seasons
#   2026:   in-progress current season
START_DATE = date(2019, 4, 1)


def log(msg: str) -> None:
    line = f"{datetime.now(timezone.utc).isoformat(timespec='seconds')} {msg}"
    print(line, flush=True)
    with LOG_PATH.open("a") as f:
        f.write(line + "\n")


def load_cache(path: Path) -> dict:
    """Load JSON cache file. For multi-GB caches (boxscores.json), the caller
    should prefer load_cache_keys() to avoid OOM."""
    if path.exists():
        try:
            return json.loads(path.read_text())
        except Exception as exc:
            log(f"WARN: couldn't load {path.name}: {exc}; starting fresh")
    return {}


def load_cache_keys(path: Path) -> set:
    """Return only the top-level keys of a JSON-object cache, streamed via
    ijson. Avoids OOM on multi-GB files where we only need to know what's
    already cached (not the full payloads)."""
    if not path.exists():
        return set()
    try:
        import ijson
        keys: set[str] = set()
        with path.open("rb") as f:
            for k, _v in ijson.kvitems(f, ""):
                keys.add(k)
        return keys
    except Exception as exc:
        log(f"WARN: streaming keys from {path.name} failed: {exc}; "
            f"falling back to full load")
        return set(load_cache(path).keys())


def save_cache(path: Path, cache: dict) -> None:
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(cache))
    tmp.replace(path)


def append_to_object_cache(path: Path, new_entries: dict) -> None:
    """Append new top-level entries to a JSON-object cache file without
    loading the full file. Streams existing entries through, then writes the
    new ones. Atomic via tmp+rename."""
    if not new_entries:
        return
    if not path.exists():
        save_cache(path, new_entries)
        return
    import ijson
    tmp = path.with_suffix(".tmp")
    with path.open("rb") as fin, tmp.open("w") as fout:
        fout.write("{")
        first = True
        for k, v in ijson.kvitems(fin, ""):
            if k in new_entries:
                continue  # overwrite with new value below
            if not first:
                fout.write(",")
            fout.write(json.dumps(k) + ":" + json.dumps(v))
            first = False
        for k, v in new_entries.items():
            if not first:
                fout.write(",")
            fout.write(json.dumps(k) + ":" + json.dumps(v))
            first = False
        fout.write("}")
    tmp.replace(path)


def date_iter(start: date, end: date):
    d = start
    while d <= end:
        yield d
        d += timedelta(days=1)


# ---------------------------------------------------------------------------
# Phase 1 — schedules
# ---------------------------------------------------------------------------

# Re-fetch window for unsettled dates. Postponed games from years past
# typically get rescheduled under a NEW gamePk on a new date — the old
# Postponed entry never transitions to Final. Without this window we'd
# re-fetch ~260 stale-postponed dates daily forever (~260 wasted API
# calls). 14d is long enough to catch a rainout-then-makeup within a
# typical homestand but short enough to keep daily costs negligible.
RECENT_REFETCH_DAYS = 14


def _date_is_settled(games: list) -> bool:
    """A cached date is 'settled' once every game has a terminal status.

    Anything else — Scheduled, In Progress, Warmup, Delayed Start,
    Postponed (which may be rescheduled later) — means re-fetching the
    schedule could change the per-game status, so the date must stay
    in `todo`. Without this check, a date fetched before its evening
    games started will stay as `Scheduled` forever, blocking phase 2
    from ever pulling its boxscores (root cause of the stale-rolling-
    stats bug surfaced 2026-05-13).
    """
    if not games:
        return True   # empty days are inherently settled (off-day)
    terminal = {"Final", "Completed Early", "Game Over", "Cancelled"}
    return all(((g.get("status") or {}).get("detailedState") in terminal)
                  for g in games)


def phase1_schedules(end_date: date) -> dict[str, list]:
    path = DATA / "schedules.json"
    cache = load_cache(path)
    dates = list(date_iter(START_DATE, end_date))
    # Two-bucket todo:
    #   (a) date is missing entirely  → always fetch
    #   (b) date is within RECENT_REFETCH_DAYS AND not settled  → re-fetch
    # Older unsettled dates (almost always lingering Postponed entries)
    # are skipped to avoid daily re-fetch waste.
    cutoff = end_date - timedelta(days=RECENT_REFETCH_DAYS)
    new_dates = sum(1 for d in dates if d.isoformat() not in cache)
    todo = [d for d in dates
              if d.isoformat() not in cache
                  or (d >= cutoff
                        and not _date_is_settled(cache.get(d.isoformat(), [])))]
    refetch = len(todo) - new_dates
    log(f"phase 1 (schedules): {len(todo)} todo  "
        f"({new_dates} new + {refetch} refetch-unsettled within "
        f"{RECENT_REFETCH_DAYS}d) / {len(dates)} total")
    sess = requests.Session()
    for i, d in enumerate(todo, 1):
        try:
            r = sess.get(
                f"{STATS_BASE}/schedule",
                params={
                    "sportId": 1,
                    "date": d.strftime("%Y-%m-%d"),
                    "hydrate": SCHEDULE_HYDRATE,
                },
                headers=UA,
                timeout=TIMEOUT,
            )
            if r.ok:
                payload = r.json()
                games = []
                for dt in payload.get("dates", []) or []:
                    games.extend(dt.get("games", []) or [])
                cache[d.isoformat()] = games
            else:
                cache[d.isoformat()] = []
        except Exception as exc:
            log(f"  schedule fail {d}: {exc}")
            cache[d.isoformat()] = []
        if i % 25 == 0:
            save_cache(path, cache)
            log(f"  schedules {i}/{len(todo)}")
        time.sleep(0.04)
    save_cache(path, cache)
    total_games = sum(len(g) for g in cache.values())
    log(f"phase 1 done: {len(cache)} dates cached, {total_games} games seen")
    return cache


# ---------------------------------------------------------------------------
# Phase 2 — boxscores
# ---------------------------------------------------------------------------

def phase2_boxscores(schedules: dict[str, list]) -> None:
    """Fetch any new boxscores and append them to data/historical/boxscores.json.

    Memory-bounded: existing cache keys are streamed via ijson (we only need
    to know which gamePks are cached). New boxscores accumulate in a small
    dict, then get appended to the file via streaming rewrite.
    """
    path = DATA / "boxscores.json"
    cached_keys = load_cache_keys(path)
    log(f"phase 2: {len(cached_keys)} boxscores already cached")

    # Collect all unique gamePks for FINAL games only (skip postponed/in-progress)
    todo = []
    for date_str, games in schedules.items():
        for g in games or []:
            status = (g.get("status") or {}).get("detailedState", "")
            if status not in ("Final", "Completed Early", "Game Over"):
                continue
            pk = g.get("gamePk")
            if pk is None:
                continue
            pk_s = str(pk)
            if pk_s in cached_keys:
                continue
            todo.append(pk_s)

    log(f"phase 2 (boxscores): {len(todo)} new games / "
        f"{sum(len(v) for v in schedules.values())} total")

    if not todo:
        log("phase 2 done: nothing to fetch")
        return

    pending: dict[str, dict] = {}
    sess = requests.Session()
    for i, pk in enumerate(todo, 1):
        try:
            r = sess.get(
                f"{STATS_BASE}/game/{pk}/boxscore",
                headers=UA,
                timeout=TIMEOUT,
            )
            pending[pk] = r.json() if r.ok else {}
        except Exception as exc:
            log(f"  boxscore fail {pk}: {exc}")
            pending[pk] = {}
        # Flush every 50 fetches to bound the in-memory pending dict
        if i % 50 == 0:
            append_to_object_cache(path, pending)
            log(f"  boxscores {i}/{len(todo)} (flushed {len(pending)})")
            pending.clear()
        time.sleep(0.04)
    if pending:
        append_to_object_cache(path, pending)
    log(f"phase 2 done: {len(todo)} new boxscores appended")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--end", type=str, default=None,
                    help="end date YYYY-MM-DD (default: today UTC)")
    ap.add_argument("--phase", type=str, default="all",
                    choices=("all", "1", "2"),
                    help="run only this phase (default: all)")
    args = ap.parse_args()

    end_date = (date.fromisoformat(args.end) if args.end
                else datetime.now(timezone.utc).date())
    log(f"=== fetch_historical START phase={args.phase} "
        f"window={START_DATE}..{end_date} ===")

    schedules: dict[str, list] = {}
    if args.phase in ("all", "1"):
        schedules = phase1_schedules(end_date)
    elif (DATA / "schedules.json").exists():
        schedules = json.loads((DATA / "schedules.json").read_text())

    if args.phase in ("all", "2"):
        phase2_boxscores(schedules)

    log("=== fetch_historical DONE ===")
    return 0


if __name__ == "__main__":
    sys.exit(main())
