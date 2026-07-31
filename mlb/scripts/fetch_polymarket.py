#!/usr/bin/env python3
"""Idempotently fetch Polymarket data for MLB games — gamma events + CLOB
prices around tip time.

Phases:
  3. Polymarket Gamma events  -> data/historical/gamma_events.json
                                 (clobTokenIds, gameStartTime, conditionIds)
  4. Polymarket CLOB prices   -> data/historical/pm_prices.json
                                 (60-min pre-tip price history per token)

Mirrors nba/scripts/fetch_historical.py phases 3+4. Phases 1+2 (MLB schedules
+ boxscores) are already done by mlb/scripts/fetch_historical.py.

PM slug pattern (confirmed 2026-05-09):
    mlb-{away_pm}-{home_pm}-{YYYY-MM-DD}
e.g. mlb-laa-tor-2026-05-09 = LAA @ TOR.

MLB Stats API uses these abbreviations that map specially to PM:
- AZ  -> ari   (Arizona Diamondbacks)
- ATH -> oak   (Athletics; PM kept the legacy 'oak' slug after the rebrand)
All other 28 MLB teams map directly via lowercase abbreviation.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import date, datetime, timezone
from pathlib import Path

import requests

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data" / "historical"
DATA.mkdir(parents=True, exist_ok=True)
LOG_PATH = DATA / "fetch_pm.log"

GAMMA = "https://gamma-api.polymarket.com"
CLOB = "https://clob.polymarket.com"

UA = {"User-Agent": "polymarket-more-research/0.1 (research)"}
TIMEOUT = 15

# MLB Stats API abbreviation -> Polymarket slug abbreviation
MLB_TO_PM: dict[str, str] = {
    "AZ":  "ari",  "ARI": "ari",
    "ATH": "oak",  "OAK": "oak",
    "ATL": "atl", "BAL": "bal", "BOS": "bos", "CHC": "chc",
    "CIN": "cin", "CLE": "cle", "COL": "col", "CWS": "cws",
    "DET": "det", "HOU": "hou", "KC":  "kc",  "LAA": "laa",
    "LAD": "lad", "MIA": "mia", "MIL": "mil", "MIN": "min",
    "NYM": "nym", "NYY": "nyy", "PHI": "phi", "PIT": "pit",
    "SD":  "sd",  "SEA": "sea", "SF":  "sf",  "STL": "stl",
    "TB":  "tb",  "TEX": "tex", "TOR": "tor", "WSH": "wsh",
}

MLB_TEAM_IDS = {
    108, 109, 110, 111, 112, 113, 114, 115, 116, 117, 118, 119, 120, 121,
    133, 134, 135, 136, 137, 138, 139, 140, 141, 142, 143, 144, 145, 146,
    147, 158,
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


def derive_pm_slug(g: dict) -> str | None:
    """Build the Polymarket per-game slug from an MLB schedule entry."""
    if g.get("gameType") != "R":
        return None
    teams = g.get("teams") or {}
    home_t = (teams.get("home") or {}).get("team") or {}
    away_t = (teams.get("away") or {}).get("team") or {}
    if home_t.get("id") not in MLB_TEAM_IDS or away_t.get("id") not in MLB_TEAM_IDS:
        return None
    h_abbr = (home_t.get("abbreviation") or "").upper()
    a_abbr = (away_t.get("abbreviation") or "").upper()
    h_pm = MLB_TO_PM.get(h_abbr)
    a_pm = MLB_TO_PM.get(a_abbr)
    if not (h_pm and a_pm):
        return None
    iso = g.get("officialDate") or (g.get("gameDate") or "")[:10]
    if not iso:
        return None
    return f"mlb-{a_pm}-{h_pm}-{iso}"


def phase3_gamma(schedules: dict) -> dict:
    path = DATA / "gamma_events.json"
    cache = load_cache(path)

    slugs = set()
    for games in schedules.values():
        for g in games or []:
            slug = derive_pm_slug(g)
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
        if i % 100 == 0:
            save_cache(path, cache)
            log(f"  gamma {i}/{len(todo)}")
        time.sleep(0.04)
    save_cache(path, cache)
    found = sum(1 for v in cache.values() if v)
    log(f"phase 3 done: {len(cache)} slugs cached, {found} matched a Polymarket event")
    return cache


def phase4_pm_prices(gamma_events: dict) -> dict:
    path = DATA / "pm_prices.json"
    cache = load_cache(path)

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
        if i % 100 == 0:
            save_cache(path, cache)
            log(f"  clob {i}/{len(todo)}")
        time.sleep(0.05)
    save_cache(path, cache)
    nonempty = sum(1 for v in cache.values() if v)
    log(f"phase 4 done: {len(cache)} pairs cached, {nonempty} have price points")
    return cache


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--phase", default="all", choices=("all", "3", "4"))
    args = ap.parse_args()

    log(f"=== fetch_polymarket START phase={args.phase} ===")

    sched_path = DATA / "schedules.json"
    if not sched_path.exists():
        log("ERROR: schedules.json not found — run mlb/scripts/fetch_historical.py first")
        return 1
    schedules = json.loads(sched_path.read_text())

    if args.phase in ("all", "3"):
        gm = phase3_gamma(schedules)
    else:
        gm = load_cache(DATA / "gamma_events.json")

    if args.phase in ("all", "4"):
        phase4_pm_prices(gm)

    log("=== fetch_polymarket DONE ===")
    return 0


if __name__ == "__main__":
    sys.exit(main())
