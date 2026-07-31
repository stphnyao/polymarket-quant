#!/usr/bin/env python3
"""Idempotent puller of SC2 match history from aligulac.com.

aligulac's /api/v1/match/ endpoint is the single source of truth for
pro SC2 results — it ships with embedded rating snapshots (per-race,
per-matchup) at the time of each match. We pull LotV-era matches
(2016+) once for the historical base, then incrementally refresh
from the newest match in our parquet.

API requires a free key (generated at https://aligulac.com/about/api/).
Read from sc2/.env (ALIGULAC_API_KEY=...).

Schema written to sc2/data/historical/matches.parquet:
    match_id           int    — aligulac match.id
    date               date   — match calendar date
    p1_id, p2_id       int    — aligulac player.id (smaller id = p1)
    p1_tag, p2_tag     str    — display tag (NOT stable; pl.id is the key)
    p1_country, p2_country str — ISO country code
    p1_race, p2_race   str    — race chosen FOR THIS MATCH ('T'/'P'/'Z'/'R')
    p1_main_race, p2_main_race str — career-main race ('T'/'P'/'Z'/'R')
    sca, scb           int    — set/map score (NB: a/b is aligulac's
                                 original order; we re-sort to p1/p2)
    won_by_p1          int    — 1 if p1's score > p2's score
    bo                 int    — best-of (sca+scb max possible; inferred)
    event_id           int    — aligulac eventobj.id
    event_name         str    — full tournament + round name
    offline            bool   — offline tournament (1) vs online (0)
    game               str    — 'LotV' (we filter to this)
    treated            bool   — aligulac's "clean / used in ratings" flag
    -- ratings AT match time (a/b in aligulac's order, NOT p1/p2)
    rta_id, rtb_id              int   — rating snapshot ids
    rta_rating, rtb_rating      float — overall rating
    rta_dev, rtb_dev            float — overall deviation
    rta_tot_vp, rta_tot_vt, rta_tot_vz  float — per-matchup TOTAL ratings (a)
    rtb_tot_vp, rtb_tot_vt, rtb_tot_vz  float — per-matchup TOTAL ratings (b)

CLI:
    python3 sc2/scripts/fetch_aligulac.py                  # full pull (slow)
    python3 sc2/scripts/fetch_aligulac.py --since 2026-05-01   # incremental
    python3 sc2/scripts/fetch_aligulac.py --no-pm-check     # skip api key probe
    python3 sc2/scripts/fetch_aligulac.py --max-pages 5     # smoke test
"""
from __future__ import annotations

import argparse
import os
import sys
import time
from datetime import date, datetime, timezone
from pathlib import Path

import pandas as pd
import requests

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data" / "historical"
DATA.mkdir(parents=True, exist_ok=True)
LOG_PATH = DATA / "fetch.log"
MATCHES_PARQUET = DATA / "matches.parquet"

API_BASE = "https://aligulac.com/api/v1"
LIMIT = 500          # aligulac max page size
SLEEP_PER_PAGE = 0.4  # be polite; the server is donation-funded
DEFAULT_SINCE = "2016-01-01"  # LotV era cutoff per MODEL_FRAMEWORK §4.1


def log(msg: str) -> None:
    line = f"{datetime.now(timezone.utc).isoformat(timespec='seconds')} {msg}"
    print(line, flush=True)
    with LOG_PATH.open("a") as f:
        f.write(line + "\n")


def _load_env() -> str:
    """Load ALIGULAC_API_KEY from sc2/.env or environment."""
    env_path = ROOT / ".env"
    if env_path.exists():
        for raw in env_path.read_text().splitlines():
            ln = raw.strip()
            if not ln or ln.startswith("#"):
                continue
            if "=" in ln:
                k, v = ln.split("=", 1)
                os.environ.setdefault(k.strip(), v.strip())
    key = os.environ.get("ALIGULAC_API_KEY", "").strip()
    if not key:
        log("ERR: ALIGULAC_API_KEY not set in sc2/.env or environment")
        sys.exit(2)
    return key


def _flatten_match(m: dict) -> dict | None:
    """Aligulac's match record → our parquet row. Returns None for rows
    we can't parse cleanly (missing player records, missing scores, etc.)."""
    pla = m.get("pla") or {}
    plb = m.get("plb") or {}
    rta = m.get("rta") or {}
    rtb = m.get("rtb") or {}
    eventobj = m.get("eventobj") or {}
    if not pla.get("id") or not plb.get("id"):
        return None
    sca = m.get("sca")
    scb = m.get("scb")
    if sca is None or scb is None:
        return None
    # Normalize player ordering: smaller player id = p1. Predictable schema.
    a_id = int(pla["id"])
    b_id = int(plb["id"])
    swap = a_id > b_id
    if swap:
        p1, p2 = plb, pla
        rt1, rt2 = rtb, rta
        s1, s2 = scb, sca
        r1, r2 = m.get("rcb"), m.get("rca")
    else:
        p1, p2 = pla, plb
        rt1, rt2 = rta, rtb
        s1, s2 = sca, scb
        r1, r2 = m.get("rca"), m.get("rcb")
    total_score = int(s1) + int(s2)
    # Bo3 = max 3 maps, Bo5 = max 5, Bo7 = max 7. Inferred from winner reach.
    winner_score = max(int(s1), int(s2))
    bo_map = {1: 1, 2: 3, 3: 5, 4: 7}
    bo = bo_map.get(winner_score, total_score)  # fallback for odd records
    return {
        "match_id": int(m["id"]),
        "date": m.get("date"),
        "p1_id": int(p1["id"]),
        "p2_id": int(p2["id"]),
        "p1_tag": p1.get("tag"),
        "p2_tag": p2.get("tag"),
        "p1_country": p1.get("country"),
        "p2_country": p2.get("country"),
        "p1_main_race": p1.get("race"),
        "p2_main_race": p2.get("race"),
        "p1_race": r1,
        "p2_race": r2,
        "sca": int(s1),
        "scb": int(s2),
        "won_by_p1": 1 if int(s1) > int(s2) else 0,
        "bo": bo,
        "event_id": int(eventobj["id"]) if eventobj.get("id") else None,
        "event_name": eventobj.get("fullname"),
        "offline": bool(m.get("offline", False)),
        "game": m.get("game"),
        "treated": bool(m.get("treated", False)),
        "rt1_id": int(rt1["id"]) if rt1.get("id") else None,
        "rt2_id": int(rt2["id"]) if rt2.get("id") else None,
        "rt1_rating": rt1.get("rating"),
        "rt2_rating": rt2.get("rating"),
        "rt1_dev": rt1.get("dev"),
        "rt2_dev": rt2.get("dev"),
        "rt1_tot_vp": rt1.get("tot_vp"),
        "rt1_tot_vt": rt1.get("tot_vt"),
        "rt1_tot_vz": rt1.get("tot_vz"),
        "rt2_tot_vp": rt2.get("tot_vp"),
        "rt2_tot_vt": rt2.get("tot_vt"),
        "rt2_tot_vz": rt2.get("tot_vz"),
    }


def fetch_matches(api_key: str, since: str | None,
                    until: str | None,
                    max_pages: int | None,
                    only_treated: bool) -> pd.DataFrame:
    """Page through /api/v1/match/ filtered to LotV + date window.
    Returns a DataFrame of flattened rows."""
    params_base = {
        "format": "json",
        "game": "LotV",
        "apikey": api_key,
        "limit": LIMIT,
        "order_by": "date",  # ascending so resumed pulls are deterministic
    }
    if since:
        params_base["date__gte"] = since
    if until:
        params_base["date__lte"] = until
    if only_treated:
        # aligulac's "treated" flag filters out admin-flagged junk matches
        params_base["treated"] = "true"

    rows: list[dict] = []
    offset = 0
    pages = 0
    while True:
        params = {**params_base, "offset": offset}
        for attempt in range(3):
            try:
                r = requests.get(f"{API_BASE}/match/", params=params,
                                    timeout=30)
                if r.status_code == 429:
                    log(f"  rate limited; sleeping 5s (attempt {attempt+1})")
                    time.sleep(5)
                    continue
                r.raise_for_status()
                break
            except Exception as exc:
                log(f"  fetch err offset={offset} attempt={attempt+1}: {exc}")
                time.sleep(2 ** attempt)
        else:
            log(f"  giving up at offset={offset}")
            break
        data = r.json()
        objects = data.get("objects", [])
        total = data["meta"]["total_count"]
        if pages == 0:
            log(f"  total matches matching filter: {total:,}")
        for m in objects:
            row = _flatten_match(m)
            if row:
                rows.append(row)
        pages += 1
        offset += LIMIT
        if pages == 1 or pages % 10 == 0:
            log(f"  page {pages}: {len(objects)} rows  "
                f"(running total {len(rows):,} / {total:,})")
        if not objects or len(objects) < LIMIT:
            break
        if max_pages is not None and pages >= max_pages:
            log(f"  stopped at --max-pages={max_pages}")
            break
        time.sleep(SLEEP_PER_PAGE)

    df = pd.DataFrame(rows)
    if len(df):
        df["date"] = pd.to_datetime(df["date"]).dt.date
        df = df.sort_values(["date", "match_id"], kind="mergesort"
                                  ).reset_index(drop=True)
    return df


def merge_into_parquet(new_df: pd.DataFrame, out_path: Path) -> None:
    """Idempotent merge: union with existing parquet on match_id."""
    if not len(new_df):
        log("  no new rows to merge")
        return
    if out_path.exists():
        prev = pd.read_parquet(out_path)
        combined = pd.concat([prev, new_df], ignore_index=True)
    else:
        combined = new_df.copy()
    # Always dedup — aligulac's `order_by=date` pagination is unstable for
    # same-date matches and can emit the same row at two offsets. Caught
    # 2026-05-17: 6,359 dupes from the initial 311k-row pull.
    before = len(combined)
    combined = combined.drop_duplicates(subset=["match_id"], keep="last")
    if before > len(combined):
        log(f"  deduped {before - len(combined):,} duplicate match_ids")
    combined = combined.sort_values(["date", "match_id"], kind="mergesort"
                                          ).reset_index(drop=True)
    combined.to_parquet(out_path, index=False)
    log(f"  wrote {out_path.name}: {len(combined):,} matches total "
        f"({len(new_df):,} new)")


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--since", default=None,
                    help="YYYY-MM-DD lower bound. Default: incremental from "
                          "the newest existing parquet row, or 2016-01-01 if "
                          "no parquet yet.")
    p.add_argument("--until", default=None,
                    help="YYYY-MM-DD upper bound (test-mode)")
    p.add_argument("--max-pages", type=int, default=None,
                    help="Stop after N pages (smoke testing)")
    p.add_argument("--include-untreated", action="store_true",
                    help="Include matches aligulac flagged as untreated")
    p.add_argument("--full-rebuild", action="store_true",
                    help="Ignore existing parquet, refetch from --since")
    args = p.parse_args()

    api_key = _load_env()

    since = args.since
    if since is None and MATCHES_PARQUET.exists() and not args.full_rebuild:
        prev = pd.read_parquet(MATCHES_PARQUET, columns=["date"])
        max_date = pd.to_datetime(prev["date"]).max().date()
        # Re-fetch from a couple days back to catch late-corrected results
        since = (max_date - pd.Timedelta(days=2)).isoformat()
        log(f"resume from {since} (max existing: {max_date})")
    elif since is None:
        since = DEFAULT_SINCE
        log(f"full pull from {since}")

    log(f"=== fetch_aligulac START since={since} until={args.until} "
        f"max_pages={args.max_pages} ===")
    df = fetch_matches(api_key, since, args.until, args.max_pages,
                          only_treated=not args.include_untreated)
    log(f"  fetched {len(df):,} match rows")
    merge_into_parquet(df, MATCHES_PARQUET)
    log("=== fetch_aligulac DONE ===")
    return 0


if __name__ == "__main__":
    sys.exit(main())
