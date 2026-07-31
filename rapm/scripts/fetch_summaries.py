#!/usr/bin/env python3
"""Incremental daily fetch of ESPN scoreboards + summaries.

Run as part of the overnight cycle. Cheap and idempotent:
  1. Re-fetch the last N days of scoreboards (catches games that were
     in-progress at last refresh and have since gone Final).
  2. For every FINAL game whose gid isn't already in espn_summaries.json,
     fetch its summary (play-by-play + box scores + DK closing odds).
  3. Save and post a Discord summary of what was added.

Designed so that 99% of nights it adds 1-15 new games and runs in ~10s.

CLI:
    python3 scripts/fetch_summaries.py
    python3 scripts/fetch_summaries.py --refetch-days 5  # default 3
    python3 scripts/fetch_summaries.py --no-discord

Storage note (2026-05-18): the espn_summaries.json blob can reach
several GB over a full season. We never `json.loads()` it — that OOMs
on multi-GB files and hits the systemd 30-min timeout. Instead:
  - reads use ijson streaming to extract the set of known gids only
  - writes use a streaming merge: copy src → tmp via ijson, swap in
    updated entries inline, append new ones at the end, atomic-rename
The morning weekly-retrain path (cache_summaries.py) already used this
pattern; this script was the last json.loads holdout on the giant blob.
A size-guard warns past 2 GB to prompt sharding to per-gid files.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import date as date_cls, datetime, timedelta, timezone
from decimal import Decimal
from pathlib import Path

import ijson
import requests

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data" / "historical"

sys.path.insert(0, str(ROOT / "scripts"))         # sibling imports
sys.path.insert(0, str(ROOT.parent / "shared"))   # cross-sport helpers
import _discord  # noqa: E402

ESPN_SB = "https://site.api.espn.com/apis/site/v2/sports/basketball/nba/scoreboard"
ESPN_SUM = "https://site.api.espn.com/apis/site/v2/sports/basketball/nba/summary"
UA = {"User-Agent": "polymarket-more-research/0.1"}
TIMEOUT = 15

# Warn loudly (but keep running) once the summaries blob crosses this
# threshold. Above ~3 GB even ijson streaming gets slow enough that we
# should shard to per-gid files instead.
MAX_SUMMARIES_FILE_GB = 2.0


def _atomic_write_json(path, obj):
    """Atomic JSON write for SMALL files: dumps into memory then renames
    over the target. Used for scoreboards.json (~70 MB). Do NOT use for
    the multi-GB summaries blob — see _streaming_merge_write below."""
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj))
    tmp.replace(path)


def _json_default(obj):
    if isinstance(obj, Decimal):
        return int(obj) if obj == obj.to_integral_value() else float(obj)
    raise TypeError(f"Object of type {type(obj).__name__} is not JSON serializable")


def _json_dumps(obj) -> str:
    return json.dumps(obj, default=_json_default, separators=(",", ":"))


def _scan_known_gids(path: Path) -> set[str]:
    """Stream the existing summaries file with ijson and return the set
    of gids whose body is non-null. Memory-bounded (peak ~few hundred KB
    per game record) — does NOT load the whole file.

    Tolerates mid-file corruption: an ijson.IncompleteJSONError stops
    the scan and returns gids found so far, with a warning. This is the
    failure mode we hit 2026-05-17 with a truncated 4.7 GB blob.
    """
    if not path.exists() or path.stat().st_size <= 2:
        return set()
    known: set[str] = set()
    try:
        with path.open("rb") as f:
            for gid, body in ijson.kvitems(f, ""):
                if body is not None:
                    known.add(str(gid))
    except ijson.IncompleteJSONError as exc:
        print(f"  WARN: ijson stopped at {len(known)} gids (corruption): "
              f"{exc}", file=sys.stderr)
    except Exception as exc:
        print(f"  WARN: ijson scan failed at {len(known)} gids: {exc}",
              file=sys.stderr)
    return known


def _streaming_merge_write(src: Path, dst: Path,
                              new_entries: dict[str, object]) -> int:
    """Write `src + new_entries` to `dst` via streaming. For each gid
    that appears in both, `new_entries` wins (so re-fetches refresh
    stale bodies). Returns the count of gids written to dst.

    Memory bounded by (a) the largest single summary and (b) the
    new_entries dict — typically <50 fresh games × a few hundred KB.
    Caller is responsible for the atomic rename `dst → src`.
    """
    new_entries = dict(new_entries)  # local copy so .pop() is safe
    wrote = 0

    if not src.exists() or src.stat().st_size <= 2:
        dst.write_text(_json_dumps(new_entries))
        return len(new_entries)

    with src.open("rb") as fin, dst.open("w") as fout:
        fout.write("{")
        first = True
        try:
            for gid, body in ijson.kvitems(fin, ""):
                gid_s = str(gid)
                if gid_s in new_entries:
                    body = new_entries.pop(gid_s)
                body_json = _json_dumps(body)
                if not first:
                    fout.write(",")
                fout.write(_json_dumps(gid_s))
                fout.write(":")
                fout.write(body_json)
                first = False
                wrote += 1
        except ijson.IncompleteJSONError as exc:
            print(f"  WARN: streaming merge stopped at {wrote} gids "
                  f"(corruption): {exc}", file=sys.stderr)
        except Exception as exc:
            print(f"  WARN: streaming merge stopped at {wrote} gids: "
                  f"{exc}", file=sys.stderr)
        # Append any new entries that weren't already in src.
        for gid, body in new_entries.items():
            body_json = _json_dumps(body)
            if not first:
                fout.write(",")
            fout.write(_json_dumps(str(gid)))
            fout.write(":")
            fout.write(body_json)
            first = False
            wrote += 1
        fout.write("}")
    return wrote


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--refetch-days", type=int, default=3,
                    help="re-fetch scoreboards for the last N days "
                         "(picks up games that finalized after last run)")
    ap.add_argument("--no-discord", action="store_true",
                    help="don't post a Discord summary of new games")
    args = ap.parse_args()

    today = datetime.now(timezone.utc).date()
    start = today - timedelta(days=args.refetch_days)

    sb_path = DATA / "scoreboards.json"
    sm_path = DATA / "espn_summaries.json"

    # Size guard — warn loudly past 2 GB. Streaming reads stay correct
    # but the rewrite step gets slow; prompts sharding to per-gid files.
    if sm_path.exists():
        size_gb = sm_path.stat().st_size / 1e9
        if size_gb > MAX_SUMMARIES_FILE_GB:
            print(f"WARN: espn_summaries.json is {size_gb:.2f} GB "
                  f"(> {MAX_SUMMARIES_FILE_GB} GB threshold). Continuing "
                  f"with streaming reads. Consider sharding to "
                  f"espn_summaries/<gid>.json files.", file=sys.stderr)

    sb = json.loads(sb_path.read_text()) if sb_path.exists() else {}
    known_gids = _scan_known_gids(sm_path)
    print(f"  loaded {len(known_gids)} known gids from "
          f"{sm_path.name}", file=sys.stderr)

    sess = requests.Session()
    refreshed_dates = []
    new_finals_by_date: dict[str, list[str]] = {}

    print(f"[fetch_summaries] refreshing scoreboards "
          f"{start.isoformat()}..{today.isoformat()}", file=sys.stderr)
    d = start
    while d <= today:
        try:
            r = sess.get(ESPN_SB, params={"dates": d.strftime("%Y%m%d")},
                         headers=UA, timeout=TIMEOUT)
            new_events = r.json().get("events", []) if r.ok else []
            sb[d.isoformat()] = new_events
            refreshed_dates.append(d.isoformat())
        except Exception as exc:
            print(f"  ! scoreboard fail {d}: {exc}", file=sys.stderr)
        time.sleep(0.05)
        d += timedelta(days=1)
    _atomic_write_json(sb_path, sb)
    print(f"  refreshed {len(refreshed_dates)} dates", file=sys.stderr)

    # Find Final games we don't have summaries for (in the refresh window)
    todo: list[tuple[str, str, str]] = []  # (gid, date, short_name)
    for date_str in refreshed_dates:
        for ev in sb.get(date_str) or []:
            gid = str(ev.get("id") or "")
            if not gid or gid in known_gids:
                continue
            comp = (ev.get("competitions") or [{}])[0]
            status = (comp.get("status") or {}).get("type", {}).get("name", "")
            if status != "STATUS_FINAL":
                continue
            todo.append((gid, date_str, ev.get("shortName", "?")))

    print(f"  {len(todo)} new FINAL games to fetch", file=sys.stderr)
    # Buffer new entries here — never mutate the giant blob in memory.
    new_entries: dict[str, object] = {}
    fetched = []
    for gid, date_str, sn in todo:
        try:
            r = sess.get(ESPN_SUM, params={"event": gid},
                         headers=UA, timeout=TIMEOUT)
            new_entries[gid] = r.json() if r.ok else None
            new_finals_by_date.setdefault(date_str, []).append(sn)
            fetched.append(sn)
            print(f"    + {date_str}  {sn}  (gid={gid})", file=sys.stderr)
        except Exception as exc:
            print(f"    ! summary fail {gid}: {exc}", file=sys.stderr)
            new_entries[gid] = None
        time.sleep(0.05)

    # Streaming-merge write: src + new_entries → tmp → atomic rename.
    # Skip the rewrite entirely when there's nothing new (avoids touching
    # a multi-GB file on no-op nights).
    if new_entries:
        tmp = sm_path.with_suffix(sm_path.suffix + ".tmp")
        try:
            n_total = _streaming_merge_write(sm_path, tmp, new_entries)
            tmp.replace(sm_path)
        except Exception:
            tmp.unlink(missing_ok=True)
            raise
        print(f"  wrote {n_total} total gids to {sm_path.name} "
              f"(+{len(new_entries)} new)", file=sys.stderr)
        total_gids = n_total
    else:
        total_gids = len(known_gids)

    # Discord
    if not args.no_discord:
        if fetched:
            lines = []
            for date_str in sorted(new_finals_by_date):
                games = new_finals_by_date[date_str]
                lines.append(f"`{date_str}`  {len(games)} game(s):  "
                             + ", ".join(games))
            embed = {
                "title": f"📥 fetched {len(fetched)} new game summaries",
                "color": 0x3498DB,
                "description": "\n".join(lines),
                "footer": {"text": f"cache: {total_gids} games · "
                                   f"{len(sb)} dates"},
            }
            _discord.post("", embeds=[embed])
        else:
            # Quiet on no-op so we don't spam the channel daily
            pass

    return 0


if __name__ == "__main__":
    sys.exit(main())
