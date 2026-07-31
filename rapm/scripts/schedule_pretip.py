#!/usr/bin/env python3
"""Queue per-game predict_today runs at multiple lead times before tip.

Default schedule per game:
    tip - 30min  ->  --snapshot pretip   (lineup announcements, beat reports)
    tip - 5min   ->  --snapshot final    (final inactives, warmup-time pulls)

For each NBA game with status SCHEDULED today, fetch its tip time from
ESPN's scoreboard and register transient systemd-run units:

    systemd-run --on-active=<sec> \
        --unit=paper-rapm-<label>-<gid>.service \
        /opt/paper-rapm/scripts/run_predict_one.sh <gid> <label>

Idempotent: re-running replaces existing units (handles game reschedules).

CLI:
    python3 scripts/schedule_pretip.py                    # default schedule
    python3 scripts/schedule_pretip.py --date 2026-05-08
    python3 scripts/schedule_pretip.py --schedule 30:pretip,15:tip15,5:final
    python3 scripts/schedule_pretip.py --dry-run
"""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
from datetime import date as date_cls, datetime, timezone, timedelta
from pathlib import Path

import requests

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data" / "historical"
RUN_ONE = ROOT / "scripts" / "run_predict_one.sh"

ESPN_SCOREBOARD = "https://site.api.espn.com/apis/site/v2/sports/basketball/nba/scoreboard"


def fetch_today_events(d: date_cls) -> list[dict]:
    """Live ESPN scoreboard for date d (don't trust the cached file —
    tip times may have shifted since last write)."""
    r = requests.get(ESPN_SCOREBOARD,
                     params={"dates": d.strftime("%Y%m%d")}, timeout=15)
    r.raise_for_status()
    return (r.json() or {}).get("events") or []


def parse_schedule(s: str) -> list[tuple[int, str]]:
    """'30:pretip,5:final' -> [(30, 'pretip'), (5, 'final')]"""
    out: list[tuple[int, str]] = []
    for chunk in s.split(","):
        chunk = chunk.strip()
        if not chunk:
            continue
        try:
            lead, label = chunk.split(":")
            out.append((int(lead.strip()), label.strip()))
        except ValueError:
            raise SystemExit(f"bad --schedule item: {chunk!r}")
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--date", default=None,
                    help="ISO date YYYY-MM-DD; default = today (UTC)")
    ap.add_argument("--schedule", default="30:pretip,5:final",
                    help="comma-sep <leadminutes>:<snapshot_label> pairs; "
                         "default '30:pretip,5:final'")
    ap.add_argument("--dry-run", action="store_true",
                    help="print what would be queued, don't actually queue")
    args = ap.parse_args()

    schedule = parse_schedule(args.schedule)
    target = (date_cls.fromisoformat(args.date) if args.date
              else datetime.utcnow().date())
    print(f"[schedule_pretip] date = {target}  schedule = {schedule}",
          file=sys.stderr)

    if not RUN_ONE.exists():
        print(f"  ! missing {RUN_ONE} — aborting", file=sys.stderr)
        return 1
    if not args.dry_run and shutil.which("systemd-run") is None:
        print("  ! systemd-run not on PATH — aborting", file=sys.stderr)
        return 1

    events = fetch_today_events(target)
    if not events:
        print("  no NBA events scheduled — exiting", file=sys.stderr)
        return 0

    now = datetime.now(timezone.utc)
    queued = 0
    for ev in events:
        comp = (ev.get("competitions") or [{}])[0]
        status = (comp.get("status") or {}).get("type", {}).get("name", "")
        if status not in ("STATUS_SCHEDULED", "STATUS_PRE", "STATUS_PRE_GAME"):
            continue
        gid = str(ev.get("id"))
        tip_iso = comp.get("date")
        if not tip_iso:
            print(f"  ! gid={gid}: no tip time", file=sys.stderr)
            continue
        try:
            tip = datetime.fromisoformat(str(tip_iso).replace("Z", "+00:00"))
        except ValueError:
            print(f"  ! gid={gid}: bad tip iso {tip_iso}", file=sys.stderr)
            continue
        teams = ev.get("shortName", "?")

        for lead, label in schedule:
            fire_at = tip - timedelta(minutes=lead)
            delay_s = (fire_at - now).total_seconds()
            if delay_s < -300:  # already >5min past — skip
                print(f"  - {teams:<14} tip {tip.isoformat()}  "
                      f"[{label}] past — skip", file=sys.stderr)
                continue
            delay_s = max(0, int(delay_s))
            unit = f"paper-rapm-{label}-{gid}.service"
            cmd = ["systemd-run",
                   f"--on-active={delay_s}",
                   f"--unit={unit}",
                   "--description", f"paper-rapm {label} predict for game {gid}",
                   str(RUN_ONE), gid, label]
            print(f"  + {teams:<14} tip {tip.isoformat()}  [{label:<6}] "
                  f"fire in {delay_s:>5d}s  unit={unit}",
                  file=sys.stderr)
            if args.dry_run:
                continue
            try:
                subprocess.run(cmd, check=True, capture_output=True, text=True)
                queued += 1
            except subprocess.CalledProcessError as exc:
                # If the unit already exists, drop and re-add (handles
                # game reschedules — tip time may have shifted).
                if "already exists" in (exc.stderr or "").lower():
                    subprocess.run(["systemctl", "stop", unit],
                                   capture_output=True)
                    subprocess.run(cmd, check=True)
                    queued += 1
                else:
                    print(f"  ! systemd-run failed: {exc.stderr.strip()}",
                          file=sys.stderr)

    print(f"\n  queued {queued} jobs", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
