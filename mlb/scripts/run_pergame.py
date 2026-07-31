#!/usr/bin/env python3
"""Per-game T-15min prediction scheduler.

Runs daily as a long-lived process. Fetches today's MLB schedule and
fires off a single-game `predict_today.py --variant prod --game-id <pk>
--snapshot game_t15` for each game ~15 minutes before its first pitch.

Why: MLB Stats API doesn't publish umpire crew assignments until
~game time. The 22:00 UTC slate-wide pretip therefore always sees
`hp_ump_id = None` and uses default umpire features. Firing per-game
at T-15min picks up the assigned crew and Polymarket's freshest mid.

Each fire writes new rows to paper_trades.csv tagged with
`snapshot=game_t15`. settle_paper.py treats `game_t15` as the latest
snapshot rank, so the T-15 decision wins for settlement (overriding
any prior `pretip` row for the same game+side+variant).

The script re-fetches the schedule every REFRESH_MINUTES to catch
rain delays / status changes. On systemd restart it resumes from
whichever games haven't fired yet today.

Usage:
    python3 mlb/scripts/run_pergame.py                 # daily mode
    python3 mlb/scripts/run_pergame.py --dry-run        # log fires, don't run
    python3 mlb/scripts/run_pergame.py --variant D      # one variant only
    python3 mlb/scripts/run_pergame.py --lead-min 30    # T-30 instead of T-15
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
import time
from datetime import date, datetime, timezone, timedelta
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
import predict_today as pt  # noqa: E402

# Default: predict 15 min before first pitch. Configurable via --lead-min.
LEAD_MIN_DEFAULT = 15
# Re-poll the schedule every 30 min to catch rain delays / status changes.
REFRESH_MINUTES = 30
# Tradeable statuses for which we still want to fire a T-N prediction.
TRADEABLE_AT_FIRE = pt.TRADEABLE_STATUSES
SNAPSHOT = "game_t15"
H1_TRADE_PY = Path(os.environ.get(
    "MLB_TRADE_PYTHON", "/opt/wx-paper-trade/.venv/bin/python"))


def parse_game_dt(game: dict) -> datetime | None:
    s = game.get("game_dt_utc")
    if not s:
        return None
    try:
        return datetime.fromisoformat(str(s).replace("Z", "+00:00")).astimezone(
            timezone.utc)
    except Exception:
        return None


def build_fire_schedule(target: date, lead_min: int,
                          now: datetime) -> list[dict]:
    """Return list of {gamePk, fire_time, game_dt, label} sorted by fire_time
    for games whose fire time is in the future."""
    games = pt.fetch_today_schedule(target)
    schedule = []
    for g in games:
        gt = parse_game_dt(g)
        if not gt:
            continue
        fire_time = gt - timedelta(minutes=lead_min)
        if fire_time <= now:
            continue
        if g.get("status") not in TRADEABLE_AT_FIRE:
            continue
        schedule.append({
            "gamePk": g["gamePk"],
            "fire_time": fire_time,
            "game_dt": gt,
            "label": f"{g['away_abbr']}@{g['home_abbr']}",
        })
    schedule.sort(key=lambda x: x["fire_time"])
    return schedule


def maybe_fire_h1_live(gamePk: int, label: str, target: date,
                       dry_run: bool) -> None:
    """Execute the tight H1 live slice for the just-fired game."""
    if dry_run:
        return
    if os.environ.get("MLB_DISABLE_H1_AUTOTRADE", "0") == "1":
        print(f"  [h1_live] SKIP {label}: MLB_DISABLE_H1_AUTOTRADE=1",
              file=sys.stderr, flush=True)
        return
    if not H1_TRADE_PY.exists():
        print(f"  [h1_live] SKIP {label}: trade python missing at "
              f"{H1_TRADE_PY}", file=sys.stderr, flush=True)
        return

    cmd = [
        str(H1_TRADE_PY), str(ROOT / "scripts" / "h1_live_trade.py"),
        "--date", target.isoformat(),
        "--snapshot", SNAPSHOT,
        "--game-id", str(gamePk),
        "--execute",
    ]
    print(f"  [h1_live] executing tight slice for {label} "
          f"(gamePk={gamePk})", file=sys.stderr, flush=True)
    try:
        subprocess.run(cmd, check=False, timeout=120)
    except subprocess.TimeoutExpired:
        print(f"  [h1_live] TIMEOUT {label}", file=sys.stderr, flush=True)
    except Exception as exc:
        print(f"  [h1_live] ERROR {label}: {exc}", file=sys.stderr,
              flush=True)


def fire_one(gamePk: int, label: str, variant: str, target: date,
             dry_run: bool) -> None:
    """Trigger predict_today for a single game."""
    if variant == "h1":
        cmd = [
            sys.executable, str(ROOT / "scripts" / "h1_home_fav_bias.py"),
            "--game-id", str(gamePk),
            "--date", target.isoformat(),
            "--snapshot", SNAPSHOT,
        ]
    else:
        cmd = [
            sys.executable, str(ROOT / "scripts" / "predict_today.py"),
            "--variant", variant,
            "--date", target.isoformat(),
            "--game-id", str(gamePk),
            "--snapshot", SNAPSHOT,
        ]
    now_str = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    print(f"[{now_str}] firing {label} (gamePk={gamePk}) variant={variant}"
            + (" [dry-run]" if dry_run else ""),
            file=sys.stderr, flush=True)
    if dry_run:
        return
    try:
        result = subprocess.run(cmd, check=False, timeout=300)
        if variant == "h1" and result.returncode == 0:
            maybe_fire_h1_live(gamePk, label, target, dry_run)
    except subprocess.TimeoutExpired:
        print(f"  TIMEOUT firing {label}", file=sys.stderr, flush=True)
    except Exception as exc:
        print(f"  ERROR firing {label}: {exc}", file=sys.stderr, flush=True)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", default="h1",
                     choices=["h1", "C", "D", "prod", "shadow", "all"],
                     help="Variant arg passed to predict_today (default: "
                          "h1=home-favorite bias paper-only. "
                          "shadow=D12+D2+D1; prod=D12+D2.)")
    ap.add_argument("--lead-min", type=int, default=LEAD_MIN_DEFAULT,
                     help=f"Minutes before first pitch to fire (default {LEAD_MIN_DEFAULT})")
    ap.add_argument("--dry-run", action="store_true",
                     help="Log fires but don't run predict_today")
    ap.add_argument("--date", default=None,
                     help="ISO date (default: today UTC). For testing.")
    args = ap.parse_args()

    pt.load_env()
    today = (date.fromisoformat(args.date) if args.date
                else datetime.now(timezone.utc).date())
    print(f"[run_pergame] target={today}  variant={args.variant}  "
            f"lead_min={args.lead_min}  dry_run={args.dry_run}",
            file=sys.stderr, flush=True)

    fired_pks: set[int] = set()
    last_refresh = datetime.now(timezone.utc) - timedelta(hours=1)
    schedule: list[dict] = []

    while True:
        now = datetime.now(timezone.utc)
        # Refresh schedule periodically (catches rain delays + status flips)
        if (now - last_refresh).total_seconds() >= REFRESH_MINUTES * 60:
            schedule = build_fire_schedule(today, args.lead_min, now)
            schedule = [s for s in schedule if s["gamePk"] not in fired_pks]
            last_refresh = now
            if schedule:
                next_s = schedule[0]
                wait_s = (next_s["fire_time"] - now).total_seconds()
                print(f"[{now.strftime('%H:%M:%S')}] refreshed: "
                        f"{len(schedule)} games pending; next is "
                        f"{next_s['label']} at "
                        f"{next_s['fire_time'].strftime('%H:%M:%S')}Z "
                        f"(in {wait_s/60:.0f}m)",
                        file=sys.stderr, flush=True)
            else:
                print(f"[{now.strftime('%H:%M:%S')}] no remaining games; "
                        f"exiting", file=sys.stderr, flush=True)
                return 0

        if not schedule:
            time.sleep(60)
            continue

        # Sleep until next fire or refresh interval, whichever comes first
        next_s = schedule[0]
        secs_to_fire = (next_s["fire_time"] - now).total_seconds()
        secs_to_refresh = (last_refresh + timedelta(minutes=REFRESH_MINUTES)
                              - now).total_seconds()
        sleep_s = max(5, min(secs_to_fire, secs_to_refresh))
        time.sleep(sleep_s)

        now = datetime.now(timezone.utc)
        if now >= next_s["fire_time"] and next_s["gamePk"] not in fired_pks:
            fire_one(next_s["gamePk"], next_s["label"], args.variant, today,
                       args.dry_run)
            fired_pks.add(next_s["gamePk"])
            schedule.pop(0)


if __name__ == "__main__":
    sys.exit(main())
