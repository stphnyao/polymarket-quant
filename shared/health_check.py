#!/usr/bin/env python3
"""Cross-pipeline VPS health check.

Runs once daily (12:00 UTC, between settle and refresh) to audit both the
MLB and NBA paper-trade pipelines. Posts a single Discord embed summarizing
PASS/WARN/FAIL across ~15 checks. Exit code 0 on all-green, 1 on any FAIL.

Checks:
  - systemd timers enabled + not failed + recently fired
  - disk usage < 80% on /opt
  - critical data files present + readable (artifacts, parquets, statcast/)
  - paper_trades.csv exists + has recent rows
  - last refresh/morning log shows "complete" not "Error" / "OOM"
  - python venv has critical deps (ijson, catboost on NBA)

Usage on VPS:
    /opt/paper-rapm/.venv/bin/python /opt/shared/health_check.py
    # systemd-managed via paper-health-check.timer

Locally:
    python3 shared/health_check.py --no-discord
"""
from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable

import requests


PASS_GREEN = 0x2ECC71
WARN_YELLOW = 0xF39C12
FAIL_RED = 0xE74C3C

# Status emojis (used in field values)
S_PASS = "✅"
S_WARN = "⚠️"
S_FAIL = "❌"

# Default paths (configurable via env for local dev)
MLB_ROOT = Path(os.environ.get("MLB_ROOT", "/opt/paper-mlb"))
NBA_ROOT = Path(os.environ.get("NBA_ROOT", "/opt/paper-rapm"))
TENNIS_ROOT = Path(os.environ.get("TENNIS_ROOT", "/opt/paper-tennis"))
LOL_ROOT = Path(os.environ.get("LOL_ROOT", "/opt/paper-lol"))
DISK_MOUNT = Path(os.environ.get("HEALTH_DISK_MOUNT", "/opt"))

MLB_TIMERS = ("paper-mlb-settle", "paper-mlb-refresh", "paper-mlb-pretip")
NBA_TIMERS = ("paper-rapm-overnight", "paper-rapm-morning")
TENNIS_TIMERS = ("paper-tennis-settle", "paper-tennis-refresh",
                  "paper-tennis-pretip")
LOL_TIMERS = ("paper-lol-settle", "paper-lol-refresh", "paper-lol-pretip")


# ---------------------------------------------------------------------------
# Result record
# ---------------------------------------------------------------------------

class Result:
    __slots__ = ("name", "status", "message")

    def __init__(self, name: str, status: str, message: str = ""):
        assert status in ("PASS", "WARN", "FAIL")
        self.name = name; self.status = status; self.message = message

    @property
    def emoji(self) -> str:
        return {"PASS": S_PASS, "WARN": S_WARN, "FAIL": S_FAIL}[self.status]


# ---------------------------------------------------------------------------
# Check primitives
# ---------------------------------------------------------------------------

def check_disk_usage() -> Result:
    """T8.4 — /opt usage under 80%."""
    if not DISK_MOUNT.exists():
        return Result("disk usage", "WARN",
                      f"{DISK_MOUNT} doesn't exist on this host")
    total, used, free = shutil.disk_usage(str(DISK_MOUNT))
    pct = used / total * 100
    msg = f"{used // (1024**3)} GB / {total // (1024**3)} GB ({pct:.1f}%)"
    if pct >= 90:
        return Result("disk usage", "FAIL", msg + " — critical")
    if pct >= 80:
        return Result("disk usage", "WARN", msg + " — high")
    return Result("disk usage", "PASS", msg)


def _systemctl(args: list[str]) -> tuple[int, str]:
    try:
        proc = subprocess.run(["systemctl", *args], capture_output=True,
                              text=True, timeout=10)
        return proc.returncode, proc.stdout + proc.stderr
    except FileNotFoundError:
        return -1, "systemctl not available on this host"
    except Exception as exc:
        return -2, str(exc)


def check_timer_enabled(timer: str) -> Result:
    """T8.1 — timer enabled + not failed."""
    rc, out = _systemctl(["is-active", f"{timer}.timer"])
    if rc != 0:
        return Result(f"{timer}.timer active", "FAIL",
                      f"systemctl says {out.strip()!r}")
    rc2, out2 = _systemctl(["is-failed", f"{timer}.service"])
    if "failed" in out2.lower():
        return Result(f"{timer}.timer active", "FAIL",
                      f"last service run failed: {out2.strip()!r}")
    return Result(f"{timer}.timer active", "PASS", out.strip())


def check_timer_last_fired(timer: str, max_age_hours: float) -> Result:
    """T8.1 — timer LastTriggerUSec within max_age_hours of now."""
    rc, out = _systemctl(["show", f"{timer}.timer",
                          "--property=LastTriggerUSec"])
    if rc != 0:
        return Result(f"{timer} recent fire", "WARN",
                      "couldn't read LastTriggerUSec")
    # parse "LastTriggerUSec=Mon 2026-05-10 22:00:11 UTC"
    raw = out.split("=", 1)[-1].strip()
    if not raw or raw == "0":
        return Result(f"{timer} recent fire", "WARN", "never fired yet")
    try:
        # Strip leading day name (e.g. "Mon ")
        ts_str = " ".join(raw.split()[1:])  # "2026-05-10 22:00:11 UTC"
        # Replace " UTC" with "+0000" for strptime; or just use UTC zone
        ts_str = ts_str.replace(" UTC", "")
        dt = datetime.strptime(ts_str, "%Y-%m-%d %H:%M:%S").replace(
            tzinfo=timezone.utc)
    except Exception:
        return Result(f"{timer} recent fire", "WARN",
                      f"unparseable timestamp: {raw!r}")
    age_h = (datetime.now(timezone.utc) - dt).total_seconds() / 3600
    msg = f"{age_h:.1f}h ago"
    if age_h > max_age_hours:
        return Result(f"{timer} recent fire", "FAIL",
                      msg + f" (> {max_age_hours:.0f}h threshold)")
    return Result(f"{timer} recent fire", "PASS", msg)


def check_file_exists(path: Path, label: str) -> Result:
    """T8.3 — critical file present + non-zero size."""
    if not path.exists():
        return Result(label, "FAIL", f"missing: {path}")
    if path.is_file() and path.stat().st_size == 0:
        return Result(label, "WARN", f"empty: {path}")
    return Result(label, "PASS", f"{path.stat().st_size // 1024} KB"
                  if path.is_file() else "ok")


def check_dir_min_files(path: Path, label: str, min_files: int) -> Result:
    """T8.3 — directory has at least N files."""
    if not path.is_dir():
        return Result(label, "FAIL", f"missing dir: {path}")
    n = sum(1 for _ in path.iterdir())
    if n < min_files:
        return Result(label, "WARN",
                      f"{n}/{min_files} files in {path}")
    return Result(label, "PASS", f"{n} files")


def check_csv_recent(path: Path, label: str, max_age_hours: float = 30) -> Result:
    """T8.5 — CSV exists + last row within max_age_hours."""
    if not path.exists():
        return Result(label, "FAIL", f"missing: {path}")
    age = (time.time() - path.stat().st_mtime) / 3600
    msg = f"mtime {age:.1f}h ago"
    if age > max_age_hours:
        return Result(label, "FAIL", msg + f" (> {max_age_hours:.0f}h)")
    return Result(label, "PASS", msg)


def check_artifact_age(path: Path, label: str, max_age_hours: float) -> Result:
    """Artifact (α/γ + model bundle) refreshed within max_age_hours.

    Catches the failure mode where the refit cron silently dies (e.g.
    NBA Sunday retrain on 2026-05-10 hit ModuleNotFoundError for ijson,
    exited 1, and left the production artifact 9+ days stale without
    any other check noticing). Reports age in HOURS up to 48h, then days.
    """
    if not path.exists():
        return Result(label, "FAIL", f"missing: {path}")
    age_h = (time.time() - path.stat().st_mtime) / 3600
    age_str = (f"{age_h:.1f}h" if age_h < 48 else f"{age_h / 24:.1f}d")
    if age_h > max_age_hours:
        thr = (f"{max_age_hours:.0f}h" if max_age_hours < 48
                 else f"{max_age_hours / 24:.0f}d")
        return Result(label, "FAIL", f"{age_str} old (> {thr})")
    return Result(label, "PASS", f"{age_str} old")


def check_log_complete(path: Path, label: str, max_age_hours: float = 30,
                        error_patterns: tuple[str, ...] = ("OOM", "Traceback",
                                                              "Error",
                                                              "Killed"),
                        success_pattern: str | None = None,
                        run_start_marker: str = "START") -> Result:
    """T8.5 — log file is recent + MOST RECENT RUN is clean.

    Scans from the LAST occurrence of `run_start_marker` in the log, so
    stale tracebacks from previous (failed) runs don't trigger alerts
    when the current run is clean. Production scripts log
    "=== <name> START ..." at the top of each invocation; falls back
    to last 4 KB if marker is not found.
    """
    if not path.exists():
        return Result(label, "WARN", f"missing: {path}")
    age = (time.time() - path.stat().st_mtime) / 3600
    if age > max_age_hours:
        return Result(label, "WARN", f"stale ({age:.1f}h old)")
    # Read last 32 KB then trim to most-recent run if marker found
    try:
        with path.open("rb") as f:
            f.seek(-min(32 * 1024, path.stat().st_size), 2)
            blob = f.read().decode("utf-8", errors="replace")
    except Exception as exc:
        return Result(label, "WARN", f"read failed: {exc}")
    idx = blob.rfind(run_start_marker)
    tail = blob[idx:] if idx >= 0 else blob[-4096:]
    # If success pattern is set, require it
    if success_pattern and success_pattern not in tail:
        return Result(label, "WARN",
                      f"recent log missing '{success_pattern}'")
    for pat in error_patterns:
        if pat in tail:
            return Result(label, "FAIL",
                          f"recent log contains '{pat}'")
    return Result(label, "PASS", f"clean ({age:.1f}h)")


def check_python_can_import(python: Path, module: str) -> Result:
    """T8 — given Python interpreter can import a critical module."""
    if not python.exists():
        return Result(f"{python.name} imports {module}", "FAIL",
                      f"python missing: {python}")
    try:
        proc = subprocess.run([str(python), "-c", f"import {module}"],
                              capture_output=True, text=True, timeout=10)
        if proc.returncode != 0:
            return Result(f"{python.parent.parent.name}/{module}", "FAIL",
                          proc.stderr.strip().splitlines()[-1] if proc.stderr
                          else "import failed")
    except Exception as exc:
        return Result(f"{python.parent.parent.name}/{module}", "FAIL", str(exc))
    return Result(f"{python.parent.parent.name}/{module}", "PASS", "importable")


# ---------------------------------------------------------------------------
# Pipeline-specific check bundles
# ---------------------------------------------------------------------------

def mlb_checks() -> list[Result]:
    out: list[Result] = []
    # Timers
    for t in MLB_TIMERS:
        out.append(check_timer_enabled(t))
    # Recent fires: settle/refresh fire daily; pretip daily
    out.append(check_timer_last_fired("paper-mlb-pretip", max_age_hours=30))
    out.append(check_timer_last_fired("paper-mlb-settle", max_age_hours=30))
    out.append(check_timer_last_fired("paper-mlb-refresh", max_age_hours=30))
    # Critical files
    out.append(check_file_exists(
        MLB_ROOT / "data" / "historical" / "artifact.pkl", "MLB artifact"))
    # MLB refits α/γ daily at 16:00 UTC — 36h gives 12h grace before alarming.
    out.append(check_artifact_age(
        MLB_ROOT / "data" / "historical" / "artifact_D.pkl",
        "MLB artifact_D age", max_age_hours=36))
    out.append(check_file_exists(
        MLB_ROOT / "data" / "historical" / "features.parquet",
        "MLB features.parquet"))
    out.append(check_dir_min_files(
        MLB_ROOT / "data" / "historical" / "statcast", "MLB statcast/", 16))
    # CSV ledger
    out.append(check_csv_recent(
        MLB_ROOT / "data" / "paper_trades.csv", "MLB paper_trades.csv",
        max_age_hours=30))
    # Last refresh complete
    out.append(check_log_complete(
        MLB_ROOT / "logs" / "refresh.log", "MLB refresh log",
        max_age_hours=30,
        success_pattern="MLB nightly refresh complete"))
    out.append(check_log_complete(
        MLB_ROOT / "logs" / "pretip.log", "MLB pretip log",
        max_age_hours=30,
        success_pattern="wrote"))
    return out


def _nba_in_season(now: datetime | None = None) -> bool:
    """Is the NBA playing?

    Regular season runs mid-October through April, playoffs into mid-June.
    July through September there are no games, so every NBA freshness check
    fails by construction: stale artifact, stale ledger, timers with nothing
    to do. A nightly red that always means "basketball is out of season"
    trains you to ignore the one night it means something else.
    """
    now = now or datetime.now(timezone.utc)
    return now.month not in (7, 8, 9)


def nba_checks() -> list[Result]:
    if not _nba_in_season():
        return [Result("NBA offseason", "PASS",
                       "Jul-Sep — no games; NBA freshness checks skipped")]
    out: list[Result] = []
    for t in NBA_TIMERS:
        out.append(check_timer_enabled(t))
    out.append(check_timer_last_fired("paper-rapm-morning", max_age_hours=30))
    out.append(check_timer_last_fired("paper-rapm-overnight", max_age_hours=30))
    out.append(check_file_exists(
        NBA_ROOT / "data" / "historical" / "artifact.pkl", "NBA artifact"))
    # NBA refits α/γ once a week (Sunday morning). 9-day threshold gives a
    # 2-day grace beyond one missed Sunday — anything older means TWO
    # consecutive Sundays failed silently (which is what the 2026-05-10
    # ijson failure looked like before this check existed).
    out.append(check_artifact_age(
        NBA_ROOT / "data" / "historical" / "artifact.pkl",
        "NBA artifact age", max_age_hours=9 * 24))
    out.append(check_file_exists(
        NBA_ROOT / "data" / "historical" / "rapm_2025_26.parquet",
        "NBA rapm_2025_26"))
    out.append(check_csv_recent(
        NBA_ROOT / "data" / "paper_trades.csv", "NBA paper_trades.csv",
        max_age_hours=30))
    # NBA's morning log captures both daily snapshot + Sunday retrain
    out.append(check_log_complete(
        NBA_ROOT / "logs" / "morning.log", "NBA morning log",
        max_age_hours=30))
    # Venv has ijson (Sunday retrain dependency — caught 2026-05-10)
    out.append(check_python_can_import(
        NBA_ROOT / ".venv" / "bin" / "python", "ijson"))
    return out


def tennis_checks() -> list[Result]:
    """Tennis paper-trade pipeline health (added 2026-05-12)."""
    out: list[Result] = []
    for t in TENNIS_TIMERS:
        out.append(check_timer_enabled(t))
    out.append(check_timer_last_fired("paper-tennis-pretip", max_age_hours=4))
    out.append(check_timer_last_fired("paper-tennis-settle", max_age_hours=30))
    out.append(check_timer_last_fired("paper-tennis-refresh", max_age_hours=30))
    # Per-tour artifacts (tennis has two)
    out.append(check_file_exists(
        TENNIS_ROOT / "data" / "historical" / "artifact_atp.pkl",
        "tennis ATP artifact"))
    out.append(check_file_exists(
        TENNIS_ROOT / "data" / "historical" / "artifact_wta.pkl",
        "tennis WTA artifact"))
    # Daily walk-forward refit at 14:00 UTC — same 36h budget as MLB.
    out.append(check_artifact_age(
        TENNIS_ROOT / "data" / "historical" / "artifact_atp.pkl",
        "tennis ATP artifact age", max_age_hours=36))
    out.append(check_artifact_age(
        TENNIS_ROOT / "data" / "historical" / "artifact_wta.pkl",
        "tennis WTA artifact age", max_age_hours=36))
    out.append(check_file_exists(
        TENNIS_ROOT / "data" / "historical" / "matches.parquet",
        "tennis matches.parquet"))
    out.append(check_csv_recent(
        TENNIS_ROOT / "data" / "paper_trades.csv", "tennis paper_trades.csv",
        max_age_hours=30))
    out.append(check_log_complete(
        TENNIS_ROOT / "logs" / "pretip.log", "tennis pretip log",
        max_age_hours=6,
        success_pattern="run_pretip DONE"))   # script-level marker
    out.append(check_log_complete(
        TENNIS_ROOT / "logs" / "settle.log", "tennis settle log",
        max_age_hours=30,
        success_pattern="run_settle DONE"))
    return out


def lol_checks() -> list[Result]:
    """LoL paper-trade pipeline health (added 2026-05-12)."""
    out: list[Result] = []
    for t in LOL_TIMERS:
        out.append(check_timer_enabled(t))
    # LoL pretip fires every 2h, so much tighter than other sports
    out.append(check_timer_last_fired("paper-lol-pretip", max_age_hours=3))
    out.append(check_timer_last_fired("paper-lol-settle", max_age_hours=30))
    out.append(check_timer_last_fired("paper-lol-refresh", max_age_hours=30))
    out.append(check_file_exists(
        LOL_ROOT / "data" / "historical" / "production_artifact.pkl",
        "LoL production_artifact"))
    # LoL is FROZEN by design (v9 cadence sweep — never retrain LightGBM).
    # 90-day window is a "did someone forget about it for a quarter?" alarm,
    # not a daily freshness check.
    out.append(check_artifact_age(
        LOL_ROOT / "data" / "historical" / "production_artifact.pkl",
        "LoL artifact age", max_age_hours=90 * 24))
    out.append(check_file_exists(
        LOL_ROOT / "data" / "historical" / "feature_matrix.parquet",
        "LoL feature_matrix"))
    out.append(check_file_exists(
        LOL_ROOT / "data" / "historical" / "series.parquet",
        "LoL series.parquet"))
    out.append(check_csv_recent(
        LOL_ROOT / "data" / "paper_trades.csv", "LoL paper_trades.csv",
        max_age_hours=30))
    out.append(check_log_complete(
        LOL_ROOT / "logs" / "pretip.log", "LoL pretip log",
        max_age_hours=3,
        success_pattern="run_pretip DONE"))
    out.append(check_python_can_import(
        LOL_ROOT / ".venv" / "bin" / "python3", "lightgbm"))
    return out


def common_checks() -> list[Result]:
    return [check_disk_usage()]


# ---------------------------------------------------------------------------
# Discord post + reporting
# ---------------------------------------------------------------------------

def build_embed(common: list[Result],
                  mlb: list[Result], nba: list[Result],
                  tennis: list[Result], lol: list[Result]) -> dict:
    all_results = common + mlb + nba + tennis + lol
    n_fail = sum(1 for r in all_results if r.status == "FAIL")
    n_warn = sum(1 for r in all_results if r.status == "WARN")
    n_pass = sum(1 for r in all_results if r.status == "PASS")

    if n_fail:
        color = FAIL_RED; emoji = S_FAIL
    elif n_warn:
        color = WARN_YELLOW; emoji = S_WARN
    else:
        color = PASS_GREEN; emoji = S_PASS

    def block(label: str, results: list[Result]) -> str:
        lines = [f"{r.emoji} `{r.name:<32}` {r.message}" for r in results]
        return "\n".join(lines) or "—"

    fields = [
        {"name": "common", "value": block("common", common), "inline": False},
        {"name": "mlb",    "value": block("mlb", mlb),       "inline": False},
        {"name": "nba",    "value": block("nba", nba),       "inline": False},
        {"name": "tennis", "value": block("tennis", tennis), "inline": False},
        {"name": "lol",    "value": block("lol", lol),       "inline": False},
    ]
    return {
        "title": f"{emoji} VPS health: {n_pass} PASS · {n_warn} WARN · {n_fail} FAIL",
        "color": color,
        "fields": fields,
        "footer": {"text": datetime.now(timezone.utc).strftime(
            "%Y-%m-%d %H:%M UTC")},
    }


def discord_post(embed: dict) -> None:
    webhook = (os.environ.get("HEALTH_DISCORD_WEBHOOK")
                or os.environ.get("MLB_DISCORD_WEBHOOK")
                or "")
    if not webhook:
        print("[discord] no webhook configured", file=sys.stderr)
        return
    prefix = os.environ.get("HEALTH_DISCORD_PREFIX", "[health]")
    body = {"content": prefix, "embeds": [embed]}
    try:
        r = requests.post(webhook, json=body, timeout=10)
        if not r.ok:
            print(f"[discord] {r.status_code}: {r.text[:300]}",
                  file=sys.stderr)
    except Exception as exc:
        print(f"[discord] post failed: {exc}", file=sys.stderr)


def load_env() -> None:
    """Load .env from each sport's ROOT if present."""
    for env_path in (MLB_ROOT / ".env", NBA_ROOT / ".env",
                       TENNIS_ROOT / ".env", LOL_ROOT / ".env"):
        if env_path.exists():
            for line in env_path.read_text().splitlines():
                line = line.strip()
                if not line or line.startswith("#") or "=" not in line:
                    continue
                k, v = line.split("=", 1)
                os.environ.setdefault(k.strip(), v.strip())


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main() -> int:
    load_env()
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-discord", action="store_true",
                    help="don't post to Discord (CI / local dev)")
    ap.add_argument("--no-fail-exit", action="store_true",
                    help="always exit 0 even if checks FAIL")
    args = ap.parse_args()

    common = common_checks()
    mlb = mlb_checks()
    nba = nba_checks()
    tennis = tennis_checks()
    lol = lol_checks()
    all_results = common + mlb + nba + tennis + lol

    # Console report
    print(f"=== VPS health check @ {datetime.now(timezone.utc).isoformat()} ===")
    for r in all_results:
        print(f"  {r.emoji} {r.name:<35} {r.message}")
    n_fail = sum(1 for r in all_results if r.status == "FAIL")
    n_warn = sum(1 for r in all_results if r.status == "WARN")
    n_pass = sum(1 for r in all_results if r.status == "PASS")
    print(f"\n=== {n_pass} PASS · {n_warn} WARN · {n_fail} FAIL ===")

    if not args.no_discord:
        discord_post(build_embed(common, mlb, nba, tennis, lol))

    if args.no_fail_exit:
        return 0
    return 1 if n_fail else 0


if __name__ == "__main__":
    sys.exit(main())
