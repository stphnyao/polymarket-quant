#!/usr/bin/env python3
"""Audit Polymarket coverage of MLB regular-season games by month.

Joins schedules.json (all games) with gamma_events.json (slugs we
queried) to produce, per month:
  - games scheduled (regular-season, MLB-only)
  - games queried (slug derived + queried in PM gamma)
  - games matched (PM event existed)
  - moneyline markets present (event has gameStartTime + clobTokenIds)

Used to decide partition strategy. The Sample 2 / Sample 3 partition
needs enough coverage in 2025 + 2026 to be statistically usable. Per
plan: pause only if total moneyline coverage < 200.

Run:
    python3 mlb/scripts/audit_pm_coverage.py
"""

from __future__ import annotations

import json
import sys
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data" / "historical"

sys.path.insert(0, str(ROOT / "scripts"))
from fetch_polymarket import derive_pm_slug  # noqa: E402


def has_moneyline(ev: dict) -> bool:
    """True iff the gamma event has a moneyline market with a clobTokenIds
    list and a real gameStartTime (older 2022 markets had null gst)."""
    if not ev:
        return False
    for m in ev.get("markets") or []:
        q = m.get("question") or ""
        if "Spread" in q or "O/U" in q or "Will the" in q:
            continue
        if not (" vs." in q or " vs " in q):
            continue
        if not m.get("gameStartTime"):
            continue
        try:
            tokens = json.loads(m.get("clobTokenIds") or "[]")
        except Exception:
            continue
        if len(tokens) >= 2:
            return True
    return False


def main() -> int:
    sched_path = DATA / "schedules.json"
    gamma_path = DATA / "gamma_events.json"
    if not sched_path.exists():
        print(f"ERROR: {sched_path} not found")
        return 1
    if not gamma_path.exists():
        print(f"WARN: {gamma_path} not found — phase 3 hasn't run yet")
        gamma = {}
    else:
        gamma = json.loads(gamma_path.read_text())

    schedules = json.loads(sched_path.read_text())

    # Per-month counters
    sched_n: dict[str, int] = defaultdict(int)
    queried_n: dict[str, int] = defaultdict(int)
    matched_n: dict[str, int] = defaultdict(int)
    money_n: dict[str, int] = defaultdict(int)

    for d, games in schedules.items():
        ym = d[:7]
        for g in games or []:
            slug = derive_pm_slug(g)
            if not slug:
                continue
            sched_n[ym] += 1
            if slug in gamma:
                queried_n[ym] += 1
                ev = gamma[slug]
                if ev:
                    matched_n[ym] += 1
                    if has_moneyline(ev):
                        money_n[ym] += 1

    months = sorted(sched_n.keys())
    print(f"\n{'month':<8}  {'sched':>6}  {'queried':>7}  {'matched':>7}  "
          f"{'moneyline':>9}  {'cov%':>5}")
    print("-" * 56)
    yr_sched = defaultdict(int)
    yr_money = defaultdict(int)
    for m in months:
        s = sched_n[m]
        q = queried_n[m]
        x = matched_n[m]
        ml = money_n[m]
        cov = (ml / s * 100) if s else 0.0
        yr_sched[m[:4]] += s
        yr_money[m[:4]] += ml
        print(f"{m:<8}  {s:>6}  {q:>7}  {x:>7}  {ml:>9}  {cov:>4.0f}%")

    print()
    print(f"{'year':<8}  {'sched':>6}  {'moneyline':>9}  {'cov%':>5}")
    print("-" * 36)
    for yr in sorted(yr_sched):
        s = yr_sched[yr]
        ml = yr_money[yr]
        cov = (ml / s * 100) if s else 0.0
        print(f"{yr:<8}  {s:>6}  {ml:>9}  {cov:>4.0f}%")

    total_sched = sum(yr_sched.values())
    total_money = sum(yr_money.values())
    print()
    print(f"TOTAL: {total_sched} regular-season MLB games scheduled "
          f"({datetime.now(timezone.utc).date()})")
    print(f"       {total_money} have a Polymarket moneyline market "
          f"({total_money / total_sched * 100:.1f}%)")

    # Plan kill-criterion check
    print()
    if total_money < 200:
        print("⚠ PAUSE: total PM coverage < 200. Reframe before building.")
    elif yr_money["2025"] < 400 or yr_money["2026"] < 200:
        print("⚠ Note: thin coverage. Walk-forward (not Sample 2/3) recommended.")
    else:
        print("✓ Coverage sufficient for Sample 1/2/3 partition.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
