#!/usr/bin/env python3
"""One-time retroactive dedup of SC2 duplicate bets.

SC2's pretip job re-logged every still-upcoming match once per day, so a
single match could produce up to seven BET rows all settling off one result.
Going forward `dedup_to_pretip.py` handles this (sc2 config added
2026-07-26), but that script deliberately refuses to touch rows already
settled to W/L, so the existing book needs this pass.

Keeps the latest decision per (pm_event_slug, side) — the same
latest-decision-wins rule `pick_canonical` applies to LoL — and marks the
rest SUPERSEDED so perf_review and the dashboard exclude them.
"""
import csv
import json
import os
import shutil
import sys
from collections import defaultdict
from datetime import datetime, timezone

CSV = '/opt/paper-sc2/data/paper_trades.csv'
AUDIT = '/opt/shared/logs/resettle_audit.jsonl'


def main() -> int:
    apply = '--apply' in sys.argv
    with open(CSV) as fh:
        reader = csv.DictReader(fh)
        fields = reader.fieldnames
        rows = list(reader)

    groups = defaultdict(list)
    for i, r in enumerate(rows):
        if r.get('decision') != 'BET' or r.get('outcome') not in ('W', 'L'):
            continue
        groups[(r.get('pm_event_slug'), r.get('side'))].append(i)

    superseded = []
    for key, idxs in groups.items():
        if len(idxs) <= 1:
            continue
        keep = max(idxs, key=lambda i: str(rows[i].get('decision_at_utc') or ''))
        for i in idxs:
            if i != keep:
                superseded.append((i, key, keep))

    freed_pnl = sum(float(rows[i].get('pnl') or 0) for i, _, _ in superseded)
    freed_stake = sum(float(rows[i].get('stake') or 0) for i, _, _ in superseded)

    print(f"SC2 retroactive dedup [{'APPLY' if apply else 'DRY RUN'}]")
    print(f"  bet groups: {len(groups)}   duplicate rows to supersede: {len(superseded)}")
    print(f"  removes ${freed_stake:.2f} of double-counted stake and "
          f"${freed_pnl:+.2f} of double-counted pnl")
    for i, key, keep in superseded:
        print(f"   supersede {key[0]:<32} side={key[1]:<3} "
              f"decided={rows[i].get('decision_at_utc','')[:16]} "
              f"pnl={float(rows[i].get('pnl') or 0):+.3f}  "
              f"(keeping {rows[keep].get('decision_at_utc','')[:16]})")

    if not apply:
        print("\ndry run — nothing written. re-run with --apply")
        return 0
    if not superseded:
        return 0

    stamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')
    shutil.copy2(CSV, f"{CSV}.bak.dedup.{stamp}")
    for i, key, keep in superseded:
        rows[i]['outcome'] = 'SUPERSEDED'
    tmp = CSV + '.tmp'
    with open(tmp, 'w', newline='') as fh:
        w = csv.DictWriter(fh, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)
    os.replace(tmp, CSV)

    os.makedirs(os.path.dirname(AUDIT), exist_ok=True)
    with open(AUDIT, 'a') as fh:
        for i, key, keep in superseded:
            fh.write(json.dumps({
                'sport': 'sc2', 'kind': 'dedup_supersede',
                'key': key[0], 'side': key[1],
                'superseded_decision_at': rows[i].get('decision_at_utc'),
                'kept_decision_at': rows[keep].get('decision_at_utc'),
                'applied_at': stamp}) + "\n")
    print(f"\napplied. backup: {CSV}.bak.dedup.{stamp}")
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
