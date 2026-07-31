#!/usr/bin/env python3
"""Re-settle paper ledgers against Polymarket resolution.

Does two jobs in one pass, per sport:

  1. Correct rows whose recorded outcome disagrees with Polymarket.
  2. Settle rows still pending whose market has since resolved (backfill).

Resolution never uses the ledger's token columns. MLB's `token_id` records
the opposing side on ~44% of rows and tennis's `bet_token_id` is absent on
83%, so both were dropped in favour of methods validated against Polymarket:
MLB by outcome index (slug order away=0, home=1, validated over 60 events),
everything else by player/team name against the match-winner market.

Writes nothing without --apply. Every change is appended to
/opt/shared/logs/resettle_audit.jsonl.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import shutil
import sys
from datetime import datetime, timezone

sys.path.insert(0, '/opt/shared')
from pm_resolve import (resolve_by_names, resolve_by_outcome_index,  # noqa: E402
                        mlb_slug, pnl_for, save_cache)

AUDIT = "/opt/shared/logs/resettle_audit.jsonl"
PENDING = ("", "PEND", "pending", None)

# Terminal states that are deliberate voids, not settlements. Never rewrite
# these: BAD_FILL means the logged fill was outside the attainable band so the
# bet is void at pnl=0, and re-settling it would invent a real loss for a bet
# that was never placed. SUPERSEDED marks a decision replaced by a later
# snapshot; PASS marks a no-bet row.
VOID = ("SUPERSEDED", "BAD_FILL", "PASS", "VOID", "CANCELLED")


def mlb_resolver(row):
    slug = mlb_slug(row.get('away_abbr'), row.get('home_abbr'),
                    row.get('game_date'))
    return resolve_by_outcome_index(slug, 0 if row.get('side') == 'away' else 1), slug


def tennis_resolver(row):
    slug = row.get('pm_event_slug')
    if not slug:
        return None, None
    names = ((row['p1_pm_name'], row['p2_pm_name']) if row.get('side') == 'p1'
             else (row['p2_pm_name'], row['p1_pm_name']))
    return resolve_by_names(slug, *names), slug


def lol_resolver(row):
    slug = row.get('slug')
    if not slug:
        return None, None
    names = ((row['team_a_name'], row['team_b_name'])
             if row.get('side') == 'team_a'
             else (row['team_b_name'], row['team_a_name']))
    return resolve_by_names(slug, *names), slug


def sc2_resolver(row):
    slug = row.get('pm_event_slug')
    if not slug:
        return None, None
    names = ((row['pm_outcome_p1'], row['pm_outcome_p2'])
             if row.get('side') == 'p1'
             else (row['pm_outcome_p2'], row['pm_outcome_p1']))
    return resolve_by_names(slug, *names), slug


SPORTS = {
    'mlb': dict(path='/opt/paper-mlb/data/paper_trades.csv',
                resolver=mlb_resolver,
                is_bet=lambda r: r.get('decision') == 'BET'),
    'tennis': dict(path='/opt/paper-tennis/data/paper_trades.csv',
                   resolver=tennis_resolver,
                   is_bet=lambda r: r.get('decision') == 'BET'),
    'lol': dict(path='/opt/paper-lol/data/paper_trades.csv',
                resolver=lol_resolver,
                is_bet=lambda r: str(r.get('bet', '0')).strip() in ('1', '1.0')),
    'sc2': dict(path='/opt/paper-sc2/data/paper_trades.csv',
                resolver=sc2_resolver,
                is_bet=lambda r: r.get('decision') == 'BET'),
}


def audit(entry: dict) -> None:
    os.makedirs(os.path.dirname(AUDIT), exist_ok=True)
    with open(AUDIT, 'a') as fh:
        fh.write(json.dumps(entry) + "\n")


def process(sport: str, cfg: dict, apply: bool) -> dict:
    path = cfg['path']
    with open(path) as fh:
        reader = csv.DictReader(fh)
        fields = reader.fieldnames
        rows = list(reader)

    corrected = backfilled = unchanged = unresolved = skipped = 0
    changes = []

    for row in rows:
        if not cfg['is_bet'](row):
            continue
        outcome = row.get('outcome')
        if outcome in VOID:
            skipped += 1
            continue

        try:
            stake = float(row.get('stake') or 0)
            fill = float(row.get('fill') or 0)
        except (TypeError, ValueError):
            skipped += 1
            continue
        if stake <= 0 or not (0 < fill < 1):
            skipped += 1
            continue

        won, key = cfg['resolver'](row)
        if won is None:
            unresolved += 1
            continue

        new_outcome = 'W' if won else 'L'
        new_pnl = round(pnl_for(stake, fill, won), 4)

        if outcome in PENDING:
            kind = 'backfill'
        elif outcome != new_outcome:
            kind = 'correction'
        else:
            unchanged += 1
            continue

        change = {'sport': sport, 'kind': kind, 'key': key,
                  'side': row.get('side'),
                  'old_outcome': outcome, 'new_outcome': new_outcome,
                  'old_pnl': row.get('pnl'), 'new_pnl': new_pnl,
                  'stake': stake, 'fill': fill}
        changes.append(change)
        if kind == 'correction':
            corrected += 1
        else:
            backfilled += 1

        if apply:
            row['outcome'] = new_outcome
            row['pnl'] = new_pnl
            # LoL and WNBA carry a separate boolean `won` column, and it is
            # what perf_review and settle_health actually read. Writing only
            # `outcome` leaves those tools reporting the bet as unsettled.
            if 'won' in row:
                row['won'] = 1 if won else 0
            if 'settle_source' in row:
                row['settle_source'] = 'pm_resolution'
            for col in ('settled_at', 'settled_at_utc'):
                if col in row:
                    row[col] = datetime.now(timezone.utc).isoformat(
                        timespec='seconds')

    if apply and changes:
        stamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')
        shutil.copy2(path, f"{path}.bak.{stamp}")
        tmp = path + '.tmp'
        with open(tmp, 'w', newline='') as fh:
            writer = csv.DictWriter(fh, fieldnames=fields)
            writer.writeheader()
            writer.writerows(rows)
        os.replace(tmp, path)
        for change in changes:
            audit({**change, 'applied_at': stamp})

    return {'corrected': corrected, 'backfilled': backfilled,
            'unchanged': unchanged, 'unresolved': unresolved,
            'skipped': skipped, 'changes': changes}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument('--apply', action='store_true',
                    help='write changes (default is a dry run)')
    ap.add_argument('--sport', default='all')
    args = ap.parse_args()

    wanted = SPORTS if args.sport == 'all' else {args.sport: SPORTS[args.sport]}
    mode = 'APPLY' if args.apply else 'DRY RUN'
    print(f"=== re-settle vs Polymarket resolution [{mode}] ===")

    net = 0.0
    for sport, cfg in wanted.items():
        stats = process(sport, cfg, args.apply)
        delta = sum(c['new_pnl'] - float(c['old_pnl'] or 0)
                    for c in stats['changes'] if c['kind'] == 'correction')
        added = sum(c['new_pnl'] for c in stats['changes']
                    if c['kind'] == 'backfill')
        net += delta + added
        print(f"\n{sport}: corrected={stats['corrected']} "
              f"backfilled={stats['backfilled']} unchanged={stats['unchanged']} "
              f"unresolved={stats['unresolved']} skipped={stats['skipped']}")
        print(f"   pnl impact: corrections {delta:+.2f}, backfill {added:+.2f}")
        for c in stats['changes'][:12]:
            print(f"   [{c['kind']:<10}] {str(c['key'])[:42]:<44} "
                  f"{c['old_outcome'] or 'PEND':<10} -> {c['new_outcome']}  "
                  f"pnl {float(c['old_pnl'] or 0):+.2f} -> {c['new_pnl']:+.2f}")
        if len(stats['changes']) > 12:
            print(f"   ... and {len(stats['changes'])-12} more")

    save_cache()
    print(f"\nnet P&L impact across ledgers: {net:+.2f}")
    if not args.apply:
        print("dry run — nothing written. re-run with --apply")
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
