#!/usr/bin/env python3
"""Compute real closing-line value from Polymarket price history.

The existing MLB implementation derived "closing" from the ledger's own last
snapshot row, so for any bet with a single snapshot closing == entry and CLV
was identically 0.0 — 801 of 949 rows. CLV computed that way cannot measure
edge, which matters because at $1 stakes realized P&L will not reach
significance for months while CLV would in weeks.

This reads the actual last traded price at match start from the CLOB
price-history endpoint, for the token of the side actually bet (resolved from
the match-winner market, never from the ledger's token columns).

CLV is expressed from the bettor's side: closing - entry. Positive means the
market moved toward the bet after it was placed.
"""
from __future__ import annotations

import argparse
import csv
import os
import shutil
import statistics
import sys
from datetime import datetime, timezone

sys.path.insert(0, '/opt/shared')
from pm_resolve import (closing_price, match_start_ts, mlb_slug,  # noqa: E402
                        token_for_index, token_for_name, save_cache)


def to_unix(value) -> int | None:
    if not value:
        return None
    text = str(value).strip().replace('Z', '+00:00')
    try:
        dt = datetime.fromisoformat(text)
    except ValueError:
        try:
            dt = datetime.fromisoformat(text[:10])
        except ValueError:
            return None
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return int(dt.timestamp())


def mlb_spec(row):
    slug = mlb_slug(row.get('away_abbr'), row.get('home_abbr'),
                    row.get('game_date'))
    idx = 0 if row.get('side') == 'away' else 1
    return slug, token_for_index(slug, idx), match_start_ts(slug)


def tennis_spec(row):
    slug = row.get('pm_event_slug')
    if not slug:
        return None, None, None
    name = row['p1_pm_name'] if row.get('side') == 'p1' else row['p2_pm_name']
    return slug, token_for_name(slug, name), match_start_ts(slug)


def lol_spec(row):
    slug = row.get('slug')
    if not slug:
        return None, None, None
    name = (row['team_a_name'] if row.get('side') == 'team_a'
            else row['team_b_name'])
    return slug, token_for_name(slug, name), match_start_ts(slug)


def sc2_spec(row):
    slug = row.get('pm_event_slug')
    if not slug:
        return None, None, None
    name = (row['pm_outcome_p1'] if row.get('side') == 'p1'
            else row['pm_outcome_p2'])
    return slug, token_for_name(slug, name), match_start_ts(slug)


SPORTS = {
    'mlb': dict(path='/opt/paper-mlb/data/paper_trades.csv', spec=mlb_spec,
                is_bet=lambda r: r.get('decision') == 'BET'),
    'tennis': dict(path='/opt/paper-tennis/data/paper_trades.csv',
                   spec=tennis_spec,
                   is_bet=lambda r: r.get('decision') == 'BET'),
    'lol': dict(path='/opt/paper-lol/data/paper_trades.csv', spec=lol_spec,
                is_bet=lambda r: str(r.get('bet', '0')).strip() in ('1', '1.0')),
    'sc2': dict(path='/opt/paper-sc2/data/paper_trades.csv', spec=sc2_spec,
                is_bet=lambda r: r.get('decision') == 'BET'),
}


def process(sport, cfg, apply, limit):
    with open(cfg['path']) as fh:
        reader = csv.DictReader(fh)
        fields = list(reader.fieldnames)
        rows = list(reader)

    for col in ('closing_pm', 'clv'):
        if col not in fields:
            fields.append(col)
            for r in rows:
                r.setdefault(col, '')

    done = miss = 0
    clvs = []
    for row in rows:
        if not cfg['is_bet'](row) or row.get('outcome') in (
                'SUPERSEDED', 'BAD_FILL', 'PASS'):
            continue
        try:
            entry = float(row.get('fill') or 0)
        except (TypeError, ValueError):
            continue
        if not (0 < entry < 1):
            continue
        if limit and done + miss >= limit:
            break

        slug, token, ts = cfg['spec'](row)
        close = closing_price(token, ts) if (token and ts) else None
        if close is None:
            miss += 1
            continue
        clv = round(close - entry, 4)
        clvs.append(clv)
        done += 1
        if apply:
            row['closing_pm'] = round(close, 4)
            row['clv'] = clv

    if apply and done:
        stamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')
        shutil.copy2(cfg['path'], f"{cfg['path']}.bak.clv.{stamp}")
        tmp = cfg['path'] + '.tmp'
        with open(tmp, 'w', newline='') as fh:
            writer = csv.DictWriter(fh, fieldnames=fields)
            writer.writeheader()
            writer.writerows(rows)
        os.replace(tmp, cfg['path'])

    print(f"\n{sport}: closing line found for {done} bets, unavailable for {miss}")
    if clvs:
        pos = sum(1 for c in clvs if c > 0)
        print(f"   mean CLV {statistics.mean(clvs):+.4f}   "
              f"median {statistics.median(clvs):+.4f}   "
              f"CLV-positive {100*pos/len(clvs):.1f}%   n={len(clvs)}")
        nonzero = [c for c in clvs if abs(c) > 1e-9]
        print(f"   non-zero CLV rows: {len(nonzero)}/{len(clvs)} "
              f"({100*len(nonzero)/len(clvs):.0f}%)")
    return clvs


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument('--apply', action='store_true')
    ap.add_argument('--sport', default='all')
    ap.add_argument('--limit', type=int, default=0,
                    help='cap rows per sport (for a quick sample)')
    args = ap.parse_args()

    wanted = SPORTS if args.sport == 'all' else {args.sport: SPORTS[args.sport]}
    print(f"=== CLV backfill from CLOB price history "
          f"[{'APPLY' if args.apply else 'DRY RUN'}] ===")
    for sport, cfg in wanted.items():
        process(sport, cfg, args.apply, args.limit)
        save_cache()
    if not args.apply:
        print("\ndry run — nothing written. re-run with --apply")
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
