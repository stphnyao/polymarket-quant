#!/usr/bin/env python3
"""Observation harness for international weather convergence (paper only).

Tests one hypothesis: does the W2 convergence window still exist in Asian
cities? In the US it closed — by June, 0% of city-days offered the running-max
bucket at a tradeable ask. The reason to think Asia differs is structural
rather than meteorological: the window sits at 18:00-20:00 local, which for
Chengdu/Shanghai/Hong Kong is ~10:00-12:00 UTC, the middle of the US night.

This script NEVER trades. It records what a trade would have looked like, the
same way convergence_panel.csv validated W2 originally, so the question can be
answered with data before any capital moves.

Sources, all verified reachable 2026-07-27:
  * Chengdu ZUUU / Shanghai ZSSS -> IEM ASOS (same feed the US cities use).
    Requested in Celsius (tmpc) because these markets resolve in Celsius;
    converting from Fahrenheit would round badly at bucket edges.
  * Hong Kong -> HKO open data API. Note it publishes whole degrees while the
    market resolves to 0.1C, so HK rows are marked lower-confidence.
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from dataclasses import dataclass
from datetime import date, datetime, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

import requests

ROOT = Path('/opt/wx-paper-trade')
sys.path.insert(0, str(ROOT))
from worker import parse_bucket_range, polymarket_event_for  # noqa: E402

OUT = ROOT / 'data' / 'intl_convergence_panel.csv'
UA = {'User-Agent': 'wx-intl-scan/0.1 (research)'}
IEM = 'https://mesonet.agron.iastate.edu/cgi-bin/request/asos.py'
HKO = 'https://data.weather.gov.hk/weatherAPI/opendata/weather.php'
TIMEOUT = 45


@dataclass(frozen=True)
class IntlCity:
    slug: str
    station: str | None      # ICAO for METAR cities, None for HKO
    tz: str
    source: str              # 'metar' | 'hko'
    hko_station: str | None = None


CITIES = [
    IntlCity('chengdu',   'ZUUU', 'Asia/Shanghai',  'metar'),
    IntlCity('shanghai',  'ZSSS', 'Asia/Shanghai',  'metar'),
    IntlCity('hong-kong', None,   'Asia/Hong_Kong', 'hko',
             hko_station='Hong Kong Observatory'),
]

FIELDS = ['ts_utc', 'city', 'source', 'station', 'hr_local', 'target_date',
          'running_max_c', 'n_obs', 'bucket_label', 'bucket_lo', 'bucket_hi',
          'token', 'bid', 'ask', 'spread', 'tradeable', 'confidence', 'note']


def metar_running_max_c(station: str, tz: str, day: date):
    """Max temperature so far today, in Celsius, from IEM ASOS."""
    # report_type must be sent twice (3=routine, 4=special). A dict literal
    # silently drops the first, which cost Chengdu every observation on the
    # first run, so build the query as a list of pairs.
    params = [
        ('station', station), ('tz', tz),
        ('year1', day.year), ('month1', day.month), ('day1', day.day),
        ('year2', day.year), ('month2', day.month), ('day2', day.day),
        ('format', 'onlycomma'), ('latlon', 'no'), ('missing', 'M'),
        ('trace', 'T'), ('direct', 'no'),
        ('report_type', '3'), ('report_type', '4'),
        ('data', 'tmpc'),
    ]
    last = None
    for attempt in range(4):
        try:
            r = requests.get(IEM, params=params, headers=UA, timeout=TIMEOUT)
            if r.status_code == 429:
                time.sleep(5 * (attempt + 1))      # IEM throttles aggressively
                continue
            r.raise_for_status()
            vals = []
            for line in r.text.splitlines():
                if not line or line.startswith('#') or line.startswith('station'):
                    continue
                parts = line.split(',')
                if len(parts) < 3 or parts[2] in ('M', ''):
                    continue
                try:
                    vals.append(float(parts[2]))
                except ValueError:
                    pass
            if vals:
                return max(vals), len(vals), None
            return None, 0, 'no observations'
        except Exception as exc:
            last = f'{type(exc).__name__}: {exc}'
            time.sleep(2 * (attempt + 1))
    return None, 0, last or 'fetch failed'


def hko_current_c(station_name: str):
    """Current temperature at a named HKO station. Whole degrees only."""
    try:
        r = requests.get(HKO, params={'dataType': 'rhrread', 'lang': 'en'},
                         headers=UA, timeout=TIMEOUT)
        r.raise_for_status()
        data = (r.json().get('temperature') or {}).get('data') or []
        for s in data:
            if str(s.get('place', '')).strip().lower() == station_name.lower():
                return float(s.get('value')), 1, None
        return None, 0, f'station {station_name} not in feed'
    except Exception as exc:
        return None, 0, f'{type(exc).__name__}: {exc}'


def scan_city(c: IntlCity) -> dict | None:
    now_utc = datetime.now(timezone.utc)
    local = now_utc.astimezone(ZoneInfo(c.tz))
    today = local.date()

    if c.source == 'metar':
        rmax, n, err = metar_running_max_c(c.station, c.tz, today)
        conf = 'high'
    else:
        # HKO's live feed is the current reading, not the day's max, and it is
        # whole-degree. Treated as a lower bound on the max.
        rmax, n, err = hko_current_c(c.hko_station or '')
        conf = 'low-whole-degree'

    row = {f: '' for f in FIELDS}
    row.update(ts_utc=now_utc.isoformat(timespec='seconds'), city=c.slug,
               source=c.source, station=c.station or c.hko_station,
               hr_local=local.hour, target_date=today.isoformat(),
               n_obs=n, confidence=conf)
    if rmax is None:
        row['note'] = err or 'no reading'
        return row
    row['running_max_c'] = round(rmax, 1)

    ev = polymarket_event_for(c.slug, today)
    if not ev:
        row['note'] = 'no polymarket event'
        return row

    for m in (ev.get('markets') or []):
        label = m.get('groupItemTitle') or m.get('question') or ''
        rng = parse_bucket_range(label)
        if not rng:
            continue
        lo, hi = rng
        if lo <= rmax < hi:
            toks = m.get('clobTokenIds')
            if isinstance(toks, str):
                try:
                    toks = json.loads(toks)
                except Exception:
                    toks = []
            bid, ask = m.get('bestBid'), m.get('bestAsk')
            row.update(bucket_label=label, bucket_lo=lo, bucket_hi=hi,
                       token=(toks or [''])[0], bid=bid, ask=ask)
            try:
                row['spread'] = round(float(ask) - float(bid), 4)
            except (TypeError, ValueError):
                pass
            try:
                row['tradeable'] = int(0.80 <= float(ask) <= 0.95)
            except (TypeError, ValueError):
                row['tradeable'] = ''
            return row
    row['note'] = f'no bucket contains {rmax:.1f}C'
    return row


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument('--quiet', action='store_true')
    args = ap.parse_args()

    OUT.parent.mkdir(parents=True, exist_ok=True)
    new = not OUT.exists()
    rows = []
    for c in CITIES:
        rows.append(scan_city(c))
        time.sleep(3)          # be polite to IEM; 429s broke W2 before
    with OUT.open('a', newline='') as fh:
        w = csv.DictWriter(fh, fieldnames=FIELDS)
        if new:
            w.writeheader()
        w.writerows(rows)

    if not args.quiet:
        for r in rows:
            if r.get('bucket_label'):
                flag = ' <-- TRADEABLE' if r.get('tradeable') == 1 else ''
                print(f"  {r['city']:<11} {r['hr_local']:>2}h local  "
                      f"max={r['running_max_c']}C  {r['bucket_label']:<18} "
                      f"bid={r['bid']} ask={r['ask']}{flag}")
            else:
                print(f"  {r['city']:<11} {r['hr_local']:>2}h local  "
                      f"-- {r.get('note')}")
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
