#!/usr/bin/env python3
"""Fetch pitch hand for every starter in our cached starter_features.

Output: mlb/data/historical/pitcher_handedness.json
        { sp_id: "L" | "R" | null }
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import pandas as pd
import requests

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data" / "historical"
OUT_PATH = DATA / "pitcher_handedness.json"

STATS_BASE = "https://statsapi.mlb.com/api/v1"
UA = {"User-Agent": "polymarket-more-research/0.1"}


def main() -> int:
    sf = pd.read_parquet(DATA / "starter_features.parquet")
    unique = sorted(int(x) for x in sf["sp_id"].dropna().unique())
    print(f"  unique starters: {len(unique)}", file=sys.stderr)

    cache = {}
    if OUT_PATH.exists():
        cache = json.loads(OUT_PATH.read_text())
    todo = [pid for pid in unique if str(pid) not in cache]
    print(f"  todo: {len(todo)}", file=sys.stderr)

    sess = requests.Session()
    for i, pid in enumerate(todo, 1):
        try:
            r = sess.get(f"{STATS_BASE}/people/{pid}", headers=UA, timeout=10)
            data = r.json() if r.ok else {}
            people = data.get("people") or []
            if people:
                code = (people[0].get("pitchHand") or {}).get("code")
                cache[str(pid)] = code
            else:
                cache[str(pid)] = None
        except Exception as exc:
            print(f"  fail {pid}: {exc}", file=sys.stderr)
            cache[str(pid)] = None
        if i % 50 == 0:
            print(f"  {i}/{len(todo)}", file=sys.stderr)
            OUT_PATH.write_text(json.dumps(cache))
        time.sleep(0.04)
    OUT_PATH.write_text(json.dumps(cache, indent=2))

    n_l = sum(1 for v in cache.values() if v == "L")
    n_r = sum(1 for v in cache.values() if v == "R")
    n_other = len(cache) - n_l - n_r
    print(f"\n  total: L={n_l}  R={n_r}  other/null={n_other}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
