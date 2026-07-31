#!/usr/bin/env python3
"""Fetch DARKO DPM history for active players + map to ESPN player IDs.

DARKO source: darko.app — Kostya Medvedovsky's daily-updated player rating,
based on RMSE-validated public predictive metrics. Used as a stronger
"current player skill" feature than our home-built multi-year-aggregate RAPM.

Output: data/historical/darko_history.parquet
   columns: nba_id, espn_id, player_name, date, dpm, o_dpm, d_dpm

Pulls /player/{nba_id}/__data.json for each active player. Each file gives
per-date DPM history dating back to player debut. We match nba_id ↔ ESPN
player_id by exact name match against our plog_cache (built from ESPN data).

ETA: ~30 min for ~600 players at ~3s each.
"""

from __future__ import annotations

import json
import sys
import time
import unicodedata
from pathlib import Path

import pandas as pd
import requests

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data" / "historical"
OUT = DATA / "darko_history.parquet"

UA = {"User-Agent": "polymarket-more-research/0.1 (research)"}
TIMEOUT = 20
SLEEP = 0.5  # be polite — 2 req/sec


def normalize_name(s: str) -> str:
    if not s:
        return ""
    s = unicodedata.normalize("NFKD", s)
    s = "".join(c for c in s if not unicodedata.combining(c))
    return (s.lower()
              .replace(".", "").replace("'", "").replace("-", " ")
              .replace("  ", " ").strip())


def load_active_player_ids() -> dict[str, str]:
    """Pull current DARKO leaderboard, return nba_id → player_name mapping."""
    print("fetching DARKO active leaderboard ...", file=sys.stderr)
    r = requests.get("https://www.darko.app/__data.json",
                     headers=UA, timeout=TIMEOUT)
    r.raise_for_status()
    d = r.json()
    data = d["nodes"][1]["data"]
    out: dict[str, str] = {}
    for rec_idx in data[1]:
        s = data[rec_idx]
        if not isinstance(s, dict):
            continue
        nba_id = data[s["nba_id"]]
        name = data[s["player_name"]]
        out[str(nba_id)] = name
    print(f"  {len(out)} active players", file=sys.stderr)
    return out


def fetch_history(nba_id: str) -> list[dict]:
    """Return list of {date, dpm, o_dpm, d_dpm, season} for one player."""
    url = f"https://www.darko.app/player/{nba_id}/__data.json"
    r = requests.get(url, headers=UA, timeout=TIMEOUT)
    if not r.ok:
        return []
    d = r.json()
    n1 = d["nodes"][1]
    if not isinstance(n1, dict):
        return []
    data = n1.get("data", [])
    if len(data) < 2:
        return []
    root = data[0]
    history_idx = root.get("historyRows")
    if history_idx is None:
        return []
    rows: list[dict] = []
    for rec_ptr in data[history_idx]:
        s = data[rec_ptr]
        if not isinstance(s, dict):
            continue
        date = data[s["date"]]
        season = data[s["season"]]
        dpm = data[s["dpm"]]
        o_dpm = data[s["o_dpm"]]
        d_dpm = data[s["d_dpm"]]
        rows.append({
            "date": date, "season": season,
            "dpm": dpm, "o_dpm": o_dpm, "d_dpm": d_dpm,
        })
    return rows


def build_espn_name_map() -> dict[str, str]:
    """Read plog_cache, return normalize_name(espn_player_name) → espn_id."""
    plog = pd.read_parquet(DATA / "plog_cache.parquet",
                           columns=["pid"])
    espn_ids = set(plog["pid"].astype(str).unique())
    # We need names. Pull from espn_summaries.json via existing utils.
    # Cheat: rapm files have player_name + player_id (espn).
    rapm_files = sorted(DATA.glob("rapm_*_*.parquet"))
    if not rapm_files:
        raise SystemExit("no rapm files — need them for espn name lookup")
    name_map: dict[str, str] = {}
    for path in rapm_files:
        df = pd.read_parquet(path)
        for _, r in df.iterrows():
            espn_id = str(r["player_id"])
            if espn_id in espn_ids and r["player_name"]:
                key = normalize_name(r["player_name"])
                if key:
                    name_map[key] = espn_id
    return name_map


def main() -> int:
    print("building espn name → id map from rapm files ...", file=sys.stderr)
    espn_map = build_espn_name_map()
    print(f"  {len(espn_map)} normalized espn names", file=sys.stderr)

    nba_id_map = load_active_player_ids()

    matched = 0
    unmatched_names: list[str] = []
    nba_to_espn: dict[str, str] = {}
    for nba_id, name in nba_id_map.items():
        key = normalize_name(name)
        espn_id = espn_map.get(key)
        if espn_id:
            nba_to_espn[nba_id] = espn_id
            matched += 1
        else:
            unmatched_names.append(name)
    print(f"  matched: {matched}/{len(nba_id_map)}",
          file=sys.stderr)
    if unmatched_names[:10]:
        print(f"  unmatched (first 10): {unmatched_names[:10]}",
              file=sys.stderr)

    print(f"\nfetching {len(nba_to_espn)} player histories ...", file=sys.stderr)
    rows: list[dict] = []
    for i, (nba_id, espn_id) in enumerate(nba_to_espn.items(), 1):
        try:
            hist = fetch_history(nba_id)
            for h in hist:
                h["nba_id"] = nba_id
                h["espn_id"] = espn_id
                h["player_name"] = nba_id_map[nba_id]
                rows.append(h)
            if i % 25 == 0:
                print(f"  {i}/{len(nba_to_espn)}  rows={len(rows):,}",
                      file=sys.stderr)
        except Exception as exc:
            print(f"  fetch fail {nba_id} {nba_id_map[nba_id]}: {exc}",
                  file=sys.stderr)
        time.sleep(SLEEP)

    df = pd.DataFrame(rows)
    print(f"\nfetched {len(df):,} (player, date) DPM rows", file=sys.stderr)
    df.to_parquet(OUT, index=False)
    print(f"wrote {OUT}: {OUT.stat().st_size / 1e6:.1f} MB", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
