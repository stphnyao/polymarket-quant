#!/usr/bin/env python3
"""Build batter_career_splits.json — per-batter career stats split by opposing
SP hand, as-of-yesterday-end. Used by predict_today.py for D1 features.

For each batter ID seen in boxscores.json, accumulate cumulative serve-side
stats for PAs faced against L-handed and R-handed starting pitchers
separately. Save the final running totals as a lookup that predict_today
can query for each starter in tonight's lineup.

Output: data/historical/batter_career_splits.json
  {
    "<batter_id>": {
      "vsL": {n_pa, n_ab, n_h, n_tb, n_bb, n_k, n_hr, n_hbp, n_sf},
      "vsR": {same},
      "last_game_date": "YYYY-MM-DD"
    }
  }
"""
from __future__ import annotations
import json
import sys
from collections import defaultdict
from pathlib import Path
import ijson

ROOT = Path("/opt/paper-mlb")
DATA = ROOT / "data" / "historical"
BOX_PATH = DATA / "boxscores.json"
PITCHER_HAND_PATH = DATA / "pitcher_handedness.json"
OUT_PATH = DATA / "batter_career_splits.json"


def _to_int(x, d=0):
    if x is None or x == "":
        return d
    try:
        return int(x)
    except (TypeError, ValueError):
        return d


def main() -> int:
    if not BOX_PATH.exists():
        print(f"ERROR: {BOX_PATH} not found", file=sys.stderr)
        return 1
    pitcher_hand = json.loads(PITCHER_HAND_PATH.read_text())
    print(f"  loaded {len(pitcher_hand):,} pitcher handedness entries",
            file=sys.stderr)

    # tally[batter_id][hand] = {n_pa, n_ab, n_h, n_tb, n_bb, n_k, n_hr, n_hbp, n_sf}
    tally: dict[int, dict[str, dict[str, int]]] = defaultdict(
        lambda: {"vsL": {k: 0 for k in ("n_pa", "n_ab", "n_h", "n_tb",
                                            "n_bb", "n_k", "n_hr", "n_hbp", "n_sf")},
                  "vsR": {k: 0 for k in ("n_pa", "n_ab", "n_h", "n_tb",
                                            "n_bb", "n_k", "n_hr", "n_hbp", "n_sf")},
                  "last_game_date": ""})

    games_seen = 0
    pa_seen = 0
    print(f"  streaming {BOX_PATH.stat().st_size/1e9:.1f} GB ...", file=sys.stderr)
    with BOX_PATH.open("rb") as f:
        for gpk, game in ijson.kvitems(f, ""):
            games_seen += 1
            game_date = (game.get("officialDate")
                            or game.get("gameDate", "")[:10] or "")
            teams = (game.get("liveData", {}) or {}).get(
                "boxscore", {}).get("teams") or {}
            if not teams:
                teams = game.get("teams") or {}
            sp_by_side = {}
            for side in ("home", "away"):
                t = teams.get(side, {}) or {}
                pitchers = t.get("pitchers") or []
                sp_by_side[side] = (int(pitchers[0]) if pitchers else None)
            for side in ("home", "away"):
                t = teams.get(side, {}) or {}
                opp_side = "away" if side == "home" else "home"
                opp_sp_id = sp_by_side.get(opp_side)
                opp_sp_hand = (pitcher_hand.get(str(opp_sp_id))
                                if opp_sp_id is not None else None)
                if opp_sp_hand not in ("L", "R"):
                    continue
                hand_key = f"vs{opp_sp_hand}"
                pl = t.get("players") or {}
                for _, p in pl.items():
                    stats = (p.get("stats") or {}).get("batting") or {}
                    pa = _to_int(stats.get("plateAppearances"))
                    if pa == 0:
                        continue
                    pid_raw = (p.get("person") or {}).get("id")
                    if pid_raw is None:
                        continue
                    pid = int(pid_raw)
                    h = _to_int(stats.get("hits"))
                    d = _to_int(stats.get("doubles"))
                    tr = _to_int(stats.get("triples"))
                    hr = _to_int(stats.get("homeRuns"))
                    ab = _to_int(stats.get("atBats"))
                    bb = _to_int(stats.get("baseOnBalls"))
                    k = _to_int(stats.get("strikeOuts"))
                    hbp = _to_int(stats.get("hitByPitch"))
                    sf = _to_int(stats.get("sacFlies"))
                    tb = h + d + 2 * tr + 3 * hr
                    rec = tally[pid][hand_key]
                    rec["n_pa"] += pa; rec["n_ab"] += ab
                    rec["n_h"] += h;   rec["n_tb"] += tb
                    rec["n_bb"] += bb; rec["n_k"] += k
                    rec["n_hr"] += hr; rec["n_hbp"] += hbp; rec["n_sf"] += sf
                    if game_date > tally[pid]["last_game_date"]:
                        tally[pid]["last_game_date"] = game_date
                    pa_seen += 1
            if games_seen % 5000 == 0:
                print(f"    {games_seen:,} games / {pa_seen:,} PA-batters",
                        file=sys.stderr)

    out = {str(pid): rec for pid, rec in tally.items()}
    OUT_PATH.write_text(json.dumps(out))
    print(f"\n  wrote {OUT_PATH}: {OUT_PATH.stat().st_size/1024:.1f} KB",
            file=sys.stderr)
    print(f"  total batters: {len(out):,}", file=sys.stderr)
    # Sample
    sample_pids = list(out.keys())[:3]
    for pid in sample_pids:
        rec = out[pid]
        print(f"    pid {pid}: vsL_pa={rec['vsL']['n_pa']:>5}  "
                f"vsR_pa={rec['vsR']['n_pa']:>5}  last={rec['last_game_date']}",
                file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
