#!/usr/bin/env python3
"""Build a single-season RAPM from the play-by-play in espn_summaries.json.

Stage 1: Extract stints (5v5 lineups, points scored, duration) from each
         game's plays array.
Stage 2: Build sparse design matrix:
           rows = stints, cols = unique players
           X[stint, p] = +1 if home, −1 if away, 0 otherwise
           y = home_pts − away_pts per 100 possessions
           weight = possessions in stint
Stage 3: Fit ridge regression with cross-validated α
Stage 4: Save player ratings to data/historical/rapm.parquet

Possession proxy: NBA average pace ≈ 14.4s/possession per team. Stint
duration is converted to expected possessions and used as the regression
weight. Score-margin attribution uses the running scoreboard from each
play's homeScore/awayScore.

Standard caveats:
  - Single-season RAPM is noisier than 3-year. ~50k stints in our cache.
  - Ridge α tuned by CV; default range 100-5000.
  - Players with <300 possessions get heavily shrunk toward 0.
"""

from __future__ import annotations

import argparse
import json
import sys
import unicodedata
from collections import defaultdict
from datetime import date, datetime
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.sparse import lil_matrix, csr_matrix
from sklearn.linear_model import Ridge

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data" / "historical"
# Default output path — points to current-season RAPM, which is what
# inference uses. Run with --date-lt + --out to produce season-vintage
# files (rapm_2024_25.parquet, etc) for cross-season evaluation.
OUT_PATH = DATA / "rapm_2025_26.parquet"


# ---------------------------------------------------------------------------
# Stage 1: Extract stints from one game
# ---------------------------------------------------------------------------

def parse_clock_seconds(clock_str: str | None) -> int | None:
    """Parse mm:ss to seconds, or m.s for last seconds of clock."""
    if not clock_str: return None
    try:
        if ":" in clock_str:
            m, s = clock_str.split(":")
            return int(m) * 60 + int(float(s))
        return int(float(clock_str))
    except (ValueError, TypeError):
        return None


def extract_stints(data: dict) -> list[dict]:
    """Walk play-by-play and emit one row per 5v5 stint."""
    if not data or not data.get("plays"):
        return []

    # Starters
    starters: dict[str, set[str]] = {}
    player_to_team: dict[str, str] = {}
    for tb in (data.get("boxscore", {}) or {}).get("players", []) or []:
        tid = tb.get("team", {}).get("id")
        if not tid: continue
        for sg in tb.get("statistics", []) or []:
            for ath in sg.get("athletes", []) or []:
                pid = (ath.get("athlete") or {}).get("id")
                if not pid: continue
                player_to_team[pid] = tid
                if ath.get("starter"):
                    starters.setdefault(tid, set()).add(pid)

    if len(starters) != 2 or any(len(s) != 5 for s in starters.values()):
        return []

    # Home/away ids
    hdr = data.get("header") or {}
    cmp_arr = (hdr.get("competitions") or [{}])[0].get("competitors") or []
    home_id = next((c["id"] for c in cmp_arr if c.get("homeAway") == "home"), None)
    away_id = next((c["id"] for c in cmp_arr if c.get("homeAway") == "away"), None)
    if not (home_id in starters and away_id in starters):
        return []

    on_court: dict[str, set[str]] = {tid: set(s) for tid, s in starters.items()}

    def open_stint(period, clock_s, hpts, apts):
        return {
            "period": period,
            "start_clock_s": clock_s if clock_s is not None else 12 * 60,
            "home_pts_start": hpts, "away_pts_start": apts,
            "home_on": frozenset(on_court[home_id]),
            "away_on": frozenset(on_court[away_id]),
        }

    plays = data.get("plays") or []
    if not plays:
        return []
    first = plays[0]
    cur = open_stint(
        (first.get("period") or {}).get("number", 1),
        parse_clock_seconds((first.get("clock") or {}).get("displayValue")),
        first.get("homeScore", 0), first.get("awayScore", 0),
    )

    stints = []

    def close_stint(stint, period, clock_s, hpts, apts):
        return {
            **stint,
            "end_period": period,
            "end_clock_s": clock_s if clock_s is not None else 0,
            "home_pts_end": hpts,
            "away_pts_end": apts,
        }

    for p in plays:
        period_num = (p.get("period") or {}).get("number", 1)
        clock_s = parse_clock_seconds((p.get("clock") or {}).get("displayValue"))
        h, a = p.get("homeScore", 0), p.get("awayScore", 0)
        ptype = (p.get("type") or {}).get("text", "")
        team_id = (p.get("team") or {}).get("id")

        if period_num != cur["period"]:
            # Quarter rollover — close stint, reopen with same lineups
            stints.append(close_stint(cur, cur["period"], 0, h, a))
            cur = open_stint(period_num, 12 * 60, h, a)

        if ptype == "Substitution":
            participants = p.get("participants") or []
            if len(participants) >= 2 and team_id in on_court:
                entering = (participants[0].get("athlete") or {}).get("id")
                exiting = (participants[1].get("athlete") or {}).get("id")
                if entering and exiting:
                    on_court[team_id].discard(exiting)
                    on_court[team_id].add(entering)
            stints.append(close_stint(cur, period_num, clock_s, h, a))
            cur = open_stint(period_num, clock_s, h, a)

    last = plays[-1]
    stints.append(close_stint(
        cur, (last.get("period") or {}).get("number", cur["period"]),
        0, last.get("homeScore", 0), last.get("awayScore", 0),
    ))

    # Compute per-stint stats
    out = []
    for s in stints:
        if len(s["home_on"]) != 5 or len(s["away_on"]) != 5:
            continue
        duration_s = s["start_clock_s"] - s["end_clock_s"]  # clock counts down
        if duration_s <= 0:
            continue
        out.append({
            **s,
            "home_pts": s["home_pts_end"] - s["home_pts_start"],
            "away_pts": s["away_pts_end"] - s["away_pts_start"],
            "duration_s": duration_s,
            # NBA pace ≈ 14.4 sec/possession per team, so total possessions in stint:
            "poss": max(1, round(duration_s / 14.4)),
        })
    return out


# ---------------------------------------------------------------------------
# Stage 2-3: Fit RAPM
# ---------------------------------------------------------------------------

def build_rapm(min_poss_per_player: int = 100, alpha_grid: list[float] | None = None,
               date_lt: "date | None" = None
               ) -> pd.DataFrame:
    """Top-level: extract stints, fit ridge, return ratings.

    date_lt: if set, only include stints from games strictly before this date.
             Lets us produce season-vintage RAPM (e.g., 'as of end of 2024-25')
             without future leakage from later games.
    """
    if alpha_grid is None:
        alpha_grid = [50, 100, 200, 500, 1000, 2000, 5000]

    # Stream the 4-5 GB summaries cache via ijson — bounded memory.
    # json.loads() of the full file blows the heap to 13+ GB; ijson keeps it
    # in the per-game record (a few KB) range.
    import ijson  # local import — only build_rapm needs it
    src = DATA / "espn_summaries.json"
    print(f"streaming {src.name} ({src.stat().st_size / 1e9:.2f} GB)  "
          f"(date_lt={date_lt})", file=sys.stderr)

    # Stage 1: extract stints + player names in one streaming pass.
    player_names: dict[str, str] = {}
    all_stints: list[dict] = []
    n_games = skipped = skipped_date = 0
    with src.open("rb") as fh:
        for gid, data in ijson.kvitems(fh, ""):
            n_games += 1
            if n_games % 500 == 0:
                print(f"  {n_games} games scanned, "
                      f"{len(all_stints):,} stints", file=sys.stderr)
            if not data:
                skipped += 1
                continue
            # Player-id → display name lookup (cheap, do it inline)
            for tb in (data.get("boxscore", {}) or {}).get("players", []) or []:
                for sg in tb.get("statistics", []) or []:
                    for ath in sg.get("athletes", []) or []:
                        a = ath.get("athlete") or {}
                        if a.get("id") and a.get("displayName"):
                            player_names.setdefault(a["id"], a["displayName"])
            if date_lt is not None:
                hdr = data.get("header") or {}
                date_iso = (hdr.get("competitions") or [{}])[0].get("date")
                if not date_iso:
                    skipped_date += 1
                    continue
                try:
                    d = datetime.fromisoformat(
                        str(date_iso).replace("Z", "+00:00")).date()
                except ValueError:
                    skipped_date += 1
                    continue
                if d >= date_lt:
                    skipped_date += 1
                    continue
            try:
                stints = extract_stints(data)
            except Exception:
                skipped += 1
                continue
            for s in stints:
                s["gid"] = gid
            all_stints.extend(stints)
    if date_lt is not None:
        print(f"  filtered out {skipped_date} games at/after {date_lt}", file=sys.stderr)
    print(f"  {len(all_stints):,} stints from "
          f"{n_games - skipped - skipped_date} games", file=sys.stderr)

    if not all_stints:
        raise RuntimeError("no stints — check data quality")

    # Player → column index
    all_players = set()
    for s in all_stints:
        all_players.update(s["home_on"])
        all_players.update(s["away_on"])
    player_idx = {pid: i for i, pid in enumerate(sorted(all_players))}
    n_players = len(player_idx)
    print(f"  {n_players} unique players", file=sys.stderr)

    # Possessions per player (for filtering tail)
    poss_count = defaultdict(int)
    for s in all_stints:
        for pid in s["home_on"]: poss_count[pid] += s["poss"]
        for pid in s["away_on"]: poss_count[pid] += s["poss"]

    print(f"  {sum(1 for v in poss_count.values() if v >= 100):,} players with ≥100 possessions",
          file=sys.stderr)
    print(f"  {sum(1 for v in poss_count.values() if v >= 500):,} players with ≥500 possessions",
          file=sys.stderr)

    # Stage 2: build sparse design matrix
    print("building sparse design matrix...", file=sys.stderr)
    n_stints = len(all_stints)
    X = lil_matrix((n_stints, n_players), dtype=np.int8)
    y = np.zeros(n_stints, dtype=np.float64)
    weights = np.zeros(n_stints, dtype=np.float64)
    for i, s in enumerate(all_stints):
        for pid in s["home_on"]:
            X[i, player_idx[pid]] = 1
        for pid in s["away_on"]:
            X[i, player_idx[pid]] = -1
        # y = (home_pts − away_pts) per 100 possessions for THIS stint
        margin = s["home_pts"] - s["away_pts"]
        # NB: possessions are split across the 2 teams; total stint poss ≈ 2*s["poss"]
        # so per-100 margin = margin / (2*poss) * 100 = 50 * margin / poss
        y[i] = 50.0 * margin / max(s["poss"], 1)
        weights[i] = max(s["poss"], 1)
    X = X.tocsr()
    print(f"  X shape: {X.shape}  nnz: {X.nnz:,}", file=sys.stderr)

    # Stage 3: fit Ridge with α tuned by held-out CV
    print("fitting ridge with α grid:", alpha_grid, file=sys.stderr)
    rng = np.random.default_rng(42)
    perm = rng.permutation(n_stints)
    split = int(n_stints * 0.85)
    tr, te = perm[:split], perm[split:]

    best_alpha = None; best_rmse = float("inf")
    for alpha in alpha_grid:
        model = Ridge(alpha=alpha, fit_intercept=True, solver="sparse_cg",
                       max_iter=5000, tol=1e-4)
        model.fit(X[tr], y[tr], sample_weight=weights[tr])
        pred = model.predict(X[te])
        rmse = np.sqrt(np.average((y[te] - pred) ** 2, weights=weights[te]))
        print(f"  α={alpha:>5}: weighted RMSE={rmse:.3f}", file=sys.stderr)
        if rmse < best_rmse:
            best_alpha, best_rmse = alpha, rmse

    print(f"\nbest α: {best_alpha}", file=sys.stderr)
    final = Ridge(alpha=best_alpha, fit_intercept=True, solver="sparse_cg",
                   max_iter=5000, tol=1e-4)
    final.fit(X, y, sample_weight=weights)

    # Build output dataframe
    coefs = final.coef_
    rapm_df = pd.DataFrame({
        "player_id":   list(player_idx.keys()),
        "player_name": [player_names.get(pid, "") for pid in player_idx.keys()],
        "rapm":        [coefs[player_idx[pid]] for pid in player_idx.keys()],
        "possessions": [poss_count[pid] for pid in player_idx.keys()],
    })
    rapm_df = rapm_df.sort_values("rapm", ascending=False).reset_index(drop=True)
    print(f"\ntop 15 by RAPM (with ≥{min_poss_per_player} possessions):", file=sys.stderr)
    qualified = rapm_df[rapm_df["possessions"] >= min_poss_per_player]
    print(qualified.head(15).to_string(index=False), file=sys.stderr)
    print(f"\nbottom 10:", file=sys.stderr)
    print(qualified.tail(10).to_string(index=False), file=sys.stderr)

    return rapm_df


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--alpha-grid", type=str, default="50,100,200,500,1000,2000,5000",
                        help="comma-separated ridge α candidates")
    parser.add_argument("--date-lt", default=None,
                        help="ISO date YYYY-MM-DD; include only stints from "
                             "games BEFORE this date. Lets us produce "
                             "season-vintage RAPM without future leak.")
    parser.add_argument("--out", default=str(OUT_PATH),
                        help=f"output parquet path (default {OUT_PATH})")
    args = parser.parse_args()
    alpha_grid = [float(x) for x in args.alpha_grid.split(",")]
    date_lt = date.fromisoformat(args.date_lt) if args.date_lt else None
    rapm_df = build_rapm(alpha_grid=alpha_grid, date_lt=date_lt)
    out_path = Path(args.out)
    # Snapshot prior so a downstream diff embed can show top movers.
    if out_path.exists():
        prev_path = out_path.with_name(out_path.stem + "_prev" + out_path.suffix)
        prev_path.write_bytes(out_path.read_bytes())
    rapm_df.to_parquet(out_path, index=False)
    print(f"\nwrote {out_path}: {len(rapm_df)} players × 4 cols", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
