#!/usr/bin/env python3
"""Join PM per-map markets to OE per-game outcomes.

Input:
    data/historical/per_map_events.json   — PM per-map markets (phase 3m)
    data/historical/per_map_prices.json   — pre-tip price history (phase 4m)
    data/historical/per_game_dataset.parquet — OE per-game features + outcomes

Output:
    data/historical/per_map_dataset.parquet — one row per (PM per-map market,
                                              matched OE game)

Each row carries:
    - PM identity: slug, map_idx, team0_name_pm, team1_name_pm, tokens, volume
    - PM price: p_team0_pm, p_team1_pm (pre-tip snapshot, normalized)
    - OE game: gameid, date, league, patch, team_a_id, team_b_id
    - OE outcome: team_a_won_game (per-game target)
    - All per-game features inherited from per_game_dataset
    - Bet-side perspective: p_a_pm (PM probability for team_a)

Join key: (tip_date ±1 day, sorted normalized team-pair, map_idx ↔ game_idx).
Uses the FIXED normalize_team (sister-team suffixes preserved) so academy
matches don't collide with senior team rows.
"""
from __future__ import annotations

import json
import math
import sys
from datetime import datetime
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data" / "historical"

sys.path.insert(0, str(ROOT / "scripts"))
from benter_seasonal_eval import normalize_team, is_sister_team  # noqa: E402


def _to_dt(s: str) -> datetime:
    s = str(s).strip()
    if " " in s and "T" not in s:
        s = s.replace(" ", "T", 1)
    s = s.replace("Z", "+00:00")
    if s.endswith("+00"):
        s = s + ":00"
    return datetime.fromisoformat(s)


def load_per_map_pm() -> pd.DataFrame:
    """Flatten per_map_events.json + per_map_prices.json into one row per
    per-map market with pre-tip price snapshot, mirroring load_pm() in
    benter_seasonal_eval but at per-map granularity."""
    events = json.loads((DATA / "per_map_events.json").read_text())
    prices = json.loads((DATA / "per_map_prices.json").read_text())

    rows = []
    n_skipped = {"bad_outcomes": 0, "no_gst": 0, "bad_tokens": 0,
                  "no_snapshot": 0, "sister_team": 0}
    for key, ev in events.items():
        m = ev.get("market") or {}
        outs = m.get("outcomes") or []
        if len(outs) != 2:
            n_skipped["bad_outcomes"] += 1
            continue
        # Skip sister-team markets — same gate as the live serving path,
        # since the model isn't trained on academy/challenger data.
        if is_sister_team(outs[0]) or is_sister_team(outs[1]):
            n_skipped["sister_team"] += 1
            continue
        gst = m.get("gameStartTime")
        if not gst:
            n_skipped["no_gst"] += 1
            continue
        try:
            gst_dt = _to_dt(gst)
        except Exception:
            n_skipped["no_gst"] += 1
            continue
        tokens = m.get("clobTokenIds") or []
        if len(tokens) != 2:
            n_skipped["bad_tokens"] += 1
            continue
        gst_unix = int(gst_dt.timestamp())

        # Pre-tip snapshot (last point ≤ tip - 300s). No lastTradePrice
        # fallback — that's settled price for closed markets and would
        # invert labels.
        snapshot = []
        for tid in tokens:
            history = prices.get(f"{tid}@{gst_unix}", [])
            best = None
            for pt in history:
                if pt.get("t") is None:
                    continue
                if pt["t"] <= gst_unix - 300:
                    best = pt
            snapshot.append(best.get("p") if best else None)
        if any(s is None for s in snapshot):
            n_skipped["no_snapshot"] += 1
            continue

        p0, p1 = float(snapshot[0]), float(snapshot[1])
        s_sum = p0 + p1
        if s_sum <= 0 or not math.isfinite(s_sum):
            n_skipped["no_snapshot"] += 1
            continue
        p0, p1 = p0 / s_sum, p1 / s_sum

        rows.append({
            "slug": ev["slug"],
            "map_idx": int(ev.get("map_idx") or 0),
            "tip_unix": gst_unix,
            "tip_date": gst_dt.date(),
            "team0_name_pm": outs[0],
            "team1_name_pm": outs[1],
            "p_team0_pm": p0,
            "p_team1_pm": p1,
            "token0": tokens[0],
            "token1": tokens[1],
            "volume": float(m.get("volumeNum") or 0),
        })

    print(f"  per-map events in cache: {len(events):,}", file=sys.stderr)
    print(f"  rows kept:               {len(rows):,}", file=sys.stderr)
    print(f"  rows skipped:", file=sys.stderr)
    for k, v in n_skipped.items():
        print(f"    {k:18s} {v:>5}", file=sys.stderr)
    return pd.DataFrame(rows)


def main() -> int:
    print(f"reading per-map PM + per-game dataset", file=sys.stderr)
    pm = load_per_map_pm()
    per_game = pd.read_parquet(DATA / "per_game_dataset.parquet")
    print(f"  per_game_dataset:       {len(per_game):,}", file=sys.stderr)

    # Build join index on per_game keyed by (date, sorted-pair, game_idx).
    per_game["date_only"] = pd.to_datetime(per_game["date"]).dt.date
    per_game["a_norm"] = per_game["team_a_id"].astype(str).map(
        # team_a_id is already normalized as an OE team_id string — but we
        # need to map to a name for matching against PM outcome strings.
        # Use the team name from a lookup we'll build below.
        lambda x: x  # placeholder; we'll switch to name-based below
    )
    # Build name lookup: team_id → most-common name (matches feature_matrix conv)
    fm = pd.read_parquet(DATA / "feature_matrix.parquet")
    id_to_name = {}
    for tid_col, nm_col in (("team_a_id", "team_a_name"),
                              ("team_b_id", "team_b_name")):
        for tid, nm in zip(fm[tid_col], fm[nm_col]):
            if isinstance(nm, str) and tid:
                id_to_name.setdefault(str(tid), nm)

    per_game["a_name"] = per_game["team_a_id"].astype(str).map(id_to_name)
    per_game["b_name"] = per_game["team_b_id"].astype(str).map(id_to_name)
    per_game["a_norm"] = per_game["a_name"].apply(
        lambda s: normalize_team(s) if isinstance(s, str) else "")
    per_game["b_norm"] = per_game["b_name"].apply(
        lambda s: normalize_team(s) if isinstance(s, str) else "")

    # Build pair_idx: (date, sorted-pair, game_idx) → list of row positions
    pair_idx: dict = {}
    for pos, row in enumerate(per_game.itertuples(index=False)):
        a, b = row.a_norm, row.b_norm
        if not a or not b:
            continue
        pair = tuple(sorted((a, b)))
        key = (row.date_only, pair, int(row.game_idx_in_series))
        pair_idx.setdefault(key, []).append(pos)

    # Walk PM rows + look up matches with ±1 day tolerance
    pm["t0_norm"] = pm["team0_name_pm"].apply(normalize_team)
    pm["t1_norm"] = pm["team1_name_pm"].apply(normalize_team)

    joins = []
    n_matched = 0
    n_unmatched = 0
    n_wrong_idx = 0
    for ev in pm.itertuples(index=False):
        pair = tuple(sorted((ev.t0_norm, ev.t1_norm)))
        matched_pos = None
        for delta in (0, 1, -1):
            d = ev.tip_date + pd.Timedelta(days=delta)
            d_date = d.date() if hasattr(d, "date") else d
            positions = pair_idx.get((d_date, pair, ev.map_idx))
            if positions:
                # Take the latest if ambiguous (rare double-headers)
                matched_pos = positions[-1]
                break
        if matched_pos is None:
            # Did we have a date+pair match but wrong map_idx?
            any_map_match = False
            for delta in (0, 1, -1):
                d = ev.tip_date + pd.Timedelta(days=delta)
                d_date = d.date() if hasattr(d, "date") else d
                for try_idx in (1, 2, 3, 4, 5):
                    if pair_idx.get((d_date, pair, try_idx)):
                        any_map_match = True
                        break
            if any_map_match:
                n_wrong_idx += 1
            else:
                n_unmatched += 1
            continue
        n_matched += 1

        # Project per_game row + PM data onto a single output record
        row = per_game.iloc[matched_pos]
        # Bet-side perspective: which PM outcome is team_a?
        t0_is_a = (ev.t0_norm == row["a_norm"])
        p_a_pm = ev.p_team0_pm if t0_is_a else ev.p_team1_pm
        joins.append({
            **{c: row[c] for c in (
                "gameid", "date", "league", "patch",
                "team_a_id", "team_b_id", "team_a_won_game",
                "game_idx_in_series", "games_won_a_before", "games_won_b_before",
                "score_state_diff", "blue_side_team_a", "first_pick_team_a",
                "is_elimination", "bo_games",
            )},
            "slug": ev.slug,
            "map_idx": ev.map_idx,
            "p_a_pm": float(p_a_pm),
            "p_t0_pm": float(ev.p_team0_pm),
            "p_t1_pm": float(ev.p_team1_pm),
            "team0_name_pm": ev.team0_name_pm,
            "team1_name_pm": ev.team1_name_pm,
            "volume": float(ev.volume),
            "tip_unix": int(ev.tip_unix),
        })

    print(f"\n=== Join results ===", file=sys.stderr)
    print(f"  PM per-map rows after filter:    {len(pm):>5}", file=sys.stderr)
    print(f"  matched to OE per-game outcome:  {n_matched:>5}", file=sys.stderr)
    print(f"  unmatched (no date+pair match):  {n_unmatched:>5}", file=sys.stderr)
    print(f"  wrong map_idx (date+pair OK):    {n_wrong_idx:>5}", file=sys.stderr)
    if pm.shape[0]:
        yield_pct = 100 * n_matched / pm.shape[0]
        print(f"  yield:                           {yield_pct:.1f}%", file=sys.stderr)

    out = pd.DataFrame(joins)
    out_path = DATA / "per_map_dataset.parquet"
    out.to_parquet(out_path)
    print(f"\nwrote {out_path}  ({len(out):,} rows)", file=sys.stderr)

    if len(out):
        print(f"\nBy league:", file=sys.stderr)
        for k, v in out["league"].value_counts().head(15).items():
            print(f"  {k:10s}: {v:>5}", file=sys.stderr)
        print(f"\nBy map_idx:", file=sys.stderr)
        for k, v in out["map_idx"].value_counts().sort_index().items():
            print(f"  map {int(k)}: {v:>5}", file=sys.stderr)
        print(f"\nDate range: {out['date'].min()} → {out['date'].max()}",
              file=sys.stderr)
        cal_end = pd.Timestamp("2026-03-01")
        in_cal = (pd.to_datetime(out["date"]) < cal_end).sum()
        in_holdout = len(out) - in_cal
        print(f"\nWindowed (cal vs holdout):", file=sys.stderr)
        print(f"  before 2026-03-01 (cal):     {in_cal:>5}", file=sys.stderr)
        print(f"  on/after 2026-03-01 (holdout):{in_holdout:>5}", file=sys.stderr)

    return 0


if __name__ == "__main__":
    sys.exit(main())
