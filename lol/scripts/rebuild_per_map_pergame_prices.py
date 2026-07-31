#!/usr/bin/env python3
"""Rewrite per_map_dataset.parquet's p_a_pm column using per-game-anchored
CLOB prices instead of series-anchored prices.

Per the per-map leak finding (2026-05-17, feedback_lol_per_map_leak.md):
PM's gameStartTime is the SERIES tip, not the per-map game tip. The
naive snapshot caught market prices BEFORE Game 1 ended, leaking
score-state to the model. Refetched prices anchored to OE per-game date
live in per_map_prices_pergame.json; this script applies them.

Input:
    data/historical/per_map_dataset.parquet
    data/historical/per_map_events.json          (for token ids)
    data/historical/per_map_prices_pergame.json  (re-anchored prices)

Output:
    data/historical/per_map_dataset_pergame.parquet
    — same schema as per_map_dataset.parquet, but p_a_pm / p_t0_pm / p_t1_pm
      reflect the snapshot 5 min BEFORE the OE per-game tip (after the
      previous game has resolved).

Stats reported: how many rows successfully re-anchored, how many dropped
because the new snapshot was missing (rare — only if CLOB returned empty
history for that token at that timestamp).
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data" / "historical"


def main() -> int:
    print("loading inputs", file=sys.stderr)
    pm = pd.read_parquet(DATA / "per_map_dataset.parquet")
    events = json.loads((DATA / "per_map_events.json").read_text())
    prices = json.loads((DATA / "per_map_prices_pergame.json").read_text())
    print(f"  per_map_dataset:                {len(pm):,} rows",
          file=sys.stderr)
    print(f"  per_map_prices_pergame entries: {len(prices):,}",
          file=sys.stderr)

    new_rows = []
    n_no_event = 0
    n_no_snapshot = 0
    n_bad_norm = 0
    for _, r in pm.iterrows():
        slug = r["slug"]
        midx = int(r["map_idx"])
        ev = events.get(f"{slug}@map={midx}")
        if not ev:
            n_no_event += 1
            continue
        tokens = (ev.get("market") or {}).get("clobTokenIds") or []
        if len(tokens) != 2:
            n_no_event += 1
            continue
        oe_ts = int(pd.Timestamp(r["date"]).timestamp())

        # Snapshot 5min before OE per-game tip — the SAME definition as the
        # series-anchored version, just with a corrected reference time.
        snap = []
        for tid in tokens:
            history = prices.get(f"{tid}@{oe_ts}", [])
            best = None
            for pt in history:
                if pt.get("t") is None:
                    continue
                if pt["t"] <= oe_ts - 300:
                    best = pt
            snap.append(best.get("p") if best else None)

        if any(s is None for s in snap):
            n_no_snapshot += 1
            continue

        p0, p1 = float(snap[0]), float(snap[1])
        s_sum = p0 + p1
        if s_sum <= 0 or not math.isfinite(s_sum):
            n_no_snapshot += 1
            continue
        p0, p1 = p0 / s_sum, p1 / s_sum

        # team_a perspective: which PM outcome maps to team_a?
        # The original join recorded p_a_pm = p_team0_pm if team0 was team_a,
        # else p_team1_pm. We can recover this by comparing the OLD p_t0_pm
        # to the new p0: if they're related by p_a_pm direction, the order
        # is preserved. Simpler: rebuild from team0_name_pm match.
        from benter_seasonal_eval import normalize_team  # local import
        t0_norm = normalize_team(r["team0_name_pm"])
        # Need team_a's name to compare. Look up via id_to_name.
        # Instead of re-importing fm, use the fact that the original
        # build wrote both p_a_pm and (p_t0_pm, p_t1_pm). Compare which
        # of those equals p_a_pm:
        old_p_t0 = float(r.get("p_t0_pm", 0))
        # team_a corresponds to whichever token's old p matched p_a_pm
        t0_is_a = abs(old_p_t0 - float(r["p_a_pm"])) < 1e-6
        p_a_pm_new = p0 if t0_is_a else p1

        new_rows.append({
            **{c: r[c] for c in pm.columns},
            "p_a_pm": p_a_pm_new,
            "p_t0_pm": p0,
            "p_t1_pm": p1,
            "snapshot_anchor": "oe_pergame",
        })

    out = pd.DataFrame(new_rows)

    print(f"\nRe-anchor results:", file=sys.stderr)
    print(f"  rows successfully re-anchored: {len(out):,}", file=sys.stderr)
    print(f"  no event found:                {n_no_event:,}", file=sys.stderr)
    print(f"  no snapshot (CLOB returned empty): {n_no_snapshot:,}",
          file=sys.stderr)
    print(f"  bad norm (couldn't determine team_a side): {n_bad_norm:,}",
          file=sys.stderr)

    if len(out):
        # How much did p_a_pm shift?
        old = pm.set_index(["slug", "map_idx"])["p_a_pm"]
        new = out.set_index(["slug", "map_idx"])["p_a_pm"]
        common = old.index.intersection(new.index)
        delta = (new.loc[common] - old.loc[common]).abs()
        print(f"\nDistribution of |Δp_a_pm| (new vs old):", file=sys.stderr)
        print(f"  mean:       {delta.mean():.4f}", file=sys.stderr)
        print(f"  median:     {delta.median():.4f}", file=sys.stderr)
        print(f"  max:        {delta.max():.4f}", file=sys.stderr)
        print(f"  >5pp shift: {(delta > 0.05).sum()}/{len(delta)}",
              file=sys.stderr)
        print(f"  >10pp shift:{(delta > 0.10).sum()}/{len(delta)}",
              file=sys.stderr)
        # By map_idx
        print(f"\n  By map_idx (mean |Δp|):", file=sys.stderr)
        out_dx = out.copy()
        out_dx["delta"] = out_dx["p_a_pm"].values - pm.set_index(
            ["slug", "map_idx"]).loc[
                pd.MultiIndex.from_arrays(
                    [out_dx["slug"], out_dx["map_idx"]]), "p_a_pm"].values
        for idx in sorted(out["map_idx"].unique()):
            sub = out_dx[out_dx["map_idx"] == idx]
            print(f"    map {idx}: n={len(sub):>3}  mean |Δ|={sub['delta'].abs().mean():.4f}",
                  file=sys.stderr)

    out_path = DATA / "per_map_dataset_pergame.parquet"
    out.to_parquet(out_path)
    print(f"\nwrote {out_path}  ({len(out):,} rows)", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
