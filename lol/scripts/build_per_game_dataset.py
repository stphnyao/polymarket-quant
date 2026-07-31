#!/usr/bin/env python3
"""Build per_game_dataset.parquet — one row per game (vs feature_matrix's
one row per series). Drives per-game model training + per-map PM market
joining (Phase B1 of the per-map expansion plan, 2026-05-18).

Each output row inherits the series-level features from feature_matrix
(Elo, form, roster, telemetry — same value across all games of a series)
and adds these game-level signals:

- game_idx_in_series      1, 2, 3, 4, 5  (chronological within the series)
- is_first_game           1 if game_idx==1, else 0
- games_won_a_before      games already won by team_a *going into* this game
- games_won_b_before      games already won by team_b *going into* this game
- score_state_diff        games_won_a_before − games_won_b_before
- blue_side_team_a        1 if team_a plays blue this game, 0 if red
- first_pick_team_a       1 if team_a has first pick (drives champion priority)
- is_elimination          1 if either team is one loss from elimination

Target column: `team_a_won_game` (0/1, per-game, not per-series).

Output: data/historical/per_game_dataset.parquet
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

DATA = Path(__file__).resolve().parent.parent / "data" / "historical"


def _canonical_pair(blue_tid: str, red_tid: str) -> tuple[str, str, bool]:
    """Map (blue, red) → (team_a, team_b, blue_is_team_a). team_a is the
    lex-smaller team_id (matches the convention in feature_matrix)."""
    if blue_tid <= red_tid:
        return blue_tid, red_tid, True
    return red_tid, blue_tid, False


def _is_elimination(games_won_a: int, games_won_b: int, bo: int) -> int:
    """Either team at match point (one loss from out)."""
    if bo <= 1:
        return 0
    wins_needed = (bo // 2) + 1
    return int(games_won_a == wins_needed - 1
                 or games_won_b == wins_needed - 1)


def main() -> int:
    print(f"reading feature_matrix + oe_games_clean from {DATA}", file=sys.stderr)
    fm = pd.read_parquet(DATA / "feature_matrix.parquet")
    oe = pd.read_parquet(DATA / "oe_games_clean.parquet")
    print(f"  feature_matrix series: {len(fm):,}", file=sys.stderr)
    print(f"  oe_games rows:         {len(oe):,}", file=sys.stderr)

    # Build canonical team_a / team_b and per-game label from blue/red.
    pairs = [_canonical_pair(b, r)
              for b, r in zip(oe["blue_teamid"], oe["red_teamid"])]
    oe["team_a_id"] = [p[0] for p in pairs]
    oe["team_b_id"] = [p[1] for p in pairs]
    oe["blue_is_team_a"] = [p[2] for p in pairs]
    oe["team_a_won_game"] = np.where(
        oe["blue_is_team_a"], oe["blue_result"], oe["red_result"]
    ).astype(int)
    oe["first_pick_team_a"] = np.where(
        oe["blue_is_team_a"] & (oe["first_pick_side"] == "Blue"), 1,
        np.where((~oe["blue_is_team_a"]) & (oe["first_pick_side"] == "Red"), 1, 0)
    )
    oe["date"] = pd.to_datetime(oe["date"])
    oe["date_day"] = oe["date"].dt.date

    # Sort within each (day, pair) so game_idx is chronological.
    oe = oe.sort_values(
        ["date_day", "team_a_id", "team_b_id", "date", "gameid"]
    ).reset_index(drop=True)

    # Compute running score state per (day, pair) group. team_a_won_game is
    # the outcome of THIS game; running totals are cumsum-minus-current so
    # the value reflects state *going into* the game.
    grp = oe.groupby(["date_day", "team_a_id", "team_b_id"], sort=False)
    oe["games_won_a_before"] = (
        grp["team_a_won_game"].cumsum() - oe["team_a_won_game"]
    ).astype(int)
    one_minus = 1 - oe["team_a_won_game"]
    oe["games_won_b_before"] = (
        one_minus.groupby(
            [oe["date_day"], oe["team_a_id"], oe["team_b_id"]],
            sort=False).cumsum() - one_minus
    ).astype(int)
    oe["game_idx_in_series"] = grp.cumcount() + 1
    oe["score_state_diff"] = oe["games_won_a_before"] - oe["games_won_b_before"]
    oe["is_first_game"] = (oe["game_idx_in_series"] == 1).astype(int)
    oe["blue_side_team_a"] = oe["blue_is_team_a"].astype(int)

    # Merge series-level features. feature_matrix has columns we want
    # (Elo, telemetry, roster) — drop columns that would conflict with
    # per-game versions or are series-only and not informative per-game.
    drop_for_merge = {
        # Conflicts with our recomputed per-game keys:
        "team_a_name", "team_b_name",
        # Series-final fields — would leak the target if kept:
        "won_by_team_a", "games_won_a", "games_won_b",
        # Game-1 side info is preserved on series; we use per-game side
        # from blue_side_team_a above. Drop the series-level alias to
        # avoid double-encoding.
        "side_blue_g1_a", "first_pick_side_g1",
        # Redundant date fields + duplicates with OE side:
        "date", "date_day", "league", "patch", "year", "split", "playoffs",
    }
    fm_features = fm.drop(
        columns=[c for c in drop_for_merge if c in fm.columns]
    )
    # The merge key is (date_day, team_a_id, team_b_id). Some series might
    # have multiple feature_matrix rows on the same day (extremely rare —
    # double-headers); we take the first.
    fm_date = pd.to_datetime(fm["date"]).dt.date
    fm_features["__date_day"] = fm_date
    fm_features = fm_features.drop_duplicates(
        subset=["__date_day", "team_a_id", "team_b_id"], keep="first"
    ).rename(columns={"__date_day": "date_day"})

    merged = oe.merge(
        fm_features,
        on=["date_day", "team_a_id", "team_b_id"],
        how="inner",
    )
    matched = len(merged)
    unmatched = len(oe) - matched
    print(f"  merged per-game rows: {matched:,}  "
          f"(dropped {unmatched:,} unmatched OE games — series not in feature_matrix)",
          file=sys.stderr)

    # Elimination feature needs bo_games which comes from feature_matrix.
    merged["is_elimination"] = merged.apply(
        lambda r: _is_elimination(
            int(r["games_won_a_before"]),
            int(r["games_won_b_before"]),
            int(r.get("bo_games", 3) or 3),
        ),
        axis=1,
    )

    # Order columns: id keys, target, game-level features, then inherited.
    id_cols = ["gameid", "series_id", "date", "date_day", "league", "patch",
                "team_a_id", "team_b_id"]
    target_cols = ["team_a_won_game", "blue_result", "red_result"]
    game_feat_cols = ["game_idx_in_series", "is_first_game",
                       "games_won_a_before", "games_won_b_before",
                       "score_state_diff", "blue_side_team_a",
                       "first_pick_team_a", "is_elimination"]
    out_cols = [c for c in id_cols + target_cols + game_feat_cols
                  if c in merged.columns]
    rest = [c for c in merged.columns if c not in out_cols]
    merged = merged[out_cols + rest]

    out_path = DATA / "per_game_dataset.parquet"
    merged.to_parquet(out_path)
    size_mb = out_path.stat().st_size / (1024 * 1024)
    print(f"wrote {out_path}  ({len(merged):,} rows, {size_mb:.1f} MB)",
          file=sys.stderr)

    # Sanity reports
    print("\n=== Sanity ===", file=sys.stderr)
    print(f"  games per game_idx:", file=sys.stderr)
    for k, v in merged["game_idx_in_series"].value_counts().sort_index().items():
        print(f"    game {int(k)}: {v:,}", file=sys.stderr)
    print(f"\n  team_a_won_game by game_idx (sanity: should be ~0.5):",
          file=sys.stderr)
    for k, sub in merged.groupby("game_idx_in_series"):
        print(f"    game {int(k)}: hit_rate={sub['team_a_won_game'].mean():.3f}  "
              f"n={len(sub):,}", file=sys.stderr)
    print(f"\n  by league:", file=sys.stderr)
    for k, v in merged["league"].value_counts().head(15).items():
        print(f"    {k:8s}: {v:,}", file=sys.stderr)
    print(f"\n  date range: {merged['date'].min()} → {merged['date'].max()}",
          file=sys.stderr)

    return 0


if __name__ == "__main__":
    sys.exit(main())
