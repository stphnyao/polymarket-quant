#!/usr/bin/env python3
"""Rebuild feature_matrix_v8b.parquet by merging the latest
feature_matrix.parquet with lol_player_career_features.parquet.

The v8c production artifact reads feature_matrix_v8b.parquet (104 feats);
the daily refresh only rebuilds the base feature_matrix.parquet (86 feats)
via train_artifact.py --skip ALL. This script bridges that gap so the
v8c team-state lookup is always current — without re-training anything.

Output:
    data/historical/feature_matrix_v8b.parquet
    data/historical/feature_cols_v8b.json   (only refreshed if missing)

Called by lol/scripts/refresh_local.sh right after train_artifact.py.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data" / "historical"

# Diagnostic columns from player career features — keep on the matrix
# for inspection but don't include in the feature list.
DROP_FROM_PLAYER = {
    "a_n_resolved", "b_n_resolved",
    "a_starters_n_games_min", "b_starters_n_games_min",
    "a_starters_n_games_mean", "b_starters_n_games_mean",
}


def main() -> int:
    base_fm_path = DATA / "feature_matrix.parquet"
    base_fc_path = DATA / "feature_cols.json"
    player_path = DATA / "lol_player_career_features.parquet"
    out_fm = DATA / "feature_matrix_v8b.parquet"
    out_fc = DATA / "feature_cols_v8b.json"

    for p in (base_fm_path, base_fc_path, player_path):
        if not p.exists():
            print(f"  ERROR: {p} missing — cannot rebuild v8b matrix",
                  file=sys.stderr)
            return 1

    fm = pd.read_parquet(base_fm_path)
    base_cols = json.loads(base_fc_path.read_text())
    player = pd.read_parquet(player_path)
    player_feat_cols = [c for c in player.columns
                          if c != "series_id" and c not in DROP_FROM_PLAYER]

    print(f"  base feature_matrix: {len(fm):,} rows, {len(base_cols)} feats",
          file=sys.stderr)
    print(f"  player_career_features: {len(player):,} rows, "
          f"{len(player_feat_cols)} usable feats", file=sys.stderr)

    fm_ext = fm.merge(player[["series_id"] + player_feat_cols],
                        on="series_id", how="left")
    have_player = fm_ext[player_feat_cols[0]].notna().sum()
    print(f"  joined: {fm_ext.shape}  "
          f"(rows with player feats: {have_player:,} / {len(fm_ext):,})",
          file=sys.stderr)

    feature_cols_ext = base_cols + player_feat_cols
    fm_ext.to_parquet(out_fm, index=False)
    print(f"  wrote {out_fm} ({out_fm.stat().st_size / 1e6:.1f} MB)",
          file=sys.stderr)

    # Refresh feature_cols only if missing OR if the column set drifted.
    # The v8c artifact's bundle["feature_cols"] is the authoritative list
    # at inference; this file is for downstream tools only.
    if (not out_fc.exists()) or json.loads(out_fc.read_text()) != feature_cols_ext:
        out_fc.write_text(json.dumps(feature_cols_ext, indent=2))
        print(f"  wrote {out_fc}", file=sys.stderr)

    return 0


if __name__ == "__main__":
    sys.exit(main())
