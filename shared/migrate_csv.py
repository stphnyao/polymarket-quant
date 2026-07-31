#!/usr/bin/env python3
"""One-shot migrator: legacy paper_trades.csv → canonical schema.

Phase 2 of the cross-sport refactor. Adds the canonical `outcome` and
`pnl` columns to sports that used `won` / `net_pnl` (WNBA + LoL).

The legacy columns are KEPT (not dropped) so downstream scripts that
haven't been migrated yet keep working. Once every consumer has moved
to `outcome` + `pnl`, run again with `--drop-legacy` to strip them.

Always writes a .bak copy alongside the original before modifying.

Usage:
    python3 shared/migrate_csv.py --sport wnba           # local repo
    python3 shared/migrate_csv.py --sport lol
    python3 shared/migrate_csv.py --sport wnba --csv /opt/paper-wnba/data/paper_trades.csv
    python3 shared/migrate_csv.py --sport wnba --dry-run --validate
    python3 shared/migrate_csv.py --sport all --drop-legacy   # final cleanup
"""
from __future__ import annotations

import argparse
import shutil
import sys
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(Path(__file__).resolve().parent))
from csv_schema import (   # type: ignore  # noqa: E402
    upgrade_won_to_outcome, upgrade_net_pnl_to_pnl, validate_schema,
    OUTCOME, PNL,
)

# Per-sport legacy columns that need migration (None means already canonical)
LEGACY_COLS = {
    "mlb":    None,                            # already canonical
    "nba":    None,
    "wnba":   {"won": OUTCOME, "net_pnl": PNL},
    "tennis": None,
    "lol":    {"won": OUTCOME},                # PnL already named pnl
    "sc2":    None,
}


def default_csv_path(sport: str) -> Path:
    return REPO_ROOT / sport / "data" / "paper_trades.csv"


def migrate(csv_path: Path, sport: str, drop_legacy: bool,
              dry_run: bool, validate_only: bool) -> int:
    if not csv_path.exists():
        print(f"  [{sport}] no CSV at {csv_path}; skip")
        return 0
    df = pd.read_csv(csv_path)
    n_before_cols = len(df.columns)

    if validate_only:
        warnings = validate_schema(df, sport)
        if warnings:
            for w in warnings:
                print(f"  WARN: {w}")
        else:
            print(f"  [{sport}] schema OK ({len(df)} rows, "
                    f"{n_before_cols} cols)")
        return 0

    legacy = LEGACY_COLS.get(sport)
    if not legacy:
        print(f"  [{sport}] already canonical — nothing to do")
        return 0

    # Backup before mutating
    if not dry_run:
        backup = csv_path.with_suffix(
            f".csv.bak.{datetime.now(timezone.utc).strftime('%Y%m%d%H%M%S')}")
        shutil.copy2(csv_path, backup)
        print(f"  backup → {backup.name}")

    # Apply each (src → dst) mapping
    for src, dst in legacy.items():
        if dst == OUTCOME:
            df = upgrade_won_to_outcome(df, won_col=src, outcome_col=dst,
                                              keep_legacy=not drop_legacy)
            print(f"  [{sport}] {src} → {dst}  "
                    f"(W={(df[dst] == 'W').sum()}, "
                    f"L={(df[dst] == 'L').sum()}, "
                    f"pending={(df[dst] == '').sum()})")
        elif dst == PNL:
            df = upgrade_net_pnl_to_pnl(df, src_col=src, dst_col=dst,
                                              keep_legacy=not drop_legacy)
            print(f"  [{sport}] {src} → {dst}")
        else:
            raise ValueError(f"unknown dst column {dst!r}")

    warnings = validate_schema(df, sport)
    for w in warnings:
        print(f"  WARN: {w}")

    if dry_run:
        print(f"  [{sport}] DRY-RUN — would write {len(df.columns)} cols "
                f"(was {n_before_cols})")
        return 0

    df.to_csv(csv_path, index=False)
    print(f"  [{sport}] wrote {csv_path.name}: {len(df)} rows, "
            f"{len(df.columns)} cols (was {n_before_cols})")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--sport", required=True,
                    choices=list(LEGACY_COLS.keys()) + ["all"])
    ap.add_argument("--csv", type=Path, default=None,
                    help="Override path (defaults to <sport>/data/paper_trades.csv)")
    ap.add_argument("--drop-legacy", action="store_true",
                    help="Also drop the legacy columns. ONLY use after every "
                          "reader has been migrated to the canonical names.")
    ap.add_argument("--dry-run", action="store_true",
                    help="Print what would change without writing")
    ap.add_argument("--validate", action="store_true",
                    help="Just check schema; don't migrate")
    args = ap.parse_args()

    sports = list(LEGACY_COLS.keys()) if args.sport == "all" else [args.sport]
    for sport in sports:
        path = args.csv or default_csv_path(sport)
        migrate(path, sport, args.drop_legacy, args.dry_run, args.validate)
    return 0


if __name__ == "__main__":
    sys.exit(main())
