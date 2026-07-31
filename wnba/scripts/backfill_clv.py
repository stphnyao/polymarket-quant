#!/usr/bin/env python3
"""One-off: re-fetch CLV for already-settled WNBA rows.

The original `closing_pm` was set to gamma's post-resolution outcomePrices
(0 or 1) which broke the CLV guard. This script re-uses the new CLOB
price-history path to get the real pre-tip midpoint, then recomputes CLV.

Idempotent — only touches rows where `won` is already set and either
`clv` is NaN or `closing_pm` ∈ {0.0, 1.0}.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
PAPER_CSV = ROOT / "data" / "paper_trades.csv"
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT.parent / "shared" / "pm"))
from settle_paper import fetch_closing_pm  # noqa: E402


def main() -> int:
    df = pd.read_csv(PAPER_CSV)
    needs_fix = (
        (df.get("decision") == "BET")
        & df["won"].notna()
        & (df["clv"].isna()
            | df["closing_pm"].isna()
            | df["closing_pm"].isin([0.0, 1.0]))
    )
    todo = df[needs_fix]
    print(f"  rows needing CLV backfill: {len(todo)}", file=sys.stderr)
    if not len(todo):
        return 0
    n_updated = 0
    for idx, r in todo.iterrows():
        away, home = r["away"], r["home"]
        date_str = str(r["game_date"])
        p_close = fetch_closing_pm(away, home, date_str)
        if p_close is None or not (0 < p_close < 1):
            print(f"  {date_str} {away}@{home}: no usable closing_pm (got {p_close})",
                    file=sys.stderr)
            continue
        if r["side"] == "home":
            p_bet = float(r["p_pm_home"])
            p_close_bet = p_close
        else:
            p_bet = 1 - float(r["p_pm_home"])
            p_close_bet = 1 - p_close
        if not (0 < p_bet < 1 and 0 < p_close_bet < 1):
            continue
        clv = float(np.log(p_close_bet / p_bet))
        df.at[idx, "closing_pm"] = p_close
        df.at[idx, "clv"] = clv
        n_updated += 1
        print(f"  {date_str} {away}@{home} {r['bet_team']}: "
                f"close={p_close:.3f}  clv={clv:+.4f}", file=sys.stderr)
    df.to_csv(PAPER_CSV, index=False)
    print(f"  updated {n_updated} rows", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
