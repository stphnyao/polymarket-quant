#!/usr/bin/env python3
"""Settle yesterday's paper-trade decisions vs actual OE outcomes.

Reads data/paper_trades.csv, looks up settled series outcomes from
data/historical/series.parquet, and writes back:
  - won (0/1)
  - pnl (Kelly bet PnL — positive on win, -stake on loss)
  - bk_after (running bankroll)
  - settled_at_utc

Only settles rows that were BET=1 AND have a known outcome (i.e., the
series exists in OE's settled data).

Run:
    python3 lol/scripts/settle_paper.py
    python3 lol/scripts/settle_paper.py --refresh  # also rebuild OE first
"""

from __future__ import annotations

import argparse
import csv
import os
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
import requests
import json

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data" / "historical"
PAPER_CSV = ROOT / "data" / "paper_trades.csv"
LOG_PATH = DATA / "settle_paper.log"
SCRIPTS = ROOT / "scripts"

START_BANKROLL = 100.0
DISCORD_TIMEOUT = 15
UA = {"User-Agent": "polymarket-more-research/0.1 (lol-paper)"}


def log(msg: str) -> None:
    line = f"{datetime.now(timezone.utc).isoformat(timespec='seconds')} {msg}"
    print(line, flush=True)
    with LOG_PATH.open("a") as f:
        f.write(line + "\n")


def refresh_oe() -> None:
    """Re-pull current-year OE CSV + rebuild parquets."""
    log("  refreshing OE current year...")
    subprocess.run([sys.executable,
                     str(SCRIPTS / "fetch_historical.py"),
                     "--years", str(datetime.now().year)],
                    check=False)
    log("  rebuilding base + features + Elo...")
    for s in ("build_base_dataframe.py",
               "build_player_rating.py",
               "build_features.py",
               "build_telemetry_features.py"):
        subprocess.run([sys.executable, str(SCRIPTS / s)], check=False)


def settle(refresh: bool = False) -> int:
    log(f"=== settle_paper START refresh={refresh} ===")
    if refresh:
        refresh_oe()

    if not PAPER_CSV.exists():
        log("  no paper_trades.csv yet; nothing to settle")
        return 0

    df = pd.read_csv(PAPER_CSV)
    if len(df) == 0:
        log("  paper_trades.csv is empty")
        return 0
    log(f"  paper_trades.csv: {len(df)} rows")

    # Identify unsettled bets. `won` is the LEGACY LoL outcome column
    # (kept until every reader migrates); `outcome` is the canonical
    # cross-sport name per shared/csv_schema.py. We write both during
    # the Phase 2 transition.
    if "bet" not in df.columns:
        df["bet"] = 0
    if "won" not in df.columns:
        df["won"] = pd.NA
    if "outcome" not in df.columns:
        df["outcome"] = ""
    if "pnl" not in df.columns:
        df["pnl"] = pd.NA
    if "bk_after" not in df.columns:
        df["bk_after"] = pd.NA
    if "settled_at_utc" not in df.columns:
        df["settled_at_utc"] = pd.NA

    df["bet"] = df["bet"].fillna(0).astype(int)
    # Cast string-typed columns to object so we can assign timestamps + sides
    # without pandas LossySetitemError when columns start as all-NaN float64.
    # (Bug caught by tests 2026-05-12: first settle run on a fresh CSV crashed
    # because settled_at_utc loaded as float64 dtype.)
    for col in ("settled_at_utc", "side", "outcome"):
        if col in df.columns:
            df[col] = df[col].astype(object)
    # Numeric columns: stay as float; .at = float-NA works fine
    unsettled = df[(df["bet"] == 1) & (df["won"].isna())]
    log(f"  unsettled bets: {len(unsettled)}")

    if len(unsettled) == 0:
        # Just recompute bankroll trail
        _recompute_bankroll(df)
        _save_csv(df)
        return 0

    series = pd.read_parquet(DATA / "series.parquet")
    series["date"] = pd.to_datetime(series["date"])
    # Build lookup: (date_day, sorted-pair) → won_by_team_a
    s = series.copy()
    s["date_day"] = s["date"].dt.normalize()
    s["team_lo"] = s[["team_a_id", "team_b_id"]].min(axis=1).astype(str)
    s["team_hi"] = s[["team_a_id", "team_b_id"]].max(axis=1).astype(str)
    s["pair_key"] = s["date_day"].dt.strftime("%Y-%m-%d") + "|" + s["team_lo"] + "|" + s["team_hi"]
    # Multiple series can share the same date+pair (rare but possible);
    # last one wins (most recent).
    lookup = {}
    for _, r in s.iterrows():
        lookup[r["pair_key"]] = (
            int(r["won_by_team_a"]),
            str(r["team_a_id"]),
            str(r["team_b_id"]),
        )

    now_iso = datetime.now(timezone.utc).isoformat(timespec="seconds")
    n_settled = 0
    for idx in unsettled.index:
        row = df.loc[idx]
        # Match by (date, pair). row["tip_utc"] is the planned tip; the
        # series should land on that day (UTC) ±1 day for tz drift.
        tip_dt = pd.to_datetime(row["tip_utc"])
        a = str(row["team_a_id"]); b = str(row["team_b_id"])
        lo, hi = sorted((a, b))
        outcome = None
        for delta_days in (0, -1, 1):
            d = (tip_dt + pd.Timedelta(days=delta_days)).strftime("%Y-%m-%d")
            key = f"{d}|{lo}|{hi}"
            if key in lookup:
                outcome = lookup[key]; break
        if outcome is None:
            continue
        won_a, oe_a, oe_b = outcome
        # row["side"] = "team_a" or "team_b" in PREDICT-canonical ordering
        # The predict canonical ordering MIGHT differ from OE's (different team-id sort).
        # Reconcile by comparing IDs.
        if str(row["team_a_id"]) == oe_a:
            row_side_won = (won_a == 1) if row["side"] == "team_a" else (won_a == 0)
        else:
            # Inverted ordering
            row_side_won = (won_a == 0) if row["side"] == "team_a" else (won_a == 1)
        df.at[idx, "won"] = 1 if row_side_won else 0            # legacy
        df.at[idx, "outcome"] = "W" if row_side_won else "L"   # canonical
        stake = float(row["stake"]); fill = float(row["fill"])
        pnl = stake * (1.0 / fill - 1.0) if row_side_won else -stake
        df.at[idx, "pnl"] = pnl
        df.at[idx, "settled_at_utc"] = now_iso
        n_settled += 1
        log(f"    settled {row['slug']}: {row['side']} {('W' if row_side_won else 'L')} "
            f"pnl=${pnl:+.2f}")

    log(f"  settled {n_settled} of {len(unsettled)} unsettled")
    _recompute_bankroll(df)
    _save_csv(df)

    # Discord settlement summary if webhook configured
    webhook = os.environ.get("LOL_DISCORD_WEBHOOK")
    if webhook and n_settled > 0:
        _post_settlement_summary(df, n_settled, webhook)

    log("=== settle_paper DONE ===")
    return 0


def _recompute_bankroll(df: pd.DataFrame) -> None:
    """Walk chronologically, rebuild bk_after from start_bankroll."""
    df.sort_values("decision_at_utc", inplace=True)
    bk = START_BANKROLL
    for idx in df.index:
        if df.at[idx, "bet"] == 1 and not pd.isna(df.at[idx, "pnl"]):
            bk += float(df.at[idx, "pnl"])
            df.at[idx, "bk_after"] = bk
        else:
            df.at[idx, "bk_after"] = bk


def _save_csv(df: pd.DataFrame) -> None:
    # Mark any past PASS rows (bet=0 + match in the past + outcome
    # still empty) as outcome="PASS" so they don't accumulate as
    # "pending" on the dashboard. See shared/csv_schema.py.
    import sys
    sys.path.insert(0, "/opt/shared")
    try:
        from csv_schema import mark_pass_rows  # type: ignore
        n_pass = mark_pass_rows(df, date_col="tip_utc",
                                  bet_col="bet", bet_value=1)
        if n_pass:
            log(f"  marked {n_pass} past PASS rows as outcome='PASS'")
    except Exception as exc:
        log(f"  WARN: mark_pass_rows failed: {exc}")
    df.to_csv(PAPER_CSV, index=False)
    log(f"  wrote {PAPER_CSV.name} ({len(df)} rows)")


def _post_settlement_summary(df: pd.DataFrame, n_just_settled: int,
                               webhook: str) -> None:
    settled = df[(df["bet"] == 1) & (df["won"].notna())]
    if len(settled) == 0:
        return
    n = len(settled)
    won = int((settled["won"] == 1).sum())
    pnl = float(settled["pnl"].astype(float).sum())
    st = float(settled["stake"].astype(float).sum())
    hit = won / n if n > 0 else 0
    last_bk = float(settled["bk_after"].dropna().iloc[-1]) if len(settled) > 0 else START_BANKROLL
    growth = (last_bk - START_BANKROLL) / START_BANKROLL * 100
    embed = {
        "title": f"LoL paper-trade settlement (+{n_just_settled} new)",
        "color": 0x3498DB,
        "fields": [
            {"name": "all-time bets", "value": str(n), "inline": True},
            {"name": "hit rate", "value": f"{hit*100:.1f}%", "inline": True},
            {"name": "PnL/$ staked", "value": f"{(pnl/st)*100:+.1f}%" if st > 0 else "—",
              "inline": True},
            {"name": "bankroll", "value": f"${last_bk:.2f}",
              "inline": True},
            {"name": "growth", "value": f"{growth:+.1f}%", "inline": True},
        ],
        "footer": {"text": "LoL v8 frozen — LCK+LCP+EWC"},
    }
    try:
        requests.post(webhook, json={"embeds": [embed]},
                       headers=UA, timeout=DISCORD_TIMEOUT)
    except Exception as exc:
        log(f"  discord settlement post err: {exc}")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--refresh", action="store_true",
                    help="Re-pull OE + rebuild parquets before settling")
    args = ap.parse_args()
    return settle(refresh=args.refresh)


if __name__ == "__main__":
    sys.exit(main())
