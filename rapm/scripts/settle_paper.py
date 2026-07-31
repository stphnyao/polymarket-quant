#!/usr/bin/env python3
"""Settle outstanding paper trades against ESPN final scores.

Reads data/paper_trades.csv, finds rows with empty `outcome`, looks up the
game's final score from ESPN scoreboard, fills `outcome` (W/L/PUSH/PEND)
and `pnl`, prints rolling stats.

PnL convention (matches walk_forward.py):
    decision == "BET" and won  -> stake / fill - stake
    decision == "BET" and lost -> -stake
    decision == "PASS"         -> 0
    not yet final              -> outcome stays empty

CLI:
    python3 scripts/settle_paper.py
    python3 scripts/settle_paper.py --refresh   # re-fetch ESPN for unsettled dates
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import date as date_cls
from pathlib import Path

import numpy as np
import pandas as pd
import requests

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data" / "historical"
PAPER_LOG = ROOT / "data" / "paper_trades.csv"

sys.path.insert(0, str(ROOT / "scripts"))         # sibling imports
sys.path.insert(0, str(ROOT.parent / "shared"))   # cross-sport helpers
import _discord  # noqa: E402

ESPN_SCOREBOARD = "https://site.api.espn.com/apis/site/v2/sports/basketball/nba/scoreboard"


def refresh_scoreboard(d: date_cls) -> list[dict]:
    yyyymmdd = d.strftime("%Y%m%d")
    r = requests.get(ESPN_SCOREBOARD, params={"dates": yyyymmdd}, timeout=15)
    r.raise_for_status()
    events = (r.json() or {}).get("events") or []
    sb_path = DATA / "scoreboards.json"
    sb = json.loads(sb_path.read_text())
    sb[d.isoformat()] = events
    sb_path.write_text(json.dumps(sb))
    return events


def lookup_winner(events: list[dict], game_id: str) -> str | None:
    """Return winning team abbr for given gid, 'PUSH' for tie, None if not final."""
    for ev in events:
        if str(ev.get("id")) != game_id:
            continue
        comp = (ev.get("competitions") or [{}])[0]
        status = (comp.get("status") or {}).get("type", {}).get("name", "")
        if status != "STATUS_FINAL":
            return None
        home = next((c for c in comp.get("competitors", []) if c.get("homeAway") == "home"), None)
        away = next((c for c in comp.get("competitors", []) if c.get("homeAway") == "away"), None)
        if not (home and away):
            return None
        try:
            hs, as_ = int(home.get("score") or 0), int(away.get("score") or 0)
        except (TypeError, ValueError):
            return None
        if hs == as_:
            return "PUSH"
        return ((home if hs > as_ else away).get("team") or {}).get("abbreviation")
    return None


_SNAPSHOT_ORDER = ["overnight", "morning", "manual", "pretip", "final"]


def _backfill_clv(df: pd.DataFrame) -> int:
    """Add closing_pm + clv per BET row using the LATEST-snapshot p_pm for the
    same (game, side) as the closing-line proxy.

    Snapshot order overnight → morning → manual → pretip → final mirrors
    physical time. The latest snapshot's p_pm is the price closest to tip,
    so we treat it as a closing-line proxy.

    CLV = closing_p_pm − entry_p_pm. Positive means the market moved toward
    our side after we entered (we got ahead of price). Single most direct
    measure that we beat the market on price.

    Idempotent — re-running fills any newly-available later snapshots.
    """
    if "closing_pm" not in df.columns:
        df["closing_pm"] = pd.Series([np.nan] * len(df), dtype="float64")
    else:
        df["closing_pm"] = pd.to_numeric(df["closing_pm"], errors="coerce")
    if "clv" not in df.columns:
        df["clv"] = pd.Series([np.nan] * len(df), dtype="float64")
    else:
        df["clv"] = pd.to_numeric(df["clv"], errors="coerce")

    # For each (game_id, side, game_date), find the latest-snapshot p_pm.
    df["_snap_rank"] = df["snapshot"].map(
        lambda s: _SNAPSHOT_ORDER.index(s) if s in _SNAPSHOT_ORDER else -1)
    closing_by_key: dict[tuple, float] = {}
    grp = df[df["_snap_rank"] >= 0].sort_values("_snap_rank")
    for (gid, side, gd), sub in grp.groupby(["game_id", "side", "game_date"]):
        last = sub.iloc[-1]
        try:
            closing_by_key[(gid, side, gd)] = float(last["p_pm"])
        except (TypeError, ValueError):
            continue
    df.drop(columns=["_snap_rank"], inplace=True)

    n_new = 0
    for idx, row in df.iterrows():
        if row.get("decision") != "BET":
            continue
        try:
            entry = float(row["p_pm"])
        except (TypeError, ValueError):
            continue
        key = (row["game_id"], row["side"], row["game_date"])
        closing = closing_by_key.get(key)
        if closing is None:
            continue
        # Skip if no snapshot AFTER this row's snapshot exists (closing == entry)
        if abs(closing - entry) < 1e-9 and row["snapshot"] in (
                "pretip", "final"):
            # Latest-snapshot row itself; CLV vs itself = 0 by definition
            df.at[idx, "closing_pm"] = closing
            if pd.isna(row.get("clv")):
                df.at[idx, "clv"] = 0.0
                n_new += 1
            continue
        df.at[idx, "closing_pm"] = round(float(closing), 4)
        df.at[idx, "clv"] = round(closing - entry, 4)
        n_new += 1
    return n_new


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--refresh", action="store_true",
                    help="re-fetch ESPN scoreboard for any unsettled dates")
    args = ap.parse_args()

    if not PAPER_LOG.exists():
        print(f"no paper_trades.csv at {PAPER_LOG}", file=sys.stderr)
        return 0

    df = pd.read_csv(PAPER_LOG)
    # Force string dtype on outcome (CSV reads back NaN as float64)
    df["outcome"] = df["outcome"].astype("object").fillna("")
    if "pnl" not in df.columns:
        df["pnl"] = ""
    df["pnl"] = df["pnl"].astype("object").fillna("")
    if "snapshot" not in df.columns:
        df["snapshot"] = "manual"

    # CLV backfill — best-effort, runs every settle pass so closing_pm gets
    # populated whenever pm_prices.json has been refreshed past tip.
    n_clv = _backfill_clv(df)
    if n_clv:
        print(f"  backfilled CLV on {n_clv} BET rows", file=sys.stderr)
    pending = df[df["outcome"].fillna("").isin(["", "PEND"])].copy()
    if len(pending) == 0:
        print("no pending paper trades", file=sys.stderr)
        return _print_summary(df)

    print(f"settling {len(pending)} pending rows ...", file=sys.stderr)

    sb = json.loads((DATA / "scoreboards.json").read_text())
    refreshed_dates = set()
    settled = 0

    for idx, row in pending.iterrows():
        gd = row["game_date"]
        if args.refresh and gd not in refreshed_dates:
            try:
                refresh_scoreboard(date_cls.fromisoformat(gd))
                sb = json.loads((DATA / "scoreboards.json").read_text())
            except Exception as exc:
                print(f"  ! refresh failed for {gd}: {exc}", file=sys.stderr)
            refreshed_dates.add(gd)

        events = sb.get(gd, [])
        winner = lookup_winner(events, str(row["game_id"]))
        if winner is None:
            df.at[idx, "outcome"] = "PEND"
            continue

        team = row["team_abbr"]
        if winner == "PUSH":
            outcome = "PUSH"
            pnl = 0.0
        elif winner == team:
            outcome = "W"
            pnl = (float(row["stake"]) / float(row["fill"]) - float(row["stake"])
                   if row["decision"] == "BET" else 0.0)
        else:
            outcome = "L"
            pnl = -float(row["stake"]) if row["decision"] == "BET" else 0.0

        df.at[idx, "outcome"] = outcome
        df.at[idx, "pnl"] = round(pnl, 4)
        settled += 1

    df.to_csv(PAPER_LOG, index=False)
    print(f"  settled {settled} rows  (still pending: {(df['outcome'] == 'PEND').sum()})",
          file=sys.stderr)
    return _print_summary(df, n_just_settled=settled)


def _summarize(bets: pd.DataFrame) -> dict:
    """Return aggregate stats for a sub-frame of settled BET rows."""
    if len(bets) == 0:
        return {"n": 0, "wins": 0, "stake": 0.0, "pnl": 0.0,
                "winrate": 0.0, "ppd": 0.0, "sharpe": 0.0,
                "n_clv": 0, "clv_mean": 0.0, "clv_pos_rate": 0.0}
    pnl = bets["pnl"].astype(float)
    stake = bets["stake"].astype(float)
    ret = pnl / stake
    out = {
        "n": len(bets),
        "wins": int((bets["outcome"] == "W").sum()),
        "stake": float(stake.sum()),
        "pnl": float(pnl.sum()),
        "winrate": float((bets["outcome"] == "W").mean()),
        "ppd": float(pnl.sum() / stake.sum()) if stake.sum() else 0.0,
        "sharpe": float(ret.mean() / ret.std() * np.sqrt(82)) if ret.std() > 0 else 0.0,
    }
    # CLV: closing_pm − entry_pm. Positive = we got ahead of the market.
    # NB: entry side is `team_abbr`; entry p_pm in the row is for that side.
    clv_vals = pd.to_numeric(bets.get("clv", pd.Series([])),
                             errors="coerce").dropna()
    out["n_clv"] = int(len(clv_vals))
    out["clv_mean"] = float(clv_vals.mean()) if len(clv_vals) else 0.0
    out["clv_pos_rate"] = (float((clv_vals > 0).mean())
                           if len(clv_vals) else 0.0)
    return out


def _print_summary(df: pd.DataFrame, n_just_settled: int = 0) -> int:
    bets = df[(df["decision"] == "BET") & df["outcome"].isin(["W", "L"])].copy()
    n_pending = (df["outcome"] == "PEND").sum()
    if len(bets) == 0:
        print("no settled BETs yet", file=sys.stderr)
        return 0

    print(f"\n=== Paper-trade summary (settled BETs by snapshot) ===", file=sys.stderr)
    snapshots = sorted(bets["snapshot"].unique())
    by_snap: dict[str, dict] = {}
    for snap in snapshots:
        sub = bets[bets["snapshot"] == snap]
        s = _summarize(sub)
        by_snap[snap] = s
        print(f"  [{snap:<9}] n={s['n']:<3} W/L={s['wins']}/{s['n']-s['wins']:<3}"
              f" stake=${s['stake']:>7.2f}  pnl=${s['pnl']:+7.2f}"
              f"  pnl/$={s['ppd']:+.4f}  Sharpe={s['sharpe']:+.2f}"
              f"  CLV n={s['n_clv']:<3} mean={s['clv_mean']:+.4f} "
              f"+rate={s['clv_pos_rate']:.0%}",
              file=sys.stderr)
    overall = _summarize(bets)
    print(f"  [overall ] n={overall['n']:<3} W/L={overall['wins']}/{overall['n']-overall['wins']:<3}"
          f" stake=${overall['stake']:>7.2f}  pnl=${overall['pnl']:+7.2f}"
          f"  pnl/$={overall['ppd']:+.4f}  Sharpe={overall['sharpe']:+.2f}"
          f"  CLV n={overall['n_clv']:<3} mean={overall['clv_mean']:+.4f} "
          f"+rate={overall['clv_pos_rate']:.0%}",
          file=sys.stderr)

    # Headline (Discord summary embed) uses the pretip snapshot if present,
    # else falls back to overall — that's the snapshot we'd actually trade.
    headline = by_snap.get("pretip") or overall
    if n_just_settled > 0:
        _discord.post("", embeds=[_discord.settle_embed(
            n_settled=int(n_just_settled), n_pending=int(n_pending),
            total_pnl=headline["pnl"], total_stake=headline["stake"],
            win_rate=headline["winrate"], sharpe=headline["sharpe"],
        )])
    return 0


if __name__ == "__main__":
    sys.exit(main())
