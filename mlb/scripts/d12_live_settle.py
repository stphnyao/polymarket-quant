#!/usr/bin/env python3
"""D12 live-trade settlement tracker.

For each row in d12_live_trades.csv that doesn't yet have an outcome,
look up the matching gamePk in paper_trades.csv (which settle_paper.py
already marks with W/L). If the paper-trade row settled, compute the
realized PnL on the LIVE position:

  PnL = (1.00 − price) × size      if won (token redeems at $1.00)
  PnL = − price × size              if lost (token redeems at $0.00)
  fees are negligible (FAK BUY incurs only PM's 1% taker on the matched
  notional, already baked into the recorded `price`).

Updates d12_live_trades.csv in-place with two new columns:
  outcome    — W / L / PEND
  pnl_usd    — realized PnL on this live position
  paper_match_ts — ISO timestamp the paper-trade row settled

Posts a Discord embed for each newly-settled position via
MLB_LIVE_DISCORD_WEBHOOK. Idempotent — already-settled rows are skipped.

Run AFTER settle_paper.py via run_settle.sh, daily at ~13:05 UTC.
"""
from __future__ import annotations
import csv
import os
import sys
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

PAPER_CSV = "/opt/paper-mlb/data/paper_trades.csv"
LIVE_CSV = "/opt/paper-mlb/data/d12_live_trades.csv"
WEBHOOK = os.environ.get("MLB_LIVE_DISCORD_WEBHOOK", "")


def discord_post(title: str, description: str, color: int) -> None:
    if not WEBHOOK:
        return
    import requests
    body = {"embeds": [{
        "title": title[:256],
        "description": description[:4000],
        "color": color,
    }]}
    try:
        r = requests.post(WEBHOOK, json=body, timeout=10)
        if not r.ok:
            print(f"[discord] post {r.status_code}: {r.text[:200]}",
                  file=sys.stderr)
    except Exception as exc:
        print(f"[discord] post failed: {exc}", file=sys.stderr)


def main() -> int:
    if not Path(LIVE_CSV).exists():
        print(f"[d12_live_settle] no live ledger at {LIVE_CSV}",
              file=sys.stderr)
        return 0

    live = pd.read_csv(LIVE_CSV)
    if not len(live):
        print("[d12_live_settle] live ledger empty", file=sys.stderr)
        return 0

    paper = pd.read_csv(PAPER_CSV)
    paper = paper[paper["variant"] == "D12"].copy()
    paper["gamePk"] = pd.to_numeric(paper["gamePk"], errors="coerce")

    # Compute paper-trade outcome map: gamePk → outcome (W/L) when settled
    # (paper-trades may have multiple rows per gamePk across snapshots; the
    # outcome is the same on all — take any with outcome ∈ {W, L}).
    paper_settled = paper[paper["outcome"].isin(["W", "L"])]
    outcome_map = dict(zip(paper_settled["gamePk"].astype("Int64"),
                                  paper_settled["outcome"]))
    print(f"[d12_live_settle] paper has {len(outcome_map)} settled D12 gamePks",
          file=sys.stderr)

    # Ensure outcome + pnl_usd + paper_match_ts columns exist with safe
    # object dtype (we'll write W/L strings + floats + ISO timestamps).
    # pandas-arrow string dtype rejects mixed assignment; force `object`.
    for col in ("outcome", "pnl_usd", "paper_match_ts"):
        if col not in live.columns:
            live[col] = ""
        live[col] = live[col].astype(object)

    # Process each unsettled live row
    newly_settled: list[dict] = []
    for i, row in live.iterrows():
        # NB: empty `error` cells in the CSV become NaN, and bool(NaN) is
        # True — naive `if row.get("error"):` was skipping every row
        # (caused 8 phantom-pending positions on 2026-05-21). Explicit
        # NaN/None check fixes that.
        err_val = row.get("error")
        err_str = ("" if err_val is None
                    or (isinstance(err_val, float) and pd.isna(err_val))
                    else str(err_val).strip())
        if err_str:
            continue  # failed orders have no position to settle
        cur_outcome = str(row.get("outcome", "")).strip()
        if cur_outcome in ("W", "L"):
            continue  # already settled
        try:
            gpk = int(row["gamePk"])
        except Exception:
            continue
        if pd.isna(gpk) or gpk == 0:
            continue
        paper_outcome = outcome_map.get(gpk)
        if paper_outcome is None:
            continue   # paper not settled yet — leave PEND
        price = float(row["price"])
        size = float(row["size"])
        notional = float(row["notional_usd"])
        if paper_outcome == "W":
            pnl = round((1.00 - price) * size, 4)
        else:
            pnl = round(-notional, 4)
        live.at[i, "outcome"] = paper_outcome
        live.at[i, "pnl_usd"] = pnl
        live.at[i, "paper_match_ts"] = datetime.now(timezone.utc).isoformat(
            timespec="seconds")
        newly_settled.append({
            "matchup": row["matchup"], "side": row["side"],
            "outcome": paper_outcome, "pnl": pnl,
            "price": price, "size": int(size), "notional": notional,
            "p_my": float(row.get("p_my", float("nan"))),
        })

    if newly_settled:
        live.to_csv(LIVE_CSV, index=False)
        print(f"[d12_live_settle] settled {len(newly_settled)} live positions",
              file=sys.stderr)

        # Post a per-position Discord embed
        for r in newly_settled:
            won = r["outcome"] == "W"
            emoji = "✅" if won else "❌"
            color = 0x2ecc71 if won else 0xe74c3c
            verb = "WON" if won else "LOST"
            discord_post(
                title=f"{emoji} MLB-D12 · {r['matchup']} {str(r['side']).upper()} {verb}",
                description=(
                    f"`{r['size']} × ${r['price']:.2f} = ${r['notional']:.2f}` "
                    f"position → token redeems at "
                    f"`${1.00 if won else 0.00:.2f}`\n"
                    f"**PnL: ${r['pnl']:+.2f}**  "
                    f"(`{((r['pnl']/r['notional'])*100):+.0f}%`)\n"
                    f"`p_my={r['p_my']:.3f}` at order time"
                ),
                color=color,
            )

        # Aggregate summary if multiple settle in same run
        if len(newly_settled) > 1:
            n_w = sum(1 for r in newly_settled if r["outcome"] == "W")
            n_l = len(newly_settled) - n_w
            total_pnl = sum(r["pnl"] for r in newly_settled)
            total_stake = sum(r["notional"] for r in newly_settled)
            pnl_per_dollar = total_pnl / total_stake if total_stake > 0 else 0
            color = (0x2ecc71 if total_pnl > 0
                      else (0xe74c3c if total_pnl < 0 else 0xf1c40f))
            discord_post(
                title=f"📊 MLB-D12 · settled {len(newly_settled)} positions",
                description=(
                    f"**{n_w}W / {n_l}L**  ·  total stake "
                    f"`${total_stake:.2f}`  ·  "
                    f"**PnL ${total_pnl:+.2f}** "
                    f"(`{pnl_per_dollar*100:+.1f}%` PnL/$)\n\n"
                    + "\n".join(
                        f"{'✅' if r['outcome']=='W' else '❌'} "
                        f"{r['matchup']} {str(r['side']).upper()}: "
                        f"`${r['pnl']:+.2f}`"
                        for r in newly_settled
                    )
                ),
                color=color,
            )
    else:
        print("[d12_live_settle] no new settlements", file=sys.stderr)

    # Also report still-pending count for visibility
    n_pend = ((live["outcome"].fillna("").astype(str) == "")
              & (live["error"].fillna("").astype(str) == "")).sum()
    print(f"[d12_live_settle] still pending: {n_pend}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
