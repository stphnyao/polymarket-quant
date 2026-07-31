#!/usr/bin/env python3
"""D12 live-trade PM-AWARE settler. Replaces the gamePk-based d12_live_settle.

WHY: The original d12_live_settle.py queried MLB Stats API by `gamePk`
to decide W/L, then computed PnL from the bet's recorded `price` and
`size`. This works in the simple case but BREAKS whenever Polymarket
resolves the market differently than MLB Stats API thinks it should.

The specific failure that exposed this on 2026-05-24:
  - DET@BAL was a doubleheader; PM created ONE market for the date.
  - PM resolved on Game 1 (gamePk 824839, BAL 5-3 → BAL won).
  - Our autotrader logged gamePk 824840 (Game 2, DET 4-1) — the game
    happening when the bet fired.
  - d12_live_settle queried MLB for 824840 → DET won → marked W
    and credited +$99 to the CSV.
  - PM never paid us. Wallet was $99 short of what the CSV claimed.

FIX: query PM directly for each token's resolution.

  gamma-api.polymarket.com/markets?clob_token_ids={token}&closed=true
  → returns the market with outcomePrices = ["0", "1"] or ["1", "0"]
  matching the outcomes array. Our token is one of the two clobTokenIds
  in the market; find its index, read its outcomePrices value, that's
  the redemption per share (1.0 = won, 0.0 = lost).

This is the SOURCE OF TRUTH for our wallet. Whatever MLB Stats API
says is informational only.

Sanity check: after PM-based settlement, we still query MLB by gamePk
and LOG if the MLB result disagrees with PM. This surfaces
doubleheaders, postponed-then-makeup mappings, or any other PM
resolution quirk without breaking the settle.
"""
from __future__ import annotations

import csv
import json
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
import requests

LIVE_CSV = "/opt/paper-mlb/data/d12_live_trades.csv"
WEBHOOK = os.environ.get("MLB_LIVE_DISCORD_WEBHOOK", "")
GAMMA_URL = "https://gamma-api.polymarket.com/markets"


def discord_post(title: str, description: str, color: int) -> None:
    if not WEBHOOK:
        return
    body = {"embeds": [{"title": title[:256],
                                  "description": description[:4000],
                                  "color": color}]}
    try:
        r = requests.post(WEBHOOK, json=body, timeout=10)
        if not r.ok:
            print(f"[discord] {r.status_code}: {r.text[:200]}",
                  file=sys.stderr)
    except Exception as exc:
        print(f"[discord] post failed: {exc}", file=sys.stderr)


def resolve_token(token_id: str) -> dict | None:
    """Look up a token's PM resolution. Returns dict or None.

    Returned dict keys:
      status:  'won' | 'lost' | 'unresolved' | 'notfound'
      payout:  1.0 if won, 0.0 if lost, None if unresolved
      question: market question for sanity
      outcomes: outcomes list
    """
    try:
        r = requests.get(GAMMA_URL,
                                params={"clob_token_ids": token_id,
                                              "closed": "true"},
                                timeout=15)
        if not r.ok:
            return None
        data = r.json()
        if not isinstance(data, list) or not data:
            # Try without closed=true (still tradeable)
            r2 = requests.get(GAMMA_URL,
                                          params={"clob_token_ids": token_id},
                                          timeout=15)
            if not r2.ok or not isinstance(r2.json(), list) or not r2.json():
                return {"status": "notfound", "payout": None,
                              "question": "", "outcomes": []}
            data = r2.json()
        m = data[0]
        ops = m.get("outcomePrices")
        outs = m.get("outcomes")
        toks = m.get("clobTokenIds")
        for k in ("outcomePrices", "outcomes", "clobTokenIds"):
            v = m.get(k)
            if isinstance(v, str):
                try:
                    parsed = json.loads(v)
                except Exception:
                    parsed = v
                if k == "outcomePrices": ops = parsed
                elif k == "outcomes": outs = parsed
                elif k == "clobTokenIds": toks = parsed
        if not toks or not ops:
            return {"status": "unresolved", "payout": None,
                          "question": m.get("question") or "",
                          "outcomes": outs or []}
        # Find our token's index
        toks_str = [str(t) for t in toks]
        if token_id not in toks_str:
            return None
        idx = toks_str.index(token_id)
        try:
            pay = float(ops[idx])
        except Exception:
            return None
        if pay == 1.0:
            status = "won"
        elif pay == 0.0:
            status = "lost"
        else:
            status = "unresolved"
        return {"status": status, "payout": pay,
                      "question": m.get("question") or "",
                      "outcomes": outs or []}
    except Exception as exc:
        print(f"  PM lookup failed for ...{token_id[-12:]}: {exc}",
                  file=sys.stderr)
        return None


def cross_check_mlb(gpk: int, side: str) -> str | None:
    """Sanity-check: what does MLB Stats API think the outcome was?
    Returns 'W' / 'L' from the BET-side perspective, or None if not
    reachable."""
    try:
        r = requests.get(
            f"https://statsapi.mlb.com/api/v1.1/game/{gpk}/feed/live",
            timeout=10)
        if not r.ok:
            return None
        j = r.json()
        ls = (j.get("liveData") or {}).get("linescore") or {}
        teams = ls.get("teams") or {}
        hr = (teams.get("home") or {}).get("runs")
        ar = (teams.get("away") or {}).get("runs")
        if hr is None or ar is None:
            return None
        home_won = hr > ar
        if side == "home":
            return "W" if home_won else "L"
        return "W" if not home_won else "L"
    except Exception:
        return None


def main() -> int:
    if not Path(LIVE_CSV).exists():
        print(f"[d12_live_pm_settle] no live ledger at {LIVE_CSV}",
                  file=sys.stderr)
        return 0
    live = pd.read_csv(LIVE_CSV)
    if not len(live):
        return 0

    for col in ("outcome", "pnl_usd", "paper_match_ts"):
        if col not in live.columns:
            live[col] = ""
        live[col] = live[col].astype(object)

    newly_settled: list[dict] = []
    mismatches: list[dict] = []

    for i, row in live.iterrows():
        err_val = row.get("error")
        err_str = ("" if err_val is None
                          or (isinstance(err_val, float) and pd.isna(err_val))
                          else str(err_val).strip())
        if err_str:
            continue
        cur_out = str(row.get("outcome", "")).strip()
        if cur_out in ("W", "L"):
            continue   # already settled (or manually-corrected)
        tok = str(row["token_id"]).split(".")[0]
        if not tok or tok in ("nan", ""):
            continue

        res = resolve_token(tok)
        if not res or res["status"] == "notfound":
            print(f"  {row['matchup']:<10} {row['side']:<5}: "
                      f"PM resolution NOT FOUND (token "
                      f"...{tok[-12:]})", file=sys.stderr)
            continue
        if res["status"] == "unresolved":
            continue   # market still open

        pm_outcome = "W" if res["status"] == "won" else "L"
        price = float(row["price"])
        size = float(row["size"])
        notional = float(row["notional_usd"])
        if pm_outcome == "W":
            pnl = round((1.00 - price) * size, 4)
        else:
            pnl = round(-notional, 4)
        live.at[i, "outcome"] = pm_outcome
        live.at[i, "pnl_usd"] = pnl
        live.at[i, "paper_match_ts"] = datetime.now(timezone.utc).isoformat(
            timespec="seconds")

        # Sanity-check against MLB API
        try:
            gpk = int(row["gamePk"])
        except Exception:
            gpk = 0
        mlb_outcome = cross_check_mlb(gpk, row["side"]) if gpk else None
        if mlb_outcome and mlb_outcome != pm_outcome:
            print(f"  ⚠ {row['matchup']:<10} {row['side']:<5}: "
                      f"PM={pm_outcome} but MLB API says {mlb_outcome} "
                      f"(gpk={gpk}) — DOUBLEHEADER / postponement risk",
                      file=sys.stderr)
            mismatches.append({
                "matchup": row["matchup"], "side": row["side"],
                "gamePk": gpk, "pm_outcome": pm_outcome,
                "mlb_outcome": mlb_outcome, "pnl_pm": pnl,
            })

        newly_settled.append({
            "matchup": row["matchup"], "side": row["side"],
            "outcome": pm_outcome, "pnl": pnl, "price": price,
            "size": int(size), "notional": notional,
            "pm_question": res["question"][:80],
        })

    if newly_settled:
        live.to_csv(LIVE_CSV, index=False)
        print(f"[d12_live_pm_settle] settled "
                  f"{len(newly_settled)} positions via PM",
                  file=sys.stderr)
        if mismatches:
            print(f"[d12_live_pm_settle] {len(mismatches)} PM/MLB MISMATCHES "
                      f"— investigate", file=sys.stderr)

        # Per-position Discord embed
        for r in newly_settled:
            won = r["outcome"] == "W"
            emoji = "✅" if won else "❌"
            color = 0x2ecc71 if won else 0xe74c3c
            verb = "WON" if won else "LOST"
            discord_post(
                title=f"{emoji} MLB-D12 · {r['matchup']} "
                          f"{str(r['side']).upper()} {verb} (PM-resolved)",
                description=(
                    f"`{r['size']} × ${r['price']:.2f} = "
                    f"${r['notional']:.2f}` position → "
                    f"token redeems at "
                    f"`${1.00 if won else 0.00:.2f}`\n"
                    f"**PnL: ${r['pnl']:+.2f}**  "
                    f"(`{((r['pnl']/r['notional'])*100):+.0f}%`)\n"
                    f"market: `{r['pm_question'][:60]}`"),
                color=color)
            time.sleep(0.15)

        # Run-summary
        if mismatches:
            desc = "\n".join(
                f"• {m['matchup']} {m['side']} — PM={m['pm_outcome']} "
                f"MLB={m['mlb_outcome']} (gpk {m['gamePk']})"
                for m in mismatches[:10])
            discord_post(
                title=f"⚠ MLB-D12 · {len(mismatches)} PM/MLB mismatches "
                          f"({datetime.now(timezone.utc).date()})",
                description=(f"PM resolution disagrees with MLB Stats API. "
                                    f"Likely doubleheader or postponement.\n\n"
                                    f"{desc}"),
                color=0xf1c40f)
    else:
        print("[d12_live_pm_settle] no new settlements",
                  file=sys.stderr)
    # How many still pending?
    still = (~live["outcome"].fillna("").isin(["W", "L"])).sum()
    err_mask = live.get("error", pd.Series([""]*len(live))).fillna("").astype(
        str).str.strip() != ""
    still = ((~live["outcome"].fillna("").isin(["W", "L"])) & ~err_mask).sum()
    print(f"[d12_live_pm_settle] still pending: {still}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
