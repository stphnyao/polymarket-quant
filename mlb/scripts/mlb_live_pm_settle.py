#!/usr/bin/env python3
"""Settle MLB live-trade ledgers from Polymarket token outcomes.

This is intentionally token-first. MLB gamePk is only a cross-check because
doubleheaders and makeup mappings can make the Stats API disagree with the
market that actually redeems in the wallet.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
import requests

GAMMA_URL = "https://gamma-api.polymarket.com/markets"
WEBHOOK = os.environ.get("MLB_LIVE_DISCORD_WEBHOOK", "")


def discord_post(title: str, description: str, color: int) -> None:
    if not WEBHOOK:
        return
    try:
        requests.post(
            WEBHOOK,
            json={"embeds": [{
                "title": title[:256],
                "description": description[:4000],
                "color": color,
            }]},
            timeout=10,
        )
    except Exception as exc:
        print(f"[discord] post failed: {exc}", file=sys.stderr)


def _payload(result_value) -> dict:
    try:
        result = json.loads(str(result_value or "{}"))
    except Exception:
        return {}
    resp = result.get("resp", result)
    return resp if isinstance(resp, dict) else {}


def matched_fill(result_value) -> tuple[float, float] | None:
    resp = _payload(result_value)
    if resp.get("success") is False or resp.get("errorMsg"):
        return None
    if str(resp.get("status", "")).lower() != "matched":
        return None
    try:
        shares = float(resp.get("takingAmount"))
        paid = float(resp.get("makingAmount"))
    except Exception:
        return None
    if shares <= 0 or paid <= 0:
        return None
    return shares, paid


def _parse_json_list(value) -> list:
    if isinstance(value, list):
        return value
    try:
        parsed = json.loads(value or "[]")
    except Exception:
        parsed = []
    return parsed if isinstance(parsed, list) else []


def resolve_token(token_id: str) -> dict | None:
    try:
        r = requests.get(
            GAMMA_URL,
            params={"clob_token_ids": token_id, "closed": "true"},
            timeout=15,
        )
        if not r.ok:
            return None
        data = r.json()
        if not isinstance(data, list) or not data:
            r = requests.get(
                GAMMA_URL,
                params={"clob_token_ids": token_id},
                timeout=15,
            )
            if not r.ok:
                return None
            data = r.json()
            if not isinstance(data, list) or not data:
                return {"status": "notfound", "payout": None, "question": ""}
        market = data[0]
        toks = [str(t) for t in _parse_json_list(market.get("clobTokenIds"))]
        prices = _parse_json_list(market.get("outcomePrices"))
        if token_id not in toks or not prices:
            return {"status": "unresolved", "payout": None,
                    "question": market.get("question") or ""}
        payout = float(prices[toks.index(token_id)])
        if payout >= 0.999:
            status = "won"
        elif payout <= 0.001:
            status = "lost"
        else:
            status = "unresolved"
        return {
            "status": status,
            "payout": payout,
            "question": market.get("question") or "",
        }
    except Exception as exc:
        print(f"  PM lookup failed for ...{token_id[-12:]}: {exc}",
              file=sys.stderr)
        return None


def cross_check_mlb(gpk: int, side: str) -> str | None:
    try:
        r = requests.get(
            f"https://statsapi.mlb.com/api/v1.1/game/{gpk}/feed/live",
            timeout=10,
        )
        if not r.ok:
            return None
        feed = r.json()
        teams = ((feed.get("liveData") or {}).get("linescore") or {}).get("teams") or {}
        hr = (teams.get("home") or {}).get("runs")
        ar = (teams.get("away") or {}).get("runs")
        if hr is None or ar is None:
            return None
        home_won = hr > ar
        return "W" if ((side == "home" and home_won)
                       or (side == "away" and not home_won)) else "L"
    except Exception:
        return None


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--live-csv", required=True)
    ap.add_argument("--label", default="MLB-LIVE")
    ap.add_argument("--recalc", action="store_true",
                    help="recompute existing W/L rows from PM + fill response")
    args = ap.parse_args()

    path = Path(args.live_csv)
    if not path.exists():
        print(f"[{args.label}] no live ledger at {path}", file=sys.stderr)
        return 0
    live = pd.read_csv(path)
    if live.empty:
        print(f"[{args.label}] live ledger empty", file=sys.stderr)
        return 0
    for col in ("outcome", "pnl_usd", "paper_match_ts",
                "filled_size", "paid_usdc", "pm_question"):
        if col not in live.columns:
            live[col] = ""
        live[col] = live[col].astype(object)

    newly: list[dict] = []
    exposure_updates = 0
    mismatches: list[dict] = []
    for i, row in live.iterrows():
        err_val = row.get("error")
        err = "" if pd.isna(err_val) else str(err_val).strip()
        if err:
            continue
        cur = str(row.get("outcome", "") or "").strip()
        if cur in {"W", "L"} and not args.recalc:
            continue
        token_id = str(row.get("token_id", "")).split(".")[0]
        if not token_id or token_id in {"nan", "None"}:
            continue
        fill = matched_fill(row.get("result"))
        if fill is None:
            continue
        shares, paid = fill
        old_shares = pd.to_numeric(pd.Series([row.get("filled_size")]),
                                   errors="coerce").iloc[0]
        old_paid = pd.to_numeric(pd.Series([row.get("paid_usdc")]),
                                 errors="coerce").iloc[0]
        if pd.isna(old_shares) or pd.isna(old_paid):
            live.at[i, "filled_size"] = round(shares, 6)
            live.at[i, "paid_usdc"] = round(paid, 6)
            exposure_updates += 1
        resolved = resolve_token(token_id)
        if not resolved or resolved["status"] in {"notfound", "unresolved"}:
            continue

        payout = float(resolved["payout"])
        outcome = "W" if payout >= 0.999 else "L"
        pnl = round(shares * payout - paid, 4)
        live.at[i, "outcome"] = outcome
        live.at[i, "pnl_usd"] = pnl
        live.at[i, "paper_match_ts"] = datetime.now(timezone.utc).isoformat(
            timespec="seconds")
        live.at[i, "filled_size"] = round(shares, 6)
        live.at[i, "paid_usdc"] = round(paid, 6)
        live.at[i, "pm_question"] = resolved["question"][:160]

        try:
            gpk = int(row.get("gamePk", 0))
        except Exception:
            gpk = 0
        mlb_outcome = cross_check_mlb(gpk, str(row.get("side", ""))) if gpk else None
        if mlb_outcome and mlb_outcome != outcome:
            mismatches.append({
                "matchup": row.get("matchup", ""),
                "side": row.get("side", ""),
                "gamePk": gpk,
                "pm": outcome,
                "mlb": mlb_outcome,
                "pnl": pnl,
            })
        newly.append({
            "matchup": row.get("matchup", ""),
            "side": row.get("side", ""),
            "outcome": outcome,
            "pnl": pnl,
            "paid": paid,
            "shares": shares,
        })

    if newly or exposure_updates:
        live.to_csv(path, index=False)
    if exposure_updates:
        print(f"[{args.label}] backfilled {exposure_updates} matched "
              "open exposure row(s)", file=sys.stderr)
    if newly:
        total_pnl = sum(r["pnl"] for r in newly)
        total_paid = sum(r["paid"] for r in newly)
        n_w = sum(1 for r in newly if r["outcome"] == "W")
        print(f"[{args.label}] settled/recalculated {len(newly)} via PM: "
              f"{n_w}W/{len(newly)-n_w}L pnl=${total_pnl:+.4f} "
              f"stake=${total_paid:.4f}", file=sys.stderr)
        if mismatches:
            print(f"[{args.label}] {len(mismatches)} PM/MLB mismatches",
                  file=sys.stderr)
        discord_post(
            title=f"{args.label} settled {len(newly)} PM token position(s)",
            description=(f"{n_w}W/{len(newly)-n_w}L · "
                         f"stake `${total_paid:.2f}` · "
                         f"PnL `${total_pnl:+.2f}`"
                         + (f"\n\nPM/MLB mismatches: `{len(mismatches)}`"
                            if mismatches else "")),
            color=0x2ecc71 if total_pnl >= 0 else 0xe74c3c,
        )
    else:
        print(f"[{args.label}] no new PM settlements", file=sys.stderr)

    pending = (
        ~live["outcome"].fillna("").astype(str).isin(["W", "L"])
        & (live["error"].fillna("").astype(str).str.strip() == "")
    ).sum()
    print(f"[{args.label}] still pending/unsettled: {int(pending)}",
          file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
