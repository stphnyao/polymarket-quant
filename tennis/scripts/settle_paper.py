#!/usr/bin/env python3
"""Settle paper-trade tennis bets against Sackmann match results.

For each open paper_trade row (where outcome is null):
  1. Look up the match in matches.parquet by (tour, p1_id, p2_id, match_date ± 2d)
  2. If found, take won_by_p1 to determine winner
  3. Compute PnL based on side, fill, stake
  4. Update CSV row with outcome + pnl

Assumes refresh_local.sh has run before us (pulled latest Sackmann data
and rebuilt matches.parquet).

Usage:
    python3 tennis/scripts/settle_paper.py
    python3 tennis/scripts/settle_paper.py --no-discord
    python3 tennis/scripts/settle_paper.py --dry-run
"""

from __future__ import annotations

import argparse
import os
import sys
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
import requests

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data" / "historical"
PAPER_CSV = ROOT / "data" / "paper_trades.csv"
LOG_PATH = DATA / "settle_paper.log"

DATE_TOLERANCE_DAYS = 3  # ± window for match-date matching
# When Sackmann lags (he batches updates near Slam endings), pending bets
# older than this many days fall back to Polymarket resolution — the
# market closes at outcomePrices=["1","0"] / ["0","1"] once UMA reports.
PM_FALLBACK_AGE_DAYS = 2
GAMMA_EVENT_URL = "https://gamma-api.polymarket.com/events"


def log(msg: str) -> None:
    line = f"{datetime.now(timezone.utc).isoformat(timespec='seconds')} {msg}"
    print(line, flush=True)
    with LOG_PATH.open("a") as f:
        f.write(line + "\n")


def _norm_name(s: str) -> str:
    """Loose name match: lowercase, strip diacritics + non-alpha."""
    import unicodedata
    s = unicodedata.normalize("NFKD", str(s))
    s = "".join(c for c in s if not unicodedata.combining(c))
    return "".join(c for c in s.lower() if c.isalpha())


def _pm_match_winner(event: dict, p1_name: str,
                       p2_name: str) -> int | None:
    """Find the winner-market in a Gamma event payload. Return 1 if p1 won,
    0 if p2 won, None if we can't resolve (market still open, name mismatch,
    multi-market ambiguity)."""
    if not event.get("closed"):
        return None
    # The match-winner market normally has the same slug as the event AND
    # outcomes that match p1/p2 names. Other markets (sets, totals, props)
    # have outcomes like ["Over","Under"] or ["Yes","No"] — those we skip.
    p1_norm = _norm_name(p1_name)
    p2_norm = _norm_name(p2_name)
    import json as _json
    for m in event.get("markets", []):
        if str(m.get("umaResolutionStatus", "")).lower() != "resolved":
            continue
        outs = m.get("outcomes")
        prices = m.get("outcomePrices")
        if isinstance(outs, str):
            try: outs = _json.loads(outs)
            except Exception: continue
        if isinstance(prices, str):
            try: prices = _json.loads(prices)
            except Exception: continue
        if not (isinstance(outs, list) and isinstance(prices, list)
                  and len(outs) == 2 and len(prices) == 2):
            continue
        a, b = _norm_name(outs[0]), _norm_name(outs[1])
        if {p1_norm, p2_norm} != {a, b}:
            continue
        # Must be exact two-name match — order may be (p1,p2) or (p2,p1).
        p1_idx = 0 if a == p1_norm else 1
        try:
            p1_price = float(prices[p1_idx])
        except (TypeError, ValueError):
            continue
        return 1 if p1_price >= 0.99 else 0
    return None


def _fetch_pm_event(slug: str) -> dict | None:
    """Fetch a single Gamma event by slug. Returns the event dict or None.
    Searches both closed=true and closed=false to handle in-progress
    settlement delay."""
    if not slug:
        return None
    for closed in ("true", "false"):
        try:
            r = requests.get(GAMMA_EVENT_URL,
                                params={"slug": slug, "closed": closed},
                                timeout=10)
            if not r.ok:
                continue
            data = r.json()
            if isinstance(data, list) and data:
                return data[0]
        except Exception:
            continue
    return None


def discord_post(content: str, embeds: list[dict] | None = None) -> None:
    webhook = os.environ.get("TENNIS_CLAY_DISCORD_WEBHOOK", "").strip()
    if not webhook:
        return
    body = {"content": f"[paper-tennis] {content}"[:2000]}
    if embeds:
        body["embeds"] = embeds[:10]
    try:
        r = requests.post(webhook, json=body, timeout=10)
        if not r.ok:
            log(f"  discord {r.status_code}: {r.text[:200]}")
    except Exception as exc:
        log(f"  discord post failed: {exc}")


def settle_one(row: dict, matches: pd.DataFrame) -> dict | None:
    """Find the Sackmann match for this paper trade. Return updated row
    (with outcome + pnl) or None if not yet settled."""
    tour = row["tour"]
    try:
        p1_id = int(row["p1_id"])
        p2_id = int(row["p2_id"])
    except (ValueError, TypeError):
        return None
    try:
        target = pd.to_datetime(row["match_date"])
    except Exception:
        return None
    lo = target - pd.Timedelta(days=DATE_TOLERANCE_DAYS)
    hi = target + pd.Timedelta(days=DATE_TOLERANCE_DAYS)
    cand = matches[
        (matches.tour == tour)
        & (matches.p1_id == p1_id)
        & (matches.p2_id == p2_id)
        & (matches.match_date >= lo)
        & (matches.match_date <= hi)
    ]

    side = row["side"]
    decision = row["decision"]
    try:
        stake = float(row["stake"])
        fill = float(row["fill"])
    except (ValueError, TypeError):
        return None

    if not cand.empty:
        # Pick closest by date
        cand = cand.copy()
        cand["abs_dt"] = (cand.match_date - target).abs()
        best = cand.sort_values("abs_dt").iloc[0]
        won_by_p1 = int(best.won_by_p1)
        settled_id = best.match_id
        score = best.score
        source = "sackmann"
    else:
        # PM-resolution fallback for old pending bets when Sackmann lags
        # (his repo batches updates between Slams). Only fires once the
        # match is more than PM_FALLBACK_AGE_DAYS days old to avoid racing
        # the Sackmann path on day-of resolution.
        age_days = (pd.Timestamp.now() - target).days
        if age_days < PM_FALLBACK_AGE_DAYS:
            return None
        slug = str(row.get("pm_event_slug") or "").strip()
        if not slug:
            return None
        event = _fetch_pm_event(slug)
        if event is None:
            return None
        p1_name = str(row.get("p1_name") or "")
        p2_name = str(row.get("p2_name") or "")
        won_by_p1 = _pm_match_winner(event, p1_name, p2_name)
        if won_by_p1 is None:
            return None
        settled_id = f"pm:{slug}"
        score = None
        source = "pm_resolution"

    if decision == "BET":
        if side == "p1":
            won = won_by_p1
        else:
            won = 1 - won_by_p1
        if won:
            pnl = stake * (1.0 / max(fill, 1e-3) - 1.0)
        else:
            pnl = -stake
    else:
        pnl = 0.0
        won = won_by_p1 if side == "p1" else (1 - won_by_p1)

    out = dict(row)
    out["outcome"] = "W" if won else "L"
    out["pnl"] = f"{pnl:.4f}"
    out["settled_match_id"] = settled_id
    out["sack_score"] = score
    out["settle_source"] = source
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--no-discord", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    log(f"=== settle_paper START ===")
    if not PAPER_CSV.exists():
        log("no paper_trades.csv — nothing to settle")
        return 0

    df = pd.read_csv(PAPER_CSV)
    log(f"loaded {len(df)} paper-trade rows")
    # Cast string-typed columns to object so we can assign W/L/PEND values
    # without pandas LossySetitemError when columns start as all-NaN float64.
    # (Bug class shared with lol/scripts/settle_paper.py — fixed 2026-05-12
    # after first-time-settle crashes confirmed reproducible.)
    # NB: settle_one() returns pnl as a formatted STRING (f"{pnl:.4f}"), so
    # pnl column also needs object dtype — caught by tennis/tests/.
    # Ensure settle_source column exists + has object dtype before assignment
    # (introduced 2026-05-17 — tracks whether a row was settled from Sackmann
    # or via the PM-resolution fallback).
    if "settle_source" not in df.columns:
        df["settle_source"] = pd.Series([pd.NA] * len(df), dtype=object)
    for col in ("outcome", "pnl", "settled_at", "settled_match_id", "score",
                  "settle_source"):
        if col in df.columns:
            df[col] = df[col].astype(object)
    open_mask = df["outcome"].isna()
    open_df = df[open_mask].copy()
    log(f"  open (unsettled): {len(open_df)}")
    if open_df.empty:
        log("  nothing to settle")
        return 0

    matches = pd.read_parquet(DATA / "matches.parquet")
    matches = matches[["tour", "p1_id", "p2_id", "match_date", "won_by_p1",
                        "match_id", "score"]]

    newly_settled = []
    bet_pnl_clay = []  # WTA Clay BETs only for the Discord summary
    for i, row in open_df.iterrows():
        updated = settle_one(row, matches)
        if not updated:
            continue
        for k, v in updated.items():
            df.at[i, k] = v
        newly_settled.append(updated)
        if updated["decision"] == "BET" \
                and updated["tour"] == "wta" \
                and updated["surface"] == "Clay":
            bet_pnl_clay.append(updated)

    n_sack = sum(1 for r in newly_settled
                     if r.get("settle_source") == "sackmann")
    n_pm = sum(1 for r in newly_settled
                  if r.get("settle_source") == "pm_resolution")
    log(f"newly settled: {len(newly_settled)} "
        f"(sackmann={n_sack}, pm_resolution={n_pm})")
    bets = [r for r in newly_settled if r["decision"] == "BET"]
    wins = sum(1 for r in bets if r["outcome"] == "W")
    losses = sum(1 for r in bets if r["outcome"] == "L")
    total_pnl = sum(float(r["pnl"] or 0) for r in bets)
    total_staked = sum(float(r["stake"] or 0) for r in bets)
    log(f"  BETs settled: {len(bets)}  W={wins}  L={losses}  "
        f"total_PnL=${total_pnl:+.2f}  total_staked=${total_staked:.2f}")

    # Mark any past PASS rows as outcome="PASS" so they don't accumulate
    # in the "pending" count. See shared/csv_schema.py.
    sys.path.insert(0, "/opt/shared")
    try:
        from csv_schema import mark_pass_rows  # type: ignore
        n_pass = mark_pass_rows(df, date_col="match_date")
        if n_pass:
            log(f"  marked {n_pass} past PASS rows as outcome='PASS'")
    except Exception as exc:
        log(f"  WARN: mark_pass_rows failed: {exc}")

    # Save updated CSV
    if not args.dry_run:
        df.to_csv(PAPER_CSV, index=False)
        log(f"  wrote {PAPER_CSV}")

    # Discord summary: WTA Clay only
    if bet_pnl_clay and not args.no_discord:
        wins_c = sum(1 for r in bet_pnl_clay if r["outcome"] == "W")
        losses_c = sum(1 for r in bet_pnl_clay if r["outcome"] == "L")
        pnl_c = sum(float(r["pnl"] or 0) for r in bet_pnl_clay)
        staked_c = sum(float(r["stake"] or 0) for r in bet_pnl_clay)
        # Build embed for each settlement
        embeds = []
        for r in bet_pnl_clay[:10]:
            color = 0x2ecc71 if r["outcome"] == "W" else 0xe74c3c
            pnl = float(r["pnl"])
            embeds.append({
                "title": f"[settled] {r['outcome']}  "
                          f"{r['p1_name']} vs {r['p2_name']}",
                "description": f"{r['tournament_pm']}  •  side={r['side']}  "
                                 f"stake=${float(r['stake']):.2f}  pnl=${pnl:+.2f}",
                "color": color,
            })
        summary = (f"settled {len(bet_pnl_clay)} WTA Clay BET(s) — "
                     f"{wins_c}W/{losses_c}L  PnL ${pnl_c:+.2f} "
                     f"on ${staked_c:.2f} staked")
        discord_post(summary, embeds)

    log("=== settle_paper DONE ===")
    return 0


if __name__ == "__main__":
    sys.exit(main())
