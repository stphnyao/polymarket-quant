#!/usr/bin/env python3
"""Settle SC2 paper trades against aligulac match results.

For each open row (outcome is null) in sc2/data/paper_trades.csv:
  1. Look up the match in matches.parquet by (p1_id, p2_id, match_date ± 2d).
  2. If found, settle from won_by_p1 + the bet's side/fill/stake.
  3. If NOT found AND the bet is >PM_FALLBACK_AGE_DAYS old, fall back
     to Polymarket resolution — read outcomePrices via gamma API.
  4. Track `settle_source` per row ("aligulac" or "pm_resolution").

Mirrors tennis/scripts/settle_paper.py — both have the PM-resolution
fallback for upstream-lag situations.

Run:
    python3 sc2/scripts/settle_paper.py
    python3 sc2/scripts/settle_paper.py --dry-run
    python3 sc2/scripts/settle_paper.py --no-discord
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import unicodedata
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import requests

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data" / "historical"
PAPER_CSV = ROOT / "data" / "paper_trades.csv"
MATCHES_PARQUET = DATA / "matches.parquet"
LOG_PATH = DATA / "settle_paper.log"

DATE_TOLERANCE_DAYS = 2
PM_FALLBACK_AGE_DAYS = 2
GAMMA_EVENT_URL = "https://gamma-api.polymarket.com/events"
TIMEOUT = 15


def log(msg: str) -> None:
    line = f"{datetime.now(timezone.utc).isoformat(timespec='seconds')} {msg}"
    print(line, flush=True)
    with LOG_PATH.open("a") as f:
        f.write(line + "\n")


def _norm(s) -> str:
    if s is None: return ""
    s = unicodedata.normalize("NFKD", str(s))
    s = "".join(c for c in s if not unicodedata.combining(c))
    return "".join(c.lower() for c in s if c.isalnum())


def _fetch_pm_event(slug: str) -> dict | None:
    if not slug:
        return None
    for closed in ("true", "false"):
        try:
            r = requests.get(GAMMA_EVENT_URL,
                                params={"slug": slug, "closed": closed},
                                timeout=TIMEOUT)
            if not r.ok:
                continue
            data = r.json()
            if isinstance(data, list) and data:
                return data[0]
        except Exception:
            continue
    return None


def _pm_match_winner(event: dict, p1_name: str, p2_name: str) -> int | None:
    """Return 1 if p1 won (per outcomePrices), 0 if p2 won, None if can't
    resolve. Matches by normalized name across the event's markets — the
    match-winner market is the one with outcomes == [p1_name, p2_name]."""
    if not event.get("closed"):
        return None
    p1_n, p2_n = _norm(p1_name), _norm(p2_name)
    for m in (event.get("markets") or []):
        if str(m.get("umaResolutionStatus", "")).lower() != "resolved":
            continue
        outs = m.get("outcomes")
        prices = m.get("outcomePrices")
        if isinstance(outs, str):
            try: outs = json.loads(outs)
            except Exception: continue
        if isinstance(prices, str):
            try: prices = json.loads(prices)
            except Exception: continue
        if not (isinstance(outs, list) and isinstance(prices, list)
                  and len(outs) == 2 and len(prices) == 2):
            continue
        a, b = _norm(outs[0]), _norm(outs[1])
        if {p1_n, p2_n} != {a, b}:
            continue
        p1_idx = 0 if a == p1_n else 1
        try:
            return 1 if float(prices[p1_idx]) >= 0.99 else 0
        except (TypeError, ValueError):
            continue
    return None


def settle_one(row: dict, matches: pd.DataFrame) -> dict | None:
    try:
        p1_id = int(row["p1_id"])
        p2_id = int(row["p2_id"])
        target = pd.to_datetime(row["match_date"])
        stake = float(row["stake"])
        fill = float(row["fill"]) if pd.notna(row.get("fill")) else None
    except (ValueError, TypeError):
        return None

    decision = str(row.get("decision", "")).upper()
    side = row.get("side")

    # Primary: aligulac match lookup
    lo = target - pd.Timedelta(days=DATE_TOLERANCE_DAYS)
    hi = target + pd.Timedelta(days=DATE_TOLERANCE_DAYS)
    cand = matches[
        (matches.p1_id == p1_id) & (matches.p2_id == p2_id)
        & (matches.match_date >= lo) & (matches.match_date <= hi)
    ]
    won_by_p1 = None
    source = None
    settled_match_id = None
    if not cand.empty:
        cand = cand.copy()
        cand["abs_dt"] = (cand.match_date - target).abs()
        best = cand.sort_values("abs_dt").iloc[0]
        won_by_p1 = int(best.won_by_p1)
        settled_match_id = int(best.match_id)
        source = "aligulac"
    else:
        # PM-resolution fallback for old pending bets
        age_days = (pd.Timestamp.now() - target).days
        if age_days < PM_FALLBACK_AGE_DAYS:
            return None
        slug = str(row.get("pm_event_slug") or "")
        if not slug:
            return None
        ev = _fetch_pm_event(slug)
        if ev is None:
            return None
        won_by_p1 = _pm_match_winner(
            ev, row.get("pm_outcome_p1"), row.get("pm_outcome_p2"))
        if won_by_p1 is None:
            return None
        settled_match_id = f"pm:{slug}"
        source = "pm_resolution"

    if decision == "BET" and fill is not None and fill > 0:
        if side == "p1":
            won = won_by_p1
        elif side == "p2":
            won = 1 - won_by_p1
        else:
            return None
        if won:
            pnl = stake * (1.0 / max(fill, 1e-3) - 1.0)
        else:
            pnl = -stake
        outcome = "W" if won else "L"
    else:
        # PASS — no PnL, but still mark as settled for record-keeping
        pnl = 0.0
        outcome = "PASS"

    out = dict(row)
    out["outcome"] = outcome
    out["pnl"] = round(pnl, 4)
    out["settled_at"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
    out["settled_match_id"] = settled_match_id
    out["settle_source"] = source
    return out


def discord_post(content: str, embeds: list | None = None) -> None:
    webhook = os.environ.get("SC2_DISCORD_WEBHOOK", "").strip()
    if not webhook:
        return
    try:
        body = {"content": content[:2000]}
        if embeds: body["embeds"] = embeds[:10]
        requests.post(webhook, json=body, timeout=10)
    except Exception as exc:
        log(f"  discord post failed: {exc}")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--no-discord", action="store_true")
    args = ap.parse_args()

    log("=== settle_paper START ===")
    if not PAPER_CSV.exists():
        log("  no paper_trades.csv; nothing to settle")
        return 0

    # Load .env so Discord webhook is available (no-op if not present)
    env_path = ROOT / ".env"
    if env_path.exists():
        for line in env_path.read_text().splitlines():
            if "=" in line and not line.startswith("#"):
                k, v = line.split("=", 1)
                os.environ.setdefault(k.strip(), v.strip())

    df = pd.read_csv(PAPER_CSV)
    log(f"  paper_trades.csv: {len(df)} rows")

    # Ensure columns exist + object dtype for string assignments
    for col in ("outcome", "settled_at", "settled_match_id", "settle_source"):
        if col not in df.columns:
            df[col] = pd.NA
        df[col] = df[col].astype(object)
    if "pnl" not in df.columns:
        df["pnl"] = pd.NA

    open_mask = df["outcome"].isna() | (df["outcome"].astype(str) == "")
    open_df = df[open_mask].copy()
    log(f"  open (unsettled): {len(open_df)}")
    if open_df.empty:
        log("  nothing to settle"); log("=== settle_paper DONE ===")
        return 0

    matches = pd.read_parquet(MATCHES_PARQUET)
    matches["match_date"] = pd.to_datetime(matches["date"])
    matches = matches[["p1_id", "p2_id", "match_date", "won_by_p1",
                          "match_id"]]

    newly_settled = []
    for idx, row in open_df.iterrows():
        updated = settle_one(row.to_dict(), matches)
        if updated is None:
            continue
        for k, v in updated.items():
            df.at[idx, k] = v
        newly_settled.append(updated)

    n_aligulac = sum(1 for r in newly_settled
                          if r.get("settle_source") == "aligulac")
    n_pm = sum(1 for r in newly_settled
                  if r.get("settle_source") == "pm_resolution")
    bets = [r for r in newly_settled if r["outcome"] in ("W", "L")]
    wins = sum(1 for r in bets if r["outcome"] == "W")
    losses = sum(1 for r in bets if r["outcome"] == "L")
    pnl = sum(float(r["pnl"] or 0) for r in bets)
    staked = sum(float(r.get("stake") or 0) for r in bets)
    log(f"  settled {len(newly_settled)} rows "
        f"(aligulac={n_aligulac}, pm_resolution={n_pm})")
    log(f"  BETs settled: {len(bets)}  W={wins} L={losses}  "
        f"PnL=${pnl:+.2f} on ${staked:.2f} staked")

    # Mark any past PASS rows as outcome="PASS" (PASS rows for future
    # matches stay empty until the match plays). See shared/csv_schema.py.
    sys.path.insert(0, "/opt/shared")
    try:
        from csv_schema import mark_pass_rows  # type: ignore
        n_pass = mark_pass_rows(df, date_col="match_date")
        if n_pass:
            log(f"  marked {n_pass} past PASS rows as outcome='PASS'")
    except Exception as exc:
        log(f"  WARN: mark_pass_rows failed: {exc}")

    if not args.dry_run and (newly_settled or "n_pass" in dir()):
        df.to_csv(PAPER_CSV, index=False)
        log(f"  wrote {PAPER_CSV.name}")

    if bets and not args.no_discord:
        embeds = []
        for r in bets[:10]:
            color = 0x2ecc71 if r["outcome"] == "W" else 0xe74c3c
            side = r.get("side") or "?"
            pick_name = (r["pm_outcome_p1"] if side == "p1"
                            else r["pm_outcome_p2"])
            opp_name = (r["pm_outcome_p2"] if side == "p1"
                           else r["pm_outcome_p1"])
            pick_race = (r.get("p1_main_race") if side == "p1"
                            else r.get("p2_main_race")) or "?"
            opp_race = (r.get("p2_main_race") if side == "p1"
                           else r.get("p1_main_race")) or "?"
            stake = float(r.get("stake") or 0)
            fill = float(r.get("fill") or 0)
            pnl_v = float(r.get("pnl") or 0)
            roi = (pnl_v / stake * 100) if stake > 0 else 0.0
            p_blend = float(r.get("p_blend_p1") or 0)
            p_my = p_blend if side == "p1" else (1 - p_blend)
            p_pm_raw = float(r.get("p_pm_p1") or 0)
            p_pm_pick = p_pm_raw if side == "p1" else (1 - p_pm_raw)
            source = r.get("settle_source") or "?"
            slug = r.get("pm_event_slug") or ""

            embeds.append({
                "title": f"[{r['outcome']}] {pick_name} ({pick_race}) "
                           f"vs {opp_name} ({opp_race})",
                "url": (f"https://polymarket.com/event/{slug}"
                          if slug else None),
                "description": (
                    f"**{'WIN' if r['outcome']=='W' else 'LOSS'}**  "
                    f"PnL **${pnl_v:+.2f}** on ${stake:.2f} stake "
                    f"(ROI {roi:+.1f}%)\n"
                    f"matchup: **{pick_race}v{opp_race}**  ·  "
                    f"source: {source}"
                ),
                "color": color,
                "fields": [
                    {"name": "Pick", "inline": True,
                      "value": f"{pick_name} ({pick_race})"},
                    {"name": "Stake", "inline": True,
                      "value": f"${stake:.2f}"},
                    {"name": "Fill", "inline": True,
                      "value": f"${fill:.2f}"},
                    {"name": "Model P(pick)", "inline": True,
                      "value": f"{p_my*100:.1f}%"},
                    {"name": "Market mid P(pick)", "inline": True,
                      "value": f"{p_pm_pick*100:.1f}%"},
                    {"name": "PnL", "inline": True,
                      "value": f"${pnl_v:+.2f}"},
                ],
            })
        # Slate summary header
        pnl_pct = (pnl / staked * 100) if staked > 0 else 0.0
        summary = (f"[paper-sc2] settled **{len(bets)} BET(s)** — "
                     f"**{wins}W / {losses}L**  ·  "
                     f"PnL **${pnl:+.2f}** on ${staked:.2f} staked "
                     f"({pnl_pct:+.1f}% PnL/$)  ·  "
                     f"sources: aligulac={n_aligulac}, pm={n_pm}")
        discord_post(summary, embeds)

    log("=== settle_paper DONE ===")
    return 0


if __name__ == "__main__":
    sys.exit(main())
