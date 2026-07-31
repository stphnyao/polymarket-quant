#!/usr/bin/env python3
"""Join Polymarket events to Sackmann matches + extract pre-match midpoint.

Inputs:
  data/historical/gamma_events.json    (from fetch_polymarket.py phase 3)
  data/historical/pm_prices.json       (from fetch_polymarket.py phase 4)
  data/historical/matches.parquet      (canonical-ordered Sackmann matches)
  data/historical/atp_matches.parquet  (raw Sackmann ATP — for player_name maps)
  data/historical/wta_matches.parquet  (raw Sackmann WTA)

Output:
  data/historical/pm_features.parquet
    match_id, tour
    pm_event_slug, pm_market_slug
    pm_token_p1, pm_token_p2          (CLOB token IDs)
    pm_outcome_p1, pm_outcome_p2      (PM outcome string for each)
    pm_gst_unix                       (gameStartTime as Unix UTC seconds)
    p_pm_p1                           (lock-time midpoint for p1's YES token,
                                       computed from pm_prices.json — latest
                                       price ≤ gst, defaulting to mid-of-bid-ask
                                       from gamma entry if no price history)
    pm_volume                         (gamma volumeNum)

Match resolution strategy (no slug arithmetic; PM player-name abbreviations
are irregular):
  1. Parse PM title into {player_a_lower, player_b_lower} via 'X vs Y' regex
  2. For each Sackmann match in the same tour, build {p1_lower, p2_lower}
     normalized last names
  3. Match when sets equal AND PM gameStartTime falls within ±21 days of
     Sackmann tourney_date (tennis tournaments run up to ~14 days)
  4. If multiple Sackmann candidates per PM event, pick the one with
     smallest |gst_date − tourney_date|
  5. Determine which PM outcome maps to p1 / p2 via name-substring match
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import unicodedata
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data" / "historical"

GAMMA_PATH = DATA / "gamma_events.json"
PRICES_PATH = DATA / "pm_prices.json"
MATCHES_PATH = DATA / "matches.parquet"
OUT_PATH = DATA / "pm_features.parquet"

WINDOW_DAYS = 21


def _strip_accents(s: str) -> str:
    nfkd = unicodedata.normalize("NFKD", s)
    return "".join(c for c in nfkd if not unicodedata.combining(c))


def _normalize_name(s: str) -> str:
    if not isinstance(s, str):
        return ""
    return _strip_accents(s).lower().strip()


def _last_token(s: str) -> str:
    """Last whitespace-separated token, lowercased, accent-stripped, hyphens kept."""
    norm = _normalize_name(s)
    return norm.split()[-1] if norm else ""


_TITLE_VS = re.compile(r"(?:^|:\s*)([^:]+?)\s+vs\s+(.+?)$", re.IGNORECASE)


def _parse_title(title: str) -> tuple[str, str] | None:
    """Parse '{tournament}: {A} vs {B}' or '{A} vs {B}'."""
    if not isinstance(title, str):
        return None
    m = _TITLE_VS.search(title.strip())
    if not m:
        return None
    return m.group(1).strip(), m.group(2).strip()


def _to_unix(s: str) -> int | None:
    s = str(s).strip()
    if not s:
        return None
    if " " in s and "T" not in s:
        s = s.replace(" ", "T", 1)
    s = s.replace("Z", "+00:00")
    if s.endswith("+00"):
        s = s + ":00"
    try:
        dt = datetime.fromisoformat(s)
    except ValueError:
        return None
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return int(dt.astimezone(timezone.utc).timestamp())


def _pre_match_price(history: list, gst_unix: int) -> float | None:
    """Latest price ≤ gst_unix from /prices-history. Defaults to None."""
    if not history:
        return None
    latest = None
    for pt in history:
        try:
            t = int(pt.get("t", 0))
            p = float(pt.get("p", 0))
        except (TypeError, ValueError):
            continue
        if t <= gst_unix and (latest is None or t > latest[0]):
            latest = (t, p)
    return latest[1] if latest else None


# NOTE on no-fallback: we used to fall back to gamma's `lastTradePrice` when
# no /prices-history was cached for a token. That was a SILENT LEAK — for
# closed (resolved) markets, lastTradePrice is the post-resolution price
# (0.0 or 1.0, the actual winner), not a pre-match probability. This made
# Δρ² look spectacular (market ρ² = 0.56) while the true pre-match Δρ² is
# much smaller. Removed 2026-05-11. Only real pre-match midpoints count.


def _build_sackmann_index(matches: pd.DataFrame) -> dict:
    """Index Sackmann matches by (tour, frozenset({last_name_p1, last_name_p2}))
    → list of (match_id, tourney_date, p1_name, p2_name)."""
    idx: dict[tuple[str, frozenset], list] = {}
    p1_norms = matches["p1_name"].astype(str).map(_last_token)
    p2_norms = matches["p2_name"].astype(str).map(_last_token)
    for i, row in enumerate(matches.itertuples(index=False)):
        key = (row.tour, frozenset({p1_norms.iloc[i], p2_norms.iloc[i]}))
        idx.setdefault(key, []).append({
            "match_id": row.match_id,
            "tourney_date": row.match_date,
            "p1_name": row.p1_name, "p2_name": row.p2_name,
            "p1_id": row.p1_id, "p2_id": row.p2_id,
        })
    return idx


def build() -> pd.DataFrame:
    gm = json.loads(GAMMA_PATH.read_text())
    try:
        prices = json.loads(PRICES_PATH.read_text())
    except FileNotFoundError:
        prices = {}
        print("WARN: pm_prices.json missing — using gamma lastTradePrice fallback",
                file=sys.stderr)
    matches = pd.read_parquet(MATCHES_PATH)
    print(f"events: {len(gm)}, sackmann matches: {len(matches)}, "
            f"prices cached: {len(prices)}", file=sys.stderr)

    sack_idx = _build_sackmann_index(matches)
    print(f"sackmann (tour, lastname-pair) keys: {len(sack_idx)}", file=sys.stderr)

    rows = []
    stats = {"parsed": 0, "matched": 0, "no_match": 0,
              "ambiguous": 0, "no_price": 0,
              "title_unparseable": 0, "no_gst": 0}

    for slug, ev in gm.items():
        tour = ev.get("tour")
        m = ev.get("market") or {}
        title = ev.get("title") or ""
        gst = m.get("gameStartTime")
        gst_unix = _to_unix(gst) if gst else None
        if gst_unix is None:
            stats["no_gst"] += 1
            continue

        parsed = _parse_title(title)
        if not parsed:
            stats["title_unparseable"] += 1
            continue
        stats["parsed"] += 1
        name_a, name_b = parsed
        last_a = _last_token(name_a)
        last_b = _last_token(name_b)

        candidates = sack_idx.get((tour, frozenset({last_a, last_b})), [])
        if not candidates:
            stats["no_match"] += 1
            continue

        # Restrict to date window
        gst_date = pd.Timestamp(gst_unix, unit="s", tz="UTC").tz_localize(None)
        in_window = [c for c in candidates
                       if abs((c["tourney_date"] - gst_date).days) <= WINDOW_DAYS]
        if not in_window:
            stats["no_match"] += 1
            continue
        if len(in_window) > 1:
            # Pick closest by |Δdays|
            in_window.sort(key=lambda c: abs((c["tourney_date"] - gst_date).days))
            stats["ambiguous"] += 1
        chosen = in_window[0]
        stats["matched"] += 1

        # Determine which PM outcome → p1, p2 by last-name substring matching.
        outs = m.get("outcomes") or []
        if len(outs) != 2:
            continue
        sack_p1_last = _last_token(chosen["p1_name"])
        outs_norm = [_normalize_name(o) for o in outs]
        # Find index of the outcome that contains sack_p1_last
        if sack_p1_last in outs_norm[0]:
            idx_p1 = 0
        elif sack_p1_last in outs_norm[1]:
            idx_p1 = 1
        else:
            # Fallback: prefix-substring; if still ambiguous, skip
            continue
        idx_p2 = 1 - idx_p1
        tokens = m.get("clobTokenIds") or []
        if len(tokens) != 2:
            continue
        token_p1 = str(tokens[idx_p1])
        token_p2 = str(tokens[idx_p2])

        # Lock-time price for p1 — ONLY real CLOB pre-match history.
        # No fallback to gamma.lastTradePrice (would be post-resolution leak).
        hist_key = f"{token_p1}@{gst_unix}"
        history = prices.get(hist_key) or []
        p_pm_p1 = _pre_match_price(history, gst_unix)
        if p_pm_p1 is None:
            stats["no_price"] += 1
            continue  # skip rows with no real pre-match price

        rows.append({
            "match_id": chosen["match_id"],
            "tour": tour,
            "pm_event_slug": slug,
            "pm_market_slug": m.get("slug"),
            "pm_token_p1": token_p1,
            "pm_token_p2": token_p2,
            "pm_outcome_p1": outs[idx_p1],
            "pm_outcome_p2": outs[idx_p2],
            "pm_gst_unix": gst_unix,
            "p_pm_p1": p_pm_p1,
            "pm_volume": m.get("volumeNum"),
        })

    print(f"  stats: {stats}", file=sys.stderr)
    df = pd.DataFrame(rows)
    if len(df):
        # Dedup: prefer the row with a price over one without; among rows with
        # price, prefer earliest gst (first-listed). Multiple PM events can
        # match one Sackmann match if a tournament has duplicates (rare).
        df["has_price"] = df["p_pm_p1"].notna().astype(int)
        df = df.sort_values(["match_id", "has_price", "pm_gst_unix"],
                              ascending=[True, False, True])
        df = df.drop_duplicates("match_id", keep="first").drop(columns=["has_price"])
    return df


def main() -> int:
    argparse.ArgumentParser(description=__doc__).parse_args()
    df = build()
    df.to_parquet(OUT_PATH, index=False)
    print(f"wrote {OUT_PATH}: {len(df)} rows", file=sys.stderr)
    if len(df):
        cov = df["p_pm_p1"].notna().mean()
        print(f"  with price: {df['p_pm_p1'].notna().sum()} "
                f"({cov:.3f})", file=sys.stderr)
        print(f"  per tour: {df.groupby('tour').size().to_dict()}",
                file=sys.stderr)
        # date histogram
        date_yr_mo = pd.to_datetime(df["pm_gst_unix"], unit="s").dt.strftime("%Y-%m")
        per_mo = date_yr_mo.value_counts().sort_index()
        print(f"  per-month coverage (matched):", file=sys.stderr)
        for ym, n in per_mo.items():
            print(f"    {ym}: {n}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
