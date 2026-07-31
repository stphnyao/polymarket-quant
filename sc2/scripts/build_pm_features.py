#!/usr/bin/env python3
"""Join Polymarket events to aligulac matches and emit per-match PM features.

Reads:
  sc2/data/historical/base.parquet         — canonical match dataframe
  sc2/data/historical/gamma_events.json    — PM events + match-winner market
  sc2/data/historical/pm_prices.json       — CLOB price history per token

Writes:
  sc2/data/historical/pm_features.parquet  — keyed by match_id

The join key is (player tag, opponent tag, match_date ± 2 days):
  - PM outcomes are full player display names (e.g. ['Clem', 'Rogue']),
    which we match against aligulac p1_tag / p2_tag case-insensitively.
  - Tags are NOT unique in aligulac (different generations can share a tag),
    so we constrain by date proximity to disambiguate.
  - PM `gameStartTime` is the canonical match timestamp.

Output schema:
  match_id            aligulac match.id (FK into base/form/h2h)
  pm_event_slug       PM event slug (URL key)
  pm_market_slug      PM match-winner market slug
  pm_token_p1         CLOB token id where outcome == p1's tag
  pm_token_p2         CLOB token id where outcome == p2's tag
  pm_outcome_p1       full outcome name aligned to p1 (e.g. "Clem")
  pm_outcome_p2       full outcome name aligned to p2
  pm_gst_unix         gameStartTime as UTC unix seconds
  pm_volume_num       cumulative market volume (USD)
  p_pm_p1             pre-tip Polymarket implied prob for p1 (mid)
  pm_outcome_price_p1 resolved outcome price (0/1) for p1's token; NaN if open
  pm_resolved         1 if market is resolved (umaResolutionStatus == 'resolved')
  pm_pretip_age_min   minutes between latest pre-tip price tick and gameStartTime
"""
from __future__ import annotations

import json
import sys
import unicodedata
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data" / "historical"
BASE_PARQUET = DATA / "base.parquet"
GAMMA_JSON = DATA / "gamma_events.json"
PRICES_JSON = DATA / "pm_prices.json"
OUT_PARQUET = DATA / "pm_features.parquet"
LOG_PATH = DATA / "build_pm_features.log"

DATE_TOLERANCE_DAYS = 2


def log(msg: str) -> None:
    line = f"{datetime.now(timezone.utc).isoformat(timespec='seconds')} {msg}"
    print(line, flush=True)
    with LOG_PATH.open("a") as f:
        f.write(line + "\n")


def _norm_tag(s) -> str:
    """Aggressively normalize player tag for comparison. Lowercase,
    strip diacritics, drop non-alphanumeric. Aligulac tags + PM names
    sometimes differ in casing / punctuation ('PartinG' vs 'parting',
    'Cure' vs 'Cure ', etc.)."""
    if s is None:
        return ""
    s = unicodedata.normalize("NFKD", str(s))
    s = "".join(c for c in s if not unicodedata.combining(c))
    return "".join(c.lower() for c in s if c.isalnum())


def _to_unix(s: str) -> int:
    s = str(s).strip()
    if " " in s and "T" not in s:
        s = s.replace(" ", "T", 1)
    s = s.replace("Z", "+00:00")
    if s.endswith("+00"):
        s = s + ":00"
    dt = datetime.fromisoformat(s)
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return int(dt.astimezone(timezone.utc).timestamp())


def _pretip_price(prices: dict, token_id: str, gst_unix: int,
                     window_min: int = 65) -> tuple[float | None, int | None]:
    """Return (last mid-price at or before gst, age_in_minutes) for the
    given token from the CLOB price-history cache. (None, None) if no
    pre-tip tick exists."""
    history = prices.get(f"{token_id}@{gst_unix}", [])
    if not history:
        return None, None
    pre = [h for h in history if h.get("t", 0) <= gst_unix]
    if not pre:
        return None, None
    last = pre[-1]
    p = last.get("p")
    if p is None:
        return None, None
    age_min = int((gst_unix - last.get("t", 0)) / 60)
    return float(p), age_min


def build() -> pd.DataFrame:
    log(f"loading {BASE_PARQUET.name}")
    base = pd.read_parquet(BASE_PARQUET)
    log(f"  loaded {len(base):,} base rows")
    log(f"loading {GAMMA_JSON.name}")
    gm = json.loads(GAMMA_JSON.read_text())
    log(f"  {len(gm)} PM events")
    log(f"loading {PRICES_JSON.name}")
    prices = json.loads(PRICES_JSON.read_text())
    log(f"  {len(prices)} (token, tip) price-history entries")

    # Pre-normalize tag for fast indexed lookup
    base = base.copy()
    base["p1_tag_norm"] = base.p1_tag.apply(_norm_tag)
    base["p2_tag_norm"] = base.p2_tag.apply(_norm_tag)
    base["date_only"] = pd.to_datetime(base.date).dt.normalize()

    rows = []
    n_total = 0
    n_join_ok = 0
    n_no_outcome = 0
    n_no_gst = 0
    n_no_candidate = 0

    for slug, ev in gm.items():
        n_total += 1
        m = ev.get("market") or {}
        outs = m.get("outcomes") or []
        tokens = m.get("clobTokenIds") or []
        gst = m.get("gameStartTime")
        if len(outs) != 2 or len(tokens) != 2:
            n_no_outcome += 1; continue
        if not gst:
            n_no_gst += 1; continue
        try:
            gst_unix = _to_unix(gst)
        except Exception:
            n_no_gst += 1; continue
        gst_dt = pd.Timestamp(gst_unix, unit="s", tz="UTC").tz_convert(None)
        target_day = gst_dt.normalize()
        lo = target_day - pd.Timedelta(days=DATE_TOLERANCE_DAYS)
        hi = target_day + pd.Timedelta(days=DATE_TOLERANCE_DAYS)

        a_norm = _norm_tag(outs[0])
        b_norm = _norm_tag(outs[1])
        if not a_norm or not b_norm:
            n_no_outcome += 1; continue

        # Candidates: both orderings (p1_tag matches outs[0] AND p2 matches outs[1])
        # OR the swapped pairing. Apply date window filter first to keep the
        # cardinality of the boolean mask small.
        date_window = (base.date_only >= lo) & (base.date_only <= hi)
        sub = base[date_window]
        m1 = (sub.p1_tag_norm == a_norm) & (sub.p2_tag_norm == b_norm)
        m2 = (sub.p1_tag_norm == b_norm) & (sub.p2_tag_norm == a_norm)
        cand = sub[m1 | m2].copy()
        if cand.empty:
            n_no_candidate += 1; continue

        # Pick closest by date (then by match_id for stability)
        cand["abs_dt"] = (cand.date - gst_dt).abs()
        cand = cand.sort_values(["abs_dt", "match_id"])
        best = cand.iloc[0]

        # Align tokens / outcomes to canonical p1/p2 (lower-id first per base)
        if best.p1_tag_norm == a_norm:
            outcome_p1, outcome_p2 = outs[0], outs[1]
            token_p1, token_p2 = str(tokens[0]), str(tokens[1])
            idx_p1 = 0
        else:
            outcome_p1, outcome_p2 = outs[1], outs[0]
            token_p1, token_p2 = str(tokens[1]), str(tokens[0])
            idx_p1 = 1

        # Pre-tip price (mid) on p1's token. PM price IS the implied prob
        # (token resolves to $1 if that player wins, so price ≈ P(win)).
        p_pm_p1, pretip_age = _pretip_price(prices, token_p1, gst_unix)

        # Resolution
        outcome_prices = m.get("outcomePrices") or []
        outcome_price_p1 = None
        resolved = False
        if (m.get("umaResolutionStatus") or "").lower() == "resolved" \
                and len(outcome_prices) == 2:
            try:
                outcome_price_p1 = float(outcome_prices[idx_p1])
                resolved = True
            except (TypeError, ValueError):
                pass

        rows.append({
            "match_id": int(best.match_id),
            "pm_event_slug": slug,
            "pm_market_slug": m.get("slug"),
            "pm_token_p1": token_p1,
            "pm_token_p2": token_p2,
            "pm_outcome_p1": outcome_p1,
            "pm_outcome_p2": outcome_p2,
            "pm_gst_unix": gst_unix,
            "pm_volume_num": m.get("volumeNum") or 0.0,
            "p_pm_p1": p_pm_p1,
            "pm_outcome_price_p1": outcome_price_p1,
            "pm_resolved": int(resolved),
            "pm_pretip_age_min": pretip_age,
        })
        n_join_ok += 1

    log(f"  joined {n_join_ok}/{n_total} PM events to aligulac matches")
    log(f"    no_outcome:    {n_no_outcome}")
    log(f"    no_gst:        {n_no_gst}")
    log(f"    no_candidate:  {n_no_candidate}")

    df = pd.DataFrame(rows)
    if len(df) > 0:
        # Drop any duplicate match_id (rare — two PM events could collapse
        # onto one aligulac match if names happen to match in window).
        before = len(df)
        df = df.drop_duplicates(subset=["match_id"], keep="last")
        if before > len(df):
            log(f"  deduped {before - len(df)} duplicate match_ids in joined output")
        df = df.sort_values("match_id").reset_index(drop=True)
    return df


def main() -> int:
    log("=== build_pm_features START ===")
    df = build()
    df.to_parquet(OUT_PARQUET, index=False)
    log(f"  wrote {OUT_PARQUET.name}: {len(df):,} rows, "
        f"{len(df.columns)} cols")
    if len(df):
        log(f"  resolved markets: {int(df.pm_resolved.sum())} "
            f"({100*df.pm_resolved.mean():.1f}%)")
        log(f"  p_pm_p1 non-null: {int(df.p_pm_p1.notna().sum())} "
            f"({100*df.p_pm_p1.notna().mean():.1f}%)")
        log(f"  pretip_age_min mean: "
            f"{df.pm_pretip_age_min.dropna().mean():.1f} min")
        log(f"  median market volume: ${df.pm_volume_num.median():.0f}")
    log("=== build_pm_features DONE ===")
    return 0


if __name__ == "__main__":
    sys.exit(main())
