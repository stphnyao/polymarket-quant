#!/usr/bin/env python3
"""Build the canonical per-match dataframe for SC2 modeling.

Reads sc2/data/historical/matches.parquet (raw aligulac dump) and writes
sc2/data/historical/base.parquet with derived columns + a few filter
flags. This is the single source of truth that every downstream
builder (form, h2h, pm_features) joins onto.

Filters applied:
  - drop bo > 9 (multi-day series score artifacts — INu's Battles etc.)
  - drop matches where sca == scb (shouldn't happen, defensive)
  - drop matches where rt1_rating or rt2_rating is NaN (untreated /
    pre-rating-period; aligulac itself excludes these from its model)
  - keep treated == True (already filtered upstream but be explicit)

Derived columns:
  matchup       6-class matchup token (e.g. 'TvP'); 'X' if either
                player picked Random
  mirror        1 if rca == rcb (mirror matchup)
  matchup_canon canonicalized matchup with p1 first (T<P<Z<R order)
  rating_diff   rt1_rating - rt2_rating (sign matters: + means p1 favored)
  rating_diff_matchup  matchup-conditioned rating diff (p1 vs p2 race)
  dev_max       max(rt1_dev, rt2_dev) — rating uncertainty
  year, month, dow  calendar derivatives
  is_premier_loose  event_name matches a permissive premier-event regex
  is_premier_strict event_name matches the strict premier-only regex
  is_qualifier  event_name contains 'Qualifier'
  bo_canon      cleaned bo: 1/3/5/7 only (Bo9+ → 7, weird scores → NaN)
  total_maps    sca + scb (actual maps played)
  p1_score, p2_score (alias of sca/scb but in canonical p1/p2 order)
"""
from __future__ import annotations

import sys
import re
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data" / "historical"
SRC = DATA / "matches.parquet"
OUT = DATA / "base.parquet"
LOG_PATH = DATA / "build_base.log"

# Premier-event regex — broad and strict variants. We surface both so
# downstream code can choose its slicing precision. v0 default is the
# strict regex because PM coverage is concentrated on those events.
PREMIER_STRICT_PATTERNS = [
    r"\bIEM\b",
    r"\bGSL\b\s*(?!.*\bQualifier\b)",   # GSL but not GSL Qualifier
    r"WCS\s+Global",
    r"WCS\s+(Winter|Spring|Summer|Fall|Circuit)\s+Championship",
    r"\bEsports World Cup\b",
    r"\bEWC\b",
    r"DH\s+SC2\s+Masters\s+\d{4}\s+(Winter|Spring|Summer|Fall|"
        r"Last Chance|Atlanta|Valencia|Stockholm|Dallas|Jönköping)",
    r"DreamHack\s+SC2\s+Masters",
    r"Code\s+S\b",
    r"\bHomeStory Cup\b\s*(?!.*\bQualifier\b)",
    r"\bRSL Revival\b",
    r"World Team League",
    r"\bWTL\b",
    r"OlimoLeague",
    r"\bTSL\b",
    r"GSL\s+Super\s+Tournament",
]
PREMIER_LOOSE_PATTERNS = PREMIER_STRICT_PATTERNS + [
    r"\bMaster\b", r"\bMasters\b", r"\bChampionship\b",
    r"\bStarLeague\b", r"\bChallenge\b", r"\bPro\s+(League|Series|Tour)\b",
    r"\bInvitational\b", r"\bChampions\s+Cup\b",
]

PREMIER_STRICT_RE = re.compile("|".join(PREMIER_STRICT_PATTERNS), re.IGNORECASE)
PREMIER_LOOSE_RE = re.compile("|".join(PREMIER_LOOSE_PATTERNS), re.IGNORECASE)
QUALIFIER_RE = re.compile(r"\bQualifier\b", re.IGNORECASE)


def log(msg: str) -> None:
    line = f"{datetime.now(timezone.utc).isoformat(timespec='seconds')} {msg}"
    print(line, flush=True)
    with LOG_PATH.open("a") as f:
        f.write(line + "\n")


def _canonical_matchup(rca: str, rcb: str) -> str:
    """Order-independent matchup label. 'X' if Random involved."""
    if rca == "R" or rcb == "R":
        return "X"
    # T < P < Z lex order for canonicality
    order = sorted([rca, rcb])
    return f"{order[0]}v{order[1]}"


def _directional_matchup(p1_race: str, p2_race: str) -> str:
    """Direction-aware matchup (p1's race perspective)."""
    if p1_race == "R" or p2_race == "R":
        return "X"
    return f"{p1_race}v{p2_race}"


def _matchup_rating(rt_rating: float, rt_tot_vp: float, rt_tot_vt: float,
                     rt_tot_vz: float, opp_race: str) -> float:
    """Pick the per-matchup TOTAL rating for the given opponent race.
    Falls back to overall rating if opponent is Random (no per-matchup
    delta is meaningful)."""
    if pd.isna(rt_rating):
        return np.nan
    if opp_race == "P": return rt_tot_vp if not pd.isna(rt_tot_vp) else rt_rating
    if opp_race == "T": return rt_tot_vt if not pd.isna(rt_tot_vt) else rt_rating
    if opp_race == "Z": return rt_tot_vz if not pd.isna(rt_tot_vz) else rt_rating
    return rt_rating  # R / unknown


def build() -> pd.DataFrame:
    log(f"loading {SRC.name}")
    df = pd.read_parquet(SRC)
    n0 = len(df)
    log(f"  loaded {n0:,} rows")

    # Filter 1: bo > 9 is score-artifact (multi-series records)
    df = df[df.bo <= 9].copy()
    log(f"  drop bo>9 score artifacts: {n0 - len(df):,} → {len(df):,} left")

    # Filter 2: scores must differ (defensive — aligulac shouldn't ship ties)
    n1 = len(df)
    df = df[df.sca != df.scb].copy()
    if n1 - len(df):
        log(f"  drop sca==scb: {n1 - len(df):,} → {len(df):,} left")

    # Filter 3: missing rating snapshot at match time
    n2 = len(df)
    df = df[df.rt1_rating.notna() & df.rt2_rating.notna()].copy()
    log(f"  drop missing rating snapshots: {n2 - len(df):,} → {len(df):,} left")

    # Filter 4: aligulac treated flag (already true after fetch but be explicit)
    n3 = len(df)
    df = df[df.treated].copy()
    if n3 - len(df):
        log(f"  drop untreated: {n3 - len(df):,} → {len(df):,} left")

    df["date"] = pd.to_datetime(df["date"])

    # Matchup tokens
    df["matchup"] = df.apply(
        lambda r: _directional_matchup(r.p1_race, r.p2_race), axis=1)
    df["matchup_canon"] = df.apply(
        lambda r: _canonical_matchup(r.p1_race, r.p2_race), axis=1)
    df["mirror"] = (df.p1_race == df.p2_race).astype(int)

    # Per-matchup ratings (p1's rating-vs-p2's-race, and vice versa)
    df["rt1_matchup_rating"] = df.apply(
        lambda r: _matchup_rating(r.rt1_rating, r.rt1_tot_vp, r.rt1_tot_vt,
                                       r.rt1_tot_vz, r.p2_race), axis=1)
    df["rt2_matchup_rating"] = df.apply(
        lambda r: _matchup_rating(r.rt2_rating, r.rt2_tot_vp, r.rt2_tot_vt,
                                       r.rt2_tot_vz, r.p1_race), axis=1)

    # Rating diffs (positive = p1 favored)
    df["rating_diff"] = df.rt1_rating - df.rt2_rating
    df["rating_diff_matchup"] = df.rt1_matchup_rating - df.rt2_matchup_rating
    df["dev_max"] = df[["rt1_dev", "rt2_dev"]].max(axis=1)

    # Calendar derivatives
    df["year"] = df.date.dt.year
    df["month"] = df.date.dt.month
    df["dow"] = df.date.dt.dayofweek  # 0=Mon

    # Event tier flags (heuristic — event_name regex)
    ev = df.event_name.fillna("").astype(str)
    df["is_premier_strict"] = ev.str.contains(PREMIER_STRICT_RE).astype(int)
    df["is_premier_loose"] = ev.str.contains(PREMIER_LOOSE_RE).astype(int)
    df["is_qualifier"] = ev.str.contains(QUALIFIER_RE).astype(int)

    # bo canonicalization: clip to 1/3/5/7
    bo_canon_map = {1: 1, 3: 3, 5: 5, 7: 7, 9: 7}
    df["bo_canon"] = df.bo.map(bo_canon_map).astype("Int64")

    df["total_maps"] = df.sca + df.scb
    df["p1_score"] = df.sca   # alias for clarity; we already canonicalized
    df["p2_score"] = df.scb

    df = df.sort_values(["date", "match_id"], kind="mergesort"
                              ).reset_index(drop=True)
    return df


def main() -> int:
    log("=== build_base_dataframe START ===")
    df = build()
    df.to_parquet(OUT, index=False)
    log(f"  wrote {OUT.name}: {len(df):,} rows, {len(df.columns)} cols")

    # Sanity prints
    log("  matchup distribution:")
    for k, v in df.matchup.value_counts().items():
        log(f"    {k}: {v:,}")
    log("  bo_canon distribution:")
    for k, v in df.bo_canon.value_counts().items():
        log(f"    bo{k}: {v:,}")
    log(f"  is_premier_strict: {int(df.is_premier_strict.sum()):,} "
        f"({100*df.is_premier_strict.mean():.1f}%)")
    log(f"  is_premier_loose:  {int(df.is_premier_loose.sum()):,} "
        f"({100*df.is_premier_loose.mean():.1f}%)")
    log(f"  is_qualifier:      {int(df.is_qualifier.sum()):,} "
        f"({100*df.is_qualifier.mean():.1f}%)")
    log(f"  mean p1 win rate:  {df.won_by_p1.mean():.4f}")
    log("=== build_base_dataframe DONE ===")
    return 0


if __name__ == "__main__":
    sys.exit(main())
