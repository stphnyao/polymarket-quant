"""Canonical paper_trades.csv schema — shared across all sports.

Phase 2 of the cross-sport refactor (see ARCHITECTURE.md). Every
sport's paper_trades.csv eventually converges on:

  decision  ∈ {BET, PASS, SKIP}              # string
  outcome   ∈ {W, L, PUSH, "" (pending)}     # string; "" for PASS / unsettled
  pnl       = realized $ PnL                 # float; 0.0 for PASS

Pre-refactor, MLB / NBA / Tennis / SC2 already use (outcome, pnl).
WNBA used (won int, net_pnl). LoL used (won int, pnl).

This module provides:
  - canonical column names + value enums
  - bidirectional convert helpers (legacy → canonical)
  - validators
"""
from __future__ import annotations

import pandas as pd
from typing import Iterable

# Canonical column names
DECISION = "decision"
OUTCOME = "outcome"
PNL = "pnl"
STAKE = "stake"
SIDE = "side"

# Canonical value enums
DECISION_VALUES = {"BET", "PASS", "SKIP", "SUPERSEDED"}
OUTCOME_VALUES = {"W", "L", "PUSH", "PASS", "SUPERSEDED", ""}
# ""           = unsettled BET (we still don't know the result)
# "PASS"       = settled PASS row — never bet, no PnL, but record exists
# "SUPERSEDED" = an earlier same-day snapshot that a later one replaced
#                (MLB / tennis pretip flow logs every snapshot)
#
# IMPORTANT: PASS rows should be marked outcome="PASS" once the match
# resolves, NOT left empty. Otherwise "unsettled" counts include the
# noise of settled-but-never-bet rows.


def normalize_outcome_from_won(won) -> str:
    """Convert a `won` int (0/1/NaN) to canonical outcome string.
    Used to migrate WNBA / LoL paper trades that used `won` column.
    """
    if pd.isna(won):
        return ""
    won_int = int(won)
    if won_int == 1:
        return "W"
    if won_int == 0:
        return "L"
    return ""


def upgrade_won_to_outcome(df: pd.DataFrame,
                              won_col: str = "won",
                              outcome_col: str = OUTCOME,
                              keep_legacy: bool = True) -> pd.DataFrame:
    """Add a canonical `outcome` column derived from `won`.

    By default keeps the `won` column too so legacy readers don't
    break. Set `keep_legacy=False` after every reader has been
    migrated.
    """
    df = df.copy()
    if won_col not in df.columns:
        return df
    df[outcome_col] = df[won_col].apply(normalize_outcome_from_won)
    if not keep_legacy:
        df = df.drop(columns=[won_col])
    return df


def upgrade_net_pnl_to_pnl(df: pd.DataFrame,
                              src_col: str = "net_pnl",
                              dst_col: str = PNL,
                              keep_legacy: bool = True) -> pd.DataFrame:
    """Add a canonical `pnl` column derived from `net_pnl` (WNBA legacy)."""
    df = df.copy()
    if src_col not in df.columns:
        return df
    if dst_col not in df.columns:
        df[dst_col] = df[src_col]
    else:
        # Dst already present — backfill from src only where dst is NaN.
        df[dst_col] = df[dst_col].where(df[dst_col].notna(), df[src_col])
    if not keep_legacy:
        df = df.drop(columns=[src_col])
    return df


def mark_pass_rows(df: pd.DataFrame, date_col: str,
                      bet_col: str = "decision",
                      bet_value: str = "BET",
                      outcome_col: str = OUTCOME,
                      pnl_col: str = PNL,
                      now: pd.Timestamp | None = None) -> int:
    """Set outcome='PASS' (and pnl=0.0) on rows where:
      - the decision was NOT a bet (PASS / SKIP / etc.)
      - the outcome is currently empty
      - the match date is in the past

    Operates in-place; returns the number of rows updated. Each settle
    script should call this near the end of its loop so PASS rows
    don't linger with empty outcome (which dashboards count as "pending").

    `bet_col` defaults to "decision" / `bet_value`="BET" (matches WNBA /
    tennis / SC2 schemas). For LoL pass `bet_col="bet"`, `bet_value=1`.
    """
    if outcome_col not in df.columns or bet_col not in df.columns \
            or date_col not in df.columns:
        return 0
    now = now or pd.Timestamp.now(tz="UTC")
    out_strs = df[outcome_col].fillna("").astype(str).str.strip()
    if isinstance(bet_value, (int, float)) and not isinstance(bet_value, bool):
        is_not_bet = df[bet_col] != bet_value
    else:
        is_not_bet = df[bet_col].astype(str).str.upper() != str(bet_value).upper()
    pd_dates = pd.to_datetime(df[date_col], errors="coerce", utc=True)
    is_past = pd_dates < now
    mask = (out_strs == "") & is_not_bet & is_past
    n = int(mask.sum())
    if not n:
        return 0
    if outcome_col not in df.columns:
        df[outcome_col] = ""
    df[outcome_col] = df[outcome_col].astype(object)
    df.loc[mask, outcome_col] = "PASS"
    if pnl_col in df.columns:
        df.loc[mask & df[pnl_col].isna(), pnl_col] = 0.0
    return n


def validate_schema(df: pd.DataFrame, sport: str) -> list[str]:
    """Return a list of schema-warning messages (empty = healthy).
    Doesn't raise — caller decides how strict to be."""
    warnings = []
    if DECISION in df.columns:
        bad = df[~df[DECISION].astype(str).isin(DECISION_VALUES | {""})]
        if len(bad):
            warnings.append(
                f"{sport}: {len(bad)} rows have non-canonical decision "
                f"values (not in {DECISION_VALUES})")
    if OUTCOME in df.columns:
        bad = df[~df[OUTCOME].fillna("").astype(str).isin(OUTCOME_VALUES)]
        if len(bad):
            warnings.append(
                f"{sport}: {len(bad)} rows have non-canonical outcome "
                f"values (not in {OUTCOME_VALUES})")
    return warnings
