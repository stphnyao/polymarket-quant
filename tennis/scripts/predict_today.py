#!/usr/bin/env python3
"""Daily tennis inference + paper-trade logger + Discord poster.

For each upcoming Polymarket tennis event in the next ~24 hours:
  1. Parse player names from event title
  2. Resolve to Sackmann player_ids (fuzzy on last-name token + tour)
  3. Look up each player's most-recent feature state from matches.parquet
     and the feature parquets (Elo, form, h2h, fatigue, serve, injury proxy)
  4. Get the live PM midpoint
  5. Predict via the artifact: raw → iso → α/γ blend
  6. Decide BET/PASS at edge_threshold (default 0.06)
  7. Log to paper_trades.csv
  8. Post Discord embeds for the deployed slice only: WTA Clay.
     ATP remains logged for paper research, but is no longer alert/live
     routed because the broader online walk-forward did not validate it.

Usage:
    python3 tennis/scripts/predict_today.py
    python3 tennis/scripts/predict_today.py --no-discord   # dry-run
    python3 tennis/scripts/predict_today.py --tour wta
    python3 tennis/scripts/predict_today.py --date 2026-05-13

Discord:
  TENNIS_CLAY_DISCORD_WEBHOOK = WTA Clay matches
  TENNIS_ATP_DISCORD_WEBHOOK  = legacy ATP paper channel; no live/alert
                                routing by default.
  Set in environment or .env file.

Approximation: uses each player's most-recent match's PRE-MATCH feature
snapshot as their "today" state. Off by one match (~1 Elo update),
acceptable for paper-trade MVP. Refresh weekly via train_artifact.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import pickle
import re
import sys
import time
import unicodedata
from datetime import datetime, timezone, timedelta
from pathlib import Path

# Ensure shared/ is importable when run from /opt/paper-tennis
_THIS = Path(__file__).resolve()
for _candidate in (_THIS.parent.parent.parent / "shared",
                       Path("/opt/shared")):
    if _candidate.exists() and str(_candidate) not in sys.path:
        sys.path.insert(0, str(_candidate))
        break
try:
    import primary_bets as _primary_bets   # type: ignore
except ImportError:
    _primary_bets = None   # graceful fallback if shared/ not on path

import numpy as np
import pandas as pd
import requests

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data" / "historical"
PAPER_CSV = ROOT / "data" / "paper_trades.csv"
LOG_PATH = DATA / "predict_today.log"

sys.path.insert(0, str(ROOT / "scripts"))

GAMMA = "https://gamma-api.polymarket.com"
CLOB = "https://clob.polymarket.com"
UA = {"User-Agent": "polymarket-more-research/0.1"}
TIMEOUT = 15

# PolyMarket tournament-name → surface mapping. The live strategy is WTA
# Clay only, so unknown tournaments must stay unknown. A prior date-bucket
# fallback silently labeled early-June unknowns as Clay, which can leak
# unvalidated events into live routing.
PM_TOURNAMENT_SURFACE = {
    # Hard-court events whose PM sponsor name has no historical equivalent.
    "Mubadala Citi DC Open": "Hard",     # Washington DC
    "The Memphis Classic": "Hard",       # Memphis
    # Clay events (current focus)
    "Internazionali BNL d'Italia": "Clay",
    "Italian Open": "Clay",
    "Italian Masters": "Clay",
    "Madrid Open": "Clay",
    "Madrid": "Clay",
    "Mutua Madrid Open": "Clay",
    "Parma": "Clay",
    "Paris": "Clay",  # The WTA 125 Paris event in May is on clay
    "Strasbourg": "Clay",
    "Rabat": "Clay",
    "Roland Garros": "Clay",
    "Roland Garros ATP": "Clay",
    "Roland Garros WTA": "Clay",
    "French Open": "Clay",
    "Bordeaux": "Clay",
    "Foggia": "Clay",
    "Makarska": "Clay",
    "Heilbronn": "Clay",
    "Prostejov": "Clay",
    "Perugia": "Clay",
    "Saint Malo": "Clay",
    "Hamburg": "Clay",
    "Munich": "Clay",
    "Barcelona": "Clay",
    "Monte Carlo": "Clay",
    "Monte Carlo Masters": "Clay",
    "Cordoba": "Clay",
    "Buenos Aires": "Clay",
    "Rio de Janeiro": "Clay",
    "Santiago": "Clay",
    # Hard courts
    "Australian Open": "Hard",
    "US Open": "Hard",
    "Indian Wells Masters": "Hard",
    "Indian Wells": "Hard",
    "Miami Masters": "Hard",
    "Miami": "Hard",
    "Dubai": "Hard",
    "Doha": "Hard",
    "Abu Dhabi": "Hard",
    "Acapulco": "Hard",
    "Auckland": "Hard",
    "Brisbane": "Hard",
    "Tyler": "Hard",
    "Centurion": "Hard",
    "Centurion 2": "Hard",
    "Hobart": "Hard",
    "Ostrava": "Hard",
    "Beijing": "Hard",
    "Tokyo": "Hard",
    "Shanghai": "Hard",
    "Toronto": "Hard",
    "Cincinnati": "Hard",
    "Montreal": "Hard",
    "Charleston": "Clay",  # WTA Charleston is green clay
    "Stuttgart": "Clay",   # WTA Stuttgart is clay (indoor)
    # Grass events
    "Wimbledon": "Grass",
    "Queens": "Grass",
    "Halle": "Grass",
    "Birmingham": "Grass",
    "Nottingham": "Grass",
    "Eastbourne": "Grass",
    "Stuttgart Open": "Grass",  # ATP Stuttgart is grass
    "Bad Homburg": "Grass",
    "Mallorca": "Grass",
    "s-Hertogenbosch": "Grass",
}

CAP_PER_TOUR = {"atp": 0.90, "wta": 0.85}

# Safety guard added after the 2026-05-22/23 tennis paper/live audit:
# several losing ATP/WTA entries came from alpha/gamma log-pool saturation
# where p_blend collapsed to ~0 or ~1. Those are calibration failures, not
# usable edges, and should never reach paper BET/live routing.
P_BLEND_HARD_MIN = 0.02
P_BLEND_HARD_MAX = 0.98
# Deployed policy (changed 2026-07-26: wta_clay_v1 -> atp_band_v1).
#
# The previous policy routed only WTA/Clay rows to live execution — the
# weakest slice in the book on every measure. Against a zero-edge CLV null of
# -0.0048 (measured realised execution cost):
#
#     ATP   n=151  mean CLV +0.0320  t=+3.67   per-bet return +10.3%
#     WTA   n= 93  mean CLV +0.0186  t=+1.66   per-bet return -14.7%
#
# The policy name is versioned deliberately: rows already written as
# `wta_clay_v1` will NOT satisfy the live trader's policy check, so nothing
# logged under the old semantics can be picked up under the new ones.
DEPLOYED_POLICY = os.environ.get("TENNIS_DEPLOYED_POLICY", "atp_band_v1")

# Sane range for the log-pool blend weights; outside this the fit diverged.
BLEND_ALPHA_MAX = float(os.environ.get("TENNIS_BLEND_ALPHA_MAX", "1.5"))
BLEND_GAMMA_MAX = float(os.environ.get("TENNIS_BLEND_GAMMA_MAX", "2.0"))
LIVE_ELIGIBLE_SCOPE = "live_eligible"
PAPER_ONLY_SCOPE = "paper_only"

# Freshness gates (inference-time only — not training-time, which we tested
# and found hurt Δρ²). PASS the match if EITHER player's most-recent match
# in our corpus is too old, OR if either has too thin a career history.
# Rationale: when a player has been off-tour 6+ months, the rating reflects
# their state from a different physical/competitive phase. Same for players
# with <20 career matches — Elo hasn't stabilized.
STALE_HARD_DAYS = 180     # >this: surface warning flag in embed
STALE_SOFT_DAYS = 60      # >this but ≤hard: lighter warning
MIN_OVERALL_MATCHES = 20  # below this: warning flag
# HARD BLOCK threshold — distinct from STALE_HARD_DAYS so existing warning
# levels stay informational. The 365d cutoff is "this player has been off
# tour for at least a year", which the 2025-09→2026-04 backtest panel
# never triggered (0 stale_data events). Reintroduces only the regime the
# backtest didn't validate, leaving the +20.9% Clay PnL untouched.
# Yesterday's slate (2026-05-12 WTA Clay) had 4 bets that would have hit
# this gate (Chiesa 2850d, Bandecchi 1023d, Radivojevic 543d, Burel 543d).
STALE_BLOCK_DAYS = 180   # lowered 2026-05-18 from 365 — residual analysis
                          # showed 12/20 ATP losing bets had max_idle > 180d
                          # (PnL/$ -44.5%); the 365d threshold was too lax.

# Tier / opponent-rank gate (added 2026-05-18 after residual analysis;
# relaxed 2026-05-21 once Challenger data was added to training).
# Block bets where:
#   - either player has effective rank > tier-appropriate MAX_OPP_RANK
#   - tournament tier is below TIER_MIN_ORD (now 0 = include Challengers)
#
# Before 2026-05-21 the model never saw Challengers, so we hard-passed
# them. Now both tours train on tour + Challenger with a match_tier_ord
# feature, so the gate is relaxed: tier-0 (Challenger) is allowed but
# the rank cap is widened to MAX_OPP_RANK_CHALLENGER because Challenger
# main draws routinely feature players ranked 100–400.
MAX_OPP_RANK_TOUR = 250
MAX_OPP_RANK_CHALLENGER = 400
TIER_MIN_ORD = 0   # 0 = Challenger/WTA-125 onwards
                   # 3 = ATP 250/500/PT (legacy cutoff)

# Required-features gate (added 2026-05-18 after Wong vs B. Harris fired
# with Harris missing 4/9 model inputs — see project_tennis_missing_inputs).
# CatBoost handles NaN natively, so missing values don't crash inference —
# but a player with no recent serve-detail Sackmann rows produces a
# half-blind prediction. STRICT mode: if ANY required feature is NaN on
# either side, force PASS. Added as a HARD gate so it can't be overridden
# by edge magnitude.
# Tournament-tier classification map (added 2026-05-21 after data validation
# revealed predict_today's sparse tlvl_map was tagging ~70% of May bets as
# tier 'A' (=ord 3) when they were actually Challengers — events the model
# was NEVER trained on. New flow: load a JSON lookup at module load, classify
# any PM tournament name into the canonical Sackmann code. Anything unknown
# OR matching Challenger heuristics → 'C' (ord 0) which fails the tier gate.
import json as _json
_TIER_MAP_PATH = ROOT / "data" / "historical" / "tournament_tier_map.json"
try:
    with _TIER_MAP_PATH.open() as _f:
        _RAW_TIER = _json.load(_f)
    _GRAND_SLAMS = set(_RAW_TIER.get("grand_slams", []))
    _ATP_MASTERS = set(_RAW_TIER.get("atp_masters_1000", []))
    _WTA_1000 = set(_RAW_TIER.get("wta_1000", []))
    _ATP_500 = set(_RAW_TIER.get("atp_500", []))
    _WTA_500 = set(_RAW_TIER.get("wta_500", []))
    _ATP_250 = set(_RAW_TIER.get("atp_250", []))
    _WTA_250 = set(_RAW_TIER.get("wta_250", []))
    _WTA_125 = set(_RAW_TIER.get("wta_125", []))
    _TOUR_FINALS = set(_RAW_TIER.get("tour_finals", []))
    _DAVIS_CUP = set(_RAW_TIER.get("davis_cup", []))
    _OLYMPICS = set(_RAW_TIER.get("olympics", []))
    _EXPLICIT_CHALLENGERS = set(_RAW_TIER.get("_explicit_known_challengers", []))
except Exception as _exc:
    print(f"[predict_today] WARN: tournament_tier_map.json missing/invalid: "
          f"{_exc}; falling back to legacy tlvl_map", file=sys.stderr)
    _GRAND_SLAMS = _ATP_MASTERS = _WTA_1000 = _ATP_500 = _WTA_500 = set()
    _ATP_250 = _WTA_250 = _WTA_125 = _TOUR_FINALS = _DAVIS_CUP = _OLYMPICS = set()
    _EXPLICIT_CHALLENGERS = set()


_TIER_HISTORY: dict | None = None
TIER_HISTORY_MIN_N = 20
TIER_HISTORY_MIN_AGREE = 1.0        # demand unanimity; tier drives a hard gate

# PM sponsor names with no historical equivalent (history stores the city).
PM_SPONSOR_TIER = {
    "mubadala citi dc open": "A",    # Washington, ATP 500
    "the memphis classic": "C",      # Memphis Challenger
}


def _load_tier_history() -> dict:
    """tourney name -> Sackmann level code, learned from match history."""
    from collections import Counter, defaultdict
    import glob as _glob
    counts = defaultdict(Counter)
    for f in _glob.glob(str(DATA / "**" / "*matches*.parquet"), recursive=True):
        try:
            d = pd.read_parquet(f)
        except Exception:
            continue
        ncol = next((c for c in d.columns
                     if c.lower() in ("tourney_name", "tournament")), None)
        lcol = next((c for c in d.columns
                     if c.lower() in ("tourney_level", "level")), None)
        if not ncol or not lcol:
            continue
        chal = "challenger" in f.lower()
        for nm, lv in zip(d[ncol], d[lcol]):
            if isinstance(nm, str) and isinstance(lv, str):
                counts[_norm_tourney(nm)][("C" if chal else lv.strip())] += 1
    out = {}
    for k, c in counts.items():
        tot = sum(c.values())
        code, n = c.most_common(1)[0]
        if tot >= TIER_HISTORY_MIN_N and n / tot >= TIER_HISTORY_MIN_AGREE:
            out[k] = code
    return out


def _tier_from_history(pm_name: str, tour: str) -> str | None:
    global _TIER_HISTORY
    key = _norm_tourney(pm_name)
    if key in PM_SPONSOR_TIER:
        return PM_SPONSOR_TIER[key]
    if _TIER_HISTORY is None:
        try:
            _TIER_HISTORY = _load_tier_history()
        except Exception:
            _TIER_HISTORY = {}
    if key in _TIER_HISTORY:
        return _TIER_HISTORY[key]
    for k, v in _TIER_HISTORY.items():
        if len(k) > 3 and (k in key or key in k):
            return v
    return None


def classify_tournament_level(pm_name: str, tour: str) -> str:
    """Return Sackmann tier code for a PM tournament name.

    Tier codes:
      G = Grand Slam (ord 6)
      F = Tour Finals (5)
      M = Masters / WTA 1000 (4)
      P = WTA Premier / 500 (3)
      A = ATP 250/500 (3)
      I = WTA International / 250 (3)
      W = Tier-IV / WTA-125 (2)
      O = Olympics (2)
      D = Davis Cup (1)
      C = Challenger (0) — Polymarket-tradeable, model trained on it
      T = ITF Futures W15/W25/W35/W50 (-1) — model NOT trained on these,
          gate blocks them via TIER_MIN_ORD=0

    Unknown / unrecognized → 'T' (ord -1, BLOCKED). The 2026-05-21 audit
    found ~70% of May bets were on Challengers tagged as ATP-250 'A' by a
    sparse lookup; safe default is to PASS unknowns rather than bet blind.
    """
    if not isinstance(pm_name, str) or not pm_name:
        return "T"
    name = pm_name.strip()
    # Strip ", Qualification" / ", Qualifying" / ", Quarter Final" etc.
    base = name.split(",")[0].strip()
    base_no_tour = re.sub(r"\s+(ATP|WTA)$", "", base, flags=re.IGNORECASE)
    name_no_tour = re.sub(r"\s+(ATP|WTA)$", "", name, flags=re.IGNORECASE)
    candidates = {name, base, base_no_tour, name_no_tour}
    lower = name.lower()
    if "doubles" in lower or "junior" in lower:
        return "T"
    # Slam / Masters qualifying = tour-level qualifying, treat as Challenger
    if "Qualifi" in name:
        return "C"
    # Strict matches by tier
    if candidates & _GRAND_SLAMS:
        return "G"
    if candidates & _TOUR_FINALS:
        return "F"
    if tour == "atp" and (candidates & _ATP_MASTERS):
        return "M"
    if tour == "wta" and (candidates & _WTA_1000):
        return "M"
    if tour == "atp" and (candidates & _ATP_500):
        return "A"   # ATP 500 maps to 'A' (ord 3) — same as ATP 250
    if tour == "wta" and (candidates & _WTA_500):
        return "P"   # WTA 500 maps to 'P' (ord 3) — closer to WTA Premier
    if tour == "atp" and (candidates & _ATP_250):
        return "A"
    if tour == "wta" and (candidates & _WTA_250):
        return "I"
    if tour == "wta" and (candidates & _WTA_125):
        return "W"
    if candidates & _DAVIS_CUP:
        return "D"
    if candidates & _OLYMPICS:
        return "O"
    # Heuristic 0: ITF Futures (W15/W25/W35/W50) — model NOT trained on these
    # so always BLOCK. PM listings use "ITF " or "$15K" / "$25K" / "$35K"
    # prefixes; Sackmann tourney_level is "15"/"25"/"35"/"50" (DROP_LEVELS).
    if lower.startswith("itf ") or " itf " in lower:
        return "T"
    if "futures" in lower:
        return "T"
    if any(s in lower for s in ("w15", "w25", "w35", "w50",
                                       "m15", "m25", "m35", "m50")):
        return "T"
    # Heuristic 1: numeric suffix like "Oeiras 4", "Bengaluru 2" → Challenger
    last_token = name.rstrip().split()[-1]
    if last_token.isdigit() and 0 < len(last_token) <= 3:
        return "C"
    # Heuristic 2: explicit known Challengers (regularly recurring)
    if candidates & _EXPLICIT_CHALLENGERS:
        return "C"
    # Heuristic 3: explicit "challenger" phrase → Challenger
    if "challenger" in lower:
        return "C"
    # Before giving up, consult the historical tourney_level index. This is
    # evidence, not a heuristic: it only answers when the same tournament
    # name has a consistent level across >=20 historical matches. Keeps the
    # fail-closed default intact while shrinking what counts as "unknown".
    hist_code = _tier_from_history(name, tour)
    if hist_code:
        return hist_code
    # Unknown → safe default = ITF/Futures (BLOCKED). The model wasn't
    # trained on unknown tier regimes either, so don't risk it.
    return "T"


def parse_round_from_pm(pm_tournament: str | None, pm_title: str | None,
                          pm_slug: str | None) -> str:
    """Heuristically extract round code from PM event metadata. Searches in
    tournament name, title, then slug. Returns Sackmann round code (F, SF,
    QF, R16, R32, R64, R128) or 'UNK' if no round info found. Fixes the
    2026-05-21 bug where round_str was hardcoded to 'R32' for every match."""
    text = " ".join(filter(None, (pm_tournament or "", pm_title or "",
                                              pm_slug or ""))).lower()
    if not text:
        return "UNK"
    # Order matters — check more-specific first
    if "qualif" in text or "qualifying" in text:
        return "Q"   # we already classify these as Challenger-tier
    if re.search(r"\bfinal\b", text) and "semi" not in text and "quarter" not in text:
        return "F"
    if "semi" in text or "semifinal" in text:
        return "SF"
    if "quarter" in text:
        return "QF"
    # Round-of-N notation
    m = re.search(r"r(\d+)|round of (\d+)|1/(\d+)", text)
    if m:
        n = int(next(g for g in m.groups() if g))
        return {128: "R128", 64: "R64", 32: "R32",
                16: "R16", 8: "QF", 4: "SF", 2: "F"}.get(n, "UNK")
    return "UNK"


REQUIRED_FEATURES_PER_SIDE = (
    "serve_ptwon_l20",    # underlying for serve_adv + completeness
    "serve_retptwon_l20", # ditto on the return side
    "surf_winrate_l20",   # surface-specific form
)

# Discord caps. The detailed feature-value embeds are ~1500-2000 chars each;
# at 10 per message we'd blow past Discord's 6000-char per-message ceiling,
# so we chunk by char budget rather than count.
DISCORD_CHAR_BUDGET = 5500
DISCORD_EMBED_CAP = 10


def _embed_chars(e: dict) -> int:
    n = len(e.get("title", "")) + len(e.get("description", ""))
    for f in e.get("fields", []) or []:
        n += len(f.get("name", "")) + len(f.get("value", ""))
    n += len((e.get("footer") or {}).get("text", ""))
    return n


def chunk_embeds_for_discord(embeds: list[dict],
                                char_budget: int = DISCORD_CHAR_BUDGET,
                                embed_cap: int = DISCORD_EMBED_CAP) -> list[list[dict]]:
    """Pack embeds into batches respecting Discord's char + count caps."""
    out: list[list[dict]] = []
    batch: list = []
    batch_chars = 0
    for e in embeds:
        ec = _embed_chars(e)
        if batch and (batch_chars + ec > char_budget
                        or len(batch) >= embed_cap):
            out.append(batch)
            batch, batch_chars = [], 0
        batch.append(e)
        batch_chars += ec
    if batch:
        out.append(batch)
    return out


def log(msg: str) -> None:
    line = f"{datetime.now(timezone.utc).isoformat(timespec='seconds')} {msg}"
    print(line, flush=True)
    with LOG_PATH.open("a") as f:
        f.write(line + "\n")


def append_rows_with_schema(path: Path, rows: list[dict]) -> None:
    """Append CSV rows, evolving the header when new columns are introduced.

    Appending wider rows under an old header corrupts downstream pandas reads.
    This helper rewrites existing rows with blank values for newly introduced
    columns before appending the current run.
    """
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    new_fields: list[str] = []
    for row in rows:
        for key in row.keys():
            if key not in new_fields:
                new_fields.append(key)

    if not path.exists() or path.stat().st_size == 0:
        with path.open("w", newline="") as f:
            wr = csv.DictWriter(f, fieldnames=new_fields)
            wr.writeheader()
            wr.writerows(rows)
        return

    with path.open(newline="") as f:
        reader = csv.DictReader(f)
        existing_fields = list(reader.fieldnames or [])
        existing_rows = list(reader)

    fieldnames = existing_fields[:]
    changed = False
    for key in new_fields:
        if key not in fieldnames:
            fieldnames.append(key)
            changed = True

    mode = "w" if changed else "a"
    with path.open(mode, newline="") as f:
        wr = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        if changed:
            wr.writeheader()
            for old_row in existing_rows:
                old_row.pop(None, None)
                wr.writerow(old_row)
        for row in rows:
            wr.writerow(row)


# ---------------------------------------------------------------------------
# Name normalization (same as build_pm_features.py)
# ---------------------------------------------------------------------------

def _strip_accents(s: str) -> str:
    nfkd = unicodedata.normalize("NFKD", s)
    return "".join(c for c in nfkd if not unicodedata.combining(c))


def _normalize_name(s: str) -> str:
    if not isinstance(s, str):
        return ""
    return _strip_accents(s).lower().strip()


def _last_token(s: str) -> str:
    norm = _normalize_name(s)
    return norm.split()[-1] if norm else ""


_TITLE_VS = re.compile(r"(?:^|:\s*)([^:]+?)\s+vs\s+(.+?)$", re.IGNORECASE)


def parse_title(title: str) -> tuple[str, str, str] | None:
    """Parse '{tournament}: {A} vs {B}' → (tournament, A_name, B_name)."""
    if not isinstance(title, str):
        return None
    if ":" in title:
        # 'X: A vs B'
        head, _, tail = title.partition(":")
        tournament = head.strip()
        m = re.match(r"^\s*(.+?)\s+vs\s+(.+?)\s*$", tail.strip(), re.IGNORECASE)
        if m:
            return tournament, m.group(1).strip(), m.group(2).strip()
    m = re.match(r"^\s*(.+?)\s+vs\s+(.+?)\s*$", title.strip(), re.IGNORECASE)
    if m:
        return "", m.group(1).strip(), m.group(2).strip()
    return None


def resolve_player(tour: str, name: str,
                     last_token_to_pids: dict,
                     player_last_match: dict) -> tuple[int, str] | None:
    """Resolve a PM-display name to a Sackmann player_id.
    Multi-stage:
      1) exact normalized full-name match in active-player index
      2) last-token match in active players; if multiple, pick the one with
         most recent match in matches.parquet (last_match_date)
    Returns (player_id, sackmann_full_name) or None.
    """
    norm_full = _normalize_name(name)
    last = _last_token(name)
    candidates = last_token_to_pids.get((tour, last), [])
    if not candidates:
        return None
    # Exact match first
    for pid, sack_name in candidates:
        if _normalize_name(sack_name) == norm_full:
            return pid, sack_name
    # Multi-candidate disambiguation: pick the player with the most recent
    # match in our corpus (most likely currently active).
    if len(candidates) == 1:
        return candidates[0]
    candidates_with_date = []
    for pid, sack_name in candidates:
        last_date = player_last_match.get((tour, pid))
        candidates_with_date.append((last_date, pid, sack_name))
    # Sort by date descending (None goes to end)
    candidates_with_date.sort(
        key=lambda x: x[0] if x[0] is not None else pd.Timestamp("1900-01-01"),
        reverse=True)
    return (candidates_with_date[0][1], candidates_with_date[0][2])


_SURFACE_HISTORY: dict | None = None
SURFACE_HISTORY_MIN_N = 20
SURFACE_HISTORY_MIN_AGREE = 0.80


def _norm_tourney(name: str) -> str:
    import re as _re
    n = _re.sub(r",\s*Qualification$", "", str(name), flags=_re.I)
    n = _re.sub(r"[^a-z0-9 ]", " ", n.lower())
    return " ".join(n.split())


def _load_surface_history() -> dict:
    """tourney name -> surface, learned from the Sackmann match files."""
    from collections import Counter, defaultdict
    import glob as _glob
    counts = defaultdict(Counter)
    for f in _glob.glob(str(DATA / "**" / "*matches*.parquet"), recursive=True):
        try:
            d = pd.read_parquet(f)
        except Exception:
            continue
        ncol = next((c for c in d.columns
                     if c.lower() in ("tourney_name", "tournament")), None)
        scol = next((c for c in d.columns if c.lower() == "surface"), None)
        if not ncol or not scol:
            continue
        for nm, sf in zip(d[ncol], d[scol]):
            if isinstance(nm, str) and isinstance(sf, str):
                counts[_norm_tourney(nm)][sf.strip().title()] += 1
    out = {}
    for k, c in counts.items():
        tot = sum(c.values())
        surf, n = c.most_common(1)[0]
        if tot >= SURFACE_HISTORY_MIN_N and n / tot >= SURFACE_HISTORY_MIN_AGREE:
            out[k] = surf
    return out


def _surface_from_history(pm_tournament: str) -> str | None:
    global _SURFACE_HISTORY
    if _SURFACE_HISTORY is None:
        try:
            _SURFACE_HISTORY = _load_surface_history()
        except Exception:
            _SURFACE_HISTORY = {}
    key = _norm_tourney(pm_tournament)
    if key in _SURFACE_HISTORY:
        return _SURFACE_HISTORY[key]
    for k, v in _SURFACE_HISTORY.items():
        if len(k) > 3 and (k in key or key in k):
            return v
    return None


def resolve_surface(pm_tournament: str, gst_dt: datetime) -> str | None:
    """Map a PM tournament name to a court surface.
    Priority: hard-coded exact/partial match → None.

    We intentionally do not infer by calendar. Unknown surfaces are skipped
    until explicitly mapped so WTA Clay live routing cannot accidentally
    consume grass/hard/unknown events.
    """
    if pm_tournament in PM_TOURNAMENT_SURFACE:
        return PM_TOURNAMENT_SURFACE[pm_tournament]
    # Try partial-name match (e.g. "Italian Open" → "Italian Open")
    for k, v in PM_TOURNAMENT_SURFACE.items():
        if k.lower() in pm_tournament.lower() or pm_tournament.lower() in k.lower():
            return v
    # Fall back to the historical tournament -> surface index. Added
    # 2026-07-26 after the hard-court swing began and every upcoming ATP
    # match was skipped as unknown.
    return _surface_from_history(pm_tournament)


def derive_strategy_scope(decision: str, tour: str, surface: str) -> str:
    """Return the routing scope for a paper row.

    Only deployed-policy BET rows should ever be consumed by live execution
    or primary Discord alerts. Other BET rows are still useful for research,
    but they stay paper-only.
    """
    # Tour is the gate; surface is deliberately NOT filtered.
    #
    # The May-July sample contains only clay and grass — there is no
    # hard-court data at all, and the hard-court swing starts now. Both
    # observed surfaces had positive CLV (grass t=+3.31, clay t=+2.17), so
    # the surface split is far weaker evidence than the tour split, and
    # restricting to grass would mean zero bets now that grass season is
    # over. Entry price does the real filtering, in tennis_auto_trade.
    allowed = {t.strip().lower()
               for t in os.environ.get("TENNIS_LIVE_TOURS", "atp").split(",")
               if t.strip()}
    if str(decision) == "BET" and str(tour).lower() in allowed:
        return LIVE_ELIGIBLE_SCOPE
    return PAPER_ONLY_SCOPE


# ---------------------------------------------------------------------------
# Build per-player current state from feature parquets
# ---------------------------------------------------------------------------

def _latest_ranks(data_dir: Path) -> dict[tuple[str, int], dict]:
    """Return the most-recent published WTA/ATP rank per player.

    Sackmann publishes weekly ranking snapshots in
    `{tour}_rankings_current.csv` with columns
    `ranking_date,rank,player_id,points,tour_year`.

    `_build_player_state` populates `p1_rank` from each player's
    last-completed-match row — that rank can be 1-2 months stale during
    in-season gaps (e.g. Navarro showed rank=25 from her Mar 4 match,
    but the WTA list moved her to rank=35 by May 4). Overlaying the
    most-recent published rank keeps the model feature aligned with
    the WTA website + Polymarket-trader expectations.

    Returns {(tour, player_id): {"rank": int, "rank_date": "YYYYMMDD"}}.
    Players absent from the rankings file are simply not included; the
    caller leaves their last-match rank unchanged.
    """
    out: dict[tuple[str, int], dict] = {}
    for tour in ("atp", "wta"):
        path = data_dir / f"_sackmann_{tour}" / f"{tour}_rankings_current.csv"
        if not path.exists():
            continue
        try:
            df = pd.read_csv(path, dtype={"player": "Int64", "rank": "Int64"})
        except Exception as exc:
            log(f"  ranking read fail {tour}: {exc}")
            continue
        # Schema: ranking_date, rank, player, points[, tour_year]
        if "ranking_date" not in df.columns or "player" not in df.columns:
            continue
        # ranking_date is YYYYMMDD as int → coerce, take latest per player
        df = df.dropna(subset=["player", "rank", "ranking_date"])
        df["ranking_date"] = df["ranking_date"].astype(str)
        df = df.sort_values("ranking_date")
        latest = df.groupby("player", as_index=False).tail(1)
        for r in latest.itertuples(index=False):
            out[(tour, int(r.player))] = {
                "rank": int(r.rank),
                "rank_date": str(r.ranking_date),
            }
    return out


def _apply_latest_ranks(state: dict[tuple[str, int], dict],
                            latest_ranks: dict[tuple[str, int], dict]) -> int:
    """Overlay `_latest_ranks` results onto a player_state dict.

    Returns the count of state entries whose rank was updated. Skips
    when the most-recent ranking is OLDER than the player's last match
    (rare; ranking files are usually fresher than match data) — using
    the more recent of the two preserves the model's leak-free policy.
    """
    refreshed = 0
    for key, lr in latest_ranks.items():
        ent = state.get(key)
        if ent is None:
            continue
        # If state has a last_match_date, prefer it when newer than the
        # ranking publication date (defensive — rankings should be ≥ matches).
        last_match = ent.get("last_match_date")
        rank_d = lr["rank_date"]   # 'YYYYMMDD' string
        try:
            lm_str = (str(pd.Timestamp(last_match).date()).replace("-", "")
                          if last_match is not None else "")
        except Exception:
            lm_str = ""
        if lm_str and lm_str > rank_d:
            continue
        ent["p1_rank"] = lr["rank"]
        ent["rank_date"] = rank_d
        refreshed += 1
    return refreshed


def _build_player_state(matches: pd.DataFrame,
                          elo: pd.DataFrame,
                          rf: pd.DataFrame,
                          h2h: pd.DataFrame,
                          fat: pd.DataFrame,
                          sv: pd.DataFrame,
                          inj: pd.DataFrame,
                          mot: pd.DataFrame | None,
                          ) -> dict:
    """For each (tour, player_id), compute the most-recent state values
    from the feature parquets. Returns:
      state[(tour, pid)] = dict of feature columns reflecting that player's
        state AT (= just before) their most recent match in our corpus.
    """
    log("building player_state index…")
    # Merge feature parquets onto matches
    df = (matches
          .merge(elo, on=["match_id", "tour"], how="left")
          .merge(rf, on=["match_id", "tour"], how="left")
          .merge(h2h, on=["match_id", "tour"], how="left")
          .merge(fat, on=["match_id", "tour"], how="left")
          .merge(sv, on=["match_id", "tour"], how="left"))
    if inj is not None:
        df = df.merge(inj, on=["match_id", "tour"], how="left")
    if mot is not None:
        df = df.merge(mot, on=["match_id", "tour"], how="left")
    df = df.sort_values(["tour", "match_date", "tourney_id", "match_num"]) \
            .reset_index(drop=True)

    state: dict[tuple[str, int], dict] = {}
    # Pre-extract per-player by row scan
    p1_cols = [c for c in df.columns if c.endswith("_p1")]
    p2_cols = [c for c in df.columns if c.endswith("_p2")]
    base_carry = ["match_date", "tour", "surface", "tourney_name"]

    for r in df.itertuples(index=False):
        for who, pid_col, suffix in (("p1", "p1_id", "_p1"),
                                       ("p2", "p2_id", "_p2")):
            pid = getattr(r, pid_col)
            if pid is None or (isinstance(pid, float) and np.isnan(pid)):
                continue
            key = (r.tour, int(pid))
            entry = {
                "last_match_date": r.match_date,
                "last_surface": r.surface,
                "last_tournament": r.tourney_name,
                "p1_age": r.p1_age if who == "p1" else r.p2_age,
                "p1_ht":  r.p1_ht  if who == "p1" else r.p2_ht,
                "p1_hand": r.p1_hand if who == "p1" else r.p2_hand,
                "p1_rank": r.p1_rank if who == "p1" else r.p2_rank,
            }
            # Copy the player's _p1 or _p2 features into a who-agnostic dict
            other_suffix = suffix
            for col in df.columns:
                if col.endswith(other_suffix):
                    base_col = col[:-len(other_suffix)]
                    entry[base_col] = getattr(r, col)
            state[key] = entry
    log(f"  state index built: {len(state)} (tour, player) entries")
    return state


def _per_surface_state(matches: pd.DataFrame, elo: pd.DataFrame,
                        rf: pd.DataFrame, sv: pd.DataFrame
                        ) -> dict:
    """Surface-specific state per (tour, player_id, surface) — for use
    when today's surface differs from the player's most-recent match.

    For elo_surf etc. we want the player's most recent state ON THIS
    SURFACE. Falls back to overall if no surface history.
    """
    df = (matches
          .merge(elo, on=["match_id", "tour"], how="left")
          .merge(rf, on=["match_id", "tour"], how="left")
          .merge(sv, on=["match_id", "tour"], how="left"))
    df = df.sort_values(["tour", "match_date", "tourney_id", "match_num"])
    state: dict[tuple[str, int, str], dict] = {}
    for r in df.itertuples(index=False):
        for who, pid_col, suffix in (("p1", "p1_id", "_p1"),
                                       ("p2", "p2_id", "_p2")):
            pid = getattr(r, pid_col)
            if pid is None or (isinstance(pid, float) and np.isnan(pid)):
                continue
            key = (r.tour, int(pid), r.surface)
            entry = {
                "last_match_date": r.match_date,
            }
            for col in df.columns:
                if col.endswith(suffix):
                    base = col[:-len(suffix)]
                    entry[base] = getattr(r, col)
            state[key] = entry
    return state


def _h2h_state(matches: pd.DataFrame, h2h: pd.DataFrame) -> dict:
    """For each (tour, p1, p2) sorted pair, the most-recent post-match
    H2H state (their cumulative head-to-head record AFTER the last match)."""
    df = matches.merge(h2h, on=["match_id", "tour"], how="left") \
                .sort_values(["tour", "match_date", "tourney_id", "match_num"])
    state: dict[tuple[str, int, int], dict] = {}
    for r in df.itertuples(index=False):
        p1, p2 = int(r.p1_id), int(r.p2_id)
        if p1 > p2:
            # shouldn't happen — canonical order — but defensive
            p1, p2 = p2, p1
        key = (r.tour, p1, p2)
        # Snapshot the AFTER-this-match H2H — easier than the pre-match
        prev_n = state.get(key, {}).get("h2h_n_total", 0)
        prev_p1_wins = state.get(key, {}).get("h2h_p1_wins", 0)
        new_n = prev_n + 1
        new_p1_wins = prev_p1_wins + int(r.won_by_p1)
        state[key] = {
            "h2h_n_total": new_n,
            "h2h_p1_wins": new_p1_wins,
            "h2h_p1_winrate": new_p1_wins / new_n,
            "last_match_date": r.match_date,
        }
    return state


# ---------------------------------------------------------------------------
# Feature vector construction for a (p1, p2, surface, today) tuple
# ---------------------------------------------------------------------------

DEFAULTS_FOR_MISSING = {
    "rolling_winrate_l20": 0.5,
    "surf_winrate_l20": 0.5,
    "surf_setwin_l20": 0.5,
    "overall_winrate_l20": 0.5,
    "days_since_last": 60.0,
    "mins_last_7d": 0.0,
    "mins_last_14d": 0.0,
    "matches_last_7d": 0,
    # Rank cap changed from 999 → 250 on 2026-05-18 — see
    # feedback_rank_missing_bug. p1_rank_missing / p2_rank_missing
    # binary flags now mark imputed values for the model.
    "rank": 250.0,
    "age": 25.0,
    "ht": 183.0,
    "hand": "R",
    # Serve defaults — tour-typical means
    "serve_holdpct_l20": 0.726,
    "serve_brkpct_l20":  0.287,
    "serve_ptwon_l20":   0.608,
    "serve_retptwon_l20":0.399,
    "serve_1stin_l20":   0.62,
    "serve_1stwon_l20":  0.73,
    "serve_2ndwon_l20":  0.51,
    "serve_ace_rate_l20":0.062,
    "serve_df_rate_l20": 0.034,
    # Injury proxy defaults
    "decay_ret": 0.0,
    "decay_wo": 0.0,
}


def _get_player_feature(state: dict, key: tuple, base: str,
                         default_key: str = None):
    """Get a feature value from the state dict, with sensible defaults."""
    entry = state.get(key) or {}
    val = entry.get(base)
    if val is None or (isinstance(val, float) and np.isnan(val)):
        return DEFAULTS_FOR_MISSING.get(default_key or base, 0.0)
    return val


def build_feature_row(p1_id: int, p2_id: int, tour: str,
                       surface: str, today: datetime,
                       overall_state: dict, surf_state: dict,
                       h2h_state: dict,
                       p1_name: str, p2_name: str,
                       bestof: int, tourney_level: str, round_str: str) -> dict:
    """Build the model's feature dict for a hypothetical match between
    p1_id and p2_id on the given surface today."""
    # Today as pd.Timestamp for date-diff computation
    today_dt = pd.Timestamp(today.astimezone(timezone.utc).replace(tzinfo=None))

    ov1 = overall_state.get((tour, p1_id), {})
    ov2 = overall_state.get((tour, p2_id), {})
    sf1 = surf_state.get((tour, p1_id, surface), ov1)  # fallback to overall
    sf2 = surf_state.get((tour, p2_id, surface), ov2)

    # Days idle since each player's last seen match
    def _days_idle(entry: dict) -> float:
        dt = entry.get("last_match_date") if entry else None
        if dt is None:
            return DEFAULTS_FOR_MISSING["days_since_last"]
        delta_days = (today_dt - pd.Timestamp(dt)).days
        return float(max(0, delta_days))

    feat = {}
    # Surface one-hots
    feat["surface_hard"] = 1 if surface == "Hard" else 0
    feat["surface_clay"] = 1 if surface == "Clay" else 0
    feat["surface_grass"] = 1 if surface == "Grass" else 0
    feat["bestof_5"] = 1 if bestof == 5 else 0
    feat["tourney_level_ord"] = {"G": 6, "F": 5, "M": 4, "PM": 4, "P": 3,
                                    "A": 3, "I": 3, "O": 2, "W": 2, "D": 1,
                                    "C": 0, "T": -1}.get(tourney_level, -1)
    feat["round_ord"] = {"R128": 1, "R64": 2, "R32": 3, "R16": 4, "QF": 5,
                           "SF": 6, "F": 7, "BR": 4, "RR": 3,
                           "Q": 0, "UNK": 0}.get(round_str, 0)
    feat["is_slam"] = 1 if tourney_level == "G" else 0
    # Tier flag (1 = main tour, 0 = Challenger/WTA-125/Futures). Mirrors
    # build_base_dataframe.py encoding so model gets a consistent signal.
    # T (Futures) hits the gate anyway; we still need a defined value
    # because the prediction runs before the gate decision. Treat T as
    # closer to Challenger than tour for the feature value.
    feat["match_tier_ord"] = 1 if tourney_level in ("G", "F", "M", "PM",
                                                          "P", "A", "I",
                                                          "O", "W", "D") else 0
    # Elo
    feat["elo_overall_p1"] = ov1.get("elo_overall", 1500.0)
    feat["elo_overall_p2"] = ov2.get("elo_overall", 1500.0)
    feat["elo_surf_p1"]    = sf1.get("elo_surf", ov1.get("elo_overall", 1500.0))
    feat["elo_surf_p2"]    = sf2.get("elo_surf", ov2.get("elo_overall", 1500.0))
    feat["elo_overall_diff"] = feat["elo_overall_p1"] - feat["elo_overall_p2"]
    feat["elo_surf_diff"]    = feat["elo_surf_p1"] - feat["elo_surf_p2"]
    feat["n_surf_min"] = min(sf1.get("n_surf", 0), sf2.get("n_surf", 0))
    feat["n_overall_min"] = min(ov1.get("n_overall", 0), ov2.get("n_overall", 0))
    # Ranking — track whether each rank was imputed (residual analysis
    # 2026-05-18 found imputed ranks were being treated as actual values,
    # generating spurious confident edges; see feedback_rank_missing_bug.md).
    _r1_raw = ov1.get("p1_rank")
    _r2_raw = ov2.get("p1_rank")
    r1_missing = (_r1_raw is None
                       or (isinstance(_r1_raw, float) and np.isnan(_r1_raw)))
    r2_missing = (_r2_raw is None
                       or (isinstance(_r2_raw, float) and np.isnan(_r2_raw)))
    r1 = DEFAULTS_FOR_MISSING["rank"] if r1_missing else _r1_raw
    r2 = DEFAULTS_FOR_MISSING["rank"] if r2_missing else _r2_raw
    # Cap real ranks at the same value as the missing-sentinel — the
    # `*_rank_missing` flag carries the imputation signal so the model
    # can distinguish "actually ranked 250" from "data missing".
    r1 = min(float(r1), DEFAULTS_FOR_MISSING["rank"])
    r2 = min(float(r2), DEFAULTS_FOR_MISSING["rank"])
    feat["p1_rank"] = r1
    feat["p2_rank"] = r2
    feat["p1_rank_missing"] = int(r1_missing)
    feat["p2_rank_missing"] = int(r2_missing)
    feat["rank_log_diff"] = float(np.log(max(r2, 1)) - np.log(max(r1, 1)))
    # Attributes
    a1 = ov1.get("p1_age") or DEFAULTS_FOR_MISSING["age"]
    a2 = ov2.get("p1_age") or DEFAULTS_FOR_MISSING["age"]
    h1 = ov1.get("p1_ht")  or DEFAULTS_FOR_MISSING["ht"]
    h2 = ov2.get("p1_ht")  or DEFAULTS_FOR_MISSING["ht"]
    feat["age_diff"] = (a1 or 25) - (a2 or 25)
    feat["height_diff"] = (h1 or 183) - (h2 or 183)
    hand1 = ov1.get("p1_hand") or "R"
    hand2 = ov2.get("p1_hand") or "R"
    feat["hand_RR"] = int(hand1 == "R" and hand2 == "R")
    feat["hand_RL"] = int(hand1 == "R" and hand2 == "L")
    feat["hand_LR"] = int(hand1 == "L" and hand2 == "R")
    feat["hand_LL"] = int(hand1 == "L" and hand2 == "L")
    # Rolling form (use SURFACE state for surf_*, OVERALL state for overall_*)
    for who, st_ov, st_sf in (("p1", ov1, sf1), ("p2", ov2, sf2)):
        feat[f"surf_winrate_l20_{who}"] = st_sf.get(
            "surf_winrate_l20", DEFAULTS_FOR_MISSING["surf_winrate_l20"]) or 0.5
        feat[f"surf_setwin_l20_{who}"] = st_sf.get(
            "surf_setwin_l20", DEFAULTS_FOR_MISSING["surf_setwin_l20"]) or 0.5
        feat[f"overall_winrate_l20_{who}"] = st_ov.get(
            "overall_winrate_l20", DEFAULTS_FOR_MISSING["overall_winrate_l20"]) or 0.5
    # NOTE: L5 / L10 winrate columns exist in rolling_form.parquet but are
    # NOT included in FEATURES — they regressed Δρ² in A/B (2026-05-18).
    # See feedback_tennis_literature_ablate for the same pattern.
    # H2H
    a, b = sorted((p1_id, p2_id))
    h_key = (tour, a, b)
    h_state = h2h_state.get(h_key, {})
    h_n = h_state.get("h2h_n_total", 0)
    feat["h2h_n_total"] = h_n
    h_wr = h_state.get("h2h_p1_winrate", 0.5)
    # h2h_p1_winrate is keyed on (a, b) where a < b → so it's already from
    # the "lower-id" perspective. Since our canonical p1 IS the lower id, this
    # matches.
    feat["h2h_p1_winrate"] = h_wr if h_n > 0 else 0.5
    # Fatigue (computed live)
    feat["days_since_last_p1"] = _days_idle(ov1)
    feat["days_since_last_p2"] = _days_idle(ov2)
    feat["mins_last_7d_p1"] = ov1.get("mins_last_7d", 0.0) or 0.0
    feat["mins_last_7d_p2"] = ov2.get("mins_last_7d", 0.0) or 0.0
    feat["mins_last_14d_p1"] = ov1.get("mins_last_14d", 0.0) or 0.0
    feat["mins_last_14d_p2"] = ov2.get("mins_last_14d", 0.0) or 0.0
    feat["matches_last_7d_p1"] = ov1.get("matches_last_7d", 0) or 0
    feat["matches_last_7d_p2"] = ov2.get("matches_last_7d", 0) or 0
    # Serve (use surface state when available)
    SERVE_KEYS = ("holdpct_l20", "brkpct_l20", "ptwon_l20", "retptwon_l20",
                    "1stin_l20", "1stwon_l20", "2ndwon_l20",
                    "ace_rate_l20", "df_rate_l20")
    for who, st in (("p1", sf1), ("p2", sf2)):
        for k in SERVE_KEYS:
            base = f"serve_{k}"
            feat[f"{base}_{who}"] = st.get(base, DEFAULTS_FOR_MISSING.get(base, 0.0)) or DEFAULTS_FOR_MISSING.get(base, 0.0)
    # Diff features for the primary 3 serve axes
    feat["serve_holdpct_diff_l20"] = feat["serve_holdpct_l20_p1"] - feat["serve_holdpct_l20_p2"]
    feat["serve_brkpct_diff_l20"]  = feat["serve_brkpct_l20_p1"] - feat["serve_brkpct_l20_p2"]
    feat["serve_ptwon_diff_l20"]   = feat["serve_ptwon_l20_p1"] - feat["serve_ptwon_l20_p2"]
    # Composites
    feat["serve_adv_p1"] = feat["serve_ptwon_l20_p1"] - feat["serve_retptwon_l20_p2"]
    feat["serve_adv_p2"] = feat["serve_ptwon_l20_p2"] - feat["serve_retptwon_l20_p1"]
    feat["serve_adv_diff"] = feat["serve_adv_p1"] - feat["serve_adv_p2"]
    feat["completeness_p1"] = feat["serve_ptwon_l20_p1"] * feat["serve_retptwon_l20_p1"]
    feat["completeness_p2"] = feat["serve_ptwon_l20_p2"] * feat["serve_retptwon_l20_p2"]
    feat["completeness_diff"] = feat["completeness_p1"] - feat["completeness_p2"]
    # Injury proxy
    feat["decay_ret_p1"] = ov1.get("decay_ret", 0.0) or 0.0
    feat["decay_ret_p2"] = ov2.get("decay_ret", 0.0) or 0.0
    feat["decay_wo_p1"]  = ov1.get("decay_wo", 0.0) or 0.0
    feat["decay_wo_p2"]  = ov2.get("decay_wo", 0.0) or 0.0
    return feat


# ---------------------------------------------------------------------------
# Polymarket live midpoint
# ---------------------------------------------------------------------------

def fetch_midpoint(token_id: str) -> float | None:
    """Get the live midpoint price for a CLOB token."""
    try:
        r = requests.get(f"{CLOB}/midpoint",
                          params={"token_id": token_id},
                          headers=UA, timeout=TIMEOUT)
        if r.ok:
            return float(r.json().get("mid", 0))
    except Exception as exc:
        log(f"  midpoint fail {token_id[:16]}: {exc}")
    return None


# ---------------------------------------------------------------------------
# Discord
# ---------------------------------------------------------------------------

def discord_post(content: str, embeds: list[dict] | None = None,
                    webhook_env: str = "TENNIS_CLAY_DISCORD_WEBHOOK",
                    prefix: str = "[paper-tennis]") -> None:
    """Post to a tennis Discord channel. The env var selects WHICH channel:
       TENNIS_CLAY_DISCORD_WEBHOOK — WTA Clay deployed slice
       TENNIS_ATP_DISCORD_WEBHOOK  — legacy/manual ATP paper channel
    """
    webhook = os.environ.get(webhook_env, "").strip()
    if not webhook:
        log(f"  discord: {webhook_env} not set — skipped")
        return
    body: dict = {"content": f"{prefix} {content}"[:2000]}
    n_embeds = 0
    if embeds:
        body["embeds"] = embeds[:DISCORD_EMBED_CAP]
        n_embeds = len(body["embeds"])
    try:
        r = requests.post(webhook, json=body, timeout=10)
        if not r.ok:
            log(f"  discord {r.status_code}: {r.text[:200]}")
        else:
            log(f"  discord posted {n_embeds} embed(s) → {r.status_code}  "
                f"({webhook_env})")
    except Exception as exc:
        log(f"  discord post failed: {exc}")


def _fmt(v, fmt: str = ".2f") -> str:
    """Compact format, '-' for NaN/None."""
    if v is None:
        return "—"
    try:
        x = float(v)
        if x != x:
            return "—"
        return format(x, fmt)
    except (TypeError, ValueError):
        return "—"


def _two_col(label: str, p1v, p2v, fmt: str = ".2f") -> str:
    """Single line of a side-by-side comparison block."""
    return f"`{label:<14}` `{_fmt(p1v, fmt):>8}` `{_fmt(p2v, fmt):>8}`"


def _compact_feature_block(feat: dict, p1: str, p2: str) -> str:
    """Side-by-side block for the primary-bets channel.

    Trimmed to headline-tier features (Elo, rank, surf winrate, serve
    composites) — fits Discord's 1024-char field-value cap and surfaces
    the most load-bearing inputs without the full per-section embeds.

    Rank is shown with "*" suffix when imputed (rank_missing=True) so the
    operator can spot the gate-trigger case at a glance.
    """
    def f(v, fmt=".2f"):
        return _fmt(v, fmt)
    p1s = (p1 or "p1")[:8]
    p2s = (p2 or "p2")[:8]
    # Rank display — mark imputed ranks with asterisk
    r1_str = f(feat.get('p1_rank'),'.0f') + ('*' if feat.get('p1_rank_missing') else '')
    r2_str = f(feat.get('p2_rank'),'.0f') + ('*' if feat.get('p2_rank_missing') else '')
    lines = [
        "```",
        f"{'':14}{p1s:>8}  {p2s:>8}",
        f"elo overall   {f(feat.get('elo_overall_p1'),'.0f'):>8}  {f(feat.get('elo_overall_p2'),'.0f'):>8}",
        f"elo surface   {f(feat.get('elo_surf_p1'),'.0f'):>8}  {f(feat.get('elo_surf_p2'),'.0f'):>8}",
        f"rank          {r1_str:>8}  {r2_str:>8}",
        f"surf winrate  {f(feat.get('surf_winrate_l20_p1')):>8}  {f(feat.get('surf_winrate_l20_p2')):>8}",
        f"overall l20   {f(feat.get('overall_winrate_l20_p1')):>8}  {f(feat.get('overall_winrate_l20_p2')):>8}",
        f"serve hold%   {f(feat.get('serve_holdpct_l20_p1'),'.3f'):>8}  {f(feat.get('serve_holdpct_l20_p2'),'.3f'):>8}",
        f"serve adv     {f(feat.get('serve_adv_p1'),'+.3f'):>8}  {f(feat.get('serve_adv_p2'),'+.3f'):>8}",
        f"completeness  {f(feat.get('completeness_p1'),'.3f'):>8}  {f(feat.get('completeness_p2'),'.3f'):>8}",
        f"days idle     {f(feat.get('days_since_last_p1'),'.0f'):>8}  {f(feat.get('days_since_last_p2'),'.0f'):>8}",
        "```",
    ]
    return "\n".join(lines)


def build_embed(decision: str, side: str, p1: str, p2: str,
                 surface: str, tournament: str, round_str: str,
                 p_raw: float, p_cal: float, p_blend: float,
                 p_pm: float, fill: float,
                 edge: float, kelly_pct: float, stake: float,
                 bankroll: float, gst_iso: str,
                 alpha: float, gamma: float,
                 feat: dict,
                 gate_reason: str = "",
                 edge_threshold: float = 0.08,
                 pm_event_slug: str | None = None) -> dict:
    """Rich BET/PASS embed showing the model's input features side-by-side.

    Designed for at-a-glance verification: the operator can read all the
    headline features the model used and spot obvious staleness/errors.
    """
    color = 0x2ecc71 if decision == "BET" else 0x95a5a6
    title = (f"[clay/{surface}] {decision} {side.upper()}: "
                f"{p1 if side == 'p1' else p2}"
                if decision == "BET"
                else f"[clay/{surface}] {decision}  {p1} vs {p2}")
    # gate_reason categories (updated 2026-05-18):
    #   HARD gates (force PASS regardless of edge):
    #     stale_block (>180d idle), thin_history (<20 priors),
    #     low_tier (tier_ord<3), unranked (max rank>=250),
    #     missing_inputs_p1/p2 (any required L20-derived serve/surface
    #     feature is NaN — added after the Wong/B.Harris bet)
    #   SOFT warnings (informational only):
    #     stale_data (>180d), soft_stale (>60d)
    HARD_GATE_KEYS = ("stale_block", "thin_history", "low_tier",
                      "unranked", "missing_inputs", "cal_saturation")
    is_hard_gated = any(k in (gate_reason or "") for k in HARD_GATE_KEYS)

    # Rank-anchor risk (added 2026-05-18): flags BETs where model picks the
    # higher-ranked player against surface-Elo + surface-form. Exactly the
    # article's "ranking anchoring" failure mode (Rinderknech vs Tirante).
    # Doesn't gate the bet — surfaces a warning so the operator can choose
    # to skip or downsize. Trigger criteria:
    #   1. It's a BET (we're picking a side)
    #   2. Our pick has BETTER rank (lower rank #) than the fade
    #   3. AND surface Elo favors the FADE (signed by side)
    #   4. AND L20 surface winrate favors the FADE (signed by side)
    rank_anchor_warn = ""
    if decision == "BET":
        my_rk = feat.get('p1_rank') if side == 'p1' else feat.get('p2_rank')
        opp_rk = feat.get('p2_rank') if side == 'p1' else feat.get('p1_rank')
        my_elo_surf = feat.get('elo_surf_p1') if side == 'p1' else feat.get('elo_surf_p2')
        opp_elo_surf = feat.get('elo_surf_p2') if side == 'p1' else feat.get('elo_surf_p1')
        my_wr = feat.get('surf_winrate_l20_p1') if side == 'p1' else feat.get('surf_winrate_l20_p2')
        opp_wr = feat.get('surf_winrate_l20_p2') if side == 'p1' else feat.get('surf_winrate_l20_p1')
        try:
            if (my_rk is not None and opp_rk is not None
                    and my_rk < opp_rk
                    and my_elo_surf is not None and opp_elo_surf is not None
                    and my_elo_surf < opp_elo_surf
                    and my_wr is not None and opp_wr is not None
                    and my_wr < opp_wr):
                rank_anchor_warn = (
                    f"🔴 RANK-ANCHOR RISK: model picks #{int(my_rk)} over #{int(opp_rk)} "
                    f"but surface elo {int(my_elo_surf)}<{int(opp_elo_surf)} AND "
                    f"L20 winrate {my_wr:.2f}<{opp_wr:.2f} — see feedback_rank_missing_bug")
        except (TypeError, ValueError):
            pass

    desc_lines = [f"**{tournament}** {round_str}  •  starts {gst_iso}"]
    if decision == "PASS":
        if is_hard_gated:
            desc_lines.append(f"🛑 GATED PASS: `{gate_reason}`")
        elif gate_reason:
            desc_lines.append(f"💤 PASS: `|edge|={abs(edge):.3f} "
                                          f"< {edge_threshold:.2f}`  "
                                          f"⚠️ flags: `{gate_reason}`")
        else:
            desc_lines.append(f"💤 PASS: `|edge|={abs(edge):.3f} "
                                          f"< threshold={edge_threshold:.2f}`")
    else:  # BET
        if rank_anchor_warn:
            desc_lines.append(rank_anchor_warn)
        if gate_reason:
            desc_lines.append(f"⚠️ soft warnings: `{gate_reason}`")
    desc = "\n".join(desc_lines)

    # Probabilities + decision
    probs_block = (f"`p_raw   ={_fmt(p_raw, '.3f')}`  "
                     f"`p_cal   ={_fmt(p_cal, '.3f')}`  "
                     f"`p_blend ={_fmt(p_blend, '.3f')}`\n"
                     f"`p_market={_fmt(p_pm, '.3f')}`  "
                     f"`fill    ={_fmt(fill, '.3f')}`  "
                     f"`edge    ={_fmt(edge, '+.3f')}`\n"
                     f"`α={_fmt(alpha, '+.2f')}  γ={_fmt(gamma, '+.2f')}`  "
                     f"`kelly_pct={_fmt(kelly_pct, '.3f')}`  "
                     f"`stake=${_fmt(stake, '.2f')}`  bk=${bankroll:.0f}")

    # Header row for two-col comparison
    head = f"`feature       ` `      p1` `      p2`\n"

    # Rating block
    surf_l = surface.lower()
    rating = head + "\n".join([
        _two_col("elo_overall", feat["elo_overall_p1"], feat["elo_overall_p2"], ".0f"),
        _two_col(f"elo_{surf_l}", feat["elo_surf_p1"], feat["elo_surf_p2"], ".0f"),
        f"`elo_diff      ` overall=`{_fmt(feat['elo_overall_diff'], '+.0f')}`  "
        f"surf=`{_fmt(feat['elo_surf_diff'], '+.0f')}`  "
        f"log_rank_diff=`{_fmt(feat['rank_log_diff'], '+.2f')}`",
        _two_col("rank", feat["p1_rank"], feat["p2_rank"], ".0f"),
    ])

    # Form block (surface-specific + overall)
    form = head + "\n".join([
        _two_col("surf_winrate", feat["surf_winrate_l20_p1"], feat["surf_winrate_l20_p2"], ".2f"),
        _two_col("surf_setwin",  feat["surf_setwin_l20_p1"],  feat["surf_setwin_l20_p2"], ".2f"),
        _two_col("overall_winrate", feat["overall_winrate_l20_p1"],
                                       feat["overall_winrate_l20_p2"], ".2f"),
    ])

    # Serve block
    serve = head + "\n".join([
        _two_col("hold%", feat["serve_holdpct_l20_p1"], feat["serve_holdpct_l20_p2"], ".3f"),
        _two_col("brk%",  feat["serve_brkpct_l20_p1"],  feat["serve_brkpct_l20_p2"], ".3f"),
        _two_col("ptwon%", feat["serve_ptwon_l20_p1"], feat["serve_ptwon_l20_p2"], ".3f"),
        _two_col("retptwon%", feat["serve_retptwon_l20_p1"], feat["serve_retptwon_l20_p2"], ".3f"),
        _two_col("ace_rate", feat["serve_ace_rate_l20_p1"], feat["serve_ace_rate_l20_p2"], ".3f"),
        _two_col("serve_adv", feat["serve_adv_p1"], feat["serve_adv_p2"], "+.3f"),
        _two_col("completeness", feat["completeness_p1"], feat["completeness_p2"], ".3f"),
    ])

    # Context (h2h + fatigue + injury)
    h2h_n = int(feat.get("h2h_n_total") or 0)
    h2h_wr = feat.get("h2h_p1_winrate")
    h2h_line = (f"h2h: {h2h_n} priors, p1 winrate={_fmt(h2h_wr, '.2f')}"
                if h2h_n > 0 else "h2h: no prior meetings")
    fatigue = (
        f"`days_idle    ` `{_fmt(feat['days_since_last_p1'], '.0f'):>8}` `{_fmt(feat['days_since_last_p2'], '.0f'):>8}`\n"
        f"`mins_last_7d ` `{_fmt(feat['mins_last_7d_p1'], '.0f'):>8}` `{_fmt(feat['mins_last_7d_p2'], '.0f'):>8}`\n"
        f"`matches_7d   ` `{_fmt(feat['matches_last_7d_p1'], '.0f'):>8}` `{_fmt(feat['matches_last_7d_p2'], '.0f'):>8}`"
    )
    injury_p1 = feat.get("decay_ret_p1", 0) + feat.get("decay_wo_p1", 0)
    injury_p2 = feat.get("decay_ret_p2", 0) + feat.get("decay_wo_p2", 0)
    injury_line = ""
    if injury_p1 > 0 or injury_p2 > 0:
        injury_line = (f"\n⚠️ injury proxy decay — "
                         f"p1: ret={_fmt(feat['decay_ret_p1'], '.2f')} "
                         f"wo={_fmt(feat['decay_wo_p1'], '.2f')}  "
                         f"p2: ret={_fmt(feat['decay_ret_p2'], '.2f')} "
                         f"wo={_fmt(feat['decay_wo_p2'], '.2f')}")
    context = head + fatigue + "\n" + h2h_line + injury_line

    fields = [
        {"name": "probabilities & sizing", "value": probs_block[:1024],
         "inline": False},
        {"name": "rating", "value": rating[:1024], "inline": False},
        {"name": "form (L20)", "value": form[:1024], "inline": True},
        {"name": "serve (L20)", "value": serve[:1024], "inline": True},
        {"name": "context", "value": context[:1024], "inline": False},
    ]
    embed = {"title": title[:256], "description": desc[:1024],
                "color": color, "fields": fields}
    if pm_event_slug:
        embed["url"] = f"https://polymarket.com/event/{pm_event_slug}"
    return embed


# ---------------------------------------------------------------------------
# Main inference loop
# ---------------------------------------------------------------------------

def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--tour", choices=("atp", "wta", "both"), default="both")
    ap.add_argument("--no-discord", action="store_true")
    ap.add_argument("--snapshot", default="pretip",
                    help="Snapshot label written to CSV (e.g. pretip / morning)")
    ap.add_argument("--window-hours", type=float, default=24.0,
                    help="Look ahead this many hours from now for events")
    ap.add_argument("--bankroll", type=float, default=100.0)
    ap.add_argument("--dry-run", action="store_true",
                    help="Skip CSV write")
    ap.add_argument("--dump-features", metavar="PATH",
                    help="Write per-event feature vectors to PATH as JSON. "
                         "Useful for input-value review without persisting "
                         "the run to paper_trades.csv (combine with --dry-run "
                         "and --no-discord).")
    args = ap.parse_args()

    log(f"=== predict_today START tour={args.tour} window={args.window_hours}h "
        f"snapshot={args.snapshot} ===")

    # Load artifact
    with (DATA / "artifact.pkl").open("rb") as f:
        bundle = pickle.load(f)
    log(f"loaded artifact (trained {bundle['meta']['trained_at_utc']})")

    # Load feature parquets ONCE
    matches = pd.read_parquet(DATA / "matches.parquet")
    elo = pd.read_parquet(DATA / "elo.parquet")
    rf  = pd.read_parquet(DATA / "rolling_form.parquet")
    h2h_p = pd.read_parquet(DATA / "h2h.parquet")
    fat = pd.read_parquet(DATA / "fatigue.parquet")
    sv  = pd.read_parquet(DATA / "serve_features.parquet")
    inj_path = DATA / "injury_proxy.parquet"
    inj = pd.read_parquet(inj_path) if inj_path.exists() else None
    mot_path = DATA / "motivation_features.parquet"
    mot = pd.read_parquet(mot_path) if mot_path.exists() else None
    log(f"loaded feature parquets ({len(matches)} matches)")

    # Build state indexes
    overall_state = _build_player_state(matches, elo, rf, h2h_p, fat, sv, inj, mot)
    surf_state    = _per_surface_state(matches, elo, rf, sv)
    h2h_state     = _h2h_state(matches, h2h_p)

    # Overlay most-recent published WTA/ATP rank from the weekly rankings
    # file — the per-match `p1_rank` can be 1-2 months stale during
    # in-season gaps. See `_latest_ranks` docstring.
    latest_ranks = _latest_ranks(DATA)
    if latest_ranks:
        n_refreshed = _apply_latest_ranks(overall_state, latest_ranks)
        log(f"  refreshed {n_refreshed} player ranks from weekly "
            f"rankings file (most-recent snapshot)")

    # Build player_id index for name resolution
    last_token_to_pids: dict[tuple[str, str], list] = {}
    player_last_match: dict[tuple[str, int], pd.Timestamp] = {}
    for tour in ("atp", "wta"):
        p_path = DATA / f"{tour}_players.parquet"
        if not p_path.exists():
            continue
        plyrs = pd.read_parquet(p_path)
        for r in plyrs.itertuples(index=False):
            if pd.isna(r.player_id):
                continue
            pid = int(r.player_id)
            full = (r.name or "").strip()
            last = _last_token(full)
            if last:
                last_token_to_pids.setdefault((tour, last), []).append((pid, full))
    # Player last match
    for tour, pid in overall_state:
        e = overall_state[(tour, pid)]
        player_last_match[(tour, pid)] = e.get("last_match_date")
    log(f"name index: {len(last_token_to_pids)} (tour, last_token) keys")

    # Load gamma cache
    gm = json.loads((DATA / "gamma_events.json").read_text())
    log(f"gamma cache: {len(gm)} events")

    # Filter to upcoming matches in window
    now = datetime.now(timezone.utc)
    window_end = now + timedelta(hours=args.window_hours)
    upcoming = []
    for slug, ev in gm.items():
        m = ev.get("market") or {}
        gst = m.get("gameStartTime")
        if not gst:
            continue
        gst_str = str(gst).strip()
        if " " in gst_str and "T" not in gst_str:
            gst_str = gst_str.replace(" ", "T", 1)
        gst_str = gst_str.replace("Z", "+00:00")
        if gst_str.endswith("+00"):
            gst_str = gst_str + ":00"
        try:
            gst_dt = datetime.fromisoformat(gst_str)
            if gst_dt.tzinfo is None:
                gst_dt = gst_dt.replace(tzinfo=timezone.utc)
        except ValueError:
            continue
        if not (now <= gst_dt <= window_end):
            continue
        tour = ev.get("tour")
        if args.tour != "both" and tour != args.tour:
            continue
        upcoming.append((slug, ev, gst_dt))
    upcoming.sort(key=lambda x: x[2])
    log(f"upcoming in next {args.window_hours}h: {len(upcoming)} events")

    if not upcoming:
        log("no upcoming events — exiting")
        return 0

    # Regime check — added 2026-05-25 after the 5/22 gamma-cache wipe
    # broke calibration for 3 days. If artifact health or recent
    # calibration tripped, every BET decision becomes PASS with
    # gate_reason=regime_warning. Cheap to call: just reads files.
    regime_status: dict[str, dict] = {}
    try:
        sys.path.insert(0, "/opt/shared")
        sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent
                                          / "shared"))
        from regime_monitor import check_regime
        for tour in ("atp", "wta"):
            regime_status[tour] = check_regime(f"tennis-{tour}")
            r = regime_status[tour]
            badge = ("WARMUP" if r.get("state") == "warmup"
                         else ("✓" if r["ok"] else "⚠ REGIME_WARN"))
            log(f"  regime[{tour}]: {badge}  {r['summary']}")
    except Exception as exc:
        log(f"  regime check failed (non-fatal): {exc}")

    rows_for_csv: list[dict] = []
    clay_bet_embeds: list[dict] = []
    clay_scan_count = 0
    clay_scan_decisions = {"BET": 0, "PASS": 0}
    atp_embeds: list[dict] = []
    feature_rows: list[dict] = []   # only populated when --dump-features set
    decisions = {"BET": 0, "PASS": 0, "SKIP": 0}

    for slug, ev, gst_dt in upcoming:
        m = ev.get("market") or {}
        title = ev.get("title") or ""
        parsed = parse_title(title)
        if not parsed:
            log(f"  SKIP unparseable title: {title}")
            decisions["SKIP"] += 1
            continue
        pm_tournament, name_a, name_b = parsed
        tour = ev.get("tour")
        bundle_t = bundle.get(tour)
        if bundle_t is None:
            log(f"  SKIP no artifact for tour={tour}: {slug}")
            decisions["SKIP"] += 1
            continue

        # Resolve players
        pa = resolve_player(tour, name_a, last_token_to_pids, player_last_match)
        pb = resolve_player(tour, name_b, last_token_to_pids, player_last_match)
        if not pa or not pb:
            log(f"  SKIP can't resolve players: {name_a} | {name_b} ({slug})")
            decisions["SKIP"] += 1
            continue
        pa_id, pa_full = pa
        pb_id, pb_full = pb

        # Canonical-order p1=lower id, p2=higher id
        if pa_id < pb_id:
            p1_id, p2_id = pa_id, pb_id
            p1_name, p2_name = pa_full, pb_full
            p1_pm_name, p2_pm_name = name_a, name_b
            outcomes = m.get("outcomes") or []
            tokens = m.get("clobTokenIds") or []
            idx_p1 = 0
        else:
            p1_id, p2_id = pb_id, pa_id
            p1_name, p2_name = pb_full, pa_full
            p1_pm_name, p2_pm_name = name_b, name_a
            outcomes = m.get("outcomes") or []
            tokens = m.get("clobTokenIds") or []
            idx_p1 = 1
        if len(tokens) != 2 or len(outcomes) != 2:
            log(f"  SKIP bad outcomes/tokens: {slug}")
            decisions["SKIP"] += 1
            continue
        idx_p2 = 1 - idx_p1
        token_p1 = str(tokens[idx_p1])
        token_p2 = str(tokens[idx_p2])

        # Surface
        surface = resolve_surface(pm_tournament, gst_dt)
        if surface is None:
            log(f"  SKIP unknown surface for {pm_tournament}: {slug}")
            decisions["SKIP"] += 1
            continue

        # Tier classification via the proper lookup table + Challenger
        # heuristics. Fixed 2026-05-21 — was a sparse hardcoded tlvl_map
        # that defaulted everything else to 'A', leaking Challengers past
        # the tier gate. See classify_tournament_level().
        tourney_level = classify_tournament_level(pm_tournament, tour)
        # Best-of: 5 only at Slams (men's). The level-G match catches all 5
        # current Slams via the JSON map.
        bestof = 5 if (tour == "atp" and tourney_level == "G") else 3
        # Round: parse from PM event metadata where possible. Q (qualifying)
        # also forces Challenger-tier downstream. Fixed 2026-05-21 — was
        # hardcoded 'R32' for every match.
        round_str = parse_round_from_pm(pm_tournament, pm_title=None,
                                                pm_slug=slug)
        if round_str == "Q":
            # Qualifying = different regime; treat tier as Challenger.
            tourney_level = "C"

        # Build features
        feat = build_feature_row(
            p1_id, p2_id, tour, surface, gst_dt,
            overall_state, surf_state, h2h_state,
            p1_name, p2_name,
            bestof, tourney_level, round_str)
        # Vectorize in the right order
        X = np.array([feat.get(f, 0.0) for f in bundle_t["features"]],
                      dtype="float32").reshape(1, -1)

        # Get live midpoint for p1's token
        mid_p1 = fetch_midpoint(token_p1)
        if mid_p1 is None or mid_p1 <= 0 or mid_p1 >= 1:
            log(f"  SKIP no midpoint for token_p1: {slug}")
            decisions["SKIP"] += 1
            continue
        p_pm_p1 = float(np.clip(mid_p1, 0.001, 0.999))

        # Predict
        p_raw = float(bundle_t["model"].predict_proba(X)[0, 1])
        cap = bundle_t["cap"]
        p_cal = float(np.clip(bundle_t["iso"].predict([p_raw])[0],
                                 1-cap, cap))
        a, g = bundle_t["alpha"], bundle_t["gamma"]
        # Fit-stability gate. An alpha/gamma pair outside these bounds means
        # the log-pool fit diverged on its refit window (production reached
        # gamma=39.1), and the resulting p_blend is a step function rather
        # than a probability. Those 6 bets returned -55.6% each. Clamping the
        # weights is not enough — the bets still clear the edge threshold —
        # so decline the slice outright.
        unstable_blend = not (BLEND_ALPHA_MAX >= a >= 0.0
                              and BLEND_GAMMA_MAX >= g >= 0.0)
        # log-pool blend
        from scipy.special import expit, logit
        p_blend = float(expit(a * logit(p_cal) + g * logit(p_pm_p1)))

        edge_p1 = p_blend - p_pm_p1
        threshold = bundle_t["edge_threshold"]
        kelly_frac = bundle_t["kelly_frac"]
        taker_fee = bundle_t["taker_fee"]

        # Freshness + thin-history gates (inference-time safety).
        # If either player's last match is too old or career history too thin,
        # the model's state is unreliable for today — decline to bet.
        days_idle_p1 = float(feat.get("days_since_last_p1", 0) or 0)
        days_idle_p2 = float(feat.get("days_since_last_p2", 0) or 0)
        n_overall_p1 = overall_state.get((tour, p1_id), {}).get("n_overall", 0)
        n_overall_p2 = overall_state.get((tour, p2_id), {}).get("n_overall", 0)
        max_idle = max(days_idle_p1, days_idle_p2)
        min_history = min(n_overall_p1 or 0, n_overall_p2 or 0)
        stale_block = max_idle > STALE_BLOCK_DAYS    # HARD-PASS at 365d
        stale_hard = max_idle > STALE_HARD_DAYS      # warning at 180d
        stale_soft = max_idle > STALE_SOFT_DAYS      # warning at 60d
        thin_history = min_history < MIN_OVERALL_MATCHES

        # Most flags are advisory only. Operators see them in the embed.
        # The 180d/60d thin_history backtest (online_walk_forward.py
        # --sweep-thresh) showed those gates HURT WTA PnL on the
        # 2025-09→2026-04 panel — kept as warnings only.
        #
        # The 365d STALE_BLOCK_DAYS threshold IS a hard gate. The same
        # backtest had 0 events at >180d idle, so it never validated the
        # extreme-stale regime. Re-enabling only this single egregious-
        # case filter preserves the backtest-validated Clay PnL while
        # blocking bets on default-value-filled player states.
        warnings: list[str] = []
        if unstable_blend:
            warnings.append(f"unstable_blend:a={a:.2f},g={g:.2f}")
        if stale_block:
            warnings.append(f"stale_block:{int(max_idle)}d")
        elif stale_hard:
            warnings.append(f"stale_data:{int(max_idle)}d")
        elif stale_soft:
            warnings.append(f"soft_stale:{int(max_idle)}d")
        if thin_history:
            warnings.append(f"thin_history:n={int(min_history)}")

        # Tier / opp-rank gates (added 2026-05-18; relaxed 2026-05-21
        # after Challenger data was added to training):
        #   - either player effective rank > tier-appropriate cap
        #     (250 main tour, 400 Challenger — main-draw Challenger
        #     fields routinely include 100–400 ranked players)
        #   - tournament tier below TIER_MIN_ORD (now 0 → Challengers
        #     and WTA-125 events are allowed through)
        rank_p1 = float(feat.get("p1_rank", 250) or 250)
        rank_p2 = float(feat.get("p2_rank", 250) or 250)
        max_rank = max(rank_p1, rank_p2)
        tier_ord = int(feat.get("tourney_level_ord", -1))
        low_tier = tier_ord < TIER_MIN_ORD
        # Pick the right rank cap based on the event tier. Note tier -1
        # (ITF Futures / unknown) already hits low_tier so the rank cap
        # doesn't matter — pick the tour value as a safe default.
        rank_cap = (MAX_OPP_RANK_CHALLENGER if tier_ord == 0
                    else MAX_OPP_RANK_TOUR)
        unranked_opp = max_rank >= rank_cap
        if low_tier:
            warnings.append(f"low_tier:{tier_ord}")
        if unranked_opp:
            warnings.append(f"unranked:{int(max_rank)}/{rank_cap}")

        # Required-features gate. Any NaN on EITHER side flips to PASS.
        # We separate the two players so the embed makes the cause obvious.
        def _missing_side(who: str) -> list[str]:
            out = []
            for f_ in REQUIRED_FEATURES_PER_SIDE:
                v = feat.get(f"{f_}_{who}")
                try:
                    if v is None or (isinstance(v, float) and np.isnan(v)):
                        out.append(f_)
                except Exception:
                    out.append(f_)
            return out
        miss_p1 = _missing_side("p1")
        miss_p2 = _missing_side("p2")
        missing_inputs = bool(miss_p1) or bool(miss_p2)
        if miss_p1:
            warnings.append(f"missing_inputs_p1:{'|'.join(miss_p1)}")
        if miss_p2:
            warnings.append(f"missing_inputs_p2:{'|'.join(miss_p2)}")

        cal_saturation = (
            p_blend < P_BLEND_HARD_MIN or p_blend > P_BLEND_HARD_MAX
        )
        if cal_saturation:
            warnings.append(f"cal_saturation:p_blend={p_blend:.3f}")

        # Regime gate — added 2026-05-25. If the per-tour regime
        # monitor tripped (artifact unhealthy or recent live behavior
        # diverges from training), force PASS on EVERY bet of this
        # tour regardless of edge. This catches future calibration
        # disasters before they hit the wallet.
        regime_warn = False
        if tour in regime_status and not regime_status[tour].get("ok", True):
            regime_warn = True
            warnings.append(
                f"regime_warning:{regime_status[tour]['summary'][:60]}")

        gate_reason = ",".join(warnings) if warnings else None

        # Decide side. Hard-pass gates regardless of edge:
        #   - stale_block (>STALE_BLOCK_DAYS=180 idle)
        #   - thin_history (<MIN_OVERALL_MATCHES=20 priors)
        #   - low_tier (tournament tier below Masters/ATP-PT)
        #   - unranked_opp (either player rank >= tier-specific cap)
        if (stale_block or thin_history or low_tier
                or unranked_opp or missing_inputs or regime_warn
                or cal_saturation):
            side = "p1" if edge_p1 > 0 else "p2"
            fill = (p_pm_p1 if side == "p1" else 1-p_pm_p1) + taker_fee
            stake = 0.0
            kelly_pct = 0.0
            decision = "PASS"
        elif abs(edge_p1) >= threshold:
            if edge_p1 > 0:
                side = "p1"
                fill = min(p_pm_p1 + taker_fee, 0.99)
                p_my = p_blend
            else:
                side = "p2"
                fill = min((1 - p_pm_p1) + taker_fee, 0.99)
                p_my = 1 - p_blend
            kelly_pct = max(0.0, (p_my - fill) / (1 - fill)) if fill < 0.99 else 0
            stake = args.bankroll * kelly_frac * kelly_pct
            decision = "BET" if stake >= 0.50 else "PASS"
        else:
            side = "p1" if edge_p1 > 0 else "p2"
            fill = (p_pm_p1 if side == "p1" else 1-p_pm_p1) + taker_fee
            stake = 0.0
            kelly_pct = 0.0
            decision = "PASS"
        decisions[decision] += 1
        strategy_scope = derive_strategy_scope(decision, tour, surface)

        row = {
            "snapshot": args.snapshot,
            "predict_utc": now.isoformat(timespec="seconds"),
            "match_date": gst_dt.date().isoformat(),
            "gst_utc": gst_dt.isoformat(timespec="seconds"),
            "tour": tour, "surface": surface,
            "strategy_policy": DEPLOYED_POLICY,
            "strategy_scope": strategy_scope,
            "tournament_pm": pm_tournament,
            "tourney_level": tourney_level,
            "bestof": bestof,
            "round": round_str,
            "p1_id": p1_id, "p2_id": p2_id,
            "p1_name": p1_name, "p2_name": p2_name,
            "p1_pm_name": p1_pm_name, "p2_pm_name": p2_pm_name,
            "pm_event_slug": slug,
            "p_raw": p_raw, "p_cal": p_cal, "p_pm_p1": p_pm_p1,
            "p_blend": p_blend,
            "alpha": a, "gamma": g, "cap": cap,
            "edge_p1": edge_p1, "side": side, "fill": fill,
            "kelly_pct": kelly_pct, "stake": stake,
            "decision": decision,
            "days_idle_p1": days_idle_p1, "days_idle_p2": days_idle_p2,
            "n_overall_p1": n_overall_p1, "n_overall_p2": n_overall_p2,
            "gate_reason": gate_reason or "",
            "outcome": None, "pnl": None,
            # PM CLOB token IDs — added 2026-05-21 to support
            # tennis_auto_trade.py (mirrors MLB d12_auto_trade pattern).
            # bet_token_id is the side we'd BUY; paper-only runs still
            # populate this so the dashboard / autotrader can reference
            # the exact PM token without re-fetching the gamma cache.
            "p1_token_id": token_p1,
            "p2_token_id": token_p2,
            "bet_token_id": token_p1 if side == "p1" else token_p2,
            # Full model input snapshot — added 2026-05-22 so the
            # live-trade Discord embed can render the fundamentals
            # without re-running predict_today. NaN-safe (replaced
            # with None) so the JSON is valid; deserialized by
            # tennis_auto_trade.py via json.loads.
            "features_json": json.dumps(
                {k: (None if (isinstance(v, float) and np.isnan(v))
                          else (int(v) if isinstance(v, (np.integer,))
                                    else (float(v) if isinstance(v, (np.floating,))
                                              else v)))
                  for k, v in feat.items()},
                default=str),
        }
        rows_for_csv.append(row)
        # Optional --dump-features: capture the full feat dict + decision
        # context for offline review. NaN-safe (replaced with None) so the
        # JSON is valid.
        if args.dump_features:
            def _jsonable(v):
                try:
                    if v is None: return None
                    if isinstance(v, float) and (np.isnan(v) or np.isinf(v)):
                        return None
                    if isinstance(v, (np.integer,)): return int(v)
                    if isinstance(v, (np.floating,)): return float(v)
                    return v
                except Exception:
                    return None
            feature_rows.append({
                **{k: _jsonable(v) for k, v in row.items()},
                "miss_p1": miss_p1, "miss_p2": miss_p2,
                "feat": {k: _jsonable(v) for k, v in feat.items()},
            })
        gate_str = f"  [{gate_reason}]" if gate_reason else ""
        log(f"  {decision} {side} {tour}/{surface} {p1_name} vs {p2_name}: "
            f"blend={p_blend:.3f} mkt={p_pm_p1:.3f} edge={edge_p1:+.3f} "
            f"stake=${stake:.2f}{gate_str}")

        # Primary BETs-only channel: deployed slice only. ATP remains
        # logged in paper_trades.csv for research, but is no longer routed
        # to primary/live alerting after the May audit.
        if (_primary_bets is not None
                and decision == "BET"
                and strategy_scope == LIVE_ELIGIBLE_SCOPE
                and not args.no_discord):
            bet_name = p1_name if side == "p1" else p2_name
            fade_name = p2_name if side == "p1" else p1_name
            p_bet = p_blend if side == "p1" else (1 - p_blend)
            p_mk_bet = p_pm_p1 if side == "p1" else (1 - p_pm_p1)
            _meta_t = bundle_t.get("meta", {}) if isinstance(bundle_t, dict) else {}
            _primary_bets.post_primary_bet(
                sport="tennis", team=bet_name, opp=fade_name,
                p_blend=p_bet, p_market=p_mk_bet, edge=abs(edge_p1),
                stake=stake, fill=fill, side=side,
                kelly_frac=kelly_pct,
                pm_event_slug=(slug if slug else None),
                feature_block=_compact_feature_block(feat, p1_name,
                                                              p2_name),
                refit_at=_meta_t.get("trained_at_utc"),
                n_rows=_meta_t.get("n_pm_panel")
                            or _meta_t.get("n_panel"),
                footer_extra=(f"{tour}/{surface} · "
                                  f"α={a:+.2f} γ={g:+.2f}"))

        # Discord routing: WTA Clay scan summary, with individual embeds
        # only for live-eligible BETs. ATP and other surfaces are still
        # logged to paper_trades.csv + the dashboard for research.
        if surface == "Clay" and tour == "wta":
            clay_scan_count += 1
            clay_scan_decisions[decision] = (
                clay_scan_decisions.get(decision, 0) + 1)
            if strategy_scope == LIVE_ELIGIBLE_SCOPE:
                emb = build_embed(
                    decision=decision, side=side,
                    p1=p1_name, p2=p2_name,
                    surface=surface, tournament=pm_tournament,
                    round_str=round_str,
                    p_raw=p_raw, p_cal=p_cal, p_blend=p_blend,
                    p_pm=p_pm_p1, fill=fill,
                    edge=edge_p1, kelly_pct=kelly_pct, stake=stake,
                    bankroll=args.bankroll, gst_iso=gst_dt.strftime("%H:%M UTC"),
                    alpha=a, gamma=g,
                    feat=feat,
                    gate_reason=gate_reason or "",
                    edge_threshold=threshold,
                    pm_event_slug=slug,
                )
                clay_bet_embeds.append(emb)

    # Append to paper_trades.csv (or create)
    if rows_for_csv and not args.dry_run:
        append_rows_with_schema(PAPER_CSV, rows_for_csv)
        log(f"appended {len(rows_for_csv)} rows to {PAPER_CSV}")

    # Per-event feature dump (for input-value review). Always writes when
    # the flag is set, even with --dry-run.
    if args.dump_features:
        dump_path = Path(args.dump_features)
        dump_path.parent.mkdir(parents=True, exist_ok=True)
        dump_path.write_text(json.dumps({
            "snapshot": args.snapshot,
            "generated_at_utc": now.isoformat(timespec="seconds"),
            "n_events": len(feature_rows),
            "decisions": decisions,
            "events": feature_rows,
        }, indent=2, default=str))
        log(f"wrote {len(feature_rows)} feature rows to {dump_path}")

    log(f"decisions: {decisions}")
    log(f"WTA Clay scan matches: {clay_scan_count}; "
            f"live-eligible BET embeds: {len(clay_bet_embeds)}  "
            f"ATP embeds disabled: {len(atp_embeds)}")

    # Discord post.
    #   TENNIS_CLAY_DISCORD_WEBHOOK ← WTA Clay deployed slice.
    # BET picks go out as individual messages; PASS rows are summarized only.
    # A 0.15s gap keeps us under Discord's 30/min webhook rate limit per
    # channel.
    if not args.no_discord:
        summary = (
            f"{args.snapshot} — WTA Clay scan: {clay_scan_count} match(es), "
            f"BET={clay_scan_decisions.get('BET', 0)}, "
            f"PASS={clay_scan_decisions.get('PASS', 0)}; "
            f"individual alerts only for {LIVE_ELIGIBLE_SCOPE} bets"
        )
        discord_post(summary, webhook_env="TENNIS_CLAY_DISCORD_WEBHOOK")
        if clay_bet_embeds:
            summary = (f"{args.snapshot} — {len(clay_bet_embeds)} "
                            f"WTA Clay live-eligible BET(s)")
            discord_post(summary, webhook_env="TENNIS_CLAY_DISCORD_WEBHOOK")
            for emb in clay_bet_embeds:
                discord_post("", [emb],
                                webhook_env="TENNIS_CLAY_DISCORD_WEBHOOK")
                time.sleep(0.15)
        if atp_embeds:
            summary = f"{args.snapshot} — {len(atp_embeds)} ATP Clay match(es)"
            discord_post(summary, webhook_env="TENNIS_ATP_DISCORD_WEBHOOK")
            for emb in atp_embeds:
                discord_post("", [emb],
                                webhook_env="TENNIS_ATP_DISCORD_WEBHOOK")
                time.sleep(0.15)

    log("=== predict_today DONE ===")
    return 0


if __name__ == "__main__":
    sys.exit(main())
