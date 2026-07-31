#!/usr/bin/env python3
"""Daily LoL inference + paper-trade logger + Discord poster.

For each upcoming Polymarket LoL match-winner event in the next ~24
hours:
  1. Parse team names from the event outcomes / title
  2. Resolve each team to its current OE team_id (fuzzy match via the
     normalize_team helper from benter_seasonal_eval)
  3. Look up each team's MOST RECENT feature state from feature_matrix.parquet
  4. Get the live PM midpoint
  5. Predict via the production artifact: model → iso → α/γ blend
  6. Decide BET/PASS at thr=0.06
  7. Apply per-league filter (DEPLOY_LEAGUES)
  8. Log to paper_trades.csv
  9. Post Discord embed for deploy leagues

Approximation: each team's "current state" = features from their most
recent prior series, with the team's own row (a or b) extracted. Off
by one series in some features (Elo, form, telemetry rolling) but
acceptable for a paper-trade MVP. Refresh nightly via refresh_local.sh.

Discord:
  LOL_DISCORD_WEBHOOK = webhook URL (deploy leagues only)
  Set in environment or .env file.

Usage:
    python3 lol/scripts/predict_today.py
    python3 lol/scripts/predict_today.py --no-discord   # dry-run
    python3 lol/scripts/predict_today.py --threshold 0.08
    python3 lol/scripts/predict_today.py --hours-ahead 6
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import pickle
import sys
from datetime import datetime, timezone, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import requests
from scipy.special import expit, logit
from sklearn.isotonic import IsotonicRegression  # noqa: F401 (used via pickle)

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data" / "historical"
PAPER_CSV = ROOT / "data" / "paper_trades.csv"
LOG_PATH = DATA / "predict_today.log"
sys.path.insert(0, str(ROOT / "scripts"))
from benter_seasonal_eval import normalize_team, is_sister_team
# shared/ for primary_bets
for _candidate in (ROOT.parent / "shared", Path("/opt/shared")):
    if _candidate.exists() and str(_candidate) not in sys.path:
        sys.path.insert(0, str(_candidate))
        break
try:
    import primary_bets as _primary_bets  # type: ignore
except ImportError:
    _primary_bets = None

# Locked production policy. The active bundle is always read from
# production_artifact_v8c.pkl for compatibility; model/version/feature count
# are taken from artifact metadata. As of 2026-06-07 this path contains the
# v8d xgb-linear PMXT-calibrated candidate.
# Threshold remains 0.10; deploy leagues come from artifact metadata.
EPS = 1e-9
DEFAULT_THRESHOLD = 0.10
DEFAULT_KELLY_FRAC = 0.10
TAKER_FEE = 0.01
MIN_STAKE = 0.50
ISO_CAP = 0.90
# Fallback if artifact metadata lacks deploy_leagues (legacy artifacts).
# Production reads from artifact["metadata"]["deploy_leagues"] at load
# time — the artifact is the single source of truth. To change deploy set,
# update build_v8c_xgboost.py and retrain (or patch the live artifact's
# metadata directly + re-sync).
DEPLOY_LEAGUES_DEFAULT = {"LCK", "LPL", "LEC", "LCS"}
DEFAULT_BANKROLL = 100.0
DEFAULT_HOURS_AHEAD = 24
# Min combined-history gate: if min(team_a_n_games_min, team_b_n_games_min)
# is below this, PASS the event. Backtest on n=242 events showed bets
# in the 0-29 min_games bucket lose money (-2% to -11% PnL/$) due to
# noisy telemetry on opponents with too few prior games. See
# project_lol_thin_history_audit memory note.
MIN_GAMES_GATE = 30

# Polymarket endpoints
GAMMA = "https://gamma-api.polymarket.com"
CLOB = "https://clob.polymarket.com"
UA = {"User-Agent": "polymarket-more-research/0.1 (lol-paper)"}
TIMEOUT = 15
DISCORD_CHAR_BUDGET = 5500
DISCORD_EMBED_CAP = 10

# Markers we use to identify sub-markets (mirror fetch_polymarket.py)
SUB_MARKET_MARKERS = (
    "map 1 winner", "map 2 winner", "map 3 winner", "map 4 winner",
    "map 5 winner", "game 1 winner", "game 2 winner", "game 3 winner",
    "game 4 winner", "game 5 winner", "first map winner", "map handicap",
    "match handicap", "game handicap", "first blood", "first tower",
    "first dragon", "first baron", "total kills", "total maps",
    "match o/u", "match total", "series total", "series:", "most kills",
    "most towers", "most inhibitors", "to win 3-0", "to win 2-0",
    "to advance", "winning region", "season winner", "to qualify",
    "to make", "odd/even", "odd or even",
)
SERIES_WINNER_MARKERS = (
    "match winner", "series winner", "to win the series",
    "to win the match",
)
NON_PLAYER_OUTCOMES = {"yes", "no", "over", "under", "tie", "draw",
                          "odd", "even"}


def log(msg: str) -> None:
    line = f"{datetime.now(timezone.utc).isoformat(timespec='seconds')} {msg}"
    print(line, flush=True)
    with LOG_PATH.open("a") as f:
        f.write(line + "\n")


def _is_match_winner_market(m: dict) -> bool:
    outs = m.get("outcomes")
    if isinstance(outs, str):
        try:
            outs = json.loads(outs)
        except Exception:
            return False
    if not isinstance(outs, list) or len(outs) != 2:
        return False
    if any(str(o).strip().lower() in NON_PLAYER_OUTCOMES for o in outs):
        return False
    q = (m.get("question") or "").lower()
    for marker in SUB_MARKET_MARKERS:
        if marker in q:
            return False
    return True


def _is_clearly_series_winner(m: dict) -> bool:
    if not _is_match_winner_market(m):
        return False
    q = (m.get("question") or "").lower()
    return any(mk in q for mk in SERIES_WINNER_MARKERS)


def _extract_match_winner_market(ev: dict) -> dict | None:
    markets = ev.get("markets") or []
    for m in markets:
        if _is_clearly_series_winner(m):
            return m
    laxes = [m for m in markets if _is_match_winner_market(m)]
    if len(laxes) == 1:
        return laxes[0]
    return None


def fetch_upcoming_events(hours_ahead: int = DEFAULT_HOURS_AHEAD) -> list[dict]:
    """Pull live LoL events from Polymarket gamma.

    Filters to: tag_slug=league-of-legends, closed=false, gameStartTime
    in the next `hours_ahead` hours, structurally a series-winner market.
    """
    sess = requests.Session()
    now_utc = datetime.now(timezone.utc)
    cutoff = now_utc + timedelta(hours=hours_ahead)
    out = []
    offset = 0
    while True:
        try:
            r = sess.get(
                f"{GAMMA}/events",
                params={"tag_slug": "league-of-legends",
                          "closed": "false",
                          "limit": 500, "offset": offset,
                          "order": "startDate", "ascending": "true"},
                headers=UA, timeout=TIMEOUT,
            )
            r.raise_for_status()
            batch = r.json()
        except Exception as exc:
            log(f"  gamma fetch err: {exc}")
            break
        if not isinstance(batch, list) or not batch:
            break
        for ev in batch:
            slug = ev.get("slug") or ""
            if not slug.startswith("lol-"):
                continue
            m = _extract_match_winner_market(ev)
            if not m:
                continue
            gst = m.get("gameStartTime")
            if not gst:
                continue
            try:
                gst_dt = _to_dt(gst)
            except Exception:
                continue
            # Never price a match that has already started. The old rule
            # allowed a 10-minute grace, and 14 of 34 settled bets (41%)
            # were placed after tip as a result — a few minutes into a LoL
            # game is past draft and into early laning, so the market price
            # already reflects information the model never had. That inflates
            # the recorded edge without the model earning it.
            if gst_dt <= now_utc:
                continue
            if gst_dt > cutoff:
                continue
            outcomes = m.get("outcomes")
            if isinstance(outcomes, str):
                try: outcomes = json.loads(outcomes)
                except Exception: outcomes = []
            tokens = m.get("clobTokenIds")
            if isinstance(tokens, str):
                try: tokens = json.loads(tokens)
                except Exception: tokens = []
            out.append({
                "slug": slug,
                "title": ev.get("title"),
                "gst_dt": gst_dt,
                "outcomes": outcomes,
                "clobTokenIds": tokens,
                "conditionId": m.get("conditionId"),
                "lastTradePrice": m.get("lastTradePrice"),
                "bestAsk": m.get("bestAsk"),
                "bestBid": m.get("bestBid"),
                "volumeNum": m.get("volumeNum"),
            })
        offset += 500
        if offset > 5000:
            break
    log(f"  found {len(out)} upcoming LoL events in next {hours_ahead}h")
    return out


def fetch_pm_midpoint(token_id: str) -> float | None:
    """Live midpoint from CLOB."""
    try:
        r = requests.get(f"{CLOB}/midpoint",
                          params={"token_id": token_id},
                          headers=UA, timeout=TIMEOUT)
        if r.ok:
            return float(r.json().get("mid"))
    except Exception as exc:
        log(f"    clob midpoint err for {token_id[:16]}: {exc}")
    return None


def _to_dt(s) -> datetime:
    s = str(s).strip()
    if " " in s and "T" not in s:
        s = s.replace(" ", "T", 1)
    s = s.replace("Z", "+00:00")
    if s.endswith("+00"):
        s = s + ":00"
    dt = datetime.fromisoformat(s)
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


def _column_a_b_map(cols: list[str]) -> dict[str, dict[str, str]]:
    """For each feature col, classify how it maps to a per-team
    "base" state value. Two naming conventions are supported:

      - Suffix pattern: "BASE_a" / "BASE_b" — used by most features
        (roster_change_count_a, series_winrate_l10_a, tlm_*_a, ...)
      - Prefix pattern: "team_a_BASE" / "team_b_BASE" — used by
        Elo features (team_a_elo, team_b_elo, team_a_elo_var, ...)
      - Short prefix pattern: "a_BASE" / "b_BASE" / "diff_BASE" —
        used by v8c player-career features

    Returns: { col_name: {"side": "a"|"b"|"diff"|"static",
                            "base": "BASE",
                            "a_src": "fm column to pull when populating
                                       team_a state",
                            "b_src": "fm column to pull when populating
                                       team_b state"} }
    """
    info: dict[str, dict] = {}
    col_set = set(cols)
    # Pre-detect paired patterns to know what counts as "side"-d
    suffix_a = {c[:-2] for c in cols if c.endswith("_a")}
    suffix_b = {c[:-2] for c in cols if c.endswith("_b")}
    suffix_paired = suffix_a & suffix_b
    prefix_a = {c[len("team_a_"):] for c in cols if c.startswith("team_a_")}
    prefix_b = {c[len("team_b_"):] for c in cols if c.startswith("team_b_")}
    prefix_paired = prefix_a & prefix_b
    short_prefix_a = {c[2:] for c in cols if c.startswith("a_")}
    short_prefix_b = {c[2:] for c in cols if c.startswith("b_")}
    short_prefix_paired = short_prefix_a & short_prefix_b
    for c in cols:
        # Suffix _a / _b
        if c.endswith("_a") and c[:-2] in suffix_paired:
            base = c[:-2]
            info[c] = {"side": "a", "base": base,
                        "a_src": base + "_a", "b_src": base + "_b"}
            continue
        if c.endswith("_b") and c[:-2] in suffix_paired:
            base = c[:-2]
            info[c] = {"side": "b", "base": base,
                        "a_src": base + "_a", "b_src": base + "_b"}
            continue
        # Prefix team_a_ / team_b_
        if c.startswith("team_a_") and c[len("team_a_"):] in prefix_paired:
            base = "team_" + c[len("team_a_"):]
            info[c] = {"side": "a", "base": base,
                        "a_src": c, "b_src": "team_b_" + c[len("team_a_"):]}
            continue
        if c.startswith("team_b_") and c[len("team_b_"):] in prefix_paired:
            base = "team_" + c[len("team_b_"):]
            info[c] = {"side": "b", "base": base,
                        "a_src": "team_a_" + c[len("team_b_"):], "b_src": c}
            continue
        # Short prefix a_ / b_ — used by player-career features
        # (a_career_dpm_mean, b_career_dpm_mean, ...).
        if c.startswith("a_") and c[2:] in short_prefix_paired:
            base = c[2:]
            info[c] = {"side": "a", "base": base,
                        "a_src": c, "b_src": "b_" + base}
            continue
        if c.startswith("b_") and c[2:] in short_prefix_paired:
            base = c[2:]
            info[c] = {"side": "b", "base": base,
                        "a_src": "a_" + base, "b_src": c}
            continue
        # _diff suffix — composite a - b
        if c.endswith("_diff"):
            base = c[:-5]
            # Check both suffix-paired and prefix-paired bases
            if base in suffix_paired:
                info[c] = {"side": "diff", "base": base,
                            "a_src": base + "_a", "b_src": base + "_b"}
                continue
            # Special case: "team_elo_diff" → base "team_elo" matched via prefix
            if base.startswith("team_") and base[len("team_"):] in prefix_paired:
                stripped = base[len("team_"):]
                info[c] = {"side": "diff", "base": base,
                            "a_src": "team_a_" + stripped,
                            "b_src": "team_b_" + stripped}
                continue
        # diff_ prefix — used by player-career features. Some columns
        # omit the trailing "_mean" present on their a_/b_ source cols
        # (diff_career_dpm vs a_career_dpm_mean).
        if c.startswith("diff_"):
            base = c[len("diff_"):]
            if base in short_prefix_paired:
                info[c] = {"side": "diff", "base": base,
                            "a_src": "a_" + base, "b_src": "b_" + base}
                continue
            mean_base = base + "_mean"
            if mean_base in short_prefix_paired:
                info[c] = {"side": "diff", "base": mean_base,
                            "a_src": "a_" + mean_base,
                            "b_src": "b_" + mean_base}
                continue
        # Static (one-hot, context, or unrecognized)
        info[c] = {"side": "static", "base": None,
                    "a_src": None, "b_src": None}
    return info


def build_team_state_index(fm: pd.DataFrame,
                              feature_cols: list[str]) -> dict[str, dict]:
    """For each team_id, return the most recent feature state.

    Walks chronologically; the LAST series each team appears in becomes
    their current "state". The state dict is keyed by side-agnostic
    "base" names; each feature col can later be reconstructed by
    knowing its side (a/b) and base.
    """
    fm = fm.sort_values("date").reset_index(drop=True)
    cmap = _column_a_b_map(feature_cols)
    # Collect (base, a_src, b_src) for every paired feature
    bases = {info["base"]: (info["a_src"], info["b_src"])
             for info in cmap.values()
             if info["side"] in ("a", "b", "diff") and info["base"]}

    state: dict[str, dict] = {}
    for r in fm.itertuples(index=False):
        tid_a = str(getattr(r, "team_a_id", ""))
        tid_b = str(getattr(r, "team_b_id", ""))
        # team_a state — read row.<a_src> for each base
        if tid_a:
            entry = {"_last_seen_date": r.date,
                      "_last_seen_as": "a",
                      "_last_seen_team_name": getattr(r, "team_a_name", ""),
                      "_last_seen_league": r.league}
            for base, (a_src, b_src) in bases.items():
                if a_src:
                    entry[base] = getattr(r, a_src, None)
            state[tid_a] = entry
        if tid_b:
            entry = {"_last_seen_date": r.date,
                      "_last_seen_as": "b",
                      "_last_seen_team_name": getattr(r, "team_b_name", ""),
                      "_last_seen_league": r.league}
            for base, (a_src, b_src) in bases.items():
                if b_src:
                    entry[base] = getattr(r, b_src, None)
            state[tid_b] = entry
    return state


def build_team_name_index(state: dict, fm: pd.DataFrame) -> dict[str, str]:
    """Build normalized-name → team_id index from all known team aliases."""
    idx: dict[str, str] = {}
    # Collect (team_id, every name we've seen for it)
    seen = {}
    for r in fm.itertuples(index=False):
        for tid_col, name_col in (("team_a_id", "team_a_name"),
                                       ("team_b_id", "team_b_name")):
            tid = str(getattr(r, tid_col, ""))
            name = getattr(r, name_col, None)
            if tid and isinstance(name, str) and name:
                seen.setdefault(tid, set()).add(name)
    for tid, names in seen.items():
        for nm in names:
            norm = normalize_team(nm)
            if norm and norm not in idx:
                idx[norm] = tid
    # Inject the team's _last_seen_team_name aliases too (defensive)
    for tid, s in state.items():
        nm = s.get("_last_seen_team_name", "")
        if isinstance(nm, str) and nm:
            norm = normalize_team(nm)
            if norm and norm not in idx:
                idx[norm] = tid
    return idx


def resolve_team(pm_name: str, name_idx: dict[str, str]) -> str | None:
    norm = normalize_team(pm_name)
    return name_idx.get(norm)


def build_feature_vector(team_a_state: dict, team_b_state: dict,
                           pm_event: dict, feature_cols: list[str],
                           today: datetime) -> tuple[np.ndarray, dict]:
    """Compose the model's feature vector for a hypothetical (a, b)
    series today, using each team's latest state values."""
    feat = {c: 0.0 for c in feature_cols}
    cmap = _column_a_b_map(feature_cols)

    def _val(state: dict, base: str) -> float:
        v = state.get(base)
        if v is None or (isinstance(v, float) and np.isnan(v)):
            return 0.0
        return float(v)

    for c in feature_cols:
        info = cmap[c]
        if info["side"] == "a":
            feat[c] = _val(team_a_state, info["base"])
        elif info["side"] == "b":
            feat[c] = _val(team_b_state, info["base"])
        elif info["side"] == "diff":
            feat[c] = (_val(team_a_state, info["base"])
                        - _val(team_b_state, info["base"]))
        # static: filled below from context

    # Context features — derive from today's PM event metadata
    # bo_games / bestof_3 / bestof_5 — parse from event title
    title = (pm_event.get("title") or "").lower()
    bo = 1
    if "bo3" in title or "best-of-3" in title or "best of 3" in title:
        bo = 3
    elif "bo5" in title or "best-of-5" in title or "best of 5" in title:
        bo = 5
    elif "bo2" in title:
        bo = 2
    feat["bestof_3"] = 1 if bo >= 3 else 0
    feat["bestof_5"] = 1 if bo >= 5 else 0
    # Fearless era flag
    feat["is_fearless_era"] = 1 if today >= datetime(2025, 1, 1, tzinfo=timezone.utc) else 0
    # Playoffs flag — infer from title
    if "playoff" in title or "final" in title:
        feat["tourney_stage_ord"] = 1
    else:
        feat["tourney_stage_ord"] = 0
    # League one-hots — best-effort guess from event title or use both teams' last_seen_league
    inferred_league = _infer_league(title, team_a_state, team_b_state)
    for c in feature_cols:
        if c.startswith("league_"):
            league_name = c[len("league_"):].replace("_", " ")
            feat[c] = 1 if league_name.upper() == inferred_league else 0
    feat["is_international"] = 1 if inferred_league in (
        "MSI", "WLDs", "WORLDS", "EWC", "FS") else 0
    # Patch age — assume 0 (we don't know today's patch state inference-side)
    feat["patch_age_days"] = 7.0
    # Side feature defaults
    if "side_blue_g1_a" in feature_cols:
        feat["side_blue_g1_a"] = 1  # neutral assumption; team_a in blue half of the time

    vec = np.array([feat[c] for c in feature_cols], dtype=float)
    return vec, {
        "bo_games_inferred": bo,
        "league_inferred": inferred_league,
    }


def has_required_player_career_features(feature_lookup: dict,
                                         feature_cols: list[str]) -> bool:
    """Fail closed when a v8c artifact expects player-career features but
    the daily matrix joined them as missing values.

    The player-career a_/b_ source features are strictly positive in the
    training data. A live zero here means the table did not join for the
    team's latest row, not that the roster has a real zero DPM/KP/etc.
    """
    required = [c for c in feature_cols
                if c.startswith(("a_career_", "b_career_"))]
    if not required:
        return True
    for c in required:
        v = feature_lookup.get(c)
        if v is None or not np.isfinite(float(v)) or abs(float(v)) <= EPS:
            return False
    return True


def _infer_league(title: str, team_a_state: dict, team_b_state: dict) -> str:
    for kw, lg in (("lck", "LCK"), ("lpl", "LPL"), ("lec", "LEC"),
                    ("lcs", "LCS"), ("lcp", "LCP"), ("msi", "MSI"),
                    ("worlds", "WLDs"), ("ewc", "EWC"),
                    ("esports world cup", "EWC"), ("first stand", "FS")):
        if kw in title:
            return lg
    # Fallback: use _last_seen_league of either team
    for s in (team_a_state, team_b_state):
        lg = s.get("_last_seen_league")
        if isinstance(lg, str) and lg:
            return lg
    return ""


def kelly_stake(p_blend: float, p_pm: float, bk: float,
                 kelly_frac: float) -> tuple[str, float, float, float]:
    """Return (side, fill, p_my, stake) or (None, fill, p_my, 0)."""
    edge = p_blend - p_pm
    if edge > 0:
        fill = min(p_pm + TAKER_FEE, 0.99)
        p_my = p_blend
        side = "team_a"
    else:
        fill = min((1 - p_pm) + TAKER_FEE, 0.99)
        p_my = 1 - p_blend
        side = "team_b"
    if fill >= 0.99:
        return None, fill, p_my, 0.0
    kelly_pct = max(0.0, (p_my - fill) / (1 - fill))
    stake = bk * kelly_frac * kelly_pct
    return side, fill, p_my, stake


def post_discord(webhook: str, embeds: list[dict]) -> None:
    """Post each embed as its own Discord message.

    Each match/prediction gets its own timestamp + notification, which
    is easier to scan than batched groups. The 0.15s gap keeps us well
    under Discord's 30/min webhook rate limit (≤ 6.7/sec). Success line
    fires per-post so logs make 'fired and succeeded' affirmative.
    """
    if not embeds:
        return
    import time as _time
    n_ok = 0
    for i, e in enumerate(embeds, 1):
        try:
            r = requests.post(webhook, json={"embeds": [e]}, timeout=TIMEOUT)
            if not r.ok:
                log(f"  discord {i}/{len(embeds)} {r.status_code}: "
                      f"{r.text[:200]}")
            else:
                n_ok += 1
        except Exception as exc:
            log(f"  discord {i}/{len(embeds)} err: {exc}")
        _time.sleep(0.15)
    log(f"  discord posted {n_ok}/{len(embeds)} embed(s) → 204")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--threshold", type=float, default=DEFAULT_THRESHOLD)
    ap.add_argument("--kelly", type=float, default=DEFAULT_KELLY_FRAC)
    ap.add_argument("--bankroll", type=float, default=None,
                    help="Override running bankroll; default reads from paper_trades.csv")
    ap.add_argument("--hours-ahead", type=int, default=DEFAULT_HOURS_AHEAD)
    ap.add_argument("--no-discord", action="store_true")
    ap.add_argument("--all-leagues", action="store_true",
                    help="Don't restrict to DEPLOY_LEAGUES")
    ap.add_argument("--min-games", type=int, default=MIN_GAMES_GATE,
                    help="Min(team_a_n_games_min, team_b_n_games_min) "
                         "must be >= this. Default 30 per backtest.")
    ap.add_argument("--no-min-games", action="store_true",
                    help="Disable the min_games gate entirely")
    args = ap.parse_args()

    log(f"=== predict_today START thr={args.threshold} kelly={args.kelly} "
        f"hours_ahead={args.hours_ahead} ===")

    # Load artifact + reference data (prefer v8c, fall back to v8)
    art_path = DATA / "production_artifact_v8c.pkl"
    fm_path = DATA / "feature_matrix_v8b.parquet"
    if not art_path.exists():
        art_path = DATA / "production_artifact.pkl"
        fm_path = DATA / "feature_matrix.parquet"
    with art_path.open("rb") as f:
        bundle = pickle.load(f)
    # deploy_leagues comes from artifact metadata; fall back to default
    # if absent (legacy / pre-v8c artifacts).
    deploy_leagues = set(bundle.get("metadata", {}).get(
        "deploy_leagues", DEPLOY_LEAGUES_DEFAULT))
    log(f"  artifact: {art_path.name}  trained "
        f"{bundle['metadata']['trained_at_utc'][:19]}  "
        f"α={bundle['alpha']:+.3f}  γ={bundle['gamma']:+.3f}  "
        f"feats={len(bundle['feature_cols'])}")
    log(f"  deploy_leagues: {sorted(deploy_leagues)}")
    fm = pd.read_parquet(fm_path)
    fm["date"] = pd.to_datetime(fm["date"])
    log(f"  feature_matrix: latest date = {fm['date'].max().date()}")

    state = build_team_state_index(fm, bundle["feature_cols"])
    name_idx = build_team_name_index(state, fm)
    log(f"  team state index: {len(state)} teams  name index: {len(name_idx)} aliases")

    # Determine current bankroll
    bk = args.bankroll if args.bankroll is not None else _current_bankroll()
    log(f"  current bankroll: ${bk:.2f}")

    # Pull today's events
    events = fetch_upcoming_events(args.hours_ahead)

    decisions = []
    embeds = []
    for ev in events:
        outs = ev["outcomes"] or []
        tokens = ev["clobTokenIds"] or []
        if len(outs) != 2 or len(tokens) != 2:
            continue
        pm_name_0, pm_name_1 = outs[0], outs[1]
        # Sister-team gate (added 2026-05-17): PM events for academy /
        # challengers / youth / reserve squads MUST be skipped — the
        # model is trained only on senior-team data, and normalize_team's
        # old aggressive suffix stripping was silently resolving these
        # to the senior team's stats (caused 4 wrong-team live bets:
        # Gen.G Global Academy → senior Gen.G, T1 Academy → senior T1,
        # Dplus KIA Challengers → senior Dplus KIA, KT Rolster Challengers
        # → senior KT Rolster). normalize_team is now safe but we keep
        # this explicit guard as defense-in-depth.
        if is_sister_team(pm_name_0) or is_sister_team(pm_name_1):
            log(f"  SKIP sister-team (academy/challengers): "
                f"{pm_name_0} | {pm_name_1}  slug={ev['slug']}")
            continue
        tid_0 = resolve_team(pm_name_0, name_idx)
        tid_1 = resolve_team(pm_name_1, name_idx)
        if not tid_0 or not tid_1:
            log(f"  SKIP unmatched: {pm_name_0} | {pm_name_1}  slug={ev['slug']}")
            continue
        # Canonical ordering (a = lex-smaller team_id)
        if tid_0 <= tid_1:
            tid_a, tid_b = tid_0, tid_1
            pm_a_idx = 0
        else:
            tid_a, tid_b = tid_1, tid_0
            pm_a_idx = 1
        s_a = state[tid_a]; s_b = state[tid_b]
        # Live PM midpoint
        mid_a = fetch_pm_midpoint(tokens[pm_a_idx])
        if mid_a is None:
            ltp = ev.get("lastTradePrice")
            ba = ev.get("bestAsk")
            bb = ev.get("bestBid")
            if isinstance(ltp, (int, float)):
                mid_a = float(ltp) if pm_a_idx == 0 else (1.0 - float(ltp))
            elif isinstance(ba, (int, float)) and isinstance(bb, (int, float)):
                m = (float(ba) + float(bb)) / 2.0
                mid_a = m if pm_a_idx == 0 else 1.0 - m
            else:
                log(f"  SKIP no price: {ev['slug']}")
                continue
        p_pm = float(np.clip(mid_a, EPS, 1 - EPS))

        # Build feature vector
        vec, ctx = build_feature_vector(s_a, s_b, ev,
                                          bundle["feature_cols"],
                                          datetime.now(timezone.utc))
        # Capture key feature values for transparency in embed + log
        feature_lookup = {c: float(v) for c, v in zip(bundle["feature_cols"], vec)}
        p_fund = float(bundle["model"].predict_proba(vec.reshape(1, -1))[:, 1][0])
        p_cal = float(np.clip(
            bundle["iso"].predict([p_fund])[0],
            1 - bundle["iso_cap"], bundle["iso_cap"]))
        p_blend = float(expit(
            bundle["alpha"] * logit(p_cal) + bundle["gamma"] * logit(p_pm)))
        edge = p_blend - p_pm

        side, fill, p_my, stake_unfiltered = kelly_stake(
            p_blend, p_pm, bk, args.kelly)
        deploy_ok = (args.all_leagues
                       or ctx["league_inferred"] in deploy_leagues)
        # Thin-history gate (per backtest: 0-29 bucket loses money)
        min_games_min = int(min(
            feature_lookup.get("team_a_n_games_min", 0),
            feature_lookup.get("team_b_n_games_min", 0),
        ))
        thick_ok = min_games_min >= args.min_games or args.no_min_games
        feature_ok = has_required_player_career_features(
            feature_lookup, bundle["feature_cols"])
        bet = (side is not None
               and abs(edge) >= args.threshold
               and stake_unfiltered >= MIN_STAKE
               and deploy_ok
               and thick_ok
               and feature_ok)
        rec = {
            "decision_at_utc": datetime.now(timezone.utc).isoformat(),
            "slug": ev["slug"],
            "tip_utc": ev["gst_dt"].isoformat(),
            "league": ctx["league_inferred"],
            "bo": ctx["bo_games_inferred"],
            "team_a_id": tid_a,
            "team_b_id": tid_b,
            "team_a_name": s_a.get("_last_seen_team_name", ""),
            "team_b_name": s_b.get("_last_seen_team_name", ""),
            "p_fund": p_fund, "p_cal": p_cal,
            "p_pm": p_pm, "p_blend": p_blend, "edge": edge,
            "side": side if bet else None,
            "fill": fill if bet else None,
            "stake": stake_unfiltered if bet else 0.0,
            "bet": int(bet),
            "deploy_league": int(deploy_ok),
            "thr": args.threshold, "kelly": args.kelly, "bk_before": bk,
            "min_games_min": min_games_min,
            "thick_ok": int(thick_ok),
            "feature_ok": int(feature_ok),
            # Key feature values for transparency
            "feat_team_elo_a": feature_lookup.get("team_a_elo", 0.0),
            "feat_team_elo_b": feature_lookup.get("team_b_elo", 0.0),
            "feat_team_elo_diff": feature_lookup.get("team_elo_diff", 0.0),
            "feat_n_games_min_a": feature_lookup.get("team_a_n_games_min", 0.0),
            "feat_n_games_min_b": feature_lookup.get("team_b_n_games_min", 0.0),
            "feat_roster_change_a": feature_lookup.get("roster_change_count_a", 0.0),
            "feat_roster_change_b": feature_lookup.get("roster_change_count_b", 0.0),
            "feat_winrate_l10_a": feature_lookup.get("series_winrate_l10_a", 0.0),
            "feat_winrate_l10_b": feature_lookup.get("series_winrate_l10_b", 0.0),
            "feat_days_since_a": feature_lookup.get("days_since_last_a", 0.0),
            "feat_days_since_b": feature_lookup.get("days_since_last_b", 0.0),
            "feat_golddiff15_diff": feature_lookup.get("tlm_golddiffat15_diff", 0.0),
            "feat_firstdragon_diff": feature_lookup.get("tlm_firstdragon_diff", 0.0),
            "feat_firsttower_diff": feature_lookup.get("tlm_firsttower_diff", 0.0),
            "feat_dpm_diff": feature_lookup.get("tlm_dpm_diff", 0.0),
            "feat_gspd_diff": feature_lookup.get("tlm_gspd_diff", 0.0),
        }
        decisions.append(rec)
        embeds.append(_make_embed(rec))

        # Primary BETs-only channel — deploy-league BETs only
        if (_primary_bets is not None and bet and deploy_ok):
            # Determine which side is BET vs FADE for display
            if side == "team_a":
                bet_team = rec["team_a_name"] or "team_a"
                fade_team = rec["team_b_name"] or "team_b"
                p_bet = p_blend; p_mk_bet = p_pm
            else:
                bet_team = rec["team_b_name"] or "team_b"
                fade_team = rec["team_a_name"] or "team_a"
                p_bet = 1 - p_blend; p_mk_bet = 1 - p_pm
            # ev["image"] populated by gamma cache fetch upstream
            pm_image = ev.get("image") if isinstance(ev, dict) else None
            a_short = (rec["team_a_name"] or "team_a")[:8]
            b_short = (rec["team_b_name"] or "team_b")[:8]
            feat_block = "\n".join([
                "```",
                f"{'':14}{a_short:>8}  {b_short:>8}",
                f"team Elo      {rec['feat_team_elo_a']:>8.0f}  {rec['feat_team_elo_b']:>8.0f}",
                f"Elo diff      {rec['feat_team_elo_diff']:+8.0f}  (a − b)",
                f"L10 win rate  {rec['feat_winrate_l10_a']:>8.2f}  {rec['feat_winrate_l10_b']:>8.2f}",
                f"roster Δ      {int(rec['feat_roster_change_a']):>8d}  {int(rec['feat_roster_change_b']):>8d}",
                f"days since    {rec['feat_days_since_a']:>8.0f}  {rec['feat_days_since_b']:>8.0f}",
                f"min n games   {int(rec['feat_n_games_min_a']):>8d}  {int(rec['feat_n_games_min_b']):>8d}",
                f"gold@15 Δ     {rec['feat_golddiff15_diff']:+8.0f}  (a − b)",
                f"dpm Δ         {rec['feat_dpm_diff']:+8.1f}  (a − b)",
                f"gspd Δ        {rec['feat_gspd_diff']:+8.3f}  (a − b)",
                f"first dragon  {rec['feat_firstdragon_diff']:+8.2f}  (a − b)",
                f"first tower   {rec['feat_firsttower_diff']:+8.2f}  (a − b)",
                "```",
            ])
            _lol_meta = bundle.get("metadata", {}) if isinstance(bundle, dict) else {}
            _lol_art_path = art_path
            _primary_bets.post_primary_bet(
                sport="lol", team=bet_team, opp=fade_team,
                p_blend=p_bet, p_market=p_mk_bet, edge=abs(edge),
                stake=stake_unfiltered, fill=fill, side=side,
                kelly_frac=(stake_unfiltered / bk if bk > 0 else None),
                pm_event_slug=ev.get("slug"),
                pm_image_url=pm_image,
                feature_block=feat_block,
                refit_at=(_lol_meta.get("trained_at_utc")
                              or (_lol_art_path if _lol_art_path.exists()
                                    else None)),
                n_rows=_lol_meta.get("n_cal"),
                footer_extra=f"{ctx['league_inferred']} BO{ctx['bo_games_inferred']}")

    # Write to paper_trades.csv
    if decisions:
        _append_paper_trades(decisions)
        log(f"  wrote {len(decisions)} decisions to {PAPER_CSV.name}")

    n_bet = sum(d["bet"] for d in decisions)
    n_pass = len(decisions) - n_bet
    log(f"  decisions: {len(decisions)} total  BET={n_bet}  PASS={n_pass}")
    for d in decisions:
        if d["bet"]:
            flag = "BET"
        elif not d["deploy_league"]:
            flag = "PASS-OffLeague"
        elif not d.get("thick_ok", 1):
            flag = "PASS-ThinHistory"
        elif not d.get("feature_ok", 1):
            flag = "PASS-MissingFeat"
        else:
            flag = "PASS-Edge"
        log(f"    [{flag:<14s}] {d['league']:<6s} "
            f"{d['team_a_name'][:18]:<18s} vs {d['team_b_name'][:18]:<18s}  "
            f"p_blend={d['p_blend']:.3f} p_pm={d['p_pm']:.3f} edge={d['edge']:+.3f} "
            f"stake=${d['stake']:.2f}")

    # Discord — post EVERY matched event so the user can see the model's
    # full view (deploy-league + off-league). Off-league events still show
    # as PASS-OffLeague embeds with stake=$0, but at least the user can
    # eyeball the edges. Filter only ditches misc unmatched events that
    # never get embeds anyway.
    webhook = os.environ.get("LOL_DISCORD_WEBHOOK")
    if webhook and not args.no_discord:
        if embeds:
            n_deploy = sum(1 for d in decisions if d.get("deploy_league"))
            n_off = len(embeds) - n_deploy
            log(f"  posting {len(embeds)} embed(s) → LOL_DISCORD_WEBHOOK "
                  f"({n_deploy} deploy-league, {n_off} off-league)")
            post_discord(webhook, embeds)
        else:
            # Always post a status message when 0 embeds — user feedback
            # for dashboard "trigger" button (otherwise looks broken).
            # Lists number of events found and the reasons they were filtered.
            n_events = len(events)
            status = {
                "title": f"🟢 paper-lol pretip ran — 0 events to post",
                "description": (
                    f"Scanned {n_events} upcoming PM event(s) in window. "
                    f"All filtered out before reaching prediction.\n\n"
                    f"**Common reasons:** sister-team (academy/challengers), "
                    f"name unmatched in OE, or no PM midpoint available."),
                "color": 0x95a5a6,
                "footer": {"text": f"window={args.hours_ahead}h"},
            }
            log(f"  posting status embed (0 betting-eligible events)")
            post_discord(webhook, [status])
    elif args.no_discord:
        log("  --no-discord: skipping Discord post")
    else:
        log("  LOL_DISCORD_WEBHOOK not set; skipping Discord post")

    log("=== predict_today DONE ===")
    return 0


def _make_embed(d: dict) -> dict:
    color = 0x2ECC71 if d["bet"] else 0x95A5A6  # green for BET, grey for PASS
    if d["bet"]:
        title_prefix = f"BET {d['side'].upper()}"
        desc = (f"stake=**${d['stake']:.2f}** @ {d['fill']:.3f}  "
                f"edge=**{d['edge']:+.1%}**  Kelly@{d['kelly']:.0%}")
    elif not d["deploy_league"]:
        title_prefix = f"PASS (not deploy league)"
        desc = f"league={d['league']}; edge={d['edge']:+.1%}"
    elif not d.get("thick_ok", 1):
        title_prefix = f"PASS (thin history)"
        desc = (f"min_games={d.get('min_games_min', 0)} < {MIN_GAMES_GATE}; "
                f"edge={d['edge']:+.1%}")
    elif not d.get("feature_ok", 1):
        title_prefix = f"PASS (missing features)"
        desc = f"player-career features missing; edge={d['edge']:+.1%}"
    else:
        title_prefix = "PASS"
        desc = f"edge={d['edge']:+.1%} < threshold"

    # Build a compact, readable team-state summary
    a_name = d["team_a_name"][:22] or "team_a"
    b_name = d["team_b_name"][:22] or "team_b"
    elo_a = d.get("feat_team_elo_a", 0)
    elo_b = d.get("feat_team_elo_b", 0)
    elo_d = d.get("feat_team_elo_diff", 0)
    wr_a = d.get("feat_winrate_l10_a", 0)
    wr_b = d.get("feat_winrate_l10_b", 0)
    rc_a = int(d.get("feat_roster_change_a", 0))
    rc_b = int(d.get("feat_roster_change_b", 0))
    days_a = d.get("feat_days_since_a", 0)
    days_b = d.get("feat_days_since_b", 0)
    n_a = int(d.get("feat_n_games_min_a", 0))
    n_b = int(d.get("feat_n_games_min_b", 0))
    teams_state = (
        f"**{a_name}**: Elo {elo_a:.0f} • L10 WR {wr_a:.2f} • "
        f"roster Δ {rc_a} • {days_a:.0f}d since • min n {n_a}\n"
        f"**{b_name}**: Elo {elo_b:.0f} • L10 WR {wr_b:.2f} • "
        f"roster Δ {rc_b} • {days_b:.0f}d since • min n {n_b}"
    )
    telemetry = (
        f"gold@15 Δ **{d.get('feat_golddiff15_diff', 0):+.0f}**  •  "
        f"dpm Δ **{d.get('feat_dpm_diff', 0):+.1f}**  •  "
        f"gspd Δ **{d.get('feat_gspd_diff', 0):+.3f}**\n"
        f"first-dragon Δ **{d.get('feat_firstdragon_diff', 0):+.2f}**  •  "
        f"first-tower Δ **{d.get('feat_firsttower_diff', 0):+.2f}**"
    )

    return {
        "title": f"[{title_prefix}] {d['league']} BO{d['bo']}: "
                  f"{a_name} vs {b_name}",
        "description": desc,
        "color": color,
        "fields": [
            {"name": "model p (team_a)", "value": f"{d['p_blend']:.3f}",
              "inline": True},
            {"name": "market p (team_a)", "value": f"{d['p_pm']:.3f}",
              "inline": True},
            {"name": "iso p (team_a)", "value": f"{d['p_cal']:.3f}",
              "inline": True},
            {"name": "Elo diff (a − b)", "value": f"{elo_d:+.0f}",
              "inline": True},
            {"name": "team_a", "value": "(canonical sort by team_id)",
              "inline": True},
            {"name": "team_b", "value": "—", "inline": True},
            {"name": "Team state", "value": teams_state, "inline": False},
            {"name": "Telemetry rolling-30 (a − b)",
              "value": telemetry, "inline": False},
        ],
        "footer": {"text": f"tip {d['tip_utc'][:16]} UTC • bk=${d['bk_before']:.2f}"},
    }


def _append_paper_trades(decisions: list[dict]) -> None:
    PAPER_CSV.parent.mkdir(parents=True, exist_ok=True)
    base_fields = list(decisions[0].keys()) + [
        "won", "pnl", "bk_after", "settled_at_utc",
    ]
    fields = base_fields
    write_header = not PAPER_CSV.exists()
    if PAPER_CSV.exists():
        with PAPER_CSV.open(newline="") as f:
            reader = csv.DictReader(f)
            existing_fields = list(reader.fieldnames or [])
            rows = list(reader)
        if existing_fields:
            fields = existing_fields + [
                c for c in base_fields if c not in existing_fields
            ]
            if fields != existing_fields:
                with PAPER_CSV.open("w", newline="") as f:
                    w = csv.DictWriter(f, fieldnames=fields,
                                       extrasaction="ignore")
                    w.writeheader()
                    for row in rows:
                        w.writerow(row)
        else:
            write_header = True
    with PAPER_CSV.open("a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        if write_header:
            w.writeheader()
        for d in decisions:
            w.writerow(d)


def _current_bankroll() -> float:
    if not PAPER_CSV.exists():
        return DEFAULT_BANKROLL
    try:
        df = pd.read_csv(PAPER_CSV)
        if "bk_after" in df.columns:
            last_bk = df["bk_after"].dropna()
            if len(last_bk) > 0:
                return float(last_bk.iloc[-1])
    except Exception:
        pass
    return DEFAULT_BANKROLL


if __name__ == "__main__":
    sys.exit(main())
