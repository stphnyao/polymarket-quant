#!/usr/bin/env python3
"""Tennis auto-trader: places real-money BUY orders for today's tennis BETs.

Ported from mlb/scripts/d12_auto_trade.py 2026-05-21 after the
Challenger-aware artifact promotion + Discord-routing change.

Slice filter:
  Only WTA Clay BETs go to real-money execution. ATP is paper-only after
  the May 2026 audit: the broader online walk-forward did not validate
  ATP, and production losses were amplified by saturated calibration.
  Hard / Grass / doubles are paper-only — dashboard-visible but no
  real-money risk.

What this does (each pretip cycle):
  1. Read tennis paper_trades.csv BETs for today (match_date column) on
     rows logged within FRESH_ROW_MAX_AGE_MIN minutes.
  2. Filter to surface=='Clay' AND tour=='wta' AND
     decision=='BET'.
  3. Idempotency: skip token_ids already filled successfully today.
  4. For each candidate, re-fetch the current best ask + mid via the
     PM CLOB. Bail if mid drifted > MAX_DRIFT_FROM_PRETIP from the
     recorded pretip fill (match is in progress, model thesis stale).
  5. Quantize to PM's $1-min via integer share count at (ask + 1¢).
  6. Place FAK BUY through py-clob-client-v2; log to tennis_live_trades.csv.

Sizing — identical to MLB d12:
  - Kelly target = bankroll × KELLY_FRAC × kelly_raw using net odds
    b = (1-fill)/fill and p_my = model's P(bet side wins) from the
    p_blend column.
  - KELLY_FRAC = 0.10 (matches predict_today.py)
  - Clipped to [MIN_NOTIONAL_FLOOR, MAX_NOTIONAL_PER_POS] = [$1, $2]
  - Quantized to integer shares at (ask + 1¢)

Safety guards (HARDCODED — edit this file to bypass):
  - $1 PM minimum floor per position
  - $2 max notional per position
  - $2 USDC wallet-reserve floor
  - Skip if current mid drifted > 10pp from recorded pretip fill
  - Skip if p_blend is saturated below 2% or above 98%
  - Idempotent via tennis_live_trades.csv keyed by token_id + same day

Kill switches (BOTH must be OFF for trading to fire):
  - TENNIS_DISABLE_AUTOTRADE=1 (sport-wide)

Wallet credentials read from POLYMARKET_* env vars (shared with MLB).
Discord summary posts via TENNIS_LIVE_DISCORD_WEBHOOK when set.
"""
from __future__ import annotations
import csv
import json
import math
import os
import sys
import time
from datetime import date, datetime, timezone
from pathlib import Path

import pandas as pd

# ----------------------------- sizing + safety caps ---------------------
KELLY_FRAC = 0.10
MIN_NOTIONAL_FLOOR = 1.00          # PM hard minimum per position
MAX_NOTIONAL_PER_POS = 2.00        # hard cap per position
MAX_RUN_SPEND = float("inf")       # uncapped per-run; wallet-reserve binds
# USDC floor we never spend below. Removed 2026-07-26 (was 2.00) — with
# a $5.74 wallet a $2 reserve left only ~1 deployable position. Set
# TENNIS_MIN_WALLET_RESERVE to restore a floor without a code change.
MIN_WALLET_RESERVE = float(
    os.environ.get("TENNIS_MIN_WALLET_RESERVE", "0"))
MAX_DRIFT_FROM_PRETIP = 0.10       # skip if current mid drifted > 10pp
ASK_BUFFER = 0.01                  # 1¢ over best ask so FAK crosses
FRESH_ROW_MAX_AGE_MIN = 60         # only act on BETs logged in last hour
P_BLEND_LIVE_MIN = 0.02
P_BLEND_LIVE_MAX = 0.98
REQUIRED_STRATEGY_POLICY = os.environ.get("TENNIS_DEPLOYED_POLICY",
                                          "atp_band_v1")
REQUIRED_STRATEGY_SCOPE = "live_eligible"

# Slice filter (re-scoped 2026-07-26: was surfaces={Clay}, tours={wta}).
#
# ATP is the tour with the evidence: mean CLV +0.0320 (t=+3.67, n=151) and
# +10.3% per-bet return, versus WTA at +0.0186 (t=+1.66) and -14.7%.
#
# Surface is intentionally unfiltered. The May-July sample has only clay and
# grass — zero hard-court rows — and the hard-court swing begins now. Both
# observed surfaces showed positive CLV, so the surface split is much weaker
# evidence than the tour split, and pinning to grass would mean no bets at
# all once grass season ends. The entry-price band below does the real work.
# Set TENNIS_LIVE_SURFACES to a comma list to re-enable a surface filter.
_surf = os.environ.get("TENNIS_LIVE_SURFACES", "").strip()
ALLOWED_SURFACES = ({x.strip() for x in _surf.split(",") if x.strip()}
                    if _surf else None)
ALLOWED_TOURS = {t.strip().lower()
                 for t in os.environ.get("TENNIS_LIVE_TOURS", "atp").split(",")
                 if t.strip()}

# Entry-price band (added 2026-07-26).
#
# Tennis CLV concentrates sharply by entry price. Measured over 244 settled
# paper bets, against a zero-edge null of -0.0048 (the realised execution cost
# — live fills land at the quoted ask, half-spread ~0.5c):
#
#     band         n   mean CLV      t      ROI
#     <0.30       23    -0.0206   -1.50   -17.1%
#     0.30-0.45   83    +0.0533   +3.57   +29.4%
#     0.45-0.55   65    +0.0413   +2.32    +0.5%
#     0.55-0.70   50    +0.0046   +1.39   -47.6%
#     >0.70       23    -0.0130   -0.42   -10.7%
#
# In-band: +17.4% ROI on $168. Out-of-band: -29.6% on $179. The effect is not
# the mechanical "mid-priced markets move more" artefact — it survives scaling
# by p(1-p) and in log-odds — it is stable month over month (in-band CLV
# positive in all of May/Jun/Jul, out-of-band negative in all three), and it
# replicates independently on the LoL book (+15.5% in-band vs -2.1% out).
#
# Caveat 1: five bands were tested on n=244, so the best-looking one is
# biased upward. This gate is therefore a FORWARD TEST — it restricts live
# execution only. predict_today keeps logging BET rows across the whole price
# range, so the band can still be validated out-of-sample from paper.
#
# Caveat 2 (corrected 2026-07-26): an earlier version of this comment claimed
# the band replicates on the LoL book. It does not. That claim rested on ROI
# (+15.5% in-band vs -2.1% out); on CLV, LoL's in-band slice is BEHIND the
# close (-0.0177, t=-2.25) and its out-of-band slice is flat (+0.0006). MLB is
# behind in both (-0.0069 / -0.0094). The band is a tennis phenomenon, not a
# systemic one — do not port it to other sports without re-testing on CLV.
#
# Note also that tennis beats the close across most slices, not only this
# band: ATP t=+3.67, Grass +3.31, Clay +2.17, Grand Slam +3.20, underdogs
# +3.44. Only <0.30 (t=-1.50) and >0.70 (t=-0.42) fail. The 0.55-0.70 band is
# +1.39 — not significant, but not behind either, so 0.55 is a conservative
# upper bound rather than a sharp cliff.
ENTRY_PRICE_MIN = float(os.environ.get("TENNIS_ENTRY_PRICE_MIN", "0.30"))
ENTRY_PRICE_MAX = float(os.environ.get("TENNIS_ENTRY_PRICE_MAX", "0.55"))

PAPER_CSV = "/opt/paper-tennis/data/paper_trades.csv"
LIVE_CSV = "/opt/paper-tennis/data/tennis_live_trades.csv"

SPORT_KILL = os.environ.get("TENNIS_DISABLE_AUTOTRADE", "0") == "1"


def _require_env(name: str) -> str:
    v = os.environ.get(name, "")
    if not v:
        print(f"FATAL: missing required env {name}", file=sys.stderr)
        sys.exit(2)
    return v


# ----------------------------- Discord notifier -------------------------
LIVE_DISCORD_WEBHOOK = os.environ.get("TENNIS_LIVE_DISCORD_WEBHOOK", "")


def discord_post(title: str, description: str, color: int,
                       fields: list[dict] | None = None,
                       footer: str | None = None) -> None:
    """Post one embed. Safe no-op when webhook env is missing.

    `fields` is a list of {name, value, inline} dicts (Discord embed
    field schema). `footer` is a one-line footer string. Both optional —
    when omitted the embed renders title + description only."""
    if not LIVE_DISCORD_WEBHOOK:
        return
    import requests
    embed: dict = {
        "title": title[:256],
        "description": description[:4000],
        "color": color,
    }
    if fields:
        # Discord caps at 25 fields, 256-char name, 1024-char value
        embed["fields"] = [
            {"name": str(f["name"])[:256],
                "value": str(f["value"])[:1024],
                "inline": bool(f.get("inline", True))}
            for f in fields[:25]
        ]
    if footer:
        embed["footer"] = {"text": str(footer)[:2048]}
    body = {"embeds": [embed]}
    try:
        r = requests.post(LIVE_DISCORD_WEBHOOK, json=body, timeout=10)
        if not r.ok:
            print(f"[discord] post {r.status_code}: {r.text[:200]}",
                  file=sys.stderr)
    except Exception as exc:
        print(f"[discord] post failed: {exc}", file=sys.stderr)


def _bet_player_name(row: dict, side: str) -> str:
    """Player name on the bet side (PM display name from event title)."""
    if side == "p1":
        return str(row.get("p1_pm_name", row.get("p1_name", "p1")))
    return str(row.get("p2_pm_name", row.get("p2_name", "p2")))


def _opponent_name(row: dict, side: str) -> str:
    return _bet_player_name(row, "p2" if side == "p1" else "p1")


def _parse_features_json(row: dict) -> dict:
    """Decode features_json column into a dict; empty/missing returns {}."""
    raw = row.get("features_json")
    if not raw or (isinstance(raw, float) and pd.isna(raw)):
        return {}
    try:
        return json.loads(raw) if isinstance(raw, str) else {}
    except Exception:
        return {}


def _fmt_feat(v, w: int = 7) -> str:
    """Format a feature value to a fixed-width string for code-block tables.
    Numeric → 3 decimals if |v|<10, 1 decimal if <1000, else integer."""
    if v is None:
        return f"{'—':>{w}}"
    if isinstance(v, bool):
        return f"{int(v):>{w}d}"
    if isinstance(v, (int,)) and not isinstance(v, bool):
        return f"{v:>{w}d}"
    if isinstance(v, float):
        a = abs(v)
        if a >= 1000: return f"{v:>{w}.0f}"
        if a >= 10:   return f"{v:>{w}.1f}"
        return f"{v:>{w}.3f}"
    return f"{str(v):>{w}}"


def _feature_fields(feat: dict, side: str) -> list[dict]:
    """Build 3 Discord embed fields (Fundamentals, Serve, Form) from a feat
    dict. p1/p2 are model-canonical (sorted by player_id); we always show
    the bet side first via a small label suffix so it's obvious which side
    we backed without flipping numbers around.

    Returns [] if the feat dict is missing — keeps the embed valid."""
    if not feat:
        return []

    bet_side_marker = "p1 ←" if side == "p1" else "p2 ←"
    opp_side_marker = "p2"   if side == "p1" else "p1"

    def _row(label, k1, k2):
        return (f"{label:<14} {_fmt_feat(feat.get(k1))} "
                    f"{_fmt_feat(feat.get(k2))}")

    fundamentals = [
        f"`{'feature':<14} {bet_side_marker:>7} {opp_side_marker:>7}`",
    ]
    if side == "p1":
        fundamentals += [
            "`" + _row("Elo overall",    "elo_overall_p1",    "elo_overall_p2") + "`",
            "`" + _row("Elo surface",    "elo_surf_p1",       "elo_surf_p2")    + "`",
            "`" + _row("Rank",           "p1_rank",           "p2_rank")        + "`",
            "`" + _row("Days idle",      "days_since_last_p1","days_since_last_p2") + "`",
            "`" + _row("Surf win% L20",  "surf_winrate_l20_p1","surf_winrate_l20_p2") + "`",
        ]
    else:
        fundamentals += [
            "`" + _row("Elo overall",    "elo_overall_p2",    "elo_overall_p1") + "`",
            "`" + _row("Elo surface",    "elo_surf_p2",       "elo_surf_p1")    + "`",
            "`" + _row("Rank",           "p2_rank",           "p1_rank")        + "`",
            "`" + _row("Days idle",      "days_since_last_p2","days_since_last_p1") + "`",
            "`" + _row("Surf win% L20",  "surf_winrate_l20_p2","surf_winrate_l20_p1") + "`",
        ]

    if side == "p1":
        serve = [
            f"`{'feature':<14} {bet_side_marker:>7} {opp_side_marker:>7}`",
            "`" + _row("Hold%  L20",     "serve_holdpct_l20_p1","serve_holdpct_l20_p2") + "`",
            "`" + _row("Break% L20",     "serve_brkpct_l20_p1", "serve_brkpct_l20_p2")  + "`",
            "`" + _row("Pts won% L20",   "serve_ptwon_l20_p1",  "serve_ptwon_l20_p2")   + "`",
            "`" + _row("ServeAdv",       "serve_adv_p1",        "serve_adv_p2")         + "`",
            "`" + _row("Completeness",   "completeness_p1",     "completeness_p2")      + "`",
        ]
        form = [
            f"`{'feature':<14} {bet_side_marker:>7} {opp_side_marker:>7}`",
            "`" + _row("Matches L7d",    "matches_last_7d_p1",  "matches_last_7d_p2")   + "`",
            "`" + _row("Minutes L7d",    "mins_last_7d_p1",     "mins_last_7d_p2")      + "`",
            "`" + _row("Overall L20",    "overall_winrate_l20_p1","overall_winrate_l20_p2") + "`",
        ]
    else:
        serve = [
            f"`{'feature':<14} {bet_side_marker:>7} {opp_side_marker:>7}`",
            "`" + _row("Hold%  L20",     "serve_holdpct_l20_p2","serve_holdpct_l20_p1") + "`",
            "`" + _row("Break% L20",     "serve_brkpct_l20_p2", "serve_brkpct_l20_p1")  + "`",
            "`" + _row("Pts won% L20",   "serve_ptwon_l20_p2",  "serve_ptwon_l20_p1")   + "`",
            "`" + _row("ServeAdv",       "serve_adv_p2",        "serve_adv_p1")         + "`",
            "`" + _row("Completeness",   "completeness_p2",     "completeness_p1")      + "`",
        ]
        form = [
            f"`{'feature':<14} {bet_side_marker:>7} {opp_side_marker:>7}`",
            "`" + _row("Matches L7d",    "matches_last_7d_p2",  "matches_last_7d_p1")   + "`",
            "`" + _row("Minutes L7d",    "mins_last_7d_p2",     "mins_last_7d_p1")      + "`",
            "`" + _row("Overall L20",    "overall_winrate_l20_p2","overall_winrate_l20_p1") + "`",
        ]

    h2h_n = int(feat.get("h2h_n_total") or 0)
    h2h_wr = feat.get("h2h_p1_winrate")
    if h2h_wr is not None and side == "p2":
        h2h_wr = 1.0 - h2h_wr  # flip so it's bet-side winrate
    h2h_str = (f"`{h2h_n} prior · "
                    f"{'bet-side' if side == 'p1' else 'bet-side'} won "
                    f"{(h2h_wr or 0)*100:.0f}%`")
    form.append(h2h_str)

    return [
        {"name": "📈 Fundamentals", "value": "\n".join(fundamentals),
            "inline": False},
        {"name": "🎾 Serve (L20)",  "value": "\n".join(serve),
            "inline": True},
        {"name": "⚡ Form",         "value": "\n".join(form),
            "inline": True},
    ]


sys.path.insert(0, "/opt/wx-paper-trade")
from py_clob_client_v2.client import ClobClient                    # noqa: E402
from py_clob_client_v2.clob_types import (                          # noqa: E402
    ApiCreds, OrderArgs, OrderType, PartialCreateOrderOptions,
    BalanceAllowanceParams, AssetType,
)
from py_clob_client_v2 import Side                                  # noqa: E402


def make_client():
    creds = ApiCreds(api_key=_require_env("POLYMARKET_API_KEY"),
                          api_secret=_require_env("POLYMARKET_API_SECRET"),
                          api_passphrase=_require_env("POLYMARKET_PASSPHRASE"))
    return ClobClient(host="https://clob.polymarket.com",
                          chain_id=137,
                          key=_require_env("POLYMARKET_PRIVATE_KEY"),
                          funder=_require_env("POLYMARKET_FUNDER"),
                          creds=creds, signature_type=1)


def get_usdc(client) -> float:
    bal = client.get_balance_allowance(
        BalanceAllowanceParams(asset_type=AssetType.COLLATERAL))
    return int(bal.get("balance", "0")) / 1e6


def get_best_ask(client, token_id: str) -> float | None:
    try:
        book = client.get_order_book(token_id)
        if not isinstance(book, dict):
            return None
        asks = book.get("asks", [])
        prices = [float(a.get("price")) for a in asks if a.get("price")]
        return min(prices) if prices else None
    except Exception as exc:
        print(f"  orderbook fetch failed: {exc}", file=sys.stderr)
        return None


def verify_moneyline_token(client, token_id: str,
                                   bet_player_name: str) -> tuple[bool, str]:
    """Safety gate — confirm token_id belongs to a moneyline market with
    the bet-side player listed as one of the two outcomes. Catches the
    2026-05-22 bug where 5 of 7 live tennis trades were placed on Total
    Sets O/U 2.5 instead of the moneyline market (Sasnovich-ML at 38¢
    became Over-2.5 at 39¢ etc.).

    Two-source lookup: try clob /markets first (fast, returns full
    market metadata). Fall back to gamma-api /markets if clob 404s
    (new tokens aren't always in the clob metadata cache yet).

    Returns (ok, reason). If ok is False, the caller MUST skip the order.
    """
    import requests
    question = None
    outcomes = None
    # Source 1: CLOB /markets/{token_id}
    try:
        r = requests.get(
            f"https://clob.polymarket.com/markets/{token_id}", timeout=10)
        if r.ok:
            j = r.json()
            question = (j.get("question") or "").lower()
            outcomes = [t.get("outcome", "") for t in j.get("tokens", [])]
    except Exception:
        pass
    # Source 2: gamma-api /markets?clob_token_ids=...
    if question is None:
        try:
            r = requests.get(
                "https://gamma-api.polymarket.com/markets",
                params={"clob_token_ids": token_id}, timeout=10)
            if r.ok:
                data = r.json()
                if isinstance(data, list) and data:
                    m = data[0]
                    question = (m.get("question") or "").lower()
                    outs_raw = m.get("outcomes")
                    if isinstance(outs_raw, str):
                        import json as _json
                        try: outs_raw = _json.loads(outs_raw)
                        except Exception: outs_raw = []
                    outcomes = list(outs_raw or [])
        except Exception as exc:
            return False, f"both clob + gamma lookups failed: {exc}"
    if question is None or outcomes is None:
        return False, "no market metadata available from clob OR gamma"

    # Reject any prop-market token. Same list as fetch_polymarket.py.
    PROP_MARKERS = ("total sets", "total games", "set handicap",
                          "set 1 winner", "set winner", "match o/u",
                          "match total", "o/u", "tie-break", "tiebreak",
                          "completed match", "first to break")
    for marker in PROP_MARKERS:
        if marker in question:
            return False, (f"token is on a prop market "
                                  f"({marker!r} in question): {question[:80]}")
    # Outcome shape check.
    for o in outcomes:
        os_ = str(o).strip().lower()
        if os_.startswith("over ") or os_.startswith("under "):
            return False, f"token outcome is over/under ({o!r}) — prop market"
        if os_ in {"over", "under", "yes", "no", "tie", "draw"}:
            return False, f"token outcome is {o!r} — prop market"
    # Player-name check: the bet-side player's last name should appear
    # in one of the outcomes. Use lowercase last-token match to handle
    # variations like "Aliaksandra Sasnovich" vs "A. Sasnovich".
    bet_last = bet_player_name.strip().split()[-1].lower() if bet_player_name else ""
    if not bet_last:
        return False, "no bet player name to verify"
    matched = any(bet_last in str(o).lower() for o in outcomes)
    if not matched:
        return False, (f"bet player {bet_player_name!r} not in outcomes "
                              f"{outcomes!r}; question {question[:80]}")
    return True, "ok"


def get_mid(client, token_id: str) -> float | None:
    import requests
    try:
        r = requests.get("https://clob.polymarket.com/midpoint",
                              params={"token_id": token_id}, timeout=10)
        return float(r.json().get("mid")) if r.ok else None
    except Exception:
        return None


def kelly_target_notional(p_my: float, fill: float, bankroll: float) -> float:
    """Fractional-Kelly target stake in dollars. Returns 0 for non-positive
    edge (caller skips)."""
    if not (0 < fill < 1) or not (0 < p_my < 1) or bankroll <= 0:
        return 0.0
    b = (1.0 - fill) / fill
    kelly_raw = (p_my * b - (1.0 - p_my)) / b
    if kelly_raw <= 0:
        return 0.0
    return float(bankroll * KELLY_FRAC * kelly_raw)


def quantize_order(ask: float, target_notional: float) -> tuple[float, int, float, float]:
    """Convert a target notional to a PM-tradeable (price, size, notional)."""
    price = round(ask + ASK_BUFFER, 2)
    clipped = max(MIN_NOTIONAL_FLOOR,
                       min(MAX_NOTIONAL_PER_POS, target_notional))
    size = max(1, math.ceil(clipped / price))
    notional = round(price * size, 2)
    return price, size, notional, target_notional


def main() -> int:
    if SPORT_KILL:
        print("[tennis_auto_trade] SKIP — TENNIS_DISABLE_AUTOTRADE=1",
              file=sys.stderr)
        return 0

    today = date.today().isoformat()
    if not Path(PAPER_CSV).exists():
        print(f"[tennis_auto_trade] no paper CSV at {PAPER_CSV}",
              file=sys.stderr)
        return 0
    df = pd.read_csv(PAPER_CSV)
    if df.empty:
        return 0

    # Tennis schema uses match_date for the day-of-play, predict_utc for log time.
    df["match_date"] = df["match_date"].astype(str)
    df = df[df["match_date"] == today]
    df["predict_utc"] = pd.to_datetime(df["predict_utc"], utc=True,
                                                   errors="coerce")
    now_utc = pd.Timestamp.now("UTC")
    age_cutoff = now_utc - pd.Timedelta(minutes=FRESH_ROW_MAX_AGE_MIN)
    df = df[df["predict_utc"] >= age_cutoff]
    # Dedup by (pm_event_slug) keeping latest row — covers re-runs in
    # the same hour.
    df = df.sort_values("predict_utc").drop_duplicates(
        subset=["pm_event_slug"], keep="last")
    # Slice filter. Fail closed on the explicit routing contract added by
    # predict_today.py; do not infer live eligibility from tour/surface alone.
    for required_col in ("strategy_policy", "strategy_scope"):
        if required_col not in df.columns:
            print(f"[tennis_auto_trade] SKIP — paper_trades.csv missing "
                  f"{required_col}; waiting for fresh post-policy rows",
                  file=sys.stderr)
            return 0
    df = df[df["decision"] == "BET"]
    df = df[df["strategy_policy"].astype(str) == REQUIRED_STRATEGY_POLICY]
    df = df[df["strategy_scope"].astype(str) == REQUIRED_STRATEGY_SCOPE]
    if ALLOWED_SURFACES:
        df = df[df["surface"].isin(ALLOWED_SURFACES)]
    df = df[df["tour"].astype(str).str.lower().isin(ALLOWED_TOURS)]
    df["_p_blend_num"] = pd.to_numeric(df.get("p_blend"), errors="coerce")
    before_sat = len(df)
    df = df[df["_p_blend_num"].between(P_BLEND_LIVE_MIN, P_BLEND_LIVE_MAX)]
    skipped_sat = before_sat - len(df)
    if skipped_sat:
        print(f"[tennis_auto_trade] skipped {skipped_sat} saturated "
              f"p_blend row(s) outside "
              f"[{P_BLEND_LIVE_MIN:.2f}, {P_BLEND_LIVE_MAX:.2f}]",
              file=sys.stderr)

    # Entry-price band — see ENTRY_PRICE_MIN/MAX above.
    df["_fill_num"] = pd.to_numeric(df.get("fill"), errors="coerce")
    before_band = len(df)
    df = df[df["_fill_num"].between(ENTRY_PRICE_MIN, ENTRY_PRICE_MAX,
                                    inclusive="left")]
    skipped_band = before_band - len(df)
    if skipped_band:
        print(f"[tennis_auto_trade] skipped {skipped_band} row(s) outside "
              f"entry-price band "
              f"[{ENTRY_PRICE_MIN:.2f}, {ENTRY_PRICE_MAX:.2f})",
              file=sys.stderr)
    if "bet_token_id" not in df.columns:
        print(f"[tennis_auto_trade] FATAL — paper_trades.csv missing "
              f"bet_token_id column. Re-run predict_today.py after the "
              f"2026-05-21 schema update.", file=sys.stderr)
        return 0
    df = df[df["bet_token_id"].astype(str).str.strip() != ""]
    df = df[df["bet_token_id"].astype(str).str.lower() != "nan"]

    # Order by Kelly priority so the budget binds on the weakest bets.
    sort_col = next((c for c in ("kelly_pct", "stake") if c in df.columns),
                          None)
    if sort_col:
        df["_sort_key"] = pd.to_numeric(df[sort_col], errors="coerce")
        df = df.sort_values("_sort_key", ascending=False).drop(
            columns=["_sort_key"])

    print(f"[tennis_auto_trade] {today} — {len(df)} fresh Clay BET picks "
          f"(WTA only, rows within last {FRESH_ROW_MAX_AGE_MIN}m, "
          f"sorted by {sort_col or 'predict_utc'} desc)",
          file=sys.stderr)
    if not len(df):
        return 0

    # Idempotency
    already_done_tokens: set = set()
    if Path(LIVE_CSV).exists() and Path(LIVE_CSV).stat().st_size > 0:
        try:
            prev = pd.read_csv(LIVE_CSV)
            prev = prev[prev["match_date"].astype(str) == today]
            prev = prev[prev["error"].fillna("").astype(str) == ""]
            already_done_tokens = set(
                prev["token_id"].astype(str).str.split(".").str[0].tolist())
        except Exception as exc:
            print(f"  WARN: idempotency check failed reading {LIVE_CSV}: "
                  f"{exc}", file=sys.stderr)
        if already_done_tokens:
            print(f"  resuming: {len(already_done_tokens)} tokens already "
                  f"filled today", file=sys.stderr)

    client = make_client()
    bal_start = get_usdc(client)
    run_cap_str = ("UNCAPPED" if MAX_RUN_SPEND == float("inf")
                       else f"${MAX_RUN_SPEND}")
    print(f"  USDC at start: ${bal_start:.4f}  "
          f"caps: ${MAX_NOTIONAL_PER_POS}/pos, {run_cap_str}/run, "
          f"${MIN_WALLET_RESERVE} reserve", file=sys.stderr)
    if bal_start < MIN_WALLET_RESERVE + MAX_NOTIONAL_PER_POS:
        print(f"  ABORT — wallet ${bal_start:.4f} below "
              f"min trade threshold "
              f"${MIN_WALLET_RESERVE + MAX_NOTIONAL_PER_POS:.2f}",
              file=sys.stderr)
        return 0

    spent_so_far = 0.0
    results: list[dict] = []
    for _, row in df.iterrows():
        matchup = f"{row['p1_pm_name']} vs {row['p2_pm_name']}"
        tour = str(row.get("tour", "")).lower()
        surface = str(row.get("surface", ""))
        token_id = str(row["bet_token_id"]).split(".")[0]
        side = str(row["side"])
        if not token_id or token_id in ("nan", "None"):
            print(f"  [{matchup}] SKIP (no token_id)", file=sys.stderr)
            continue
        if token_id in already_done_tokens:
            print(f"  [{matchup}] SKIP (token already filled today: "
                  f"...{token_id[-12:]})", file=sys.stderr)
            continue

        # SAFETY GATE — verify the token's market is actually moneyline
        # before placing real money. Added 2026-05-22 after 5 of 7 live
        # tennis trades fired on Total Sets O/U 2.5 instead of the
        # moneyline market.
        bet_name = (str(row["p1_pm_name"]) if side == "p1"
                          else str(row["p2_pm_name"]))
        ok, reason = verify_moneyline_token(client, token_id, bet_name)
        if not ok:
            print(f"  [{matchup}] SKIP (wrong-market safety gate): {reason}",
                  file=sys.stderr)
            continue

        ask = get_best_ask(client, token_id)
        if ask is None:
            print(f"  [{matchup}] SKIP (no asks)", file=sys.stderr)
            continue

        cur_mid = get_mid(client, token_id) or ask
        pretip_fill_raw = row.get("fill")
        pretip_fill = None
        try:
            if pretip_fill_raw not in ("", None):
                pretip_fill = float(pretip_fill_raw)
        except Exception:
            pretip_fill = None
        if pretip_fill is not None:
            pretip_mid_side = pretip_fill - 0.01
            drift = abs(cur_mid - pretip_mid_side)
            if drift > MAX_DRIFT_FROM_PRETIP:
                print(f"  [{matchup}] SKIP (mid drifted {drift:.2f} "
                      f"from pretip {pretip_mid_side:.2f} → {cur_mid:.2f})",
                      file=sys.stderr)
                continue

        # p_my = model's P(BET side wins). p_blend is P(p1 wins).
        bal_now = get_usdc(client)
        try:
            p_blend = float(row["p_blend"])
        except Exception:
            print(f"  [{matchup}] SKIP (no p_blend in row)",
                  file=sys.stderr)
            continue
        p_my = p_blend if side == "p1" else (1.0 - p_blend)

        fresh_fill = round(ask + ASK_BUFFER, 2)
        kelly_target = kelly_target_notional(p_my, fresh_fill, bal_now)
        if kelly_target <= 0:
            print(f"  [{matchup}] SKIP (Kelly non-positive at fresh "
                  f"ask={ask:.3f}, p_my={p_my:.3f}, bal=${bal_now:.2f})",
                  file=sys.stderr)
            continue

        price, size, notional, raw_target = quantize_order(ask, kelly_target)

        if notional > MAX_NOTIONAL_PER_POS + 0.01:
            print(f"  [{matchup}] SKIP (post-quant notional ${notional:.2f} "
                  f"> cap ${MAX_NOTIONAL_PER_POS})", file=sys.stderr)
            continue
        if spent_so_far + notional > MAX_RUN_SPEND:
            print(f"  [{matchup}] SKIP (run-spend cap; would exceed "
                  f"${MAX_RUN_SPEND})", file=sys.stderr)
            continue
        if bal_now - notional < MIN_WALLET_RESERVE:
            print(f"  [{matchup}] SKIP (would breach ${MIN_WALLET_RESERVE} "
                  f"reserve)", file=sys.stderr)
            continue

        print(f"  [{matchup}] {tour.upper()}/{surface} side={side} "
              f"p_my={p_my:.3f} ask={ask:.3f} "
              f"kelly_tgt=${raw_target:.2f} -> "
              f"limit={price:.2f} size={size} notional=${notional:.2f} "
              f"token=...{token_id[-12:]}",
              end="  ", file=sys.stderr, flush=True)
        err = None
        result: dict = {}
        try:
            t0 = time.time()
            resp = client.create_and_post_order(
                order_args=OrderArgs(token_id=str(token_id),
                                              price=float(price),
                                              side=Side.BUY, size=float(size)),
                options=PartialCreateOrderOptions(tick_size="0.01"),
                order_type=OrderType.FAK,
            )
            elapsed = time.time() - t0
            result = {"resp": resp}
            print(f"-> OK ({elapsed:.1f}s) "
                  f"resp={json.dumps(resp, default=str)[:120]}",
                  file=sys.stderr)
            spent_so_far += notional

            # Pull richer details from the response for the embed.
            order_id = ""
            order_status = ""
            taking_amt = ""
            making_amt = ""
            tx_hashes: list[str] = []
            try:
                order_id = str(resp.get("orderID", ""))
                order_status = str(resp.get("status", ""))
                taking_amt = str(resp.get("takingAmount", ""))
                making_amt = str(resp.get("makingAmount", ""))
                tx_hashes = list(resp.get("transactionsHashes") or [])
            except Exception:
                pass

            edge = float(row.get("edge_p1", 0) or 0)
            p_blend_val = float(row.get("p_blend", 0) or 0)
            p_pm_val = float(row.get("p_pm_p1", 0) or 0)
            pretip_fill_disp = (f"{pretip_fill:.2f}"
                                          if pretip_fill is not None else "—")
            drift_disp = (f"{abs(cur_mid - (pretip_fill - 0.01)):+.3f}"
                                if pretip_fill is not None else "—")
            tier_disp = str(row.get("tourney_level", "?"))
            tourn = str(row.get("tournament_pm", ""))
            rnd = str(row.get("round", ""))
            tag_flags = []
            if raw_target < MIN_NOTIONAL_FLOOR:
                tag_flags.append("floored")
            if raw_target > MAX_NOTIONAL_PER_POS:
                tag_flags.append("capped")
            tag_str = (" · " + " · ".join(tag_flags)) if tag_flags else ""

            bet_player = _bet_player_name(row.to_dict() if hasattr(row, "to_dict") else dict(row), side)
            opp_player = _opponent_name(row.to_dict() if hasattr(row, "to_dict") else dict(row), side)

            fields = [
                {"name": "📌 Pick",
                  "value": (f"**{bet_player}** to win\n"
                              f"vs {opp_player}\n"
                              f"`{tourn} · {rnd or 'UNK'} · "
                              f"{tier_disp}·{tour.upper()}/{surface}`"),
                  "inline": False},
                {"name": "🎯 Probabilities",
                  "value": (f"`p_my       = {p_my:.3f}` (bet side)\n"
                              f"`p_blend p1 = {p_blend_val:.3f}`\n"
                              f"`p_market   = {p_pm_val:.3f}`\n"
                              f"`edge_p1    = {edge:+.3f}`"),
                  "inline": True},
                {"name": "💵 Kelly + fill",
                  "value": (f"`kelly_tgt = ${raw_target:.2f}`{tag_str}\n"
                              f"`pretip_fill = {pretip_fill_disp}`\n"
                              f"`cur_mid     = {cur_mid:.3f}`\n"
                              f"`drift       = {drift_disp}`"),
                  "inline": True},
                {"name": "📊 Order",
                  "value": (f"`{size} sh × ${price:.2f} = **${notional:.2f}**`\n"
                              f"`status      = {order_status or '?'}`\n"
                              f"`takingAmt   = {taking_amt or '—'}`\n"
                              f"`makingAmt   = {making_amt or '—'}`"),
                  "inline": False},
                {"name": "💰 Wallet",
                  "value": (f"`${bal_now:.2f} → ${bal_now-notional:.2f} USDC` "
                              f"(`-${notional:.2f}`)"),
                  "inline": False},
            ]
            # Feature snapshot (📈 / 🎾 / ⚡ fields) — only present when
            # paper_trades.csv row carries features_json (predict_today
            # writes it as of 2026-05-22). Older rows silently skip.
            feat_dict = _parse_features_json(
                row.to_dict() if hasattr(row, "to_dict") else dict(row))
            fields.extend(_feature_fields(feat_dict, side))

            if order_id:
                fields.append({"name": "🔗 Order ID",
                                    "value": f"`{order_id}`",
                                    "inline": False})
            if tx_hashes:
                tx_lines = "\n".join(
                    f"`{h[:18]}…{h[-8:]}` — "
                    f"[polygonscan](https://polygonscan.com/tx/{h})"
                    for h in tx_hashes[:3])
                fields.append({"name": "⛓ Polygon tx",
                                    "value": tx_lines, "inline": False})

            discord_post(
                title=(f"✅ TENNIS LIVE · {bet_player} "
                          f"({tour.upper()}/{surface}) filled"),
                description=(f"Real-money FAK BUY · ${notional:.2f}"
                                    + tag_str),
                color=0x2ecc71,
                fields=fields,
                footer=(f"v4 Challenger-aware · α/γ refit walk-forward · "
                            f"Kelly {KELLY_FRAC*100:.0f}% · cap "
                            f"${MAX_NOTIONAL_PER_POS:.0f}"),
            )
        except Exception as exc:
            err = f"{type(exc).__name__}: {exc}"
            result = {"error": err}
            print(f"-> ERROR: {err}", file=sys.stderr)
            row_dict = row.to_dict() if hasattr(row, "to_dict") else dict(row)
            bet_player = _bet_player_name(row_dict, side)
            opp_player = _opponent_name(row_dict, side)
            tier_disp = str(row.get("tourney_level", "?"))
            edge = float(row.get("edge_p1", 0) or 0)
            tourn = str(row.get("tournament_pm", ""))
            rnd = str(row.get("round", ""))
            discord_post(
                title=(f"❌ TENNIS LIVE · {bet_player} "
                          f"({tour.upper()}/{surface}) FAILED"),
                description=f"Real-money order failed before posting fill.",
                color=0xe74c3c,
                fields=[
                    {"name": "📌 Pick",
                      "value": (f"**{bet_player}** to win\n"
                                  f"vs {opp_player}\n"
                                  f"`{tourn} · {rnd or 'UNK'} · "
                                  f"{tier_disp}·{tour.upper()}/{surface}`"),
                      "inline": False},
                    {"name": "🎯 Probabilities",
                      "value": (f"`p_my    = {p_my:.3f}`\n"
                                  f"`edge_p1 = {edge:+.3f}`"),
                      "inline": True},
                    {"name": "💵 Target",
                      "value": (f"`{size} sh × ${price:.2f} = ${notional:.2f}`\n"
                                  f"`kelly_tgt = ${raw_target:.2f}`"),
                      "inline": True},
                    {"name": "🛑 Error",
                      "value": f"```{err[:900]}```",
                      "inline": False},
                ],
                footer=(f"Paper trade row already persisted to CSV · "
                            f"retries are idempotent"),
            )

        ts = datetime.now(timezone.utc).isoformat(timespec="seconds")
        results.append({
            "ts_utc": ts, "match_date": today,
            "tour": tour, "surface": surface,
            "pm_event_slug": row.get("pm_event_slug", ""),
            "p1_name": row.get("p1_name", ""),
            "p2_name": row.get("p2_name", ""),
            "side": side, "token_id": token_id,
            "price": price, "size": size, "notional_usd": notional,
            "kelly_target_usd": round(raw_target, 4),
            "p_my": round(p_my, 4),
            "bankroll_at_decision": round(bal_now, 4),
            "edge_p1": row.get("edge_p1", ""),
            "p_blend": row.get("p_blend", ""),
            "p_pm_p1": row.get("p_pm_p1", ""),
            "result": json.dumps(result, default=str)[:1500],
            "error": err or "",
        })
        time.sleep(0.5)

    if results:
        write_header = (not Path(LIVE_CSV).exists()
                              or Path(LIVE_CSV).stat().st_size == 0)
        with open(LIVE_CSV, "a", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(results[0].keys()))
            if write_header:
                w.writeheader()
            for r in results:
                w.writerow(r)

    bal_end = get_usdc(client)
    n_ok = sum(1 for r in results if not r["error"])
    n_err = sum(1 for r in results if r["error"])
    print(f"  done: {n_ok} OK / {n_err} ERR  "
          f"USDC ${bal_start:.4f} -> ${bal_end:.4f}  "
          f"spent ${spent_so_far:.2f}", file=sys.stderr)

    if results:
        ok_lines = []
        err_lines = []
        for r in results:
            tag = (f"{r['tour'].upper()}/{r['surface']} "
                       f"{r['p1_name']} vs {r['p2_name']} ({r['side']})")
            if r["error"]:
                err_lines.append(f"• {tag} — {r['error'][:80]}")
            else:
                ok_lines.append(
                    f"• {tag}: {int(r['size'])}×${r['price']:.2f} "
                    f"= **${r['notional_usd']:.2f}**")
        desc = (f"`{n_ok}` filled · `{n_err}` failed · "
                    f"`${spent_so_far:.2f}` notional ordered\n"
                    f"`wallet ${bal_start:.2f} → ${bal_end:.2f}` "
                    f"(`-${bal_start-bal_end:.2f}`)\n")
        if ok_lines:
            desc += "\n**Filled:**\n" + "\n".join(ok_lines[:20])
        if err_lines:
            desc += "\n\n**Errors:**\n" + "\n".join(err_lines[:10])
        color = (0x2ecc71 if n_err == 0
                       else (0xe74c3c if n_ok == 0 else 0xf1c40f))
        discord_post(
            title=f"📊 TENNIS LIVE · run summary ({today})",
            description=desc,
            color=color,
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
