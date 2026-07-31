#!/usr/bin/env python3
"""Live WNBA prediction + Discord posting for today's games.

For each upcoming WNBA game today:
  1. Fetch ESPN scoreboard + summaries (for pre-tip injury reports)
  2. Append placeholder row(s) to scoreboards.json (no box stats yet)
  3. Rebuild base dataframe + all feature builders — leak-free shift(1)
     ensures today's row's features use only prior games' data
  4. Score with deployed model (artifact_A.pkl): p_fund, p_mk → blend
  5. Apply edge threshold (0.06) + Kelly fraction (0.10) → BET/PASS
  6. Post Discord embeds + write to paper_trades.csv

Usage:
    python3 wnba/scripts/predict_today.py                 # default variant A
    python3 wnba/scripts/predict_today.py --snapshot pretip
    python3 wnba/scripts/predict_today.py --no-discord    # dry-run

Environment:
    WNBA_DISCORD_WEBHOOK    primary channel (variant A pings here)
    WNBA_DISCORD_PREFIX     embed content prefix (default "[paper-wnba-A]")
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import pickle
import sys
import time
from datetime import date, datetime, timezone, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import requests
from scipy.special import expit, logit

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data" / "historical"
PAPER_CSV = ROOT / "data" / "paper_trades.csv"

sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT.parent / "shared" / "pm"))
# shared/ for primary_bets + pm_event_lookup
for _candidate in (ROOT.parent / "shared", Path("/opt/shared")):
    if _candidate.exists() and str(_candidate) not in sys.path:
        sys.path.insert(0, str(_candidate))
        break
import benter_seasonal_eval as ev  # noqa: E402
from polymarket import _get as pm_get  # noqa: E402
try:
    import primary_bets as _primary_bets  # type: ignore
    import pm_event_lookup as _pm_lookup  # type: ignore
except ImportError:
    _primary_bets = None
    _pm_lookup = None

ESPN_SB  = "https://site.api.espn.com/apis/site/v2/sports/basketball/wnba/scoreboard"
ESPN_SUM = "https://site.api.espn.com/apis/site/v2/sports/basketball/wnba/summary"
GAMMA = "https://gamma-api.polymarket.com"
UA = {"User-Agent": "polymarket-more-research/0.1 (wnba)"}
TIMEOUT = 15

TRADEABLE_STATUSES = {"Scheduled", "Pre-Game"}

VARIANT_CONFIGS = {
    "A": {
        "artifact": "artifact_A.pkl",
        "webhook_env": "WNBA_DISCORD_WEBHOOK",
        "prefix_env": "WNBA_DISCORD_PREFIX",
        "default_prefix": "[paper-wnba-A]",
    },
}

# ESPN abbrev → PM abbrev (mirrors fetch_historical)
ESPN_TO_PM = {
    "GS": "gsv", "NY": "nyl", "WSH": "wsh", "LV": "las", "CON": "conn",
}

# 15 WNBA team abbreviations (full list)
WNBA_ABBRS = {
    "ATL", "CHI", "CON", "DAL", "GS", "IND", "LA", "LV",
    "MIN", "NY", "PHX", "POR", "SEA", "TOR", "WSH",
}


# ---------------------------------------------------------------------------
# Discord
# ---------------------------------------------------------------------------

def load_env():
    """Load .env from project root if present."""
    env_path = ROOT.parent / ".env"
    if not env_path.exists():
        env_path = ROOT / ".env"
    if env_path.exists():
        for line in env_path.read_text().splitlines():
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            k, v = line.split("=", 1)
            os.environ.setdefault(k.strip(), v.strip())


def discord_post(content: str, embeds: list = None, *,
                          webhook: str | None = None, prefix: str | None = None):
    if not webhook:
        print("  discord: no webhook configured — skipped", file=sys.stderr)
        return
    if prefix is None:
        prefix = "[paper-wnba]"
    body = {"content": f"{prefix} {content}"[:2000]}
    n_embeds = 0
    if embeds:
        body["embeds"] = embeds[:10]
        n_embeds = len(body["embeds"])
    try:
        r = requests.post(webhook, json=body, timeout=10)
        if not r.ok:
            print(f"  discord post {r.status_code}: {r.text[:200]}",
                      file=sys.stderr)
        else:
            print(f"  discord posted {n_embeds} embed(s) → {r.status_code}",
                      file=sys.stderr)
    except Exception as exc:
        print(f"  discord post failed: {exc}", file=sys.stderr)


def _embed_chars(e: dict) -> int:
    """Approximate character count of a Discord embed (10K limit per request)."""
    n = len((e.get("title") or "")) + len((e.get("description") or ""))
    for f in (e.get("fields") or []):
        n += len(f.get("name", "")) + len(f.get("value", ""))
    return n


def chunk_embeds(embeds: list, max_per_msg: int = 10,
                          max_total_chars: int = 5800):
    cur, cur_chars = [], 0
    for e in embeds:
        ec = _embed_chars(e)
        if len(cur) >= max_per_msg or cur_chars + ec > max_total_chars:
            if cur:
                yield cur
            cur, cur_chars = [e], ec
        else:
            cur.append(e)
            cur_chars += ec
    if cur:
        yield cur


# ---------------------------------------------------------------------------
# Today's schedule fetching
# ---------------------------------------------------------------------------

def fetch_today_schedule(target: date) -> list[dict]:
    """ESPN WNBA scoreboard for target date. Returns list of event dicts
    filtered to WNBA-team matchups."""
    r = requests.get(ESPN_SB, params={"dates": target.strftime("%Y%m%d")},
                                  headers=UA, timeout=TIMEOUT)
    if not r.ok:
        return []
    events = r.json().get("events", []) or []
    out = []
    for ev in events:
        comp = (ev.get("competitions") or [{}])[0]
        competitors = comp.get("competitors") or []
        if len(competitors) != 2:
            continue
        h = next((c for c in competitors if c.get("homeAway") == "home"), None)
        a = next((c for c in competitors if c.get("homeAway") == "away"), None)
        if not (h and a):
            continue
        h_abbr = ((h.get("team") or {}).get("abbreviation") or "").upper()
        a_abbr = ((a.get("team") or {}).get("abbreviation") or "").upper()
        if h_abbr not in WNBA_ABBRS or a_abbr not in WNBA_ABBRS:
            continue
        season = ev.get("season") or {}
        if season.get("slug") != "regular-season":
            continue
        status = (ev.get("status") or {}).get("type", {}).get("description", "")
        out.append({
            "gamePk": str(ev.get("id") or ""),
            "h_abbr": h_abbr, "a_abbr": a_abbr,
            "h_team_id": int((h.get("team") or {}).get("id") or 0),
            "a_team_id": int((a.get("team") or {}).get("id") or 0),
            "game_date": target.isoformat(),
            "status": status,
            "raw": ev,
        })
    return out


def fetch_summary(game_id: str) -> dict | None:
    """ESPN summary endpoint for a game (includes pre-tip injuries)."""
    r = requests.get(ESPN_SUM, params={"event": game_id},
                              headers=UA, timeout=TIMEOUT)
    return r.json() if r.ok else None


# ---------------------------------------------------------------------------
# Polymarket price fetching
# ---------------------------------------------------------------------------

def fetch_pm_price(away_abbr: str, home_abbr: str,
                            target_date: str) -> dict | None:
    """Return {p_home, p_away} for today's WNBA game on Polymarket."""
    apm = ESPN_TO_PM.get(away_abbr, away_abbr.lower())
    hpm = ESPN_TO_PM.get(home_abbr, home_abbr.lower())
    slug = f"wnba-{apm}-{hpm}-{target_date}"
    try:
        r = pm_get(f"{GAMMA}/events", params={"slug": slug})
        ev = (r[0] if r else None) if isinstance(r, list) else r
    except Exception:
        return None
    if not ev:
        return None
    for m in (ev.get("markets") or []):
        q = (m.get("question") or "")
        if "Spread" in q or "O/U" in q or "Will the" in q or "Series" in q:
            continue
        if not (" vs." in q or " vs " in q):
            continue
        # Outcomes order: [Away, Home]
        outcomes = m.get("outcomes") or "[]"
        if isinstance(outcomes, str):
            try:
                outcomes = json.loads(outcomes)
            except Exception:
                outcomes = []
        prices = m.get("outcomePrices") or "[]"
        if isinstance(prices, str):
            try:
                prices = json.loads(prices)
            except Exception:
                prices = []
        if len(prices) >= 2:
            try:
                p_away = float(prices[0])
                p_home = float(prices[1])
                # Sanity: skip if it looks resolved (one side ~0 or ~1)
                if p_away < 0.005 or p_home < 0.005:
                    continue
                return {"p_home": p_home, "p_away": p_away, "slug": slug}
            except (TypeError, ValueError):
                pass
    return None


# ---------------------------------------------------------------------------
# Cache + dataframe augmentation
# ---------------------------------------------------------------------------

def augment_caches_with_today(today_games: list[dict],
                                                summaries: dict) -> None:
    """Append today's games to scoreboards.json + cache their summaries.
    Idempotent — re-running adds no duplicates."""
    sb_path = DATA / "scoreboards.json"
    sm_path = DATA / "espn_summaries.json"
    sb = json.loads(sb_path.read_text()) if sb_path.exists() else {}
    sm = json.loads(sm_path.read_text()) if sm_path.exists() else {}

    bucket = today_games[0]["game_date"] if today_games else None
    if bucket is not None:
        # Replace today's bucket with the fresh fetch (handles status changes)
        sb[bucket] = [g["raw"] for g in today_games]
        sb_path.write_text(json.dumps(sb))

    for gid, summary in summaries.items():
        if summary is not None:
            sm[gid] = summary
    sm_path.write_text(json.dumps(sm))


def rebuild_features():
    """Re-run all feature builders so today's games get features computed.
    Each builder is leak-free (shift(1) before rolling).

    Uses the current python interpreter (sys.executable) to ensure the
    same venv is used — bare `python3` may resolve to the system
    interpreter which lacks catboost/sklearn/etc."""
    import subprocess
    py = sys.executable
    for script in ["build_base_dataframe.py", "build_rolling_team.py",
                          "build_schedule_features.py", "build_kf_team.py",
                          "build_prev_season.py", "build_rapm_lineup.py",
                          "build_injury_features.py", "build_situational_features.py",
                          "build_tier1_features.py"]:
        path = ROOT / "scripts" / script
        if not path.exists():
            print(f"  WARN: {script} not found, skipping", file=sys.stderr)
            continue
        result = subprocess.run([py, str(path)], capture_output=True, text=True)
        if result.returncode != 0:
            print(f"  ⚠ {script} FAILED (rc={result.returncode}):", file=sys.stderr)
            print(f"    stderr: {result.stderr[-500:]}", file=sys.stderr)
            raise RuntimeError(f"feature builder {script} failed")
    print("  feature parquets rebuilt", file=sys.stderr)


# ---------------------------------------------------------------------------
# Scoring
# ---------------------------------------------------------------------------

def kelly_fraction(p: float, q: float) -> float:
    if q >= 0.99 or q <= 0.01:
        return 0.0
    return max(0.0, min(1.0, (p - q) / (1 - q)))


def _load_artifact(variant: str) -> dict:
    path = DATA / VARIANT_CONFIGS[variant]["artifact"]
    if not path.exists():
        raise SystemExit(f"artifact missing: {path}")
    with path.open("rb") as f:
        return pickle.load(f)


def _fmt(v, spec=".3f"):
    if v is None or (isinstance(v, float) and np.isnan(v)):
        return "—"
    return format(v, spec)


def _format_inputs_block(row: dict, side: str, game: dict) -> str:
    """Side-by-side feature comparison code-block: BET team vs FADE team.
    Mirrors MLB's _model_inputs_block format. The dataframe row is from
    the HOME team's perspective, so we relabel based on which side we bet."""
    if side == "home":
        t_lab = game["h_abbr"]; o_lab = game["a_abbr"]
        def t(k): return row.get(k)
        def o(k): return row.get(f"opp_{k}")
    elif side == "away":
        t_lab = game["a_abbr"]; o_lab = game["h_abbr"]
        def t(k): return row.get(f"opp_{k}")
        def o(k): return row.get(k)
    else:
        # PASS — display the home team on the left for consistency
        t_lab = f"{game['h_abbr']}(h)"; o_lab = game["a_abbr"]
        def t(k): return row.get(k)
        def o(k): return row.get(f"opp_{k}")

    # KF strength is stored as a single home-perspective pair
    # (kf_strength_team = home, kf_strength_opp = away). There is no
    # `opp_kf_strength_team` column, so we can't route it through t()/o().
    kf_home = row.get("kf_strength_team")
    kf_away = row.get("kf_strength_opp")
    if side == "away":
        kf_bet, kf_fade = kf_away, kf_home
    else:  # home or PASS — col 1 is home, col 2 is away
        kf_bet, kf_fade = kf_home, kf_away

    rows = [
        ("net rating",      _fmt(t("rolling_net_rating_ewma"), "+.2f"),
                                _fmt(o("rolling_net_rating_ewma"), "+.2f")),
        ("off rating",      _fmt(t("rolling_off_rtg_ewma"), ".1f"),
                                _fmt(o("rolling_off_rtg_ewma"), ".1f")),
        ("def rating",      _fmt(t("rolling_def_rtg_ewma"), ".1f"),
                                _fmt(o("rolling_def_rtg_ewma"), ".1f")),
        ("pace",            _fmt(t("rolling_pace_ewma"), ".1f"),
                                _fmt(o("rolling_pace_ewma"), ".1f")),
        ("eFG%",            _fmt(t("rolling_efg_ewma"), ".3f"),
                                _fmt(o("rolling_efg_ewma"), ".3f")),
        ("WP% L10",         _fmt(t("rolling_winpct_l10"), ".3f"),
                                _fmt(o("rolling_winpct_l10"), ".3f")),
        ("KF strength",     _fmt(kf_bet, "+.2f"), _fmt(kf_fade, "+.2f")),
        ("prev pythag",     _fmt(t("prev_year_pythag_winpct"), ".3f"),
                                _fmt(o("prev_year_pythag_winpct"), ".3f")),
        ("prev winpct",     _fmt(t("prev_year_winpct"), ".3f"),
                                _fmt(o("prev_year_winpct"), ".3f")),
        ("RAPM lineup",     _fmt(t("rapm_lineup_impact"), "+.2f"),
                                _fmt(o("rapm_lineup_impact"), "+.2f")),
        ("RAPM available",  _fmt(t("rapm_lineup_available"), "+.2f"),
                                _fmt(o("rapm_lineup_available"), "+.2f")),
        ("starter lineup",  _fmt(t("starter_lineup_impact"), "+.2f"),
                                _fmt(o("starter_lineup_impact"), "+.2f")),
        ("injured RAPM",    _fmt(t("injured_rapm_out"), "+.2f"),
                                _fmt(o("injured_rapm_out"), "+.2f")),
        ("top injured",     _fmt(t("top_injured_rapm"), "+.2f"),
                                _fmt(o("top_injured_rapm"), "+.2f")),
        ("# OUT",           f"{int(t('injured_n_out') or 0)}",
                                f"{int(o('injured_n_out') or 0)}"),
        ("win streak",      f"{int(t('win_streak') or 0):+d}",
                                f"{int(o('win_streak') or 0):+d}"),
        ("rest (d)",        f"{int(row.get('rest_days') or 0)}",
                                f"{int(row.get('opp_rest_days') or 0)}"),
        ("new sign %",      _fmt(t("pct_minutes_new_signing"), ".1%"),
                                _fmt(o("pct_minutes_new_signing"), ".1%")),
    ]

    lines = ["```",
                  f"{'':16}{t_lab:>8}  {o_lab:>8}"]
    for label, tv, ov in rows:
        lines.append(f"{label:<16}{tv:>8}  {ov:>8}")
    lines.append("```")

    # Flags / context appended after the table
    flags = []
    if row.get("is_ring_ceremony"):
        flags.append("🏆 RING CEREMONY")
    if row.get("is_team_season_opener"):
        flags.append("⏱  team season opener")
    if row.get("opp_is_team_season_opener"):
        flags.append("⏱  opp season opener")
    if row.get("is_post_fiba_break"):
        flags.append("🌍 post-FIBA")
    if row.get("is_expansion_team"):
        flags.append("🆕 expansion team")
    if row.get("is_year_2_team"):
        flags.append("year-2 team")
    if row.get("is_first_year_coach"):
        flags.append("👤 first-year coach")
    if flags:
        lines.append(" · ".join(flags))
    return "\n".join(lines)


def build_embed(game: dict, row: dict, p_fund: float, p_mk: float,
                       p_blend: float, alpha: float, gamma: float,
                       edge: float, side: str, stake: float, q: float,
                       decision: str, variant: str) -> dict:
    h_abbr = game["h_abbr"]; a_abbr = game["a_abbr"]
    if side == "home":
        bet = h_abbr; fade = a_abbr; p_bet = p_blend; p_mk_bet = p_mk
    elif side == "away":
        bet = a_abbr; fade = h_abbr; p_bet = 1 - p_blend; p_mk_bet = 1 - p_mk
    else:
        bet = "—"; fade = "—"; p_bet = p_blend; p_mk_bet = p_mk
    color = 0x2e7d32 if decision == "BET" else 0x757575
    title = (f"{a_abbr} @ {h_abbr}  •  {decision}"
                + (f"  {bet}" if decision == "BET" else ""))
    desc = _format_inputs_block(row, side, game)
    embed = {
        "title": title,
        "description": desc,
        "color": color,
        "fields": [
            {"name": "p_fund", "value": f"{p_fund:.3f}", "inline": True},
            {"name": "p_market", "value": f"{p_mk:.3f}", "inline": True},
            {"name": "p_blend", "value": f"{p_blend:.3f}", "inline": True},
            {"name": "edge", "value": f"{edge:+.3f}", "inline": True},
            {"name": "α/γ", "value": f"{alpha:+.2f}/{gamma:+.2f}", "inline": True},
            {"name": "stake", "value": f"${stake:.2f}" if stake > 0 else "—",
              "inline": True},
        ],
    }
    if decision == "BET":
        embed["fields"].append(
            {"name": "fill price", "value": f"{q:.3f}", "inline": True})
        embed["fields"].append(
            {"name": "payout if win", "value": f"${stake/q:.2f}", "inline": True})
    return embed


# ---------------------------------------------------------------------------
# Main scoring loop
# ---------------------------------------------------------------------------

def run_variant(variant: str, args, target: date, today_games: list[dict],
                          ) -> tuple[list[dict], list[dict]]:
    """Run prediction for one variant. Returns (rows_for_csv, embeds)."""
    cfg = VARIANT_CONFIGS[variant]
    bundle = _load_artifact(variant)
    feats = bundle["feature_set"]
    model = bundle["model"]
    a = bundle["alpha"]; g = bundle["gamma"]
    cap = bundle["cap"]
    edge_threshold = bundle.get("edge_threshold", 0.06)
    kelly_frac = bundle.get("kelly_frac", 0.10)
    print(f"\n[variant {variant}] α={a:+.3f}  γ={g:+.3f}  "
              f"thr={edge_threshold}  kelly_frac={kelly_frac}  "
              f"n_feats={len(feats)}", file=sys.stderr)

    # Load the assembled dataframe (already includes today's rows post-rebuild)
    df = ev._prep_dataframe()
    df = df[df["is_home"] == 1].copy()
    df["game_date"] = pd.to_datetime(df["game_date"])
    today_str = target.isoformat()
    df_today = df[df["game_date"].dt.date == target].copy()
    if len(df_today) == 0:
        print(f"  no today rows in dataframe (date={target})", file=sys.stderr)
        return [], []

    rows: list[dict] = []
    embeds: list[dict] = []
    skip_counts = {"non_tradeable": 0, "no_features": 0, "no_pm": 0}

    def _skip_embed(game: dict, reason: str, detail: str = "") -> dict:
        """Build a SKIP embed so the user sees every game we know about,
        not just BET/PASS games. Keeps slate coverage visible in Discord."""
        return {
            "title": f"{game['a_abbr']} @ {game['h_abbr']}  •  SKIPPED",
            "description": f"**Reason:** {reason}" + (f"\n{detail}" if detail else ""),
            "color": 0xb71c1c,  # red — signals "we did NOT score this game"
            "fields": [
                {"name": "Status", "value": game.get("status", "?"), "inline": True},
                {"name": "gamePk", "value": game.get("gamePk", "?"), "inline": True},
            ],
        }

    for game in today_games:
        if game["status"] not in TRADEABLE_STATUSES:
            print(f"  skip {game['a_abbr']}@{game['h_abbr']} "
                      f"(status={game['status']})", file=sys.stderr)
            skip_counts["non_tradeable"] += 1
            embeds.append(_skip_embed(
                game,
                reason=f"Status `{game['status']}` not tradeable",
                detail="(only Scheduled / Pre-Game games are bet)"))
            continue
        # Match by gamePk
        match = df_today[df_today["gamePk"].astype(str) == game["gamePk"]]
        if len(match) == 0:
            print(f"  ⚠ {game['a_abbr']}@{game['h_abbr']} not in dataframe",
                      file=sys.stderr)
            skip_counts["no_features"] += 1
            embeds.append(_skip_embed(
                game,
                reason="Features not computed (game not in dataframe)",
                detail="Likely an ESPN summary fetch failure pre-tip — try "
                          "rerunning predict_today (without --skip-rebuild)."))
            continue
        row = match.iloc[0].to_dict()
        x = np.array([[row.get(c, 0.0) if not (
            isinstance(row.get(c, 0.0), float) and np.isnan(row.get(c, 0.0)))
                            else 0.0 for c in feats]])
        p_fund = float(np.clip(model.predict_proba(x)[0, 1], 1e-2, 1 - 1e-2))

        # Fetch PM price
        pm = fetch_pm_price(game["a_abbr"], game["h_abbr"], today_str)
        if not pm:
            print(f"  [{variant}][SKIP] {game['a_abbr']}@{game['h_abbr']}  "
                      f"no PM market", file=sys.stderr)
            skip_counts["no_pm"] += 1
            embeds.append(_skip_embed(
                game,
                reason="No Polymarket moneyline market yet",
                detail=f"p_fund (model only) = {p_fund:.3f}. "
                          "Polymarket creates markets progressively; rerun "
                          "closer to tip-off if a market appears."))
            continue
        p_pm_home = float(np.clip(pm["p_home"], 1e-3, 1 - 1e-3))
        p_blend_home = float(np.clip(
            expit(a * logit(p_fund) + g * logit(p_pm_home)), 1e-3, 1 - 1e-3))
        edge_home = p_blend_home - p_pm_home
        edge_away = -edge_home

        # BET decision
        if edge_home >= edge_threshold:
            side = "home"; bet = game["h_abbr"]; edge = edge_home
            fill = p_pm_home + 0.01; p_for_kelly = p_blend_home
        elif edge_away >= edge_threshold:
            side = "away"; bet = game["a_abbr"]; edge = edge_away
            fill = (1 - p_pm_home) + 0.01; p_for_kelly = 1 - p_blend_home
        else:
            side = None; bet = None; edge = max(edge_home, edge_away)
            fill = None; p_for_kelly = None

        if side and fill is not None and fill < 0.99:
            f = kelly_frac * kelly_fraction(p_for_kelly, fill)
            # Stake on a $100 paper bankroll for sizing display
            stake = 100.0 * f
        else:
            stake = 0.0

        decision = "BET" if (side and stake > 0.01) else "PASS"
        print(f"  [{variant}]  {game['a_abbr']}@{game['h_abbr']}  "
                  f"p_fund={p_fund:.3f}  p_pm={p_pm_home:.3f}  "
                  f"p_blend={p_blend_home:.3f}  edge={edge:+.3f}  "
                  f"-> {decision}{(' '+bet) if bet else ''}  stake=${stake:.2f}",
                  file=sys.stderr)

        # CSV row
        rows.append({
            "snapshot": args.snapshot,
            "snapshot_ts": datetime.now(timezone.utc).isoformat(),
            "variant": variant,
            "game_date": today_str,
            "gamePk": game["gamePk"],
            "away": game["a_abbr"], "home": game["h_abbr"],
            "p_fund": p_fund,
            "p_pm_home": p_pm_home,
            "p_blend_home": p_blend_home,
            "edge_home": edge_home,
            "decision": decision,
            "side": side or "",
            "bet_team": bet or "",
            "stake": stake,
            "fill": fill if fill is not None else "",
            "alpha": a, "gamma": g,
        })

        # Discord embed
        if not args.no_discord:
            q_val = fill if fill is not None else 0.5
            embeds.append(build_embed(
                game, row, p_fund, p_pm_home, p_blend_home, a, g,
                edge, side or "none", stake, q_val, decision, variant))

        # Primary BETs-only channel — every WNBA BET
        if (_primary_bets is not None and decision == "BET"
                and not args.no_discord):
            p_bet = p_blend_home if side == "home" else (1 - p_blend_home)
            p_mk_bet = p_pm_home if side == "home" else (1 - p_pm_home)
            pm_event = {}
            if _pm_lookup is not None:
                pm_event = _pm_lookup.lookup_event(
                    sport="wnba",
                    away_abbr=game["a_abbr"], home_abbr=game["h_abbr"],
                    game_date=today_str,
                    gamma_path=str(DATA / "gamma_events.json"))
            # Fallback to the slug already returned by the live PM fetch
            # (handles cache-miss when gamma_events.json is from yesterday).
            if not pm_event.get("slug") and pm.get("slug"):
                pm_event = {**pm_event, "slug": pm["slug"]}
            _meta = bundle.get("meta", {}) if isinstance(bundle, dict) else {}
            _art_path = DATA / VARIANT_CONFIGS[variant]["artifact"]
            _primary_bets.post_primary_bet(
                sport="wnba", team=bet, opp=(game["h_abbr"] if side == "away"
                                                   else game["a_abbr"]),
                p_blend=p_bet, p_market=p_mk_bet, edge=edge,
                stake=stake, fill=fill, side=side,
                kelly_frac=(stake / 100.0 if stake > 0 else None),
                pm_event_slug=pm_event.get("slug"),
                pm_image_url=pm_event.get("image_url"),
                feature_block=_format_inputs_block(row, side or "home",
                                                            game),
                refit_at=(_meta.get("trained_at_utc")
                              or (_art_path if _art_path.exists() else None)),
                n_rows=(_meta.get("n_panel")
                            or _meta.get("n_pool")),
                footer_extra=f"α={a:+.2f} γ={g:+.2f}")

    # Slate summary embed prepended so the operator sees coverage at a glance
    n_total = len(today_games)
    n_bet = sum(1 for r in rows if r.get("decision") == "BET")
    n_pass = sum(1 for r in rows if r.get("decision") == "PASS")
    n_skip = sum(skip_counts.values())
    summary_lines = []
    if n_skip:
        skip_breakdown = ", ".join(f"{v} {k.replace('_', ' ')}"
                                                 for k, v in skip_counts.items() if v)
        summary_lines.append(f"⚠ **{n_skip} skipped** — {skip_breakdown}")
    summary_lines.append(
        f"Scored: **{n_bet} BET · {n_pass} PASS · {n_skip} SKIP** "
        f"of {n_total} total games")
    color = 0x757575 if n_skip == 0 else 0xef6c00  # orange when skips present
    summary_embed = {
        "title": f"WNBA slate · variant {variant} · {len(today_games)} games",
        "description": "\n".join(summary_lines),
        "color": color,
    }
    embeds.insert(0, summary_embed)
    print(f"  [{variant}] slate summary: {n_bet} BET, {n_pass} PASS, "
              f"{n_skip} SKIP of {n_total}", file=sys.stderr)
    return rows, embeds


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--variant", choices=["A", "all"], default="A")
    ap.add_argument("--snapshot", default="pretip",
                              help="label written to paper_trades.csv")
    ap.add_argument("--date", default=None,
                              help="YYYY-MM-DD; defaults to today")
    ap.add_argument("--no-discord", action="store_true")
    ap.add_argument("--skip-rebuild", action="store_true",
                              help="reuse existing feature parquets "
                                    "(faster but stale)")
    args = ap.parse_args()

    load_env()
    target = (date.fromisoformat(args.date) if args.date else
                  datetime.now(timezone.utc).date())

    print(f"[predict_today] date={target}  variant={args.variant}  "
              f"snapshot={args.snapshot}", file=sys.stderr)

    # 1. Today's schedule
    today_games = fetch_today_schedule(target)
    print(f"  found {len(today_games)} WNBA reg-season games", file=sys.stderr)
    if not today_games:
        print("  no games today; done.", file=sys.stderr)
        return 0

    # 2. Fetch summaries (pre-tip injuries)
    print("  fetching summaries (for pre-tip injury reports) ...",
              file=sys.stderr)
    summaries = {}
    for g in today_games:
        summaries[g["gamePk"]] = fetch_summary(g["gamePk"])
        time.sleep(0.05)

    # 3. Append to caches
    augment_caches_with_today(today_games, summaries)

    # 4. Rebuild feature parquets (so today's rows get features)
    if not args.skip_rebuild:
        print("  rebuilding feature parquets ...", file=sys.stderr)
        rebuild_features()

    # 5. Score per variant
    variants = (["A"] if args.variant == "A" else ["A"])
    all_rows: list[dict] = []
    variant_embeds: dict[str, list[dict]] = {}
    for v in variants:
        try:
            rows, embeds = run_variant(v, args, target, today_games)
            all_rows.extend(rows)
            variant_embeds[v] = embeds
        except Exception as exc:
            print(f"  [variant {v}] FAILED: {exc}", file=sys.stderr)
            import traceback
            traceback.print_exc()

    # 6. Append to paper_trades.csv
    if all_rows:
        PAPER_CSV.parent.mkdir(parents=True, exist_ok=True)
        write_header = not PAPER_CSV.exists()
        with PAPER_CSV.open("a", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(all_rows[0].keys()))
            if write_header:
                w.writeheader()
            for r in all_rows:
                w.writerow(r)
        print(f"\n  wrote {len(all_rows)} rows to {PAPER_CSV}",
                  file=sys.stderr)

    # 7. Post Discord embeds
    if not args.no_discord:
        for v, embeds_v in variant_embeds.items():
            cfg = VARIANT_CONFIGS[v]
            if not embeds_v:
                # Trigger feedback (added 2026-05-19): post a status so
                # dashboard trigger button confirms even when 0 games.
                webhook = os.environ.get(cfg["webhook_env"], "")
                prefix = os.environ.get(cfg["prefix_env"], cfg["default_prefix"])
                if webhook:
                    discord_post(
                        content=(f"🟢 {target.isoformat()} predictions "
                                  f"(variant {v}) — 0 games to post"),
                        embeds=None, webhook=webhook, prefix=prefix)
                continue
            cfg = VARIANT_CONFIGS[v]
            webhook = os.environ.get(cfg["webhook_env"], "")
            prefix = os.environ.get(cfg["prefix_env"], cfg["default_prefix"])
            if not webhook:
                print(f"  [variant {v}] no webhook in env {cfg['webhook_env']!r}",
                          file=sys.stderr)
                continue
            # One embed per Discord message — each prediction gets its
            # own timestamp + ping, sidesteps the 6000-char/message cap,
            # and 0.15s spacing keeps us under the 30/min webhook limit.
            import time as _time
            discord_post(
                content=f"{target.isoformat()} predictions (variant {v}) — "
                          f"{len(embeds_v)} game(s)",
                embeds=None, webhook=webhook, prefix=prefix)
            for emb in embeds_v:
                discord_post(content="", embeds=[emb],
                                  webhook=webhook, prefix=prefix)
                _time.sleep(0.15)
    return 0


if __name__ == "__main__":
    sys.exit(main())
