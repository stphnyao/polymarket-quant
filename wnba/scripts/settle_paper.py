#!/usr/bin/env python3
"""Settle WNBA paper bets — backfill outcomes + closing line value.

For each row in paper_trades.csv with decision=BET and missing outcome:
  1. Fetch the game's final score from ESPN (if Final)
  2. Compute won/lost based on the bet side
  3. Compute realized PnL: (stake/fill - stake) if won else -stake
  4. Compute CLV: log(p_close/p_bet) for the bet side, where
     p_close is the latest pre-tip price snapshot from Polymarket

Updates paper_trades.csv in place with settled rows.
Posts a daily summary embed to Discord.

Usage:
    python3 wnba/scripts/settle_paper.py                  # settle yesterday
    python3 wnba/scripts/settle_paper.py --date 2026-05-12
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import sys
from datetime import date, datetime, timezone, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import requests

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data" / "historical"
PAPER_CSV = ROOT / "data" / "paper_trades.csv"

sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT.parent / "shared" / "pm"))

ESPN_SB = "https://site.api.espn.com/apis/site/v2/sports/basketball/wnba/scoreboard"
GAMMA = "https://gamma-api.polymarket.com"
CLOB = "https://clob.polymarket.com"
UA = {"User-Agent": "polymarket-more-research/0.1 (wnba)"}
TIMEOUT = 15

ESPN_TO_PM = {
    "GS": "gsv", "NY": "nyl", "WSH": "wsh", "LV": "las", "CON": "conn",
}


def load_env():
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


def fetch_finals(target: date) -> dict[str, dict]:
    """Return {gamePk: {'h_score', 'a_score', 'h_abbr', 'a_abbr', 'status'}}
    for the target date's WNBA games."""
    r = requests.get(ESPN_SB, params={"dates": target.strftime("%Y%m%d")},
                              headers=UA, timeout=TIMEOUT)
    if not r.ok:
        return {}
    out: dict[str, dict] = {}
    for ev in r.json().get("events", []) or []:
        gid = str(ev.get("id") or "")
        comp = (ev.get("competitions") or [{}])[0]
        competitors = comp.get("competitors") or []
        h = next((c for c in competitors if c.get("homeAway") == "home"), None)
        a = next((c for c in competitors if c.get("homeAway") == "away"), None)
        if not (h and a):
            continue
        status = (ev.get("status") or {}).get("type", {}).get("description")
        try:
            h_score = int(h.get("score")) if h.get("score") else None
            a_score = int(a.get("score")) if a.get("score") else None
        except (TypeError, ValueError):
            h_score = a_score = None
        out[gid] = {
            "h_score": h_score, "a_score": a_score,
            "h_abbr": (h.get("team") or {}).get("abbreviation", "").upper(),
            "a_abbr": (a.get("team") or {}).get("abbreviation", "").upper(),
            "status": status,
        }
    return out


def fetch_closing_pm(away_abbr: str, home_abbr: str, target_date: str
                                ) -> float | None:
    """Home-win Polymarket midpoint just before tipoff as the closing line.

    NOTE: by settle time (~14h post-game) the gamma `outcomePrices`
    has resolved to [0,1] or [1,0]. We can't use it for CLV. Instead
    pull the CLOB /prices-history for the home token and take the last
    midpoint with t <= gameStartTime (within a 65-min lookback)."""
    apm = ESPN_TO_PM.get(away_abbr, away_abbr.lower())
    hpm = ESPN_TO_PM.get(home_abbr, home_abbr.lower())
    slug = f"wnba-{apm}-{hpm}-{target_date}"
    try:
        from polymarket import _get as pm_get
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
        # Parse game start time + clob tokens. clobTokenIds is [away, home].
        gst = m.get("gameStartTime")
        if not gst:
            continue
        try:
            gst_dt = datetime.fromisoformat(str(gst).replace("Z", "+00:00")
                                              ).astimezone(timezone.utc)
            gst_unix = int(gst_dt.timestamp())
        except Exception:
            continue
        tokens = m.get("clobTokenIds") or "[]"
        if isinstance(tokens, str):
            try:
                tokens = json.loads(tokens)
            except Exception:
                tokens = []
        if len(tokens) < 2:
            continue
        home_token = tokens[1]
        try:
            resp = requests.get(
                f"{CLOB}/prices-history",
                params={"market": home_token,
                        "startTs": gst_unix - 65 * 60,
                        "endTs":   gst_unix + 60,
                        "fidelity": 1},
                headers=UA, timeout=TIMEOUT)
            history = resp.json().get("history", []) if resp.ok else []
        except Exception:
            history = []
        # Last price point at-or-before tipoff
        pre = [h for h in history if h.get("t", 0) <= gst_unix]
        if not pre:
            continue
        try:
            return float(pre[-1]["p"])
        except (TypeError, ValueError, KeyError):
            continue
    return None


def settle(target: date) -> int:
    if not PAPER_CSV.exists():
        print(f"  no paper_trades.csv at {PAPER_CSV}", file=sys.stderr)
        return 0
    df = pd.read_csv(PAPER_CSV)
    target_str = target.isoformat()
    # Add columns if missing. `won` + `net_pnl` are the LEGACY WNBA cols
    # (kept until every reader migrates); `outcome` + `pnl` are the
    # canonical cross-sport names per shared/csv_schema.py. We write
    # both so legacy readers stay green during the Phase 2 transition.
    for c in ("won", "net_pnl", "outcome", "pnl",
                "closing_pm", "clv", "settled_ts"):
        if c not in df.columns:
            df[c] = np.nan if c in ("won", "net_pnl", "pnl",
                                              "closing_pm", "clv") else ""
    # Cast string-typed columns to object so we can assign timestamps without
    # pandas LossySetitemError when they start as all-NaN float64 from a
    # fresh CSV. (Bug class shared with lol + tennis settle — fixed 2026-05-12.)
    for c in ("settled_ts", "outcome"):
        if c in df.columns:
            df[c] = df[c].astype(object)

    # Rows to settle: BET decision, on target date, not yet settled (no won)
    mask = (df["game_date"] == target_str) & (df["decision"] == "BET") \
              & df["won"].isna()
    todo = df[mask]
    if len(todo) == 0:
        print(f"  no unsettled BET rows on {target_str}", file=sys.stderr)
        return 0

    finals = fetch_finals(target)
    print(f"  {len(todo)} unsettled BET rows; {len(finals)} games found",
              file=sys.stderr)

    n_settled = 0
    for idx, r in todo.iterrows():
        gid = str(r["gamePk"])
        info = finals.get(gid)
        if not info or info.get("status") != "Final":
            print(f"  {r['away']}@{r['home']} (gid {gid}) not yet final",
                      file=sys.stderr)
            continue
        h_score = info["h_score"]; a_score = info["a_score"]
        if h_score is None or a_score is None:
            continue
        # Did the bet side win?
        if r["side"] == "home":
            bet_won = h_score > a_score
        elif r["side"] == "away":
            bet_won = a_score > h_score
        else:
            continue
        stake = float(r["stake"])
        fill = float(r["fill"])
        net = (stake / fill - stake) if bet_won else -stake
        # Closing line
        p_close = fetch_closing_pm(r["away"], r["home"], target_str)
        clv = None
        if p_close is not None and 0 < p_close < 1:
            if r["side"] == "home":
                p_bet = float(r["p_pm_home"])
                p_close_bet = p_close
            else:
                p_bet = 1 - float(r["p_pm_home"])
                p_close_bet = 1 - p_close
            if 0 < p_bet < 1 and 0 < p_close_bet < 1:
                # CLV = log(p_bet_close / p_bet_open) — positive = beat market
                clv = float(np.log(p_close_bet / p_bet))

        df.at[idx, "won"] = int(bet_won)         # legacy
        df.at[idx, "net_pnl"] = net               # legacy
        df.at[idx, "outcome"] = "W" if bet_won else "L"   # canonical
        df.at[idx, "pnl"] = net                   # canonical
        df.at[idx, "closing_pm"] = p_close if p_close is not None else np.nan
        df.at[idx, "clv"] = clv if clv is not None else np.nan
        df.at[idx, "settled_ts"] = datetime.now(timezone.utc).isoformat()
        n_settled += 1
        print(f"  settled {r['away']}@{r['home']} {r['bet_team']}: "
                  f"{'W' if bet_won else 'L'}  net=${net:+.2f}  "
                  f"clv={clv if clv is None else f'{clv:+.4f}'}",
                  file=sys.stderr)

    # Mark any past PASS rows as outcome="PASS" so they don't accumulate
    # in the "pending" count on the dashboard. See shared/csv_schema.py.
    sys.path.insert(0, "/opt/shared")
    try:
        from csv_schema import mark_pass_rows  # type: ignore
        n_pass = mark_pass_rows(df, date_col="game_date")
        if n_pass:
            print(f"  marked {n_pass} past PASS rows as outcome='PASS'",
                    file=sys.stderr)
    except Exception as exc:
        print(f"  WARN: mark_pass_rows failed: {exc}", file=sys.stderr)

    df.to_csv(PAPER_CSV, index=False)
    print(f"\n  wrote {n_settled} settlements to {PAPER_CSV}", file=sys.stderr)
    return n_settled


def post_summary(target: date):
    """Daily Discord summary of settled bets."""
    if not PAPER_CSV.exists():
        return
    df = pd.read_csv(PAPER_CSV)
    sub = df[(df["game_date"] == target.isoformat())
                & (df["decision"] == "BET") & df["won"].notna()]
    if len(sub) == 0:
        return
    wins = int(sub["won"].sum())
    total_stake = float(sub["stake"].sum())
    total_pnl = float(sub["net_pnl"].sum())
    pct_pnl = (total_pnl / total_stake * 100) if total_stake > 0 else 0.0
    clv_vals = sub["clv"].dropna()
    avg_clv = clv_vals.mean() if len(clv_vals) else None

    fields = [
        {"name": "Bets", "value": str(len(sub)), "inline": True},
        {"name": "W-L", "value": f"{wins}-{len(sub)-wins}", "inline": True},
        {"name": "Hit %",
          "value": f"{100*wins/len(sub):.0f}%", "inline": True},
        {"name": "Net PnL", "value": f"${total_pnl:+.2f}", "inline": True},
        {"name": "PnL/$", "value": f"{pct_pnl:+.1f}%", "inline": True},
        {"name": "Avg CLV",
          "value": f"{avg_clv:+.4f}" if avg_clv is not None else "—",
          "inline": True},
    ]
    embed = {
        "title": f"WNBA settled — {target.isoformat()}",
        "color": 0x2e7d32 if total_pnl >= 0 else 0xc62828,
        "fields": fields,
    }
    detail_lines = []
    for _, r in sub.iterrows():
        clv_str = f" clv={r['clv']:+.3f}" if pd.notna(r.get("clv")) else ""
        detail_lines.append(
            f"{'✅' if r['won']==1 else '❌'} {r['away']}@{r['home']} "
            f"({r['bet_team']}) ${r['stake']:.2f} → "
            f"${r['net_pnl']:+.2f}{clv_str}")
    embed["description"] = "\n".join(detail_lines)[:4000]

    webhook = os.environ.get("WNBA_DISCORD_WEBHOOK", "")
    prefix = os.environ.get("WNBA_DISCORD_PREFIX", "[paper-wnba-A]")
    if not webhook:
        print(f"  no WNBA_DISCORD_WEBHOOK; skipping summary post",
                  file=sys.stderr)
        return
    body = {"content": f"{prefix} settled {target.isoformat()}",
                "embeds": [embed]}
    try:
        r = requests.post(webhook, json=body, timeout=10)
        if not r.ok:
            print(f"  discord post {r.status_code}: {r.text[:200]}",
                      file=sys.stderr)
    except Exception as exc:
        print(f"  discord post failed: {exc}", file=sys.stderr)


def _pending_dates(lookback_days: int = 14) -> list[date]:
    """Return distinct game_dates with unsettled BET rows within the
    lookback window. Catches up if a daily run was missed or if the
    upstream finals weren't posted on the original day."""
    if not PAPER_CSV.exists():
        return []
    df = pd.read_csv(PAPER_CSV)
    if "won" not in df.columns or "decision" not in df.columns \
            or "game_date" not in df.columns:
        return []
    cutoff = (datetime.now(timezone.utc).date()
                  - timedelta(days=lookback_days)).isoformat()
    mask = (df["decision"] == "BET") & df["won"].isna() \
              & (df["game_date"] >= cutoff)
    dates_str = sorted(df.loc[mask, "game_date"].dropna().unique().tolist())
    return [date.fromisoformat(s) for s in dates_str]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--date", default=None,
                              help="YYYY-MM-DD; if omitted, settles every "
                                       "date with pending BETs in the last 14 days")
    ap.add_argument("--no-discord", action="store_true")
    args = ap.parse_args()

    load_env()
    if args.date:
        targets = [date.fromisoformat(args.date)]
    else:
        targets = _pending_dates(lookback_days=14)
        if not targets:
            # Nothing pending — still run yesterday for the daily cron path
            # so the discord summary fires when applicable.
            targets = [datetime.now(timezone.utc).date() - timedelta(days=1)]
    print(f"[settle_paper] settling dates: {[t.isoformat() for t in targets]}",
              file=sys.stderr)

    total = 0
    for target in targets:
        n = settle(target)
        total += n or 0
        if n and not args.no_discord:
            post_summary(target)
    return 0


if __name__ == "__main__":
    sys.exit(main())
