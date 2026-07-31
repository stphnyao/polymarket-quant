#!/usr/bin/env python3
"""Settle outstanding MLB paper trades against MLB Stats API final scores.

Reads mlb/data/paper_trades.csv, finds rows with empty `outcome`, looks up
the game's final score by gamePk, fills `outcome` (W/L/PUSH/PEND) and
`pnl`, prints rolling stats. Optionally backfills CLV from a later
snapshot's p_pm_home.

PnL convention (matches walk_forward.py):
    decision == "BET" and won  -> stake / fill - stake
    decision == "BET" and lost -> -stake
    decision == "PASS"         -> 0
    not yet final              -> outcome stays empty / "PEND"

CLI:
    python3 mlb/scripts/settle_paper.py
    python3 mlb/scripts/settle_paper.py --refresh   # re-fetch MLB API
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from datetime import date as date_cls
from pathlib import Path

import numpy as np
import pandas as pd
import requests

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data" / "historical"
PAPER_LOG = ROOT / "data" / "paper_trades.csv"

STATS_BASE = "https://statsapi.mlb.com/api/v1"
UA = {"User-Agent": "polymarket-more-research/0.1"}

MIN_SETTLE_FILL = 0.05
MAX_SETTLE_FILL = 0.95


def load_env():
    env_path = ROOT / ".env"
    if env_path.exists():
        for line in env_path.read_text().splitlines():
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            k, v = line.split("=", 1)
            os.environ.setdefault(k.strip(), v.strip())


# Variant → Discord webhook env-var mapping (mirrors predict_today).
# Tuple: (primary_env, prefix_env, default_prefix, fallback_env).
VARIANT_WEBHOOK_ENV = {
    "A": ("MLB_DISCORD_WEBHOOK_A", "MLB_DISCORD_PREFIX_A", "[paper-mlb-A]", None),
    "B": ("MLB_DISCORD_WEBHOOK_B", "MLB_DISCORD_PREFIX_B", "[paper-mlb-B]", None),
    "C": ("MLB_DISCORD_WEBHOOK", "MLB_DISCORD_PREFIX", "[paper-mlb-C]", None),
    "D": ("MLB_DISCORD_WEBHOOK_D", "MLB_DISCORD_PREFIX_D",
            "[paper-mlb-D]", "MLB_DISCORD_WEBHOOK"),
    "H1": ("MLB_DISCORD_WEBHOOK_H1", "MLB_DISCORD_PREFIX_H1",
             "[paper-mlb-H1]", None),
}


def discord_post(content: str, embeds: list = None, *,
                  webhook: str | None = None, prefix: str | None = None):
    if webhook is None:
        webhook = os.environ.get("MLB_DISCORD_WEBHOOK", "")
    if not webhook:
        return
    if prefix is None:
        prefix = os.environ.get("MLB_DISCORD_PREFIX", "[paper-mlb]")
    body = {"content": f"{prefix} {content}"[:2000]}
    if embeds:
        body["embeds"] = embeds[:10]
    try:
        r = requests.post(webhook, json=body, timeout=10)
        if not r.ok:
            print(f"[discord] {r.status_code}: {r.text[:200]}", file=sys.stderr)
    except Exception as exc:
        print(f"[discord] post failed: {exc}", file=sys.stderr)


def fetch_game_result(gamePk: int) -> dict | None:
    """Return {'status': str, 'home_runs': int, 'away_runs': int,
    'home_abbr': str, 'away_abbr': str} or None."""
    try:
        r = requests.get(f"{STATS_BASE}/game/{gamePk}/linescore",
                         headers=UA, timeout=15)
        if not r.ok:
            return None
        ls = r.json() or {}
        # Get game-status from game endpoint
        r2 = requests.get(f"https://statsapi.mlb.com/api/v1.1/game/{gamePk}/feed/live",
                           headers=UA, timeout=15)
        if not r2.ok:
            return None
        feed = r2.json() or {}
        gd = (feed.get("gameData") or {})
        status = (gd.get("status") or {}).get("detailedState", "")
        teams = gd.get("teams") or {}
        home_abbr = (teams.get("home") or {}).get("abbreviation", "")
        away_abbr = (teams.get("away") or {}).get("abbreviation", "")
        teams_ls = ls.get("teams") or {}
        home_runs = (teams_ls.get("home") or {}).get("runs")
        away_runs = (teams_ls.get("away") or {}).get("runs")
        return {
            "status": status,
            "home_runs": home_runs, "away_runs": away_runs,
            "home_abbr": home_abbr, "away_abbr": away_abbr,
        }
    except Exception as exc:
        print(f"  ! fetch failed for gamePk={gamePk}: {exc}", file=sys.stderr)
        return None


_SNAPSHOT_ORDER = ["overnight", "morning", "manual", "pretip", "game_t15", "final"]


def _mark_superseded_rows(df: pd.DataFrame) -> int:
    """For each (gamePk, side, variant, game_date) group, mark all rows
    except the latest-snapshot row as `outcome=SUPERSEDED`. The latest
    row keeps its existing outcome (PEND, blank, W, L, PUSH) and is the
    one settled. Returns count of rows marked SUPERSEDED.

    This lets a 22:00 `pretip` row and a T-15 `game_t15` row coexist in
    the CSV audit trail but only the T-15 (later snapshot) gets settled.
    """
    if "variant" not in df.columns:
        df["variant"] = "A"
    else:
        df["variant"] = df["variant"].fillna("A").replace("", "A")
    if "snapshot" not in df.columns:
        return 0
    df["_snap_rank"] = df["snapshot"].map(
        lambda s: _SNAPSHOT_ORDER.index(s) if s in _SNAPSHOT_ORDER else -1)
    n = 0
    # For each (gamePk, side, variant, game_date) keep the row with the
    # highest _snap_rank. Mark earlier rows superseded.
    for _, sub in df.groupby(["gamePk", "side", "game_date", "variant"]):
        if len(sub) <= 1:
            continue
        max_rank = sub["_snap_rank"].max()
        # Only supersede rows whose outcome is still pending/blank — never
        # overwrite an already-resolved W/L/PUSH or an existing SUPERSEDED.
        for idx, row in sub.iterrows():
            if (row["_snap_rank"] < max_rank
                    and row["outcome"] in {"", "PEND"}):
                df.at[idx, "outcome"] = "SUPERSEDED"
                n += 1
    df.drop(columns=["_snap_rank"], inplace=True)
    return n


def _mark_bad_fill_rows(df: pd.DataFrame) -> int:
    """Keep stale/extreme PM fills out of settled paper PnL."""
    if "decision" not in df.columns or "fill" not in df.columns:
        return 0
    if "gate_reason" not in df.columns:
        df["gate_reason"] = ""
    fill = pd.to_numeric(df["fill"], errors="coerce")
    outcome = df["outcome"].fillna("").astype(str)
    mask = (
        (df["decision"] == "BET")
        & outcome.isin(["", "PEND", "W", "L"])
        & (
            fill.isna()
            | (fill < MIN_SETTLE_FILL)
            | (fill > MAX_SETTLE_FILL)
        )
    )
    n = 0
    for idx in df.index[mask]:
        bad_value = fill.loc[idx] if pd.notna(fill.loc[idx]) else "nan"
        reason = f"bad_fill:{bad_value}"
        existing = str(df.at[idx, "gate_reason"] or "")
        if reason not in existing:
            df.at[idx, "gate_reason"] = f"{existing};{reason}" if existing else reason
        df.at[idx, "outcome"] = "BAD_FILL"
        df.at[idx, "pnl"] = 0.0
        n += 1
    return n


def _backfill_clv(df: pd.DataFrame) -> int:
    """Add closing_pm + clv per BET row using the LATEST-snapshot p_pm_home
    for the same (gamePk, side) as the closing-line proxy."""
    if "closing_pm" not in df.columns:
        df["closing_pm"] = pd.Series([np.nan] * len(df), dtype="float64")
    else:
        df["closing_pm"] = pd.to_numeric(df["closing_pm"], errors="coerce")
    if "clv" not in df.columns:
        df["clv"] = pd.Series([np.nan] * len(df), dtype="float64")
    else:
        df["clv"] = pd.to_numeric(df["clv"], errors="coerce")

    df["_snap_rank"] = df["snapshot"].map(
        lambda s: _SNAPSHOT_ORDER.index(s) if s in _SNAPSHOT_ORDER else -1)
    # Group key includes `variant` so A's closing line doesn't pollute B's
    # (and vice versa). Older rows without a variant column default to "A".
    if "variant" not in df.columns:
        df["variant"] = "A"
    else:
        df["variant"] = df["variant"].fillna("A").replace("", "A")
    closing: dict[tuple, float] = {}
    grp = df[df["_snap_rank"] >= 0].sort_values("_snap_rank")
    for (gp, side, gd, var), sub in grp.groupby(
            ["gamePk", "side", "game_date", "variant"]):
        last = sub.iloc[-1]
        try:
            p_home = float(last["p_pm_home"])
            closing[(gp, side, gd, var)] = (p_home if side == "home"
                                              else 1 - p_home)
        except (TypeError, ValueError):
            continue
    df.drop(columns=["_snap_rank"], inplace=True)

    n_new = 0
    for idx, row in df.iterrows():
        if row.get("decision") != "BET":
            continue
        try:
            p_home = float(row["p_pm_home"])
        except (TypeError, ValueError):
            continue
        side = row["side"]
        entry = p_home if side == "home" else 1 - p_home
        key = (row["gamePk"], side, row["game_date"],
                row.get("variant", "A") or "A")
        c = closing.get(key)
        if c is None:
            continue
        df.at[idx, "closing_pm"] = round(float(c), 4)
        df.at[idx, "clv"] = round(c - entry, 4)
        n_new += 1
    return n_new


def _summarize(bets: pd.DataFrame) -> dict:
    if len(bets) == 0:
        return {"n": 0, "wins": 0, "stake": 0.0, "pnl": 0.0,
                "winrate": 0.0, "ppd": 0.0, "sharpe": 0.0,
                "n_clv": 0, "clv_mean": 0.0, "clv_pos_rate": 0.0}
    pnl = bets["pnl"].astype(float)
    stake = bets["stake"].astype(float)
    ret = pnl / stake.replace(0, np.nan)
    out = {
        "n": len(bets),
        "wins": int((bets["outcome"] == "W").sum()),
        "stake": float(stake.sum()),
        "pnl": float(pnl.sum()),
        "winrate": float((bets["outcome"] == "W").mean()),
        "ppd": float(pnl.sum() / stake.sum()) if stake.sum() else 0.0,
        # MLB has 162 games per team — use 162 as the annualizer per side
        "sharpe": (float(ret.mean() / ret.std() * np.sqrt(162))
                    if ret.std() > 0 else 0.0),
    }
    clv_vals = pd.to_numeric(bets.get("clv", pd.Series([])),
                              errors="coerce").dropna()
    out["n_clv"] = int(len(clv_vals))
    out["clv_mean"] = float(clv_vals.mean()) if len(clv_vals) else 0.0
    out["clv_pos_rate"] = (float((clv_vals > 0).mean())
                            if len(clv_vals) else 0.0)
    return out


def _settle_embed(*, n_settled: int, n_pending: int, total_pnl: float,
                   total_stake: float, win_rate: float, sharpe: float):
    color = 0x2ECC71 if total_pnl >= 0 else 0xE74C3C
    fields = [
        {"name": "settled / pending",
          "value": f"{n_settled} / {n_pending}", "inline": True},
        {"name": "win rate", "value": f"{win_rate:.1%}", "inline": True},
        {"name": "PnL", "value": f"${total_pnl:+.2f}", "inline": True},
        {"name": "staked", "value": f"${total_stake:.2f}", "inline": True},
        {"name": "PnL/$",
          "value": f"{(total_pnl/total_stake) if total_stake else 0:+.4f}",
          "inline": True},
        {"name": "Sharpe (162g)", "value": f"{sharpe:+.2f}", "inline": True},
    ]
    return {"title": "MLB paper-trade summary", "color": color,
             "fields": fields,
             "footer": {"text": time.strftime("%Y-%m-%d %H:%M UTC",
                                                 time.gmtime())}}


def main() -> int:
    load_env()
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-discord", action="store_true")
    args = ap.parse_args()

    if not PAPER_LOG.exists():
        print(f"no paper_trades.csv at {PAPER_LOG}", file=sys.stderr)
        return 0

    df = pd.read_csv(PAPER_LOG)
    df["outcome"] = df["outcome"].astype("object").fillna("")
    if "pnl" not in df.columns:
        df["pnl"] = ""
    df["pnl"] = df["pnl"].astype("object").fillna("")
    if "snapshot" not in df.columns:
        df["snapshot"] = "manual"

    # Dedupe within (gamePk, side, variant, game_date): when multiple
    # snapshots exist (e.g. 22:00 `pretip` + T-15 `game_t15`), only the
    # latest snapshot is settled. Older-snapshot rows get outcome=SUPERSEDED
    # so they remain in the CSV audit trail but don't contribute to PnL or
    # to the pending-settle loop.
    n_superseded = _mark_superseded_rows(df)
    if n_superseded:
        print(f"  marked {n_superseded} earlier-snapshot rows as "
                f"SUPERSEDED (latest snapshot wins per gamePk+side+variant)",
                file=sys.stderr)

    n_bad_fill = _mark_bad_fill_rows(df)
    if n_bad_fill:
        print(f"  marked {n_bad_fill} BET row(s) as BAD_FILL "
              f"(fill outside [{MIN_SETTLE_FILL:.2f}, {MAX_SETTLE_FILL:.2f}])",
              file=sys.stderr)

    n_clv = _backfill_clv(df)
    if n_clv:
        print(f"  backfilled CLV on {n_clv} BET rows", file=sys.stderr)

    pending = df[df["outcome"].fillna("").isin(["", "PEND"])].copy()
    if len(pending) == 0:
        print("no pending paper trades", file=sys.stderr)
        return _print_summary(df, no_discord=args.no_discord)

    print(f"settling {len(pending)} pending rows ...", file=sys.stderr)
    settled = 0
    cache: dict[int, dict | None] = {}
    for idx, row in pending.iterrows():
        gp = int(row["gamePk"])
        if gp not in cache:
            cache[gp] = fetch_game_result(gp)
        result = cache[gp]
        if not result:
            df.at[idx, "outcome"] = "PEND"
            continue
        if result["status"] not in ("Final", "Game Over", "Completed Early"):
            df.at[idx, "outcome"] = "PEND"
            continue
        hr = result["home_runs"]; ar = result["away_runs"]
        if hr is None or ar is None:
            df.at[idx, "outcome"] = "PEND"
            continue
        side = row["side"]
        if hr == ar:
            outcome = "PUSH"; pnl = 0.0
        else:
            home_won = hr > ar
            won = (side == "home" and home_won) or (side == "away" and not home_won)
            if row["decision"] != "BET":
                outcome = "W" if won else "L"; pnl = 0.0
            elif won:
                outcome = "W"
                try:
                    pnl = float(row["stake"]) / float(row["fill"]) - float(row["stake"])
                except (TypeError, ValueError, ZeroDivisionError):
                    pnl = 0.0
            else:
                outcome = "L"; pnl = -float(row["stake"])

        df.at[idx, "outcome"] = outcome
        df.at[idx, "pnl"] = round(pnl, 4)
        settled += 1

    df.to_csv(PAPER_LOG, index=False)
    n_pend = (df["outcome"] == "PEND").sum()
    print(f"  settled {settled} rows  (still pending: {n_pend})",
          file=sys.stderr)
    return _print_summary(df, n_just_settled=settled,
                            no_discord=args.no_discord)


def _print_summary(df, n_just_settled: int = 0, no_discord: bool = False) -> int:
    if "variant" not in df.columns:
        df = df.copy()
        df["variant"] = "A"
    else:
        df = df.copy()
        df["variant"] = df["variant"].fillna("A").replace("", "A")

    bets = df[(df["decision"] == "BET") & df["outcome"].isin(["W", "L"])].copy()
    n_pending_total = int((df["outcome"] == "PEND").sum())
    if len(bets) == 0:
        print("no settled BETs yet", file=sys.stderr)
        return 0

    # Per-variant summary
    variants = sorted(bets["variant"].unique())
    for var in variants:
        bets_v = bets[bets["variant"] == var]
        if len(bets_v) == 0:
            continue
        print(f"\n=== MLB paper-trade summary — variant {var} ===",
              file=sys.stderr)
        snapshots = sorted(bets_v["snapshot"].unique())
        by_snap = {}
        for snap in snapshots:
            sub = bets_v[bets_v["snapshot"] == snap]
            s = _summarize(sub); by_snap[snap] = s
            print(f"  [{snap:<9}] n={s['n']:<3} "
                  f"W/L={s['wins']}/{s['n']-s['wins']:<3}"
                  f" stake=${s['stake']:>7.2f}  pnl=${s['pnl']:+7.2f}"
                  f"  pnl/$={s['ppd']:+.4f}  Sharpe={s['sharpe']:+.2f}"
                  f"  CLV n={s['n_clv']:<3} mean={s['clv_mean']:+.4f}"
                  f" +rate={s['clv_pos_rate']:.0%}",
                  file=sys.stderr)
        overall_v = _summarize(bets_v)
        print(f"  [overall ] n={overall_v['n']:<3} "
              f"W/L={overall_v['wins']}/{overall_v['n']-overall_v['wins']:<3}"
              f" stake=${overall_v['stake']:>7.2f}  pnl=${overall_v['pnl']:+7.2f}"
              f"  pnl/$={overall_v['ppd']:+.4f}  Sharpe={overall_v['sharpe']:+.2f}"
              f"  CLV n={overall_v['n_clv']:<3} mean={overall_v['clv_mean']:+.4f}"
              f" +rate={overall_v['clv_pos_rate']:.0%}",
              file=sys.stderr)

        # Per-variant Discord summary embed via this variant's webhook
        if n_just_settled > 0 and not no_discord:
            n_pending_v = int(((df["outcome"] == "PEND") &
                                 (df["variant"] == var)).sum())
            n_settled_v = int(((bets["variant"] == var)).sum())
            headline = by_snap.get("pretip") or overall_v
            webhook_env, prefix_env, default_prefix, fallback_env = \
                VARIANT_WEBHOOK_ENV.get(var, ("MLB_DISCORD_WEBHOOK",
                                                "MLB_DISCORD_PREFIX",
                                                "[paper-mlb]", None))
            webhook = os.environ.get(webhook_env, "")
            if not webhook and fallback_env:
                webhook = os.environ.get(fallback_env, "")
            prefix = os.environ.get(prefix_env, default_prefix)
            if webhook:
                discord_post("", embeds=[_settle_embed(
                    n_settled=n_settled_v, n_pending=n_pending_v,
                    total_pnl=headline["pnl"], total_stake=headline["stake"],
                    win_rate=headline["winrate"], sharpe=headline["sharpe"],
                )], webhook=webhook, prefix=prefix)
    return 0


if __name__ == "__main__":
    sys.exit(main())
