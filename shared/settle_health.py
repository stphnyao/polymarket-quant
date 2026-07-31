#!/usr/bin/env python3
"""Cross-sport settle-health monitor.

Reads each sport's paper_trades.csv, computes how many BET rows are
pending (`outcome` empty / `won` NaN), and how old the oldest pending
row is. Emits a JSON summary the dashboard consumes so we surface
"settle is silently broken" cases (e.g. the 2026-05-13..15 tennis
stall caused by upstream Sackmann lag).

Outputs:
    /opt/shared/settle_health.json
    {
        generated_at: ISO-UTC,
        sports: {
            mlb: {
                n_bets, n_settled, n_pending, oldest_pending_days,
                last_bet_at, last_settle_at, status, sources: {...}
            },
            ...
        }
    }

Status thresholds (per sport):
    ok       — pending bets only from today or yesterday
    warn     — pending bet older than 2 days (likely just upstream lag)
    stale    — pending bet older than 5 days (action needed)
    broken   — pending bet older than 10 days (silent failure)
"""
from __future__ import annotations

import json
import os
import sys
from datetime import datetime, timezone, timedelta
from pathlib import Path

import pandas as pd

SHARED_DIR = Path(__file__).resolve().parent
OUT_PATH = Path(os.environ.get(
    "SETTLE_HEALTH_OUT", "/opt/shared/settle_health.json"))

# Per-sport CSV path + which columns identify a bet / outcome / date.
# `bet_col`/`bet_val`: how to filter to real BETs (vs PASS/SKIP rows).
# `outcome_col`: column that is NaN/empty when the row is unsettled.
# `date_col`: per-row event date for age computation.
# `decision_col`: when set, an additional decision == "BET" filter.
SPORTS = {
    "mlb": dict(csv="/opt/paper-mlb/data/paper_trades.csv",
                  bet_col="decision", bet_val="BET",
                  outcome_col="outcome",
                  date_col="game_date",
                  decision_at_col="snapshot_ts"),
    "nba": dict(csv="/opt/paper-rapm/data/paper_trades.csv",
                  bet_col="decision", bet_val="BET",
                  outcome_col="outcome",
                  date_col="game_date",
                  decision_at_col="snapshot_ts"),
    "wnba": dict(csv="/opt/paper-wnba/data/paper_trades.csv",
                   bet_col="decision", bet_val="BET",
                   outcome_col="won",
                   date_col="game_date",
                   decision_at_col="snapshot_ts"),
    "tennis": dict(csv="/opt/paper-tennis/data/paper_trades.csv",
                     bet_col="decision", bet_val="BET",
                     outcome_col="outcome",
                     date_col="match_date",
                     decision_at_col="decision_at_utc"),
    "lol": dict(csv="/opt/paper-lol/data/paper_trades.csv",
                  bet_col="bet", bet_val=1,
                  outcome_col="won",
                  date_col="tip_utc",
                  decision_at_col="decision_at_utc"),
    # SC2 — scaffold phase, paper_trades.csv doesn't exist yet. Will report
    # status=unknown ("csv missing") until train_artifact + predict_today ship.
    "sc2": dict(csv="/opt/paper-sc2/data/paper_trades.csv",
                  bet_col="decision", bet_val="BET",
                  outcome_col="outcome",
                  date_col="match_date",
                  decision_at_col="decision_at_utc"),
}

# Status thresholds (days since the oldest pending bet).
STATUS_THRESHOLDS = [
    (10, "broken"),
    (5, "stale"),
    (2, "warn"),
    (0, "ok"),
]


def _status_for(age_days: float | None) -> str:
    if age_days is None:
        return "ok"
    for thr, label in STATUS_THRESHOLDS:
        if age_days >= thr:
            return label
    return "ok"


def _per_sport(sid: str, spec: dict) -> dict:
    csv_path = Path(spec["csv"])
    if not csv_path.exists():
        return {"status": "unknown", "reason": "csv missing"}
    try:
        df = pd.read_csv(csv_path)
    except Exception as exc:
        return {"status": "unknown", "reason": f"read failed: {exc}"}

    bet_col = spec["bet_col"]
    bet_val = spec["bet_val"]
    outcome_col = spec["outcome_col"]
    date_col = spec["date_col"]

    if bet_col not in df.columns:
        return {"status": "unknown",
                "reason": f"missing column {bet_col!r}"}
    if outcome_col not in df.columns:
        return {"status": "unknown",
                "reason": f"missing column {outcome_col!r}"}

    # Filter to actual BETs
    if isinstance(bet_val, str):
        bets = df[df[bet_col].astype(str).str.upper() == bet_val.upper()]
    else:
        bets = df[df[bet_col] == bet_val]

    # Pending = outcome column is NaN or empty-string
    if pd.api.types.is_numeric_dtype(bets[outcome_col]):
        pending_mask = bets[outcome_col].isna()
    else:
        s = bets[outcome_col].fillna("").astype(str).str.strip()
        pending_mask = (s == "") | (s == "PEND")
    pending = bets[pending_mask]
    settled = bets[~pending_mask]

    # Oldest pending age in days
    oldest_pending_days = None
    oldest_pending_date = None
    if len(pending) > 0 and date_col in pending.columns:
        try:
            dts = pd.to_datetime(pending[date_col], errors="coerce", utc=True)
            dts = dts.dropna()
            if len(dts):
                now = pd.Timestamp.now(tz="UTC")
                oldest = dts.min()
                oldest_pending_days = max(0.0,
                                              (now - oldest).total_seconds() / 86400)
                oldest_pending_date = oldest.strftime("%Y-%m-%d")
        except Exception:
            pass

    # Last bet timestamp (for noting when the model last fired)
    last_bet_at = None
    decision_at_col = spec.get("decision_at_col")
    if decision_at_col and decision_at_col in bets.columns and len(bets):
        try:
            dts = pd.to_datetime(bets[decision_at_col], errors="coerce", utc=True)
            dts = dts.dropna()
            if len(dts):
                last_bet_at = dts.max().isoformat()
        except Exception:
            pass

    # Per-source breakdown for sports that track it (tennis settle_source)
    sources = {}
    if "settle_source" in df.columns:
        sources = df["settle_source"].dropna().value_counts().to_dict()

    status = _status_for(oldest_pending_days)
    return {
        "status": status,
        "n_bets": int(len(bets)),
        "n_settled": int(len(settled)),
        "n_pending": int(len(pending)),
        "oldest_pending_days": (round(oldest_pending_days, 1)
                                       if oldest_pending_days is not None else None),
        "oldest_pending_date": oldest_pending_date,
        "last_bet_at": last_bet_at,
        "sources": {str(k): int(v) for k, v in sources.items()},
    }


def main() -> int:
    out = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "thresholds_days": {label: thr for thr, label in STATUS_THRESHOLDS},
        "sports": {sid: _per_sport(sid, spec)
                       for sid, spec in SPORTS.items()},
    }
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    tmp = OUT_PATH.with_suffix(OUT_PATH.suffix + ".tmp")
    tmp.write_text(json.dumps(out, indent=2))
    tmp.replace(OUT_PATH)

    # Human-readable summary to stderr
    print(f"\n=== settle health @ {out['generated_at']} ===", file=sys.stderr)
    print(f"  {'sport':<8} {'status':<8} {'bets':>5} {'pend':>5} "
            f"{'oldest':>8} {'oldest_date':>12}", file=sys.stderr)
    for sid, info in out["sports"].items():
        oldest_d = (f"{info.get('oldest_pending_days', 0):.1f}d"
                     if info.get("oldest_pending_days") is not None else "—")
        print(f"  {sid:<8} {info.get('status','?'):<8} "
                f"{info.get('n_bets',0):>5} {info.get('n_pending',0):>5} "
                f"{oldest_d:>8} {info.get('oldest_pending_date') or '—':>12}",
                file=sys.stderr)
    print(f"  wrote {OUT_PATH}", file=sys.stderr)

    _alert(out)
    return 0


ALERT_STATUSES = ("broken", "stale")


def _alert(out: dict) -> None:
    """Post to Discord when a sport's settlement is stale or broken.

    Silent when everything is healthy — a daily green ping is how alerts get
    ignored, which is the failure mode this is meant to fix.
    """
    if "--no-discord" in sys.argv:
        return
    bad = {sid: i for sid, i in out.get("sports", {}).items()
           if i.get("status") in ALERT_STATUSES}
    if not bad:
        return

    webhook = ""
    for var in ("SETTLE_DISCORD_WEBHOOK", "HEALTH_DISCORD_WEBHOOK",
                "PERF_DISCORD_WEBHOOK", "DRIFT_DISCORD_WEBHOOK",
                "MLB_DISCORD_WEBHOOK"):
        webhook = os.environ.get(var, "").strip()
        if webhook:
            break
    if not webhook:
        print("  [alert] no webhook configured; skipping Discord",
              file=sys.stderr)
        return

    lines = []
    for sid, i in sorted(bad.items()):
        oldest = i.get("oldest_pending_days")
        lines.append(
            f"**{sid}** — {i.get('status')}: {i.get('n_pending', 0)} pending "
            f"of {i.get('n_bets', 0)}"
            + (f", oldest {oldest:.1f}d ({i.get('oldest_pending_date')})"
               if oldest is not None else ""))
    body = ("\n".join(lines)
            + "\n\nUnsettled bets are excluded from ROI, so reported "
              "performance is computed on only part of the book.")
    try:
        sys.path.insert(0, str(Path(__file__).resolve().parent))
        from discord_post import post_embed
        post_embed(webhook, title="⚠️ settlement health",
                   description=body, color=0xE74C3C)
        print(f"  [alert] posted {len(bad)} unhealthy sport(s) to Discord",
              file=sys.stderr)
    except Exception as exc:
        print(f"  [alert] discord post failed: {type(exc).__name__}: {exc}",
              file=sys.stderr)


if __name__ == "__main__":
    sys.exit(main())
