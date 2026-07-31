#!/usr/bin/env python3
"""Sequential monitor for H1 home-favorite bias.

This is a pre-registered forward test, not a fitting routine.

Tracked rule:
    variant=H1 paper bets only, starting 2026-06-01.

Test statistic:
    z = (actual_wins - sum(entry_fill)) / sqrt(sum(fill * (1 - fill)))

Decision boundaries:
    - Before MIN_N settled bets: COLLECTING
    - z >= UPPER_Z: PROMOTE_REVIEW
    - z <= LOWER_Z after MIN_N: STOP_REVIEW
    - n >= MAX_N without promotion: REJECT_LIVE_PROMOTION
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
import requests

ROOT = Path(__file__).resolve().parent.parent
PAPER_LOG = ROOT / "data" / "paper_trades.csv"
STATE_PATH = ROOT / "data" / "historical" / "h1_sequential_state.json"

DEFAULT_START_DATE = "2026-06-01"
DEFAULT_MIN_N = 100
DEFAULT_MAX_N = 500
DEFAULT_UPPER_Z = 2.5
DEFAULT_LOWER_Z = 0.0


def load_env() -> None:
    env_path = ROOT / ".env"
    if not env_path.exists():
        return
    for line in env_path.read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        os.environ.setdefault(k.strip(), v.strip().strip("\"'"))


def _num(series: pd.Series) -> pd.Series:
    return pd.to_numeric(series, errors="coerce")


def _status(*, n: int, z: float | None, min_n: int, max_n: int,
            upper_z: float, lower_z: float) -> tuple[str, str]:
    if n < min_n or z is None:
        return "COLLECTING", f"need at least {min_n} settled H1 bets"
    if z >= upper_z:
        return "PROMOTE_REVIEW", f"z={z:.3f} crossed upper boundary {upper_z:.2f}"
    if z <= lower_z:
        return "STOP_REVIEW", f"z={z:.3f} crossed lower boundary {lower_z:.2f}"
    if n >= max_n:
        return "REJECT_LIVE_PROMOTION", (
            f"reached max_n={max_n} without z crossing {upper_z:.2f}"
        )
    return "CONTINUE", "edge remains positive but not proven"


def compute_state(start_date: str, min_n: int, max_n: int,
                  upper_z: float, lower_z: float) -> dict:
    if not PAPER_LOG.exists():
        rows = pd.DataFrame()
    else:
        rows = pd.read_csv(PAPER_LOG)
    if rows.empty or "variant" not in rows.columns:
        h1 = pd.DataFrame()
    else:
        rows["game_date_dt"] = pd.to_datetime(rows.get("game_date"),
                                               errors="coerce")
        h1 = rows[
            (rows["variant"].fillna("").astype(str) == "H1")
            & (rows.get("decision", "").fillna("").astype(str) == "BET")
            & (rows["game_date_dt"] >= pd.Timestamp(start_date))
            & (rows.get("outcome", "").fillna("").astype(str).isin(["W", "L"]))
        ].copy()

    if h1.empty:
        n = wins = 0
        expected = variance = pnl = 0.0
        z = None
        edge = roi = hit = avg_fill = None
        by_month = []
    else:
        h1["fill_n"] = _num(h1["fill"])
        h1 = h1[(h1["fill_n"] > 0.05) & (h1["fill_n"] < 0.95)].copy()
        h1["won_n"] = (h1["outcome"].astype(str) == "W").astype(int)
        h1["pnl_unit"] = h1.apply(
            lambda r: (1.0 / float(r["fill_n"]) - 1.0)
            if int(r["won_n"]) == 1 else -1.0,
            axis=1,
        )
        n = int(len(h1))
        wins = int(h1["won_n"].sum())
        expected = float(h1["fill_n"].sum())
        variance = float((h1["fill_n"] * (1.0 - h1["fill_n"])).sum())
        pnl = float(h1["pnl_unit"].sum())
        z = ((wins - expected) / math.sqrt(variance)) if variance > 0 else None
        hit = wins / n if n else None
        avg_fill = expected / n if n else None
        edge = (wins - expected) / n if n else None
        roi = pnl / n if n else None
        h1["ym"] = h1["game_date_dt"].dt.to_period("M").astype(str)
        by_month = []
        for ym, sub in h1.groupby("ym"):
            sub_exp = float(sub["fill_n"].sum())
            sub_wins = int(sub["won_n"].sum())
            sub_n = int(len(sub))
            by_month.append({
                "month": ym,
                "n": sub_n,
                "wins": sub_wins,
                "expected_wins": sub_exp,
                "edge_vs_be": (sub_wins - sub_exp) / sub_n if sub_n else None,
                "pnl": float(sub["pnl_unit"].sum()),
                "roi": float(sub["pnl_unit"].sum() / sub_n) if sub_n else None,
            })

    status, reason = _status(n=n, z=z, min_n=min_n, max_n=max_n,
                             upper_z=upper_z, lower_z=lower_z)
    return {
        "updated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "config": {
            "variant": "H1",
            "start_date": start_date,
            "min_n": min_n,
            "max_n": max_n,
            "upper_z": upper_z,
            "lower_z": lower_z,
            "rule": (
                "At T-15, buy away when home midpoint is in [0.55, 0.70); "
                "entry fill is away midpoint + 0.01."
            ),
        },
        "status": status,
        "reason": reason,
        "n": n,
        "wins": wins,
        "expected_wins": expected,
        "excess_wins": wins - expected,
        "variance": variance,
        "z": z,
        "hit_rate": hit,
        "avg_fill": avg_fill,
        "edge_vs_be": edge,
        "pnl_units_flat": pnl,
        "roi_flat": roi,
        "by_month": by_month,
    }


def post_discord(state: dict) -> None:
    webhook = os.environ.get("MLB_DISCORD_WEBHOOK_H1", "")
    if not webhook:
        return
    color = {
        "PROMOTE_REVIEW": 0x2ecc71,
        "STOP_REVIEW": 0xe74c3c,
        "REJECT_LIVE_PROMOTION": 0xe74c3c,
        "CONTINUE": 0x3498db,
        "COLLECTING": 0x95a5a6,
    }.get(state["status"], 0x95a5a6)
    desc = (
        f"status `{state['status']}` - {state['reason']}\n"
        f"n `{state['n']}` | wins `{state['wins']}` | "
        f"exp wins `{state['expected_wins']:.2f}` | "
        f"z `{state['z'] if state['z'] is not None else 'NA'}`\n"
        f"edge `{_fmt_pct(state['edge_vs_be'])}` | "
        f"ROI `{_fmt_pct(state['roi_flat'])}`"
    )
    try:
        requests.post(webhook, json={"embeds": [{
            "title": "MLB H1 sequential monitor",
            "description": desc[:4000],
            "color": color,
        }]}, timeout=10)
    except Exception as exc:
        print(f"[h1_seq] discord failed: {exc}", file=sys.stderr)


def _fmt_pct(value) -> str:
    if value is None:
        return "NA"
    return f"{100.0 * float(value):+.2f}%"


def _json_default(obj):
    if isinstance(obj, (pd.Timestamp,)):
        return obj.isoformat()
    return str(obj)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--start-date", default=os.environ.get(
        "H1_SEQ_START_DATE", DEFAULT_START_DATE))
    ap.add_argument("--min-n", type=int, default=int(os.environ.get(
        "H1_SEQ_MIN_N", DEFAULT_MIN_N)))
    ap.add_argument("--max-n", type=int, default=int(os.environ.get(
        "H1_SEQ_MAX_N", DEFAULT_MAX_N)))
    ap.add_argument("--upper-z", type=float, default=float(os.environ.get(
        "H1_SEQ_UPPER_Z", DEFAULT_UPPER_Z)))
    ap.add_argument("--lower-z", type=float, default=float(os.environ.get(
        "H1_SEQ_LOWER_Z", DEFAULT_LOWER_Z)))
    ap.add_argument("--discord", action="store_true")
    args = ap.parse_args()

    load_env()
    state = compute_state(args.start_date, args.min_n, args.max_n,
                          args.upper_z, args.lower_z)
    STATE_PATH.parent.mkdir(parents=True, exist_ok=True)
    STATE_PATH.write_text(json.dumps(state, indent=2, default=_json_default))

    print("=== H1 sequential monitor ===")
    print(f"status={state['status']} reason={state['reason']}")
    print(f"n={state['n']} wins={state['wins']} "
          f"expected={state['expected_wins']:.2f} "
          f"excess={state['excess_wins']:+.2f} "
          f"z={state['z'] if state['z'] is not None else 'NA'}")
    print(f"edge_vs_be={_fmt_pct(state['edge_vs_be'])} "
          f"roi={_fmt_pct(state['roi_flat'])}")
    print(f"wrote {STATE_PATH}")
    if args.discord:
        post_discord(state)
    return 0


if __name__ == "__main__":
    sys.exit(main())
