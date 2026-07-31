#!/usr/bin/env python3
"""Post-fix WTA Clay strategy report.

This evaluates only the deployed tennis slice after the current regime reset:
  - tour == wta
  - surface == Clay
  - decision == BET
  - p_blend in [0.02, 0.98]

It intentionally reports both:
  - flat $1 PnL, which measures selection quality, and
  - logged stake PnL, which includes Kelly sizing.
"""
from __future__ import annotations

import argparse
import json
import math
import os
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import requests

ROOT = Path(__file__).resolve().parent.parent
PAPER_CSV = ROOT / "data" / "paper_trades.csv"
OUT_JSON = ROOT / "data" / "wta_clay_postfix_report.json"
RESET_PATH = Path(os.environ.get("REGIME_RESET_PATH", "/opt/shared/regime_resets.json"))

P_BLEND_MIN = 0.02
P_BLEND_MAX = 0.98
REQUIRED_STRATEGY_POLICY = "wta_clay_v1"
REQUIRED_STRATEGY_SCOPE = "live_eligible"
TARGET_N_1 = 50
TARGET_N_2 = 100


def _load_reset_ts() -> pd.Timestamp | None:
    try:
        raw = json.loads(RESET_PATH.read_text())
        ts = raw.get("tennis-wta")
        if not ts:
            return None
        out = pd.to_datetime(ts, utc=True, errors="coerce")
        return None if pd.isna(out) else out
    except Exception:
        return None


def _flat_pnl(fill: pd.Series, won: pd.Series) -> pd.Series:
    f = pd.to_numeric(fill, errors="coerce").clip(0.02, 0.99)
    return pd.Series(np.where(won, 1.0 / f - 1.0, -1.0), index=fill.index)


def _z_score(returns: pd.Series) -> float | None:
    vals = pd.to_numeric(returns, errors="coerce").dropna()
    if len(vals) < 2:
        return None
    sd = float(vals.std(ddof=1))
    if sd <= 0:
        return None
    return float(vals.mean() / (sd / math.sqrt(len(vals))))


def load_slice() -> tuple[pd.DataFrame, pd.Timestamp | None]:
    reset_ts = _load_reset_ts()
    if not PAPER_CSV.exists():
        return pd.DataFrame(), reset_ts

    df = pd.read_csv(PAPER_CSV, low_memory=False)
    if df.empty:
        return df, reset_ts

    df["predict_utc"] = pd.to_datetime(df.get("predict_utc"), utc=True, errors="coerce")
    if reset_ts is not None:
        df = df[df["predict_utc"] >= reset_ts]

    df = df[
        (df.get("decision").astype(str) == "BET")
        & (df.get("tour").astype(str).str.lower() == "wta")
        & (df.get("surface").astype(str) == "Clay")
    ].copy()
    if "strategy_policy" not in df.columns or "strategy_scope" not in df.columns:
        return pd.DataFrame(), reset_ts
    df = df[
        (df["strategy_policy"].astype(str) == REQUIRED_STRATEGY_POLICY)
        & (df["strategy_scope"].astype(str) == REQUIRED_STRATEGY_SCOPE)
    ].copy()
    if df.empty:
        return df, reset_ts

    for col in ("p_blend", "p_pm_p1", "edge_p1", "fill", "stake", "pnl"):
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    df = df[df["p_blend"].between(P_BLEND_MIN, P_BLEND_MAX)].copy()
    if "pm_event_slug" in df.columns:
        df = df.sort_values("predict_utc").drop_duplicates("pm_event_slug", keep="last")

    side = df.get("side").astype(str).str.lower()
    df["p_bet_side"] = np.where(side == "p1", df["p_blend"], 1.0 - df["p_blend"])
    df["market_bet_side"] = np.where(side == "p1", df["p_pm_p1"], 1.0 - df["p_pm_p1"])
    df["trade_edge"] = df["p_bet_side"] - df["fill"]
    df["abs_model_edge"] = df["edge_p1"].abs()
    return df, reset_ts


def build_report() -> dict:
    df, reset_ts = load_slice()
    now = datetime.now(timezone.utc).isoformat(timespec="seconds")
    report: dict = {
        "generated_at_utc": now,
        "reset_at_utc": reset_ts.isoformat() if reset_ts is not None else None,
        "policy": {
            "tour": "wta",
            "surface": "Clay",
            "decision": "BET",
            "strategy_policy": REQUIRED_STRATEGY_POLICY,
            "strategy_scope": REQUIRED_STRATEGY_SCOPE,
            "p_blend_min": P_BLEND_MIN,
            "p_blend_max": P_BLEND_MAX,
        },
        "n_bets": int(len(df)),
        "n_pending": 0,
        "n_settled": 0,
    }
    if df.empty:
        return report

    outcome = df.get("outcome").fillna("").astype(str)
    settled = df[outcome.isin(["W", "L"])].copy()
    pending = df[~outcome.isin(["W", "L", "PASS", "SUPERSEDED"])].copy()

    report["n_pending"] = int(len(pending))
    report["n_settled"] = int(len(settled))
    report["progress_to_50"] = min(1.0, len(settled) / TARGET_N_1)
    report["progress_to_100"] = min(1.0, len(settled) / TARGET_N_2)
    report["avg_abs_model_edge"] = float(df["abs_model_edge"].mean()) if len(df) else None
    report["avg_trade_edge"] = float(df["trade_edge"].mean()) if len(df) else None
    report["avg_fill"] = float(df["fill"].mean()) if len(df) else None

    if len(settled):
        won = settled["outcome"].astype(str) == "W"
        settled["flat_pnl"] = _flat_pnl(settled["fill"], won)
        stake = pd.to_numeric(settled.get("stake"), errors="coerce").fillna(0.0)
        pnl = pd.to_numeric(settled.get("pnl"), errors="coerce").fillna(0.0)
        valid_stake = stake > 0
        flat_ret = settled["flat_pnl"]
        actual_ret = pnl[valid_stake] / stake[valid_stake] if valid_stake.any() else pd.Series(dtype=float)

        report["settled"] = {
            "wins": int(won.sum()),
            "losses": int((~won).sum()),
            "hit_rate": float(won.mean()),
            "flat_1usd_pnl": float(flat_ret.sum()),
            "flat_1usd_roi": float(flat_ret.mean()),
            "flat_z": _z_score(flat_ret),
            "actual_staked": float(stake.sum()),
            "actual_pnl": float(pnl.sum()),
            "actual_roi": float(pnl.sum() / stake.sum()) if stake.sum() > 0 else None,
            "actual_z": _z_score(actual_ret),
        }
        last_cols = [
            "predict_utc", "match_date", "tournament_pm", "p1_pm_name",
            "p2_pm_name", "side", "fill", "p_blend", "edge_p1",
            "outcome", "pnl",
        ]
        tail = (
            settled.sort_values("predict_utc")
            [[c for c in last_cols if c in settled.columns]]
            .tail(10)
            .astype(object)
        )
        report["last_settled"] = tail.where(pd.notna(tail), None).to_dict(
            orient="records")
    return report


def save_report(report: dict) -> None:
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(report, indent=2, default=str) + "\n")


def _fmt_pct(v) -> str:
    if v is None:
        return "n/a"
    return f"{float(v) * 100:+.1f}%"


def post_discord(report: dict) -> None:
    webhook = os.environ.get("TENNIS_CLAY_DISCORD_WEBHOOK", "").strip()
    if not webhook:
        print("[wta_clay_postfix_report] no TENNIS_CLAY_DISCORD_WEBHOOK set")
        return

    settled = report.get("settled") or {}
    n_settled = int(report.get("n_settled", 0))
    n_pending = int(report.get("n_pending", 0))
    n_bets = int(report.get("n_bets", 0))
    actual_roi = settled.get("actual_roi")
    flat_roi = settled.get("flat_1usd_roi")
    color = 0x95A5A6
    if n_settled >= 10:
        color = 0x2ECC71 if (flat_roi or 0) > 0 else 0xE74C3C

    if n_settled:
        headline = (
            f"{settled.get('wins', 0)}W/{settled.get('losses', 0)}L "
            f"hit={settled.get('hit_rate', 0) * 100:.1f}%"
        )
        flat_line = (
            f"flat $1: pnl=${settled.get('flat_1usd_pnl', 0):+.2f} "
            f"ROI={_fmt_pct(flat_roi)} z={settled.get('flat_z')}"
        )
        actual_line = (
            f"actual: pnl=${settled.get('actual_pnl', 0):+.2f} "
            f"on ${settled.get('actual_staked', 0):.2f} "
            f"ROI={_fmt_pct(actual_roi)}"
        )
    else:
        headline = "no settled post-fix bets yet"
        flat_line = "flat $1: n/a"
        actual_line = "actual: n/a"

    desc = (
        f"reset_at={report.get('reset_at_utc') or 'none'}\n"
        f"bets={n_bets} settled={n_settled} pending={n_pending}\n"
        f"{headline}\n{flat_line}\n{actual_line}"
    )
    fields = [
        {
            "name": "policy",
            "value": (
                "`WTA Clay only; BET rows; p_blend 0.02-0.98; "
                "dedup latest by event`"
            ),
            "inline": False,
        },
        {
            "name": "sample progress",
            "value": f"`{n_settled}/{TARGET_N_1}` to first read, `{n_settled}/{TARGET_N_2}` to stronger read",
            "inline": False,
        },
    ]
    embed = {
        "title": "WTA Clay post-fix strategy report",
        "description": desc[:4000],
        "color": color,
        "fields": fields,
        "footer": {"text": "Flat $1 ROI is the primary edge metric; actual ROI includes sizing."},
    }
    r = requests.post(webhook, json={"embeds": [embed]}, timeout=10)
    if not r.ok:
        print(f"[wta_clay_postfix_report] discord {r.status_code}: {r.text[:200]}")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--no-discord", action="store_true")
    args = ap.parse_args()

    report = build_report()
    save_report(report)
    print(json.dumps(report, indent=2, default=str))
    if not args.no_discord:
        post_discord(report)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
