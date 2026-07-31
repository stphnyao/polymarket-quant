#!/usr/bin/env python3
"""Fit the ensemble-spread → sigma-scale map for the W1 temperature model.

Reads trailing predictions_*.csv (city-day mu + AIFS/GFS ensemble std), fetches
METAR daily-max actuals from IEM, splits days into spread terciles, and writes
models/sigma_map.json with per-regime sigma RATIOS (regime RMSE / pooled RMSE).
The worker multiplies each station's own sigma_train by the regime ratio, so
per-station scale differences are preserved.

Usage:
    python3 wx_fit_sigma_map.py [--days 60] [--dry-run]

Intended cadence: monthly (or after any model retrain).
"""
from __future__ import annotations

import argparse
import io
import json
import sys
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import requests

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
MODELS = ROOT / "models"
OUT = MODELS / "sigma_map.json"

IEM_ASOS = "https://mesonet.agron.iastate.edu/cgi-bin/request/asos.py"
HDRS = {"User-Agent": "wx-paper-trade/0.1 (research)"}

STATION_TZ = {
    "KLGA": "America/New_York", "KORD": "America/Chicago",
    "KATL": "America/New_York", "KDAL": "America/Chicago",
    "KMIA": "America/New_York", "KSEA": "America/Los_Angeles",
    "KLAX": "America/Los_Angeles", "KBKF": "America/Denver",
    "KAUS": "America/Chicago", "KSFO": "America/Los_Angeles",
    "KHOU": "America/Chicago",
}

MIN_DAYS = 90          # refuse to fit a map on less than this many city-days
MAX_RATIO_STEP = 0.5   # clamp ratios to [1-step, 1+step] as a safety rail


def load_predictions(days: int) -> pd.DataFrame:
    cutoff = (datetime.now(timezone.utc) - timedelta(days=days)).date()
    frames = []
    for p in sorted(DATA.glob("predictions_*.csv")):
        try:
            frames.append(pd.read_csv(p))
        except Exception as exc:  # noqa: BLE001
            print(f"skip {p.name}: {exc}", file=sys.stderr)
    if not frames:
        raise SystemExit("no predictions files found")
    df = pd.concat(frames, ignore_index=True)
    df = df.drop_duplicates(subset=["city", "target_date"])
    for c in ("aifs_ens_std", "gfs_ens_std", "mu_tmpf"):
        df[c] = pd.to_numeric(df.get(c), errors="coerce")
    df["spread"] = df[["aifs_ens_std", "gfs_ens_std"]].mean(axis=1)
    df = df[df.spread.notna() & df.mu_tmpf.notna()]
    df["target_date"] = pd.to_datetime(df.target_date).dt.date
    df = df[(df.target_date >= cutoff) & (df.target_date < date.today())]
    return df[["city", "station", "target_date", "mu_tmpf", "spread"]]


def fetch_daily_max(station: str, start: date, end: date) -> pd.Series:
    tz = STATION_TZ.get(station, "America/New_York")
    params = [
        ("station", station),
        ("year1", start.year), ("month1", start.month), ("day1", start.day),
        ("year2", end.year), ("month2", end.month), ("day2", end.day),
        ("tz", tz), ("format", "onlycomma"),
        ("latlon", "no"), ("missing", "M"), ("trace", "T"), ("direct", "no"),
        ("report_type", 3), ("report_type", 4), ("data", "tmpf"),
    ]
    import time as _time
    r = None
    for attempt in range(4):
        r = requests.get(IEM_ASOS, params=params, headers=HDRS, timeout=120)
        if r.status_code != 429:
            break
        _time.sleep(45 * (attempt + 1))
    _time.sleep(3)  # be gentle between stations
    r.raise_for_status()
    h = pd.read_csv(io.StringIO(r.text))
    h["tmpf"] = pd.to_numeric(h["tmpf"], errors="coerce")
    h["local_date"] = pd.to_datetime(h["valid"]).dt.date
    return h.groupby("local_date")["tmpf"].max()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--days", type=int, default=60)
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    preds = load_predictions(args.days)
    if preds.empty:
        raise SystemExit("no prediction rows with ensemble spread in window")
    start, end = preds.target_date.min(), preds.target_date.max()

    actual_frames = []
    for station in preds.station.unique():
        try:
            s = fetch_daily_max(station, start, end)
        except Exception as exc:  # noqa: BLE001
            print(f"actuals fetch failed for {station}: {exc}", file=sys.stderr)
            continue
        actual_frames.append(pd.DataFrame({
            "station": station, "target_date": s.index, "actual_max": s.values}))
    actuals = pd.concat(actual_frames, ignore_index=True)

    m = preds.merge(actuals, on=["station", "target_date"])
    m = m[m.actual_max.notna()]
    if len(m) < MIN_DAYS:
        raise SystemExit(f"only {len(m)} matched city-days (< {MIN_DAYS}); not fitting")

    m["err"] = m.mu_tmpf - m.actual_max
    q1, q2 = (float(x) for x in m.spread.quantile([1 / 3, 2 / 3]))
    # Stand-down threshold: only the extreme spread tail is toxic (>q90:
    # -21%/trade, 33% blowup rate on May-Jun 2026); terciles price the rest.
    gate_cutpoint = float(m.spread.quantile(0.90))
    pooled = float(np.sqrt((m.err ** 2).mean()))
    ratios, rmses, counts = {}, {}, {}
    for name, lo, hi in [("low", -np.inf, q1), ("mid", q1, q2), ("high", q2, np.inf)]:
        e = m[(m.spread > lo) & (m.spread <= hi)].err
        rmse = float(np.sqrt((e ** 2).mean()))
        rmses[name], counts[name] = rmse, int(len(e))
        ratios[name] = float(np.clip(rmse / pooled, 1 - MAX_RATIO_STEP, 1 + MAX_RATIO_STEP))

    # Per-city trailing forecast skill (MAE). City skill persists month-to-month
    # (Spearman rho=+0.55 Apr+May->June); cities above the MAE threshold are
    # stood down by the preflight/live gate. Threshold 1.3F pre-registered from
    # the June OOS study (gate moved June portfolio -8.4% -> +2.3%).
    city_mae = m.assign(abs_err=m.err.abs()).groupby("city").abs_err.agg(["mean", "size"])
    city_mae_out = {c: round(float(r["mean"]), 3)
                    for c, r in city_mae.iterrows() if r["size"] >= 15}

    out = {
        "fitted_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "window": [start.isoformat(), end.isoformat()],
        "n_city_days": int(len(m)),
        "cutpoints": [round(q1, 3), round(q2, 3)],
        "gate_cutpoint": round(gate_cutpoint, 3),
        "pooled_rmse": round(pooled, 3),
        "regime_rmse": {k: round(v, 3) for k, v in rmses.items()},
        "regime_n": counts,
        "ratios": {k: round(v, 4) for k, v in ratios.items()},
        "city_mae": city_mae_out,
        "mae_gate_threshold": 1.3,
    }
    print(json.dumps(out, indent=2))
    if args.dry_run:
        print("(dry-run: not written)")
        return 0
    OUT.write_text(json.dumps(out, indent=2) + "\n")
    print(f"wrote {OUT}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
