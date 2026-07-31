#!/usr/bin/env python3
"""Build shared/alpha_gamma_traces.json — the cumulative α/γ-vs-n trace per sport.

Each point is (n, alpha, gamma) where α/γ were fit on the first n calibration
rows. Shows how the Benter logit-pool weights evolve as the calibration panel
grows — and when (if) they stabilize.

Sources:
  mlb / atp / wta : the walk-forward bet-log CSVs already carry per-row
                      i / alpha / gamma columns — just extract + downsample.
  wnba            : train_artifact.py dumps panel_ag_trace.csv (cumulative
                      α/γ over its 283-row walk-forward panel).
  lol             : daily monitor parquet — each row is "what α/γ would
                      be if we refit on all-cal-data today" (frozen v8c
                      α/γ are the deployed weights; the refit values are
                      the drift signal). x-axis = n_extended.

Run after the walk-forward evals / WNBA retrain refresh. Cheap (just CSV
reads), safe to run on the dashboard timer if desired.
"""
from __future__ import annotations

import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

SHARED_DIR = Path(__file__).resolve().parent
OUT = SHARED_DIR / "alpha_gamma_traces.json"
MAX_POINTS = 150          # downsample target — keeps the JSON + chart light

# (sport, csv path, n-col, alpha-col, gamma-col)
CSV_SOURCES = [
    ("mlb", "/opt/paper-mlb/data/online_walkforward_mlb.csv", "i", "alpha", "gamma"),
    ("atp", "/opt/paper-tennis/data/online_walkforward_atp.csv", "i", "alpha", "gamma"),
    ("wta", "/opt/paper-tennis/data/online_walkforward_wta.csv", "i", "alpha", "gamma"),
    ("wnba", "/opt/paper-wnba/data/historical/panel_ag_trace.csv", "n", "alpha", "gamma"),
]

UNAVAILABLE: dict = {}

# (sport, parquet path) — daily refit traces from the live monitor.
# Columns expected: date, n_extended, alpha_refit_extended,
# gamma_refit_extended, alpha_deployed, gamma_deployed.
PARQUET_SOURCES = [
    ("lol", "/opt/paper-lol/data/historical/lol_calibration_monitor.parquet"),
]


def _downsample(df: pd.DataFrame, n_col: str, a_col: str, g_col: str) -> list[dict]:
    df = df[[n_col, a_col, g_col]].dropna().sort_values(n_col)
    if len(df) > MAX_POINTS:
        step = len(df) // MAX_POINTS
        # keep every `step`-th row, but always include the last point
        df = pd.concat([df.iloc[::step], df.iloc[[-1]]]).drop_duplicates(n_col)
    return [
        {"n": int(r[n_col]), "alpha": round(float(r[a_col]), 4),
           "gamma": round(float(r[g_col]), 4)}
        for _, r in df.iterrows()
    ]


def main() -> int:
    traces: dict = {"mlb": None, "nba": None, "wnba": None,
                      "atp": None, "wta": None, "lol": None}
    for sport, path, n_col, a_col, g_col in CSV_SOURCES:
        p = Path(path)
        if not p.exists():
            print(f"  {sport}: {path} missing — skipping", file=sys.stderr)
            continue
        try:
            df = pd.read_csv(p)
            if not {n_col, a_col, g_col}.issubset(df.columns):
                print(f"  {sport}: {path} lacks {n_col}/{a_col}/{g_col}",
                        file=sys.stderr)
                continue
            pts = _downsample(df, n_col, a_col, g_col)
            traces[sport] = {
                "points": pts,
                "n_start": pts[0]["n"] if pts else None,
                "n_end": pts[-1]["n"] if pts else None,
                "alpha_final": pts[-1]["alpha"] if pts else None,
                "gamma_final": pts[-1]["gamma"] if pts else None,
                "source": Path(path).name,
            }
            print(f"  {sport}: {len(pts)} points "
                    f"(n {pts[0]['n']}→{pts[-1]['n']})", file=sys.stderr)
        except Exception as exc:
            print(f"  {sport}: FAILED {exc}", file=sys.stderr)

    # Daily-refit monitor parquets (LoL today; can extend per sport).
    for sport, path in PARQUET_SOURCES:
        p = Path(path)
        if not p.exists():
            print(f"  {sport}: {path} missing — skipping", file=sys.stderr)
            continue
        try:
            df = pd.read_parquet(p)
            needed = {"n_extended", "alpha_refit_extended",
                        "gamma_refit_extended"}
            if not needed.issubset(df.columns):
                print(f"  {sport}: {path} lacks expected cols",
                        file=sys.stderr)
                continue
            df = df.dropna(subset=list(needed)).sort_values("n_extended")
            pts = _downsample(df, "n_extended", "alpha_refit_extended",
                                  "gamma_refit_extended")
            traces[sport] = {
                "points": pts,
                "n_start": pts[0]["n"] if pts else None,
                "n_end": pts[-1]["n"] if pts else None,
                "alpha_final": pts[-1]["alpha"] if pts else None,
                "gamma_final": pts[-1]["gamma"] if pts else None,
                "alpha_deployed": (
                    round(float(df["alpha_deployed"].iloc[-1]), 4)
                    if "alpha_deployed" in df.columns and len(df) else None),
                "gamma_deployed": (
                    round(float(df["gamma_deployed"].iloc[-1]), 4)
                    if "gamma_deployed" in df.columns and len(df) else None),
                "source": Path(path).name,
            }
            print(f"  {sport}: {len(pts)} points "
                    f"(n {pts[0]['n']}→{pts[-1]['n']})  daily-refit monitor",
                    file=sys.stderr)
        except Exception as exc:
            print(f"  {sport}: FAILED {exc}", file=sys.stderr)

    payload = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "_note": "Cumulative α/γ-vs-n trace per sport. Each point: α/γ fit on "
                   "the first n calibration rows. Regenerate with "
                   "shared/alpha_gamma_trace.py.",
        "traces": traces,
        "_unavailable": UNAVAILABLE,
    }
    OUT.write_text(json.dumps(payload, indent=2) + "\n")
    print(f"wrote {OUT}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
