#!/usr/bin/env python3
"""Dump the top feature values for variant D's predictions today.

Loads the same lookups as predict_today.py, runs variant D for every
game on today's slate, and prints the top features by |z-score| against
the 2019-2024 train pool — so you can sanity-check WHY a bet was placed.

Usage:
    python3 mlb/scripts/validate_d_features.py
    python3 mlb/scripts/validate_d_features.py --game COL@PIT
"""

from __future__ import annotations

import argparse
import json
import pickle
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import expit, logit

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))

import predict_today as pt  # noqa: E402
import benter_seasonal_eval as ev  # noqa: E402

DATA = ROOT / "data" / "historical"


def build_lookups(target, games):
    """Mirror predict_today.main()'s lookup-loading + per-game weather fetch."""
    starter_df = pd.read_parquet(DATA / "starter_features.parquet")
    pr_df = pd.read_parquet(DATA / "pitcher_recency_features.parquet")
    sp_starter, sp_recency = pt.build_sp_lookups(starter_df, pr_df)
    park_df = pd.read_parquet(DATA / "park_features.parquet")
    venue_park_factor: dict[int, float] = {}
    sched_path = DATA / "schedules.json"
    if sched_path.exists():
        sched = json.loads(sched_path.read_text())
        pk_to_venue: dict[int, int] = {}
        for _d, glist in sched.items():
            for gg in (glist or []):
                pk = gg.get("gamePk")
                v = (gg.get("venue") or {}).get("id")
                if pk and v:
                    pk_to_venue[int(pk)] = int(v)
        if pk_to_venue:
            tmp = park_df.copy()
            tmp["venue_id"] = tmp["gamePk"].map(pk_to_venue)
            tmp = tmp.dropna(subset=["venue_id"])
            tmp["venue_id"] = tmp["venue_id"].astype(int)
            for v_id, sub in tmp.groupby("venue_id"):
                venue_park_factor[int(v_id)] = float(
                    sub["park_factor_runs_3y"].median())
    lookups = {
        "features": pd.read_parquet(DATA / "features.parquet"),
        "kf": pd.read_parquet(DATA / "kf_team.parquet"),
        "bullpen": pd.read_parquet(DATA / "bullpen_features.parquet"),
        "starter": starter_df,
        "park": park_df,
        "venue_park_factor": venue_park_factor,
        "umpire": pd.read_parquet(DATA / "umpire_features.parquet"),
        "motivation": pd.read_parquet(DATA / "motivation_features.parquet"),
        "pitcher_recency": pr_df,
        "extra": pd.read_parquet(DATA / "extra_features.parquet"),
        "sp_starter": sp_starter,
        "sp_recency": sp_recency,
        "weather_today": {},
        "bp_yesterday": pt.fetch_yesterday_bullpen_pitches(target),
    }
    # Fetch weather for each venue (mirrors predict_today.main loop)
    venues = json.loads((DATA / "venue_locations.json").read_text())
    for game in games:
        v = venues.get(str(game.get("venue_id"))) or {}
        if v.get("lat") is not None:
            w = pt.fetch_weather(v["lat"], v["lon"], target.isoformat())
            w["is_dome"] = 1 if game.get("venue_id") in {
                14, 2392, 2680, 2602, 3289, 4969, 5325, 32} else 0
            lookups["weather_today"][game["gamePk"]] = w
    return lookups


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--game", default=None,
                     help="Restrict to one game, e.g. 'COL@PIT'")
    ap.add_argument("--top-n", type=int, default=15)
    args = ap.parse_args()

    pt.load_env()
    today = datetime.now(timezone.utc).date()

    bundle = pickle.load(open(DATA / "artifact_D.pkl", "rb"))
    feats = bundle["feature_set"]
    model = bundle["model"]
    iso = bundle["iso"]
    a, gm = bundle["alpha"], bundle["gamma"]
    cap = bundle["cap"]
    thr = bundle["edge_threshold"]
    print(f"\nvariant D  α={a:+.3f}  γ={gm:+.3f}  thr={thr}  cap={cap}")
    print(f"trained_thru={bundle['trained_thru']}  "
            f"val_thru={bundle['val_thru']}  n_feats={len(feats)}\n")

    # 2019-2024 home-row baseline for z-scoring
    g_pool = ev._prep_dataframe()
    pool = g_pool[g_pool["season"].isin(range(2019, 2025))].copy()
    means = pool[feats].mean().to_dict()
    stds = pool[feats].std().fillna(1.0).to_dict()

    games = pt.fetch_today_schedule(today)
    lookups = build_lookups(today, games)
    print(f"=== variant D feature validation — {today}  "
            f"({len(games)} games) ===\n")

    for game in games:
        label = f"{game['away_abbr']}@{game['home_abbr']}"
        if args.game and label.lower() != args.game.lower():
            continue
        if game["status"] not in pt.TRADEABLE_STATUSES:
            print(f"{label}  SKIP (status={game['status']})\n")
            continue

        f_home = pt.build_feature_row(game, home=True, lookups=lookups,
                                         today=today)
        x = np.array([[f_home.get(c, 0.0)
                          if not pd.isna(f_home.get(c, 0.0)) else 0.0
                          for c in feats]])
        p_raw = float(model.predict_proba(x)[0, 1])
        p_cal = float(np.clip(iso.predict([p_raw])[0], 1 - cap, cap))

        pm = pt.fetch_pm_price(game["home_abbr"], game["away_abbr"],
                                  today.isoformat())
        if not pm:
            print(f"{label}  no PM market — skipping\n")
            continue
        p_pm = float(np.clip(pm["p_home"], 1e-3, 1 - 1e-3))
        p_blend = float(expit(a * logit(p_cal) + gm * logit(p_pm)))
        edge = p_blend - p_pm
        side = "HOME" if edge > thr else ("AWAY" if edge < -thr else "PASS")

        print(f"=== {label}  →  {side} ===")
        print(f"  p_raw={p_raw:.3f}  p_cal={p_cal:.3f}  p_pm={p_pm:.3f}  "
                f"p_blend={p_blend:.3f}  edge={edge:+.3f}")

        # Human-readable team form snapshot
        def fv(k, fmt=".3f"):
            v = f_home.get(k)
            if v is None or (isinstance(v, float) and np.isnan(v)):
                return "  n/a"
            try:
                return f"{float(v):{fmt}}"
            except Exception:
                return str(v)[:10]

        print(f"\n  team form (home vs away):")
        print(f"    rolling_rs       {fv('rolling_rs')}  vs  "
                f"{fv('opp_rolling_rs')}")
        print(f"    rolling_ra       {fv('rolling_ra')}  vs  "
                f"{fv('opp_rolling_ra')}")
        print(f"    rolling_run_diff {fv('rolling_run_diff', '+.3f')}  vs  "
                f"{fv('opp_rolling_run_diff', '+.3f')}")
        print(f"    rolling_team_pit_era    {fv('rolling_team_pit_era')}  vs  "
                f"{fv('opp_rolling_team_pit_era')}")
        print(f"    prev_pythag_winpct      {fv('prev_pythag_winpct')}  vs  "
                f"{fv('opp_prev_pythag_winpct')}")
        print(f"    kf_strength             {fv('kf_strength_team', '+.3f')}  vs  "
                f"{fv('_disp_kf_strength_opp', '+.3f')}")
        print(f"    kf_uncertainty          {fv('kf_uncertainty_team')}")
        print(f"    park_factor_runs_3y     {fv('park_factor_runs_3y')}")
        print(f"    weather wind/temp       {fv('weather_wind_speed_max_mph')} mph  "
                f"{fv('weather_wind_dir_deg', '.0f')}°  "
                f"{fv('weather_temp_mean_f', '.0f')}°F  "
                f"dome={fv('weather_is_dome', '.0f')}")
        print(f"    hp_ump n_prior          {fv('hp_ump_n_prior_games', '.0f')}")

        # Z-score each feature vs the 2019-2024 home pool
        scored = []
        for c in feats:
            v = f_home.get(c, np.nan)
            m = means.get(c, 0.0)
            s = stds.get(c, 1.0) or 1.0
            try:
                vf = float(v)
            except (TypeError, ValueError):
                continue
            if pd.isna(vf):
                continue
            z = (vf - m) / s
            scored.append((abs(z), c, vf, m, z))
        scored.sort(reverse=True)
        print(f"\n  Top {args.top_n} features by |z| vs 2019-2024 pool:")
        print(f"    {'feature':<40} {'value':>10} {'pool_mean':>10} {'z':>7}")
        print(f"    {'-'*40} {'-'*10} {'-'*10} {'-'*7}")
        for _, c, v, m, z in scored[:args.top_n]:
            print(f"    {c:<40} {v:>10.3f} {m:>10.3f} {z:>+7.2f}")
        print()
    return 0


if __name__ == "__main__":
    sys.exit(main())
