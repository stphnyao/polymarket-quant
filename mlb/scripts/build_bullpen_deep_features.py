#!/usr/bin/env python3
"""Bullpen-deep features — per-arm quality, closer availability, starter→bullpen
interaction.

Extends build_bullpen_features.py (team-aggregate) with per-pitcher tracking.
For each (gamePk, team_id) computes:

  Top-3 most-used reliever quality (last 21 days, prior-only, leak-free):
    bp_top3_n_apps_l21d     — combined appearance count
    bp_top3_outs_l21d       — combined outs recorded
    bp_top3_era_l21d        — combined ERA
    bp_top3_kbb_per_bf_l21d — combined K-BB%

  High-leverage role availability:
    bp_closer_days_since      — days since pitcher with most saves (last 30d)
                                 last appeared (0 = pitched yesterday)
    bp_closer_pitches_last    — pitches in that closer's most recent outing
    bp_top2_setup_days_min    — min days-since across top-2 by holds (excl closer)
    bp_high_lev_arms_avail    — count of (closer + top-2 setup) with >= 1d rest

  Starter→bullpen interaction:
    bp_sp_expected_ip_l5      — own starter's mean IP over last 5 starts (joined
                                 in from pitcher_recency_features.parquet)
    bp_expected_workload      — 9 − bp_sp_expected_ip_l5

All features are mirrored for the opponent (`opp_` prefix), producing 18
new column pairs total (9 own + 9 opp).

Streams boxscores.json once via ijson, joins game_date from features.parquet,
then a single chronological pass per team to compute the window features.

Output: data/historical/bullpen_deep_features.parquet
"""
from __future__ import annotations

import sys
from collections import defaultdict
from pathlib import Path

import ijson
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data" / "historical"
BOX_PATH = DATA / "boxscores.json"
FEATURES_PATH = DATA / "features.parquet"
SP_RECENCY_PATH = DATA / "pitcher_recency_features.parquet"
OUT_PATH = DATA / "bullpen_deep_features.parquet"

# Window lengths
WIN_USE_DAYS = 21    # for top-3 most-used relievers
WIN_ROLE_DAYS = 30   # for closer / setup role identification
TOP_N = 3            # top-N reliever group


def _to_float(x, default=0.0):
    if x is None or x == "" or x in ("-.--", ".---"):
        return float(default)
    try:
        return float(x)
    except (ValueError, TypeError):
        return float(default)


def _ip_to_outs(ip):
    """6.1 IP -> 19 outs; 6.2 IP -> 20 outs."""
    if ip is None:
        return 0
    try:
        s = str(ip)
        whole, _, frac = s.partition(".")
        outs = int(whole or 0) * 3
        if frac:
            outs += int(frac[:1])
        return outs
    except Exception:
        return 0


def _stream_pitcher_apps(box_path: Path):
    """Yield one record per (pitcher, game) — every pitcher who appeared.

    is_starter is set by checking if this pitcher is FIRST in the team's
    `pitchers` list (the boxscore stores pitcher order under teams[side].pitchers).
    """
    with box_path.open("rb") as f:
        for gpk, game in ijson.kvitems(f, ""):
            teams = (game.get("liveData", {}) or {}).get("boxscore", {}).get("teams") or {}
            if not teams:
                teams = game.get("teams") or {}
            for side in ("home", "away"):
                t = teams.get(side, {}) or {}
                team_id_raw = (t.get("team") or {}).get("id")
                if team_id_raw is None:
                    continue
                team_id = int(team_id_raw)
                pitcher_order = t.get("pitchers") or []  # list of personIds, SP first
                first_pid = (str(pitcher_order[0]) if pitcher_order else None)
                pl = t.get("players") or {}
                for _, p in pl.items():
                    pst = ((p.get("stats") or {}).get("pitching") or {})
                    if not pst:
                        continue
                    person = p.get("person") or {}
                    pid = person.get("id")
                    if pid is None:
                        continue
                    pid = int(pid)
                    yield {
                        "gamePk": int(gpk),
                        "team_id": team_id,
                        "pitcher_id": pid,
                        "is_starter": (str(pid) == first_pid),
                        "outs": _ip_to_outs(pst.get("inningsPitched")),
                        "bf": int(_to_float(pst.get("battersFaced"))),
                        "k": int(_to_float(pst.get("strikeOuts"))),
                        "bb": int(_to_float(pst.get("baseOnBalls"))),
                        "er": int(_to_float(pst.get("earnedRuns"))),
                        "pitches": int(_to_float(pst.get("numberOfPitches")
                                                    or pst.get("pitchesThrown"))),
                        "saves": int(_to_float(pst.get("saves"))),
                        "holds": int(_to_float(pst.get("holds"))),
                        "blown": int(_to_float(pst.get("blownSaves"))),
                        "games_finished": int(_to_float(pst.get("gamesFinished"))),
                        "inh_runners": int(_to_float(pst.get("inheritedRunners"))),
                    }


def _compute_team_features(pa: pd.DataFrame, tg: pd.DataFrame) -> pd.DataFrame:
    """For each team-game, compute the deep bullpen features.

    pa: long pitcher-appearance table with `game_date` joined.
    tg: team-game frame (gamePk, team_id, game_date).

    Strategy:
      - sort pa by (team_id, game_date), and tg likewise
      - for each (team_id, game_date) in tg, scan pa rows for THIS team with
        game_date strictly before — windowed.
      - aggregate the per-pitcher prior stats into team-level features

    Implementation: for each team, walk chronologically and maintain a small
    rolling window of pitcher appearances. ~20-100 entries per team-game,
    ~38K team-games total — runs in seconds.
    """
    pa = pa.sort_values(["team_id", "game_date", "gamePk"]).reset_index(drop=True)
    tg = tg.sort_values(["team_id", "game_date", "gamePk"]).reset_index(drop=True)
    out_rows = []
    pa_by_team = {tid: g.reset_index(drop=True)
                    for tid, g in pa.groupby("team_id")}

    for tid, tg_sub in tg.groupby("team_id"):
        pa_team = pa_by_team.get(tid)
        if pa_team is None or len(pa_team) == 0:
            for _, r in tg_sub.iterrows():
                out_rows.append({"gamePk": int(r["gamePk"]),
                                   "team_id": int(tid)})
            continue
        dates = pa_team["game_date"].values
        for _, r in tg_sub.iterrows():
            gd = r["game_date"]
            gd_use = gd - pd.Timedelta(days=WIN_USE_DAYS)
            gd_role = gd - pd.Timedelta(days=WIN_ROLE_DAYS)
            # USE window: appearances in [gd-21d, gd)
            mask_use = (dates >= gd_use.to_numpy()) & (dates < gd.to_numpy())
            win_use = pa_team[mask_use]
            # ROLE window: appearances in [gd-30d, gd)
            mask_role = (dates >= gd_role.to_numpy()) & (dates < gd.to_numpy())
            win_role = pa_team[mask_role]
            # Reliever appearances only for top-3 / closer / setup
            win_use_rel = win_use[~win_use["is_starter"]]
            win_role_rel = win_role[~win_role["is_starter"]]
            feat = _aggregate(win_use_rel, win_role_rel, pa_team, gd)
            feat["gamePk"] = int(r["gamePk"])
            feat["team_id"] = int(tid)
            out_rows.append(feat)
    return pd.DataFrame(out_rows)


def _aggregate(win_use_rel: pd.DataFrame, win_role_rel: pd.DataFrame,
                 pa_team: pd.DataFrame, gd: pd.Timestamp) -> dict:
    """One team-game's worth of features."""
    f: dict = {}

    # --- Top-3 most-used relievers in last 21d ---
    if len(win_use_rel) > 0:
        per_pid = win_use_rel.groupby("pitcher_id").agg(
            n_apps=("gamePk", "count"),
            outs=("outs", "sum"),
            er=("er", "sum"),
            k=("k", "sum"),
            bb=("bb", "sum"),
            bf=("bf", "sum"),
        ).sort_values("n_apps", ascending=False)
        top = per_pid.head(TOP_N)
        f["bp_top3_n_apps_l21d"] = float(top["n_apps"].sum())
        f["bp_top3_outs_l21d"]   = float(top["outs"].sum())
        f["bp_top3_era_l21d"]    = (top["er"].sum() * 27.0 / top["outs"].sum()
                                       if top["outs"].sum() > 0 else np.nan)
        bf = top["bf"].sum()
        f["bp_top3_kbb_per_bf_l21d"] = ((top["k"].sum() - top["bb"].sum()) / bf
                                            if bf > 0 else np.nan)
    else:
        f["bp_top3_n_apps_l21d"] = 0.0
        f["bp_top3_outs_l21d"] = 0.0
        f["bp_top3_era_l21d"] = np.nan
        f["bp_top3_kbb_per_bf_l21d"] = np.nan

    # --- Closer (most saves last 30d, ties → most gamesFinished) ---
    closer_pid = None
    if len(win_role_rel) > 0:
        cdf = win_role_rel.groupby("pitcher_id").agg(
            saves=("saves", "sum"),
            gf=("games_finished", "sum"),
            holds=("holds", "sum"),
        ).sort_values(["saves", "gf"], ascending=False)
        if cdf["saves"].iloc[0] > 0 or cdf["gf"].iloc[0] >= 3:
            closer_pid = int(cdf.index[0])

    # closer days_since + pitches in last outing
    if closer_pid is not None:
        prior = pa_team[(pa_team["pitcher_id"] == closer_pid)
                          & (pa_team["game_date"] < gd)]
        if len(prior) > 0:
            last = prior.iloc[-1]
            f["bp_closer_days_since"] = float(
                (gd - last["game_date"]).days)
            f["bp_closer_pitches_last"] = float(last["pitches"])
        else:
            f["bp_closer_days_since"] = np.nan
            f["bp_closer_pitches_last"] = np.nan
    else:
        f["bp_closer_days_since"] = np.nan
        f["bp_closer_pitches_last"] = np.nan

    # --- Top-2 setup arms (most holds, last 30d, excluding closer) ---
    setup_pids: list[int] = []
    if len(win_role_rel) > 0:
        sdf = (win_role_rel[win_role_rel["pitcher_id"] != closer_pid]
                 if closer_pid is not None else win_role_rel)
        if len(sdf) > 0:
            sdf_agg = sdf.groupby("pitcher_id").agg(
                holds=("holds", "sum")).sort_values("holds", ascending=False)
            setup_pids = [int(p) for p in sdf_agg.head(2).index
                            if sdf_agg.loc[p, "holds"] >= 1]

    setup_days = []
    for pid in setup_pids:
        prior = pa_team[(pa_team["pitcher_id"] == pid)
                          & (pa_team["game_date"] < gd)]
        if len(prior) > 0:
            setup_days.append((gd - prior.iloc[-1]["game_date"]).days)
    f["bp_top2_setup_days_min"] = (float(min(setup_days)) if setup_days
                                       else np.nan)

    # --- High-leverage arms available (>=1d rest, of closer + setup) ---
    hl_pids = ([closer_pid] if closer_pid is not None else []) + setup_pids
    avail = 0
    for pid in hl_pids:
        prior = pa_team[(pa_team["pitcher_id"] == pid)
                          & (pa_team["game_date"] < gd)]
        if len(prior) == 0:
            avail += 1   # never pitched → fresh
        else:
            d = (gd - prior.iloc[-1]["game_date"]).days
            if d >= 1:
                avail += 1
    f["bp_high_lev_arms_avail"] = float(avail)

    return f


def main() -> int:
    if not BOX_PATH.exists():
        print(f"ERROR: {BOX_PATH} not found", file=sys.stderr)
        return 1
    if not FEATURES_PATH.exists():
        print(f"ERROR: {FEATURES_PATH} not found", file=sys.stderr)
        return 1

    print(f"streaming {BOX_PATH} ({BOX_PATH.stat().st_size / 1e9:.1f} GB) ...",
            file=sys.stderr, flush=True)
    records = []
    for i, r in enumerate(_stream_pitcher_apps(BOX_PATH), 1):
        records.append(r)
        if i % 50000 == 0:
            print(f"  {i:,} pitcher rows", file=sys.stderr, flush=True)
    pa = pd.DataFrame(records)
    print(f"  total: {len(pa):,} pitcher rows", file=sys.stderr)

    # Join game_date from features.parquet
    feat = pd.read_parquet(FEATURES_PATH, columns=["gamePk", "team_id",
                                                       "game_date"])
    feat["gamePk"] = feat["gamePk"].astype(int)
    feat["team_id"] = feat["team_id"].astype(int)
    feat["game_date"] = pd.to_datetime(feat["game_date"])
    tg = feat.drop_duplicates(["gamePk", "team_id"])
    pa = pa.merge(tg, on=["gamePk", "team_id"], how="inner")
    print(f"  after join: {len(pa):,} rows (dropped {len(records) - len(pa):,} "
            f"missing in features.parquet)", file=sys.stderr)

    print("  computing per-team-game features ...", file=sys.stderr)
    deep = _compute_team_features(pa, tg)
    print(f"  computed {len(deep):,} team-game rows", file=sys.stderr)

    # Join starter expected IP from pitcher_recency_features.parquet (if present)
    if SP_RECENCY_PATH.exists():
        spr = pd.read_parquet(SP_RECENCY_PATH)
        ip_cols = [c for c in spr.columns
                     if "ip" in c.lower() and ("l5" in c or "last5" in c or "avg" in c)]
        if ip_cols and {"gamePk", "team_id"}.issubset(spr.columns):
            spr = spr[["gamePk", "team_id", ip_cols[0]]].rename(
                columns={ip_cols[0]: "bp_sp_expected_ip_l5"})
            spr["gamePk"] = spr["gamePk"].astype(int)
            spr["team_id"] = spr["team_id"].astype(int)
            deep = deep.merge(spr, on=["gamePk", "team_id"], how="left")
            deep["bp_expected_workload"] = 9.0 - deep["bp_sp_expected_ip_l5"]
            print(f"  joined starter expected IP from {ip_cols[0]}",
                    file=sys.stderr)
        else:
            print(f"  pitcher_recency_features.parquet doesn't have an "
                    f"ip-l5 column; skipping SP→BP interaction features",
                    file=sys.stderr)
            deep["bp_sp_expected_ip_l5"] = np.nan
            deep["bp_expected_workload"] = np.nan
    else:
        print(f"  no pitcher_recency_features.parquet; "
                f"skipping SP→BP interaction features", file=sys.stderr)
        deep["bp_sp_expected_ip_l5"] = np.nan
        deep["bp_expected_workload"] = np.nan

    deep.to_parquet(OUT_PATH, index=False)
    print(f"\nwrote {OUT_PATH}: {OUT_PATH.stat().st_size / 1024:.1f} KB  "
            f"({len(deep):,} rows)", file=sys.stderr)

    # Distribution sanity check
    print("\ndeep-bullpen feature summary:", file=sys.stderr)
    for c in ["bp_top3_n_apps_l21d", "bp_top3_era_l21d",
                "bp_top3_kbb_per_bf_l21d", "bp_closer_days_since",
                "bp_closer_pitches_last", "bp_top2_setup_days_min",
                "bp_high_lev_arms_avail", "bp_sp_expected_ip_l5",
                "bp_expected_workload"]:
        if c not in deep.columns:
            continue
        s = pd.to_numeric(deep[c], errors="coerce")
        nn = s.notna().sum()
        print(f"  {c:30}  n={nn:>6}  mean={s.mean():.3f}  "
                f"med={s.median():.3f}  std={s.std():.3f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
