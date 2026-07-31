#!/usr/bin/env python3
"""Per-game injury-aware lineup features for WNBA.

Reads each game's `injuries` blob from the cached ESPN summary (which
reflects the team's injury status AS OF that game — leak-free for
predicting the game's outcome).

For each (game, team), computes:
  injured_rapm_out     Σ RAPM of players in status=Out (definitive absences)
  injured_n_out        count of Out players
  injured_rapm_dtd     Σ RAPM × 0.5 of Day-To-Day players (50% prob proxy)
  rapm_lineup_available  rapm_lineup_impact minus the expected impact of
                          OUT players (proj_min × RAPM contribution removed)
  rapm_lineup_available_diff  team - opp

Opp-side mirror + diffs.

Output: data/historical/injury_features.parquet
Keyed by (gamePk, team_id, is_home).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data" / "historical"
SUM_PATH = DATA / "espn_summaries.json"
GAMES_PATH = DATA / "games.parquet"
LINEUP_PATH = DATA / "rapm_lineup.parquet"
OUT_PATH = DATA / "injury_features.parquet"

GAME_MIN = 40


def _load_vintage_lookups() -> dict[int, dict[str, float]]:
    """Mirror of build_rapm_lineup._load_vintage_lookups but local for
    independence (so this module doesn't have a cross-script import)."""
    out: dict[int, dict[str, float]] = {}
    for sy in range(2019, 2027):
        path = DATA / f"rapm_{sy}.parquet"
        if path.exists():
            d = pd.read_parquet(path)
            out[sy] = dict(zip(d["player_id"].astype(str),
                                       d["rapm"].astype(float)))
    return out


def _monthly_vintage(season: int, month: int) -> dict[str, float] | None:
    path = DATA / f"rapm_{season}_{month:02d}.parquet"
    if path.exists():
        d = pd.read_parquet(path)
        return dict(zip(d["player_id"].astype(str),
                                d["rapm"].astype(float)))
    return None


def _rapm_for(player_id: str, season: int, month: int,
                  season_vintages: dict, monthly_cache: dict) -> float:
    """Look up player RAPM using the same vintage rule as
    build_rapm_lineup: prefer monthly when available, else season vintage."""
    key = (season, month)
    if key not in monthly_cache:
        monthly_cache[key] = _monthly_vintage(season, month)
    mv = monthly_cache[key]
    if mv and player_id in mv:
        return mv[player_id]
    sv = season_vintages.get(season)
    if sv and player_id in sv:
        return sv[player_id]
    return 0.0


def _player_proj_min_lookup(plog_path: Path) -> dict:
    """Build a (gid, pid) → proj_min lookup from the same plog logic as
    build_rapm_lineup. Re-build inline so this module is independent."""
    sm = json.loads(SUM_PATH.read_text())
    rows = []
    for gid, data in sm.items():
        if not data: continue
        hdr = data.get("header") or {}
        comp = (hdr.get("competitions") or [{}])[0]
        date_iso = comp.get("date") or comp.get("startDate")
        date_key = (date_iso or "")[:10]
        if not date_key: continue
        bp = (data.get("boxscore") or {}).get("players", []) or []
        for tb in bp:
            tid = (tb.get("team") or {}).get("id")
            for sg in tb.get("statistics", []) or []:
                keys = sg.get("keys") or []
                if "minutes" not in keys: continue
                midx = keys.index("minutes")
                for ath in sg.get("athletes") or []:
                    a = ath.get("athlete") or {}
                    pid = a.get("id")
                    if not pid: continue
                    stats = ath.get("stats") or []
                    try:
                        mins = float(stats[midx])
                    except (ValueError, TypeError, IndexError):
                        mins = 0.0
                    dnp = bool(ath.get("didNotPlay")) or (mins == 0)
                    rows.append({"gid": str(gid), "date": date_key,
                                       "team_id": str(tid), "player_id": str(pid),
                                       "min": mins, "dnp": int(dnp)})
    plog = pd.DataFrame(rows)
    plog["date"] = pd.to_datetime(plog["date"])
    plog = plog.sort_values(["player_id", "date", "gid"]).reset_index(drop=True)
    # Leak-free rolling: shift(1) before rolling
    plog["proj_min"] = (
        plog.groupby("player_id")["min"]
            .transform(lambda s: s.shift(1).rolling(10, min_periods=1).mean())
    ).fillna(0.0)
    return dict(zip(zip(plog["gid"], plog["player_id"]),
                            plog["proj_min"]))


def main() -> int:
    print("loading vintage RAPM ...", file=sys.stderr)
    vintages = _load_vintage_lookups()
    if not vintages:
        raise SystemExit("no RAPM vintages — run build_all_rapm.sh first")

    print("loading espn summaries ...", file=sys.stderr)
    sm = json.loads(SUM_PATH.read_text())
    print(f"  {len(sm)} games", file=sys.stderr)

    print("building proj_min lookup ...", file=sys.stderr)
    proj_min = _player_proj_min_lookup(SUM_PATH)
    print(f"  {len(proj_min)} (gid, pid) entries", file=sys.stderr)

    print("scanning injuries ...", file=sys.stderr)
    monthly_cache: dict = {}
    rows = []
    for gid, data in sm.items():
        if not data: continue
        hdr = data.get("header") or {}
        comp = (hdr.get("competitions") or [{}])[0]
        date_iso = comp.get("date") or comp.get("startDate")
        date_key = (date_iso or "")[:10]
        if not date_key: continue
        d = pd.to_datetime(date_key)
        season, month = int(d.year), int(d.month)
        for team_inj in (data.get("injuries") or []):
            tid = str((team_inj.get("team") or {}).get("id") or "")
            if not tid: continue
            inj_list = team_inj.get("injuries") or []
            rapm_out = 0.0
            rapm_dtd = 0.0
            n_out = 0
            n_dtd = 0
            # Sum of (proj_min × RAPM) for OUT players — the contribution
            # that needs to be REMOVED from the team's lineup_impact.
            removed_impact = 0.0
            for item in inj_list:
                status = (item.get("status") or "").lower()
                ath = item.get("athlete") or {}
                pid = str(ath.get("id") or "")
                if not pid: continue
                rapm = _rapm_for(pid, season, month, vintages, monthly_cache)
                pm = proj_min.get((str(gid), pid), 0.0)
                if status == "out":
                    rapm_out += rapm
                    n_out += 1
                    removed_impact += pm * rapm
                elif "day" in status:   # day-to-day / GTD
                    rapm_dtd += 0.5 * rapm
                    n_dtd += 1
                    removed_impact += 0.5 * pm * rapm
            rows.append({
                "gid": str(gid), "team_id": tid,
                "injured_rapm_out": rapm_out,
                "injured_n_out": n_out,
                "injured_rapm_dtd": rapm_dtd,
                "injured_n_dtd": n_dtd,
                "injured_removed_impact": removed_impact,
            })

    inj_df = pd.DataFrame(rows)
    print(f"  injury rows: {len(inj_df):,}", file=sys.stderr)
    print(f"  mean injured_n_out: {inj_df.injured_n_out.mean():.2f}",
              file=sys.stderr)
    print(f"  mean injured_rapm_out: {inj_df.injured_rapm_out.mean():+.3f}  "
              f"(std {inj_df.injured_rapm_out.std():.3f})", file=sys.stderr)

    # Merge onto games + compute rapm_lineup_impact_available
    games = pd.read_parquet(GAMES_PATH)
    games["gid"] = games["gamePk"].astype(str)
    games["team_id"] = games["team_id"].astype(str)
    games["opp_id"] = games["opp_id"].astype(str)
    lineup = pd.read_parquet(LINEUP_PATH)
    lineup["gamePk"] = lineup["gamePk"].astype(str)
    lineup["team_id"] = lineup["team_id"].astype(str)

    base = games[["gamePk", "team_id", "opp_id", "is_home", "gid"]].copy()
    base = base.merge(inj_df, on=["gid", "team_id"], how="left")
    for c in ("injured_rapm_out", "injured_n_out", "injured_rapm_dtd",
                "injured_n_dtd", "injured_removed_impact"):
        base[c] = base[c].fillna(0.0)

    # Bring in original rapm_lineup_impact and compute "available" version
    base = base.merge(
        lineup[["gamePk", "team_id", "rapm_lineup_impact"]],
        on=["gamePk", "team_id"], how="left")
    base["rapm_lineup_impact"] = base["rapm_lineup_impact"].fillna(0.0)
    base["rapm_lineup_available"] = (
        base["rapm_lineup_impact"] - base["injured_removed_impact"] / GAME_MIN)

    # Opp mirror
    opp_view = base[["gid", "team_id",
                            "injured_rapm_out", "injured_n_out",
                            "injured_rapm_dtd", "rapm_lineup_available"]].rename(
        columns={
            "team_id": "opp_id",
            "injured_rapm_out": "opp_injured_rapm_out",
            "injured_n_out": "opp_injured_n_out",
            "injured_rapm_dtd": "opp_injured_rapm_dtd",
            "rapm_lineup_available": "opp_rapm_lineup_available",
        })
    out = base.merge(opp_view, on=["gid", "opp_id"], how="left")
    for c in ("opp_injured_rapm_out", "opp_injured_n_out",
                "opp_injured_rapm_dtd", "opp_rapm_lineup_available"):
        out[c] = out[c].fillna(0.0)
    out["rapm_lineup_available_diff"] = (
        out["rapm_lineup_available"] - out["opp_rapm_lineup_available"])
    out["injured_rapm_out_diff"] = (
        out["injured_rapm_out"] - out["opp_injured_rapm_out"])

    out = out.drop(columns=["gid", "opp_id", "rapm_lineup_impact"])
    out.to_parquet(OUT_PATH, index=False)
    print(f"\nwrote {OUT_PATH}: {len(out)} rows × {len(out.columns)} cols",
              file=sys.stderr)

    # Diagnostic
    out26 = out.merge(games[["gamePk", "team_id", "team_abbr", "game_date",
                                       "season"]].astype({"gamePk": str, "team_id": str}),
                              on=["gamePk", "team_id"], how="left")
    out26 = out26[out26.season == 2026]
    if len(out26) > 0:
        print(f"\n2026 injury impact preview (n={len(out26)} team-game rows):",
                  file=sys.stderr)
        for _, r in out26.sort_values("injured_rapm_out", ascending=False).head(6).iterrows():
            print(f"  {r['game_date'].date() if pd.notna(r['game_date']) else '???':<10}  "
                      f"{r['team_abbr']:<4}  injured_n_out={int(r['injured_n_out'])} "
                      f"rapm_out_sum={r['injured_rapm_out']:+.3f}  "
                      f"impact_removed={r['injured_removed_impact']:+.2f}  "
                      f"avail={r['rapm_lineup_available']:+.3f}",
                      file=sys.stderr)
    return 0


def add_injury_features(df: pd.DataFrame) -> pd.DataFrame:
    if not OUT_PATH.exists():
        out = df.copy()
        for c in ("injured_rapm_out", "injured_n_out", "injured_rapm_dtd",
                      "injured_n_dtd", "injured_removed_impact",
                      "rapm_lineup_available",
                      "opp_injured_rapm_out", "opp_injured_n_out",
                      "opp_injured_rapm_dtd", "opp_rapm_lineup_available",
                      "rapm_lineup_available_diff", "injured_rapm_out_diff"):
            out[c] = 0.0
        return out
    inj = pd.read_parquet(OUT_PATH)
    df = df.copy()
    df["gamePk"] = df["gamePk"].astype(str)
    df["team_id"] = df["team_id"].astype(str)
    inj["gamePk"] = inj["gamePk"].astype(str)
    inj["team_id"] = inj["team_id"].astype(str)
    out = df.merge(inj, on=["gamePk", "team_id", "is_home"], how="left")

    # Re-derive rapm_lineup_available on the fly. At build time, today's
    # games had rapm_lineup_impact=0 (no plog yet) so available also got
    # written as 0. After add_rapm_lineup_features carry-forwards the
    # lineup_impact, we can compute the up-to-date available value here.
    if "rapm_lineup_impact" in out.columns and "injured_removed_impact" in out.columns:
        out["rapm_lineup_available"] = (
            out["rapm_lineup_impact"].fillna(0)
            - out["injured_removed_impact"].fillna(0) / GAME_MIN)
        # Opp mirror — derive via self-merge on opp_id
        if "opp_id" in out.columns:
            opp_view = out[["gamePk", "team_id",
                                  "rapm_lineup_available"]].rename(columns={
                "team_id": "opp_id_match",
                "rapm_lineup_available": "_ff_opp_rapm_lineup_available",
            })
            out["opp_id"] = out["opp_id"].astype(str)
            opp_view["opp_id_match"] = opp_view["opp_id_match"].astype(str)
            out = out.merge(opp_view,
                                  left_on=["gamePk", "opp_id"],
                                  right_on=["gamePk", "opp_id_match"],
                                  how="left")
            mask = (out["opp_rapm_lineup_available"].isna()
                       | (out["opp_rapm_lineup_available"] == 0))
            out.loc[mask, "opp_rapm_lineup_available"] = (
                out.loc[mask, "_ff_opp_rapm_lineup_available"])
            out = out.drop(columns=["_ff_opp_rapm_lineup_available",
                                              "opp_id_match"], errors="ignore")
        out["rapm_lineup_available_diff"] = (
            out["rapm_lineup_available"].fillna(0)
            - out["opp_rapm_lineup_available"].fillna(0))
    return out


if __name__ == "__main__":
    sys.exit(main())
