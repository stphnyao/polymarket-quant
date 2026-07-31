#!/usr/bin/env python3
"""Build walk-forward starter career features for LoL series.

Inputs:
    data/historical/oe_games.parquet  (raw OE 12-row-per-game schema)
    data/historical/series.parquet    (canonical series + starters)

Output:
    data/historical/lol_player_career_features.parquet

For each series, each starter is represented by that player's career
averages from games strictly before the series start. The team feature is
the mean of the five starter career means, with diagnostic resolved-count
columns kept out of the deployed feature list.
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data" / "historical"
LOG_PATH = DATA / "build_player_career.log"

BASE_METRICS = [
    "dpm",
    "vspm",
    "earnedgoldshare",
    "golddiffat15",
    "xpdiffat15",
    "kp",
]

OUTPUT_COLUMNS = [
    "series_id",
    "a_career_dpm_mean",
    "b_career_dpm_mean",
    "diff_career_dpm",
    "a_career_vspm_mean",
    "b_career_vspm_mean",
    "diff_career_vspm",
    "a_career_earnedgoldshare_mean",
    "b_career_earnedgoldshare_mean",
    "diff_career_earnedgoldshare",
    "a_career_golddiffat15_mean",
    "b_career_golddiffat15_mean",
    "diff_career_golddiffat15",
    "a_career_xpdiffat15_mean",
    "b_career_xpdiffat15_mean",
    "diff_career_xpdiffat15",
    "a_career_kp_mean",
    "b_career_kp_mean",
    "diff_career_kp",
    "a_starters_n_games_min",
    "b_starters_n_games_min",
    "a_starters_n_games_mean",
    "b_starters_n_games_mean",
    "a_n_resolved",
    "b_n_resolved",
]


@dataclass
class PlayerHistory:
    dates: np.ndarray
    sums: dict[str, np.ndarray]
    counts: dict[str, np.ndarray]


def log(msg: str) -> None:
    line = f"{datetime.now(timezone.utc).isoformat(timespec='seconds')} {msg}"
    print(line, flush=True)
    with LOG_PATH.open("a") as f:
        f.write(line + "\n")


def _valid_player_id(s: pd.Series) -> pd.Series:
    text = s.fillna("").astype(str)
    return (text != "") & (text != "nan")


def load_player_rows(oe_path: Path) -> pd.DataFrame:
    cols = [
        "date", "datacompleteness", "position", "playerid",
        "dpm", "vspm", "earnedgoldshare", "golddiffat15", "xpdiffat15",
        "kills", "assists", "teamkills",
    ]
    raw = pd.read_parquet(oe_path, columns=cols)
    players = raw[raw["position"] != "team"].copy()
    players = players[_valid_player_id(players["playerid"])]
    players["date"] = pd.to_datetime(players["date"], errors="coerce")
    players = players.dropna(subset=["date"])
    if "datacompleteness" in players.columns:
        players = players[
            players["datacompleteness"].isin(["complete", "partial"])
        ].copy()

    numeric = [
        "dpm", "vspm", "earnedgoldshare", "golddiffat15", "xpdiffat15",
        "kills", "assists", "teamkills",
    ]
    for col in numeric:
        players[col] = pd.to_numeric(players[col], errors="coerce")
    players["kp"] = np.where(
        players["teamkills"] > 0,
        (players["kills"] + players["assists"]) / players["teamkills"],
        np.nan,
    )
    return players[["date", "playerid"] + BASE_METRICS].sort_values("date")


def build_histories(players: pd.DataFrame) -> dict[str, PlayerHistory]:
    histories: dict[str, PlayerHistory] = {}
    for pid, g in players.groupby("playerid", sort=False):
        g = g.sort_values("date")
        dates = g["date"].to_numpy("datetime64[ns]")
        sums: dict[str, np.ndarray] = {}
        counts: dict[str, np.ndarray] = {}
        for metric in BASE_METRICS:
            vals = g[metric].to_numpy(float)
            ok = np.isfinite(vals)
            sums[metric] = np.cumsum(np.where(ok, vals, 0.0))
            counts[metric] = np.cumsum(ok.astype(int))
        histories[str(pid)] = PlayerHistory(dates=dates, sums=sums,
                                            counts=counts)
    return histories


def player_snapshot(histories: dict[str, PlayerHistory],
                    player_id: str,
                    before: np.datetime64) -> tuple[dict[str, float], int]:
    hist = histories.get(str(player_id))
    if hist is None:
        return {m: np.nan for m in BASE_METRICS}, 0
    pos = int(np.searchsorted(hist.dates, before, side="left"))
    if pos <= 0:
        return {m: np.nan for m in BASE_METRICS}, 0

    means: dict[str, float] = {}
    n_games = int(hist.counts["dpm"][pos - 1])
    for metric in BASE_METRICS:
        cnt = int(hist.counts[metric][pos - 1])
        means[metric] = (
            float(hist.sums[metric][pos - 1] / cnt) if cnt > 0 else np.nan
        )
    return means, n_games


def _nanmean(vals: list[float]) -> float:
    arr = np.asarray(vals, dtype=float)
    arr = arr[np.isfinite(arr)]
    return float(arr.mean()) if len(arr) else np.nan


def side_features(histories: dict[str, PlayerHistory],
                  starters: list[str],
                  before: np.datetime64,
                  prefix: str) -> dict[str, float]:
    snapshots = []
    n_games = []
    for pid in starters:
        means, n = player_snapshot(histories, str(pid), before)
        snapshots.append(means)
        if n > 0:
            n_games.append(n)

    out: dict[str, float] = {}
    for metric in BASE_METRICS:
        out[f"{prefix}_career_{metric}_mean"] = _nanmean(
            [s[metric] for s in snapshots])
    out[f"{prefix}_starters_n_games_min"] = (
        float(min(n_games)) if n_games else np.nan
    )
    out[f"{prefix}_starters_n_games_mean"] = (
        float(np.mean(n_games)) if n_games else np.nan
    )
    out[f"{prefix}_n_resolved"] = len(n_games)
    return out


def build_features(series: pd.DataFrame,
                   histories: dict[str, PlayerHistory]) -> pd.DataFrame:
    rows: list[dict] = []
    series = series.sort_values("date").reset_index(drop=True)
    for _, sr in series.iterrows():
        before = np.datetime64(pd.Timestamp(sr["date"]).to_datetime64(), "ns")
        a = side_features(histories, list(sr["starters_a"]), before, "a")
        b = side_features(histories, list(sr["starters_b"]), before, "b")
        row = {"series_id": sr["series_id"], **a, **b}
        for metric in BASE_METRICS:
            row[f"diff_career_{metric}"] = (
                row[f"a_career_{metric}_mean"]
                - row[f"b_career_{metric}_mean"]
            )
        rows.append(row)
    return pd.DataFrame(rows)[OUTPUT_COLUMNS]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--oe", type=Path, default=DATA / "oe_games.parquet")
    ap.add_argument("--series", type=Path, default=DATA / "series.parquet")
    ap.add_argument("--out", type=Path,
                    default=DATA / "lol_player_career_features.parquet")
    args = ap.parse_args()

    log("=== build_player_career_features START ===")
    series = pd.read_parquet(args.series)
    series["date"] = pd.to_datetime(series["date"])
    log(f"loaded series={len(series):,} from {args.series}")

    players = load_player_rows(args.oe)
    log(f"loaded player-game rows={len(players):,} from {args.oe}")
    histories = build_histories(players)
    log(f"built histories for {len(histories):,} players")

    feat = build_features(series, histories)
    resolved = int((feat["a_n_resolved"].eq(5)
                    & feat["b_n_resolved"].eq(5)).sum())
    log(f"full 5v5 resolved rows: {resolved:,}/{len(feat):,}")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    feat.to_parquet(args.out, index=False)
    log(f"wrote {args.out} ({args.out.stat().st_size / 1e6:.1f} MB)")

    recent = feat.merge(
        series[["series_id", "date", "league", "team_a_name", "team_b_name"]],
        on="series_id",
    ).sort_values("date").tail(3)
    log("sample recent player-career diffs:")
    for _, r in recent.iterrows():
        log(f"  {r.date.date()} {r.league} {r.team_a_name} vs {r.team_b_name}: "
            f"dpm_diff={r.diff_career_dpm:+.1f} "
            f"kp_diff={r.diff_career_kp:+.3f} "
            f"resolved=({int(r.a_n_resolved)},{int(r.b_n_resolved)})")
    log("=== build_player_career_features DONE ===")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
