#!/usr/bin/env python3
"""Home-plate umpire features (leak-free).

Streams boxscores.json once, extracts per-game (HP_umpire_id, total K,
total BB, total BF). Builds a per-umpire chronological log; per game
attaches the HP umpire's PRE-GAME rolling 30-game K and BB rates.

Per public research, HP umpires shift K rate by 10-20% (some "high-zone"
umps run K rates 0.05+ higher than league avg). Pre-game ump assignment
is announced via MLB API.

Output: mlb/data/historical/umpire_features.parquet
        per (gamePk):
          hp_ump_id
          hp_ump_k_per_bf_l30      — last-30-game ump K rate (strictly prior)
          hp_ump_bb_per_bf_l30
          hp_ump_n_prior_games     — sample size (capped at 30)

Run:
    python3 mlb/scripts/build_umpire_features.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import ijson
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data" / "historical"
BOX_PATH = DATA / "boxscores.json"
OUT_PATH = DATA / "umpire_features.parquet"


def _to_int(x, default=0):
    if x is None:
        return default
    try:
        return int(x)
    except (TypeError, ValueError):
        return default


def _ump_lines(boxscores_iter):
    """Yield one record per game with HP umpire + total K/BB/BF."""
    for pk, v in boxscores_iter:
        if not v or "teams" not in v:
            continue
        # Find the home-plate umpire
        hp_id = None
        for off in (v.get("officials") or []):
            if (off.get("officialType") or "") == "Home Plate":
                hp_id = (off.get("official") or {}).get("id")
                break
        if hp_id is None:
            continue
        # Aggregate K, BB, BF across both teams
        total_k = 0
        total_bb = 0
        total_bf = 0
        valid = True
        for side in ("home", "away"):
            t = v["teams"].get(side) or {}
            stats = t.get("teamStats") or {}
            # Use pitching team stats (K and BB allowed = batters' K and BB)
            pit = stats.get("pitching") or {}
            k = _to_int(pit.get("strikeOuts"))
            bb = _to_int(pit.get("baseOnBalls"))
            bf = _to_int(pit.get("battersFaced"))
            if bf == 0:
                valid = False
                break
            total_k += k
            total_bb += bb
            total_bf += bf
        if not valid or total_bf == 0:
            continue
        yield {
            "gamePk": int(pk),
            "hp_ump_id": int(hp_id),
            "g_k": total_k,
            "g_bb": total_bb,
            "g_bf": total_bf,
        }


def main() -> int:
    if not BOX_PATH.exists():
        print(f"ERROR: {BOX_PATH} not found", file=sys.stderr)
        return 1

    print(f"streaming {BOX_PATH} ({BOX_PATH.stat().st_size / 1e9:.1f} GB) ...",
          file=sys.stderr, flush=True)
    rows = []
    n = 0
    with BOX_PATH.open("rb") as f:
        for r in _ump_lines(ijson.kvitems(f, "")):
            rows.append(r)
            n += 1
            if n % 5000 == 0:
                print(f"  {n} games", file=sys.stderr, flush=True)
    print(f"  {n} total game-ump rows", file=sys.stderr)

    ul = pd.DataFrame(rows)

    # Attach game_date from features.parquet (single source of truth)
    feat = pd.read_parquet(DATA / "features.parquet")
    dates = feat[["gamePk", "game_date"]].drop_duplicates()
    ul = ul.merge(dates, on="gamePk", how="inner")
    ul = ul.sort_values(["hp_ump_id", "game_date", "gamePk"]).reset_index(drop=True)

    # Per-umpire rolling 30-game K and BB rate, STRICTLY BEFORE the current
    # game (shift(1) + rolling sum).
    g = ul.groupby("hp_ump_id")
    rolling_k_30 = g["g_k"].transform(
        lambda s: s.shift(1).rolling(window=30, min_periods=1).sum())
    rolling_bb_30 = g["g_bb"].transform(
        lambda s: s.shift(1).rolling(window=30, min_periods=1).sum())
    rolling_bf_30 = g["g_bf"].transform(
        lambda s: s.shift(1).rolling(window=30, min_periods=1).sum())
    ul["hp_ump_k_per_bf_l30"] = rolling_k_30 / rolling_bf_30.replace(0, pd.NA)
    ul["hp_ump_bb_per_bf_l30"] = rolling_bb_30 / rolling_bf_30.replace(0, pd.NA)
    ul["hp_ump_n_prior_games"] = g.cumcount()  # 0 for ump's first game

    # Coerce to float64 (parquet-safe)
    for c in ("hp_ump_k_per_bf_l30", "hp_ump_bb_per_bf_l30"):
        ul[c] = pd.to_numeric(ul[c], errors="coerce").astype("float64")

    keep = ["gamePk", "hp_ump_id",
            "hp_ump_k_per_bf_l30", "hp_ump_bb_per_bf_l30",
            "hp_ump_n_prior_games"]
    out = ul[keep].copy()
    out.to_parquet(OUT_PATH, index=False)
    print(f"\nwrote {OUT_PATH}: {len(out)} rows  "
          f"({OUT_PATH.stat().st_size/1024:.1f} KB)", file=sys.stderr)

    # Sanity: distribution of ump K rates
    fil = ul[ul["hp_ump_n_prior_games"] >= 30].copy()
    print(f"\nump K rate (n_prior >= 30): "
          f"mean={fil['hp_ump_k_per_bf_l30'].mean():.3f}  "
          f"std={fil['hp_ump_k_per_bf_l30'].std():.4f}", file=sys.stderr)
    print(f"  range: [{fil['hp_ump_k_per_bf_l30'].min():.3f}, "
          f"{fil['hp_ump_k_per_bf_l30'].max():.3f}]", file=sys.stderr)
    # Top + bottom 5 umps by latest rolling K rate
    final = (ul.sort_values(["hp_ump_id", "game_date"])
              .groupby("hp_ump_id")
              .tail(1).copy())
    final = final[final["hp_ump_n_prior_games"] >= 100]
    final = final.sort_values("hp_ump_k_per_bf_l30", ascending=False)
    print("\nTop 5 high-K umps (latest, n_prior>=100):", file=sys.stderr)
    print(final.head(5)[["hp_ump_id", "hp_ump_k_per_bf_l30",
                          "hp_ump_n_prior_games"]].to_string(index=False),
          file=sys.stderr)
    print("\nBottom 5 low-K umps:", file=sys.stderr)
    print(final.tail(5)[["hp_ump_id", "hp_ump_k_per_bf_l30",
                          "hp_ump_n_prior_games"]].to_string(index=False),
          file=sys.stderr)
    return 0


def add_umpire_features(df: pd.DataFrame) -> pd.DataFrame:
    if not OUT_PATH.exists():
        out = df.copy()
        for c in ("hp_ump_id", "hp_ump_k_per_bf_l30", "hp_ump_bb_per_bf_l30",
                  "hp_ump_n_prior_games"):
            out[c] = float("nan")
        return out
    uf = pd.read_parquet(OUT_PATH)
    return df.merge(uf, on="gamePk", how="left")


if __name__ == "__main__":
    sys.exit(main())
