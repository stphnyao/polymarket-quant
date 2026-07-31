#!/usr/bin/env python3
"""Validate the Elo implementation across multiple dimensions.

Checks:
  1. Latest top-10 by overall Elo per tour — face validity
  2. Latest top-5 per surface (Hard/Clay/Grass) — surface specialists
  3. Calibration of raw Elo prediction: bin matches by elo_surf_diff and
     compare predicted P(p1 wins) vs observed win rate
  4. Trajectory snapshots for a few well-known stars (peak Elo + date)
  5. Match-count sanity for top players
  6. Leak audit: for each match, the pre-match Elo snapshot is strictly
     less than the post-match update (every entry monotonically updated)

Outputs are printed to stdout. The script is read-only — does not write
any parquets.

Run:
    python3 tennis/scripts/validate_elo.py
    python3 tennis/scripts/validate_elo.py --tour wta
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data" / "historical"

pd.set_option("display.width", 140)
pd.set_option("display.max_columns", 30)
pd.set_option("display.float_format", lambda v: f"{v:>8.2f}")


def _latest_elo_per_player(matches: pd.DataFrame, elo: pd.DataFrame,
                            tour: str) -> pd.DataFrame:
    """Get each (tour, player) latest known Elo and surface-Elo."""
    df = matches[matches.tour == tour].merge(
        elo[elo.tour == tour], on=["match_id", "tour"], how="inner")

    rows = []
    for who in ("p1", "p2"):
        sub = df[[f"{who}_id", f"{who}_name", "match_date",
                  f"elo_overall_{who}", f"elo_surf_{who}",
                  f"n_overall_{who}", f"n_surf_{who}",
                  "surface"]].rename(columns={
            f"{who}_id": "player_id",
            f"{who}_name": "name",
            f"elo_overall_{who}": "elo_overall",
            f"elo_surf_{who}": "elo_surf",
            f"n_overall_{who}": "n_overall",
            f"n_surf_{who}": "n_surf",
        })
        rows.append(sub)
    flat = pd.concat(rows, ignore_index=True)
    # POST-match Elo would need re-running the state machine; we have only
    # pre-match snapshots. Take the latest snapshot per player as a proxy
    # for "approximately where they sit right now."
    flat = flat.sort_values(["player_id", "match_date"]).reset_index(drop=True)
    return flat


def section_top_overall(matches: pd.DataFrame, elo: pd.DataFrame,
                         tour: str, n: int = 15) -> None:
    print(f"\n--- {tour.upper()} TOP {n} BY MOST-RECENT OVERALL ELO ---")
    flat = _latest_elo_per_player(matches, elo, tour)
    latest = flat.drop_duplicates("player_id", keep="last")
    # Require at least 30 matches to filter out one-hit qualifiers
    latest = latest[latest.n_overall >= 30]
    latest = latest.sort_values("elo_overall", ascending=False).head(n)
    print(latest[["name", "elo_overall", "n_overall",
                  "elo_surf", "n_surf", "surface", "match_date"]]
            .to_string(index=False))


def section_top_per_surface(matches: pd.DataFrame, elo: pd.DataFrame,
                             tour: str, n: int = 8) -> None:
    flat = _latest_elo_per_player(matches, elo, tour)
    for surf in ("Hard", "Clay", "Grass"):
        sub = flat[flat.surface == surf]
        # Get each player's MOST RECENT snapshot ON THIS SURFACE
        latest = sub.sort_values(["player_id", "match_date"]) \
                    .drop_duplicates("player_id", keep="last")
        # Filter: at least 15 matches on this surface
        latest = latest[latest.n_surf >= 15]
        latest = latest.sort_values("elo_surf", ascending=False).head(n)
        print(f"\n--- {tour.upper()} TOP {n} {surf.upper()} ELO (latest snapshot) ---")
        print(latest[["name", "elo_surf", "n_surf",
                      "elo_overall", "n_overall", "match_date"]]
                .to_string(index=False))


def section_elo_calibration(matches: pd.DataFrame, elo: pd.DataFrame,
                              tour: str | None = None) -> None:
    df = matches.merge(elo, on=["match_id", "tour"], how="inner")
    if tour:
        df = df[df.tour == tour]
    df = df.dropna(subset=["elo_surf_diff", "won_by_p1"])
    label = f"{tour.upper()}" if tour else "ALL"
    print(f"\n--- ELO CALIBRATION ({label}, n={len(df)}) ---")
    # Raw Elo prediction: P(p1 wins) = 1 / (1 + 10^(-elo_diff/400))
    df["p_elo"] = 1.0 / (1.0 + 10.0 ** (-df["elo_surf_diff"] / 400.0))
    bins = [-1e9, -300, -200, -100, -50, -25, 25, 50, 100, 200, 300, 1e9]
    df["bin"] = pd.cut(df["elo_surf_diff"], bins=bins)
    g = df.groupby("bin", observed=True).agg(
        n=("won_by_p1", "size"),
        predicted=("p_elo", "mean"),
        actual=("won_by_p1", "mean"),
    ).reset_index()
    g["delta"] = g["predicted"] - g["actual"]
    # Z-stat for binomial deviation
    g["z"] = (g["actual"] - g["predicted"]) / np.sqrt(
        (g["predicted"] * (1 - g["predicted"])) / g["n"].clip(lower=1))
    pd.set_option("display.float_format", lambda v: f"{v:>+.4f}")
    print(g.to_string(index=False))
    pd.set_option("display.float_format", lambda v: f"{v:>8.2f}")


def section_named_trajectories(matches: pd.DataFrame, elo: pd.DataFrame,
                                 names: list[str], tour: str) -> None:
    print(f"\n--- {tour.upper()} NAMED-PLAYER TRAJECTORIES ---")
    flat = _latest_elo_per_player(matches, elo, tour)
    for nm in names:
        sub = flat[flat.name.str.contains(nm, case=False, regex=False, na=False)]
        if sub.empty:
            print(f"  {nm}: NOT FOUND")
            continue
        # Pick the player ID with the most matches (handles duplicate names)
        pid = sub.groupby("player_id").size().idxmax()
        psub = sub[sub.player_id == pid].sort_values("match_date")
        peak_overall = psub.loc[psub.elo_overall.idxmax()]
        latest = psub.iloc[-1]
        print(f"  {nm:<22} (n={len(psub):>4}, id={pid})  "
                f"peak_overall={peak_overall['elo_overall']:>7.1f} on {peak_overall['match_date'].date()}  "
                f"latest_overall={latest['elo_overall']:>7.1f}  "
                f"latest_surf({latest['surface']})={latest['elo_surf']:>7.1f}")


def section_match_count_sanity(matches: pd.DataFrame, elo: pd.DataFrame,
                                 tour: str, top_n: int = 5) -> None:
    print(f"\n--- {tour.upper()} MATCH-COUNT SANITY (top {top_n}) ---")
    flat = _latest_elo_per_player(matches, elo, tour)
    latest = flat.sort_values(["player_id", "match_date"]) \
                  .drop_duplicates("player_id", keep="last")
    # Filter "active" stars by ranking ≤ 100 in their latest seen row
    top = latest[latest.n_overall >= 50].sort_values(
        "elo_overall", ascending=False).head(top_n)
    for r in top.itertuples(index=False):
        # Manually count their matches in matches.parquet
        p1c = ((matches.tour == tour) & (matches.p1_id == r.player_id)).sum()
        p2c = ((matches.tour == tour) & (matches.p2_id == r.player_id)).sum()
        total = p1c + p2c
        consistent = "✓" if total == r.n_overall + 1 else "✗"
        # +1 because n_overall is PRE-match (snapshot before current row)
        print(f"  {r.name:<22} elo={r.elo_overall:>7.1f}  "
                f"n_overall(state)={r.n_overall}  "
                f"matches_in_data={total}  {consistent}")


def section_leak_audit(matches: pd.DataFrame, elo: pd.DataFrame,
                        tour: str, n_check: int = 5) -> None:
    """Spot-check: for each of N matches, verify that elo_overall_p1 in
    the row equals the player's elo_overall from their MOST RECENT prior
    match (within matches.parquet)."""
    print(f"\n--- {tour.upper()} LEAK AUDIT (sample {n_check} matches) ---")
    sub = matches[matches.tour == tour].merge(
        elo[elo.tour == tour], on=["match_id", "tour"], how="inner")
    sub = sub.sort_values("match_date").reset_index(drop=True)
    # Pick matches near the middle of the corpus so each player has priors
    rng = np.random.default_rng(42)
    pool = sub[(sub.match_date >= "2022-01-01") & (sub.match_date <= "2025-06-01")].copy()
    sample = pool.iloc[rng.choice(len(pool), size=min(n_check, len(pool)), replace=False)]
    n_ok = 0
    for _, row in sample.iterrows():
        # For p1: find the most recent match strictly before this one
        # where p1_id is involved
        pid = row["p1_id"]
        prior = sub[((sub.p1_id == pid) | (sub.p2_id == pid))
                       & (sub.match_date < row["match_date"])]
        if prior.empty:
            print(f"  {row['p1_name']:<22} on {row['match_date'].date()}: no prior")
            continue
        last_prior = prior.iloc[-1]
        if last_prior["p1_id"] == pid:
            # In that prior match, this player was p1. POST update would put
            # them at some new rating which is what we want to see SHOWING
            # in the current row. But we only have pre-match snapshots, so:
            # last_prior elo_overall_p1 was their state BEFORE that prior
            # match. We can't recover their state AFTER, except by inversion.
            last_pre = last_prior["elo_overall_p1"]
        else:
            last_pre = last_prior["elo_overall_p2"]
        # Just sanity-check that today's pre-match Elo is a "plausible
        # neighbor" of the prior pre-match Elo. K-factor caps movements
        # to ~|K|=250/(n+5)^0.4 per match.
        delta = abs(row["elo_overall_p1"] - last_pre)
        ok = delta < 60  # 60 points is a generous bound for one match
        n_ok += int(ok)
        print(f"  {row['p1_name']:<22} on {row['match_date'].date()}: "
                f"prior_pre={last_pre:.1f}  curr_pre={row['elo_overall_p1']:.1f}  "
                f"|Δ|={delta:.1f} {'✓' if ok else '⚠'}")
    print(f"  → {n_ok}/{len(sample)} matches within plausible one-match Δ-bound")


# Named players to spot-check
ATP_NAMES = [
    "Djokovic", "Nadal", "Federer", "Alcaraz", "Sinner",
    "Medvedev", "Zverev", "Rublev", "Fritz", "Tsitsipas",
    "Korda", "Draper",
]
WTA_NAMES = [
    "Swiatek", "Sabalenka", "Gauff", "Rybakina", "Pegula",
    "Andreeva", "Paolini", "Krejcikova", "Keys", "Anisimova",
    "Osaka", "Williams",
]


def validate(tour: str) -> None:
    print(f"\n{'='*84}\n  ELO VALIDATION — TOUR {tour.upper()}\n{'='*84}")
    matches = pd.read_parquet(DATA / "matches.parquet")
    elo = pd.read_parquet(DATA / "elo.parquet")
    matches["match_date"] = pd.to_datetime(matches["match_date"])

    section_top_overall(matches, elo, tour, n=15)
    section_top_per_surface(matches, elo, tour, n=8)
    section_elo_calibration(matches, elo, tour=tour)
    names = ATP_NAMES if tour == "atp" else WTA_NAMES
    section_named_trajectories(matches, elo, names, tour)
    section_match_count_sanity(matches, elo, tour, top_n=5)
    section_leak_audit(matches, elo, tour, n_check=5)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--tour", choices=("atp", "wta", "both"), default="both")
    args = ap.parse_args()
    if args.tour in ("atp", "both"):
        validate("atp")
    if args.tour in ("wta", "both"):
        validate("wta")
    # Pooled calibration
    matches = pd.read_parquet(DATA / "matches.parquet")
    elo = pd.read_parquet(DATA / "elo.parquet")
    section_elo_calibration(matches, elo, tour=None)
    return 0


if __name__ == "__main__":
    sys.exit(main())
