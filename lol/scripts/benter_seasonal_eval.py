#!/usr/bin/env python3
"""First-pass Benter eval: Elo-alone vs PM market.

Joins Polymarket per-series events to our OE series_elo.parquet by
(date, team-name normalized). Computes:

  - ρ²_elo, ρ²_market, Δρ²  on the calibration slice
  - log-loss decomposition
  - n events matched, hit rate vs market
  - blue-side hit rate (sanity for first-pick)

This is a *minimal* readout, not the full walk-forward panel α/γ.
The point is to answer: "Does our Elo alone beat the PM market on a
held-out slice?" If yes, we have a foundation worth investing more
features in. If no, the Elo K-factor / scale / partition need work.

Run:
    python3 lol/scripts/benter_seasonal_eval.py
    python3 lol/scripts/benter_seasonal_eval.py --slice cal
    python3 lol/scripts/benter_seasonal_eval.py --slice test --bo-aware
"""

from __future__ import annotations

import argparse
import json
import math
import re
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data" / "historical"

CAL_START = "2025-09-01"
CAL_END = "2026-01-01"
TEST_START = "2026-01-01"
ELO_SCALE = 400.0


# Hand-coded synonyms for teams whose PM↔OE names diverge structurally
# (not by suffix alone). Mapping is applied AFTER suffix-stripping.
TEAM_SYNONYMS = {
    "redforce": "red force",
    "nrf": "nongshim red force",
    "hle": "hanwha life",
    "dk": "dplus kia",
    "dplus": "dplus kia",
    "dplus kia": "dplus kia",
    "blg": "bilibili",
    "bilibili gaming": "bilibili",
    "ig": "invictus",
    "invictus gaming": "invictus",
    "jdg": "jd",
    "jd gaming": "jd",
    "tes": "top",
    "top esports": "top",
    "we": "team we",
    "thundertalk gaming": "thundertalk",
    "geng": "gen.g",
    "gen.g global academy": "geng academy",
    "100 thieves": "100",
    "cfo": "ctbc flying oyster",
    "al": "anyones legend",
    "anyone's legend": "anyones legend",
}


# Sister-team suffixes that identify an OE-distinct team (academy /
# challengers / youth / reserve squads). Stripping these collapses the
# senior team's normalized key with its sister team's key — which caused
# Gen.G Global Academy to be resolved to senior Gen.G and ~4 live bets to
# be placed using the wrong team's stats (2026-05-17 audit). Keep them.
SISTER_TEAM_SUFFIXES = (
    " global academy", " academy", " challengers", " challenger",
    " youth", " junior", " reserve", " .b",
)

# Generic suffixes that PM and OE disagree on (org name boilerplate, not
# team identity). Safe to strip — these don't change which team it is.
GENERIC_TEAM_SUFFIXES = (
    " esports", " gaming", " e-sports", " club", " team", " esport",
)


def normalize_team(s: str) -> str:
    """Aggressive normalization to maximize join hits.

    Steps: lowercase → strip punctuation → strip GENERIC org suffixes →
    collapse all internal whitespace → apply synonym map.

    DOES NOT strip sister-team suffixes (academy / challengers / youth /
    reserve). Those are different teams from the senior squad; collapsing
    them caused the 2026-05-17 mismatch incident (4 live bets on the
    wrong matchup).
    """
    s = (s or "").lower().strip()
    s = re.sub(r"[\.\,\'\"\!\?]", "", s)
    s = s.replace("&", "and")
    s = re.sub(r"\s+", " ", s)
    # Strip GENERIC suffixes only — sister-team suffixes are preserved.
    for suffix in GENERIC_TEAM_SUFFIXES:
        if s.endswith(suffix):
            s = s[: -len(suffix)]
    if s.startswith("the "):
        s = s[4:]
    s = s.strip()
    if s in TEAM_SYNONYMS:
        s = TEAM_SYNONYMS[s]
    s_nospace = s.replace(" ", "")
    return s_nospace


def is_sister_team(s: str) -> bool:
    """Return True if the team name carries an academy/challenger/youth/
    reserve suffix — i.e. a development squad that the model wasn't trained
    on. Used in predict_today to PASS the bet rather than risk using the
    senior team's data."""
    if not s:
        return False
    s = s.lower().strip()
    s = re.sub(r"[\.\,\'\"\!\?]", "", s)
    s = re.sub(r"\s+", " ", s)
    return any(s.endswith(suf) for suf in SISTER_TEAM_SUFFIXES)


def load_pm() -> pd.DataFrame:
    """Flatten gamma_events.json + pm_prices.json into a per-event DF
    with pre-match snapshot prices."""
    gamma = json.loads((DATA / "gamma_events.json").read_text())
    prices = json.loads((DATA / "pm_prices.json").read_text())

    rows = []
    for slug, ev in gamma.items():
        m = ev.get("market") or {}
        outs = m.get("outcomes") or []
        if len(outs) != 2:
            continue
        gst = m.get("gameStartTime")
        if not gst:
            continue
        try:
            gst_dt = _to_dt(gst)
        except Exception:
            continue
        tokens = m.get("clobTokenIds") or []
        if len(tokens) != 2:
            continue
        gst_unix = int(gst_dt.timestamp())
        # Snapshot price 5 min before tip: pick last observed price ≤ gst-300.
        # If no pre-tip points, fall back to the closing lastTradePrice.
        # Pre-tip snapshot only: require an observed point strictly
        # before gameStartTime - 300s. No `lastTradePrice` fallback —
        # it's the SETTLED price for closed markets and silently
        # inverts labels.
        snapshot = []
        for tid in tokens:
            history = prices.get(f"{tid}@{gst_unix}", [])
            best = None
            for pt in history:
                t = pt.get("t")
                if t is None:
                    continue
                if t <= gst_unix - 300:
                    best = pt
            snapshot.append(best.get("p") if best else None)
        if any(s is None for s in snapshot):
            continue
        # Normalize: PM markets occasionally drift slightly off-sum due
        # to AMM curve; clip then re-normalize to sum=1.
        p0, p1 = float(snapshot[0]), float(snapshot[1])
        s = p0 + p1
        if s <= 0 or not math.isfinite(s):
            continue
        p0, p1 = p0 / s, p1 / s

        rows.append({
            "slug": slug,
            "tip_unix": gst_unix,
            "tip_date": gst_dt.date(),
            "team0_name_pm": outs[0],
            "team1_name_pm": outs[1],
            "p_team0_pm": p0,
            "p_team1_pm": p1,
            "volume": float(m.get("volumeNum") or 0),
        })
    return pd.DataFrame(rows)


def _to_dt(s: str) -> datetime:
    s = str(s).strip()
    if " " in s and "T" not in s:
        s = s.replace(" ", "T", 1)
    s = s.replace("Z", "+00:00")
    if s.endswith("+00"):
        s = s + ":00"
    dt = datetime.fromisoformat(s)
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


def join_pm_to_series(pm: pd.DataFrame, series: pd.DataFrame) -> pd.DataFrame:
    """For each PM event, find the matching series by date + normalized teams.

    Match if: PM event tip_date within ±1 day of series date AND BOTH
    PM team names match (after normalization) the series team names."""
    s = series.copy()
    s["date_only"] = pd.to_datetime(s["date"]).dt.date
    s["a_norm"] = s["team_a_name"].apply(normalize_team)
    s["b_norm"] = s["team_b_name"].apply(normalize_team)

    pm = pm.copy()
    pm["t0_norm"] = pm["team0_name_pm"].apply(normalize_team)
    pm["t1_norm"] = pm["team1_name_pm"].apply(normalize_team)

    # Build an index for fast lookup: (date, sorted-pair) -> series_id
    pair_idx: dict = {}
    for _, row in s.iterrows():
        pair = tuple(sorted((row["a_norm"], row["b_norm"])))
        pair_idx.setdefault((row["date_only"], pair), []).append(row["series_id"])

    rows = []
    for _, ev in pm.iterrows():
        pair_pm = tuple(sorted((ev["t0_norm"], ev["t1_norm"])))
        for delta in (0, 1, -1):
            d = ev["tip_date"] + pd.Timedelta(days=delta)
            sid_list = pair_idx.get((d, pair_pm))
            if sid_list:
                # Most-recent if multiple (e.g., LCK Bo3 + LCK Bo1 same day rare)
                sid = sid_list[-1]
                # Map team0_pm/team1_pm back to canonical team_a/team_b
                s_row = s[s["series_id"] == sid].iloc[0]
                t0_is_a = (ev["t0_norm"] == s_row["a_norm"])
                p_a_pm = ev["p_team0_pm"] if t0_is_a else ev["p_team1_pm"]
                rows.append({
                    "series_id": sid,
                    "slug": ev["slug"],
                    "p_a_pm": p_a_pm,
                    "volume": ev["volume"],
                })
                break

    return pd.DataFrame(rows)


def series_prob_from_game_prob(p_game: float, bo: int) -> float:
    """Series-winner probability assuming independent games."""
    if bo <= 1:
        return p_game
    if bo == 3:
        # Win 2-0 + win 2-1; sum = p^2(1 + 2*(1-p)) = 3p^2 - 2p^3
        return p_game ** 2 * (3 - 2 * p_game)
    if bo == 5:
        # 10p^3 - 15p^4 + 6p^5
        p = p_game
        return 10 * p**3 - 15 * p**4 + 6 * p**5
    # BO2 / BO4 are draw-eligible (rare in pro LoL — only LPL legacy);
    # fall back to game prob.
    return p_game


def logloss(p: np.ndarray, y: np.ndarray) -> float:
    eps = 1e-12
    p = np.clip(p, eps, 1 - eps)
    return -float(np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))


def rho2(p: np.ndarray, y: np.ndarray) -> float:
    ll_x = logloss(p, y)
    ll_uniform = logloss(np.full_like(p, 0.5, dtype=float), y)
    return 1.0 - ll_x / ll_uniform


def bootstrap_ci(p_a: np.ndarray, p_b: np.ndarray, y: np.ndarray,
                  n_boot: int = 2000, alpha: float = 0.05) -> tuple[float, float]:
    """Bootstrap CI for ρ²(p_a) − ρ²(p_b)."""
    rng = np.random.default_rng(42)
    n = len(y)
    deltas = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, n)
        d = rho2(p_a[idx], y[idx]) - rho2(p_b[idx], y[idx])
        if math.isfinite(d):
            deltas.append(d)
    deltas = np.asarray(deltas)
    return float(np.quantile(deltas, alpha / 2)), float(np.quantile(deltas, 1 - alpha / 2))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--slice", default="cal", choices=("cal", "test", "all"))
    ap.add_argument("--bo-aware", action="store_true",
                    help="Convert game-level Elo prob to series prob via BO formula")
    ap.add_argument("--scale", type=float, default=ELO_SCALE)
    args = ap.parse_args()

    print(f"=== benter_seasonal_eval slice={args.slice} "
          f"bo_aware={args.bo_aware} ===")

    series = pd.read_parquet(DATA / "series_elo.parquet")
    series["date"] = pd.to_datetime(series["date"])
    print(f"loaded {len(series):,} series  "
          f"date_range={series['date'].min()} -> {series['date'].max()}")

    pm = load_pm()
    print(f"loaded {len(pm):,} PM events with prices")

    joined = join_pm_to_series(pm, series)
    print(f"joined {len(joined):,} PM events to series pool")

    df = series.merge(joined, on="series_id", how="inner")
    if args.slice == "cal":
        df = df[(df["date"] >= CAL_START) & (df["date"] < CAL_END)]
    elif args.slice == "test":
        df = df[df["date"] >= TEST_START]
    df = df.dropna(subset=["team_elo_diff", "p_a_pm", "won_by_team_a"])
    print(f"slice rows: {len(df):,}")
    if df.empty:
        print("NO ROWS — nothing to evaluate.")
        return 0

    # Elo predicted probability for team_a (canonical-low team)
    df["p_a_elo_game"] = 1.0 / (1.0 + 10 ** (-df["team_elo_diff"] / args.scale))
    if args.bo_aware:
        df["p_a_elo"] = df.apply(
            lambda r: series_prob_from_game_prob(r["p_a_elo_game"], int(r["bo_games"])),
            axis=1,
        )
    else:
        df["p_a_elo"] = df["p_a_elo_game"]

    y = df["won_by_team_a"].astype(int).values
    p_elo = df["p_a_elo"].values
    p_mkt = df["p_a_pm"].values

    ll_elo = logloss(p_elo, y)
    ll_mkt = logloss(p_mkt, y)
    r2_elo = rho2(p_elo, y)
    r2_mkt = rho2(p_mkt, y)
    delta = r2_elo - r2_mkt
    lo, hi = bootstrap_ci(p_elo, p_mkt, y)

    hit_elo = float(np.mean((p_elo >= 0.5).astype(int) == y))
    hit_mkt = float(np.mean((p_mkt >= 0.5).astype(int) == y))

    # Disagreement subset (where elo and market disagree on favorite)
    disagree = (p_elo >= 0.5) != (p_mkt >= 0.5)
    n_dis = int(disagree.sum())
    if n_dis > 0:
        elo_right = float(np.mean(
            (p_elo[disagree] >= 0.5).astype(int) == y[disagree]
        ))
    else:
        elo_right = float("nan")

    print()
    print(f"  n               : {len(df):,}")
    print(f"  log_loss(elo)   : {ll_elo:.4f}")
    print(f"  log_loss(market): {ll_mkt:.4f}")
    print(f"  ρ²(elo)         : {r2_elo:+.4f}")
    print(f"  ρ²(market)      : {r2_mkt:+.4f}")
    print(f"  Δρ² (elo-mkt)   : {delta:+.4f}  [95% CI: {lo:+.4f}, {hi:+.4f}]")
    print(f"  hit_rate(elo)   : {hit_elo:.3f}")
    print(f"  hit_rate(market): {hit_mkt:.3f}")
    print(f"  n_disagree      : {n_dis}  elo_right_when_disagree={elo_right:.3f}")

    # League breakdown
    print()
    print("  per-league (slice rows):")
    for lg, sub in df.groupby("league"):
        if len(sub) < 5:
            continue
        y_l = sub["won_by_team_a"].astype(int).values
        p_e = sub["p_a_elo"].values
        p_m = sub["p_a_pm"].values
        d_l = rho2(p_e, y_l) - rho2(p_m, y_l)
        hit_l = float(np.mean((p_e >= 0.5).astype(int) == y_l))
        print(f"    {lg:8s} n={len(sub):>4d}  "
              f"hit_elo={hit_l:.3f}  Δρ²={d_l:+.4f}")

    return 0


if __name__ == "__main__":
    sys.exit(main())
