#!/usr/bin/env python3
"""Per-match career-on-surface stats (D1 analog for tennis).

For each (player, surface) maintain a running cumulative serve+return tally
across the player's whole match history. At each match, SNAPSHOT pre-match
career stats for both p1 and p2 on the current surface (leak-free), then
update the tallies with the just-played match.

Mirrors the math in build_serve_features.py but uses CAREER aggregates on
surface (potentially hundreds of matches per veteran) instead of an L20
rolling window. The hypothesis: more data → less noise → better feature.

Output: data/historical/career_surface_stats.parquet
  match_id, tour, n features (p1 / p2 / diff):

  career_serve_ptwon_surf_{p1,p2,diff}
  career_ret_ptwon_surf_{p1,p2,diff}
  career_holdpct_surf_{p1,p2,diff}
  career_bp_save_surf_{p1,p2,diff}
  career_n_matches_surf_{p1,p2,min}
"""
from __future__ import annotations
import sys
from collections import defaultdict
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path("/opt/paper-tennis")
DATA = ROOT / "data" / "historical"
MATCHES_PATH = DATA / "matches.parquet"
OUT_PATH = DATA / "career_surface_stats.parquet"


def _g(v, default=0.0):
    if v is None or (isinstance(v, float) and np.isnan(v)):
        return default
    return float(v)


def _new_acc() -> dict:
    """Cumulative tallies for one (player, surface) bucket."""
    return {
        "n_matches": 0,
        # Serve side
        "svpt": 0.0, "ace": 0.0, "df": 0.0,
        "in1": 0.0, "won1": 0.0, "won2": 0.0,
        "svgms": 0.0, "bpf": 0.0, "bps": 0.0,
        # Return side (opponent's serving stats this player faced)
        "opp_svpt": 0.0, "opp_won1": 0.0, "opp_won2": 0.0,
        "opp_svgms": 0.0, "opp_bpf": 0.0, "opp_bps": 0.0,
    }


def _add_match(acc: dict, *, svpt, ace, df, in1, won1, won2,
                  svgms, bpf, bps,
                  opp_svpt, opp_won1, opp_won2,
                  opp_svgms, opp_bpf, opp_bps) -> None:
    if svpt is None or svpt <= 0 or np.isnan(svpt):
        return  # no serve data → skip update
    acc["n_matches"] += 1
    acc["svpt"] += _g(svpt); acc["ace"] += _g(ace); acc["df"] += _g(df)
    acc["in1"] += _g(in1); acc["won1"] += _g(won1); acc["won2"] += _g(won2)
    acc["svgms"] += _g(svgms); acc["bpf"] += _g(bpf); acc["bps"] += _g(bps)
    acc["opp_svpt"] += _g(opp_svpt)
    acc["opp_won1"] += _g(opp_won1); acc["opp_won2"] += _g(opp_won2)
    acc["opp_svgms"] += _g(opp_svgms)
    acc["opp_bpf"] += _g(opp_bpf); acc["opp_bps"] += _g(opp_bps)


def _derive(acc: dict) -> dict:
    """Derive per-(player, surface) career rates. NaN if n_matches == 0."""
    if acc["n_matches"] == 0:
        return {"serve_ptwon": np.nan, "ret_ptwon": np.nan,
                  "holdpct": np.nan, "bp_save": np.nan, "n": 0}
    svpt = acc["svpt"] or 1.0
    opp_svpt = acc["opp_svpt"] or 1.0
    svgms = acc["svgms"] or 1.0
    bpf = acc["bpf"]
    serve_ptwon = (acc["won1"] + acc["won2"]) / svpt
    ret_ptwon = (opp_svpt - acc["opp_won1"] - acc["opp_won2"]) / opp_svpt
    breaks_lost = max(bpf - acc["bps"], 0)
    holdpct = max(0.0, (svgms - breaks_lost) / svgms)
    bp_save = (acc["bps"] / bpf) if bpf > 0 else np.nan
    return {"serve_ptwon": float(serve_ptwon),
              "ret_ptwon": float(ret_ptwon),
              "holdpct": float(holdpct),
              "bp_save": float(bp_save) if bp_save is not np.nan else np.nan,
              "n": int(acc["n_matches"])}


def main() -> int:
    if not MATCHES_PATH.exists():
        print(f"ERROR: {MATCHES_PATH} not found", file=sys.stderr)
        return 1
    df = pd.read_parquet(MATCHES_PATH)
    print(f"loaded {len(df):,} matches", file=sys.stderr)

    # Sort chronologically — sequential accumulation requires it.
    df = df.sort_values(["match_date", "tourney_id", "match_num"]).reset_index(
        drop=True)

    # Per (tour, player_id, surface) → accumulator
    accs: dict[tuple, dict] = defaultdict(_new_acc)

    rows_out = []
    for i, row in df.iterrows():
        tour = row["tour"]; surface = row["surface"]
        p1, p2 = int(row["p1_id"]), int(row["p2_id"])

        # SNAPSHOT pre-match career-on-surface for both players
        d1 = _derive(accs[(tour, p1, surface)])
        d2 = _derive(accs[(tour, p2, surface)])
        diff_pt = d1["serve_ptwon"] - d2["serve_ptwon"] if (
            not np.isnan(d1["serve_ptwon"]) and not np.isnan(d2["serve_ptwon"])
        ) else np.nan
        diff_ret = d1["ret_ptwon"] - d2["ret_ptwon"] if (
            not np.isnan(d1["ret_ptwon"]) and not np.isnan(d2["ret_ptwon"])
        ) else np.nan
        diff_hold = d1["holdpct"] - d2["holdpct"] if (
            not np.isnan(d1["holdpct"]) and not np.isnan(d2["holdpct"])
        ) else np.nan
        diff_bps = d1["bp_save"] - d2["bp_save"] if (
            not np.isnan(d1["bp_save"]) and not np.isnan(d2["bp_save"])
        ) else np.nan

        rows_out.append({
            "match_id": row["match_id"], "tour": tour,
            "career_serve_ptwon_surf_p1": d1["serve_ptwon"],
            "career_serve_ptwon_surf_p2": d2["serve_ptwon"],
            "career_serve_ptwon_surf_diff": diff_pt,
            "career_ret_ptwon_surf_p1": d1["ret_ptwon"],
            "career_ret_ptwon_surf_p2": d2["ret_ptwon"],
            "career_ret_ptwon_surf_diff": diff_ret,
            "career_holdpct_surf_p1": d1["holdpct"],
            "career_holdpct_surf_p2": d2["holdpct"],
            "career_holdpct_surf_diff": diff_hold,
            "career_bp_save_surf_p1": d1["bp_save"],
            "career_bp_save_surf_p2": d2["bp_save"],
            "career_bp_save_surf_diff": diff_bps,
            "career_n_matches_surf_p1": d1["n"],
            "career_n_matches_surf_p2": d2["n"],
            "career_n_matches_surf_min": min(d1["n"], d2["n"]),
        })

        # ---- UPDATE tallies with this match's data ----
        _add_match(accs[(tour, p1, surface)],
                      svpt=row["p1_svpt"], ace=row["p1_ace"], df=row["p1_df"],
                      in1=row["p1_1stIn"], won1=row["p1_1stWon"],
                      won2=row["p1_2ndWon"], svgms=row["p1_SvGms"],
                      bpf=row["p1_bpFaced"], bps=row["p1_bpSaved"],
                      opp_svpt=row["p2_svpt"], opp_won1=row["p2_1stWon"],
                      opp_won2=row["p2_2ndWon"], opp_svgms=row["p2_SvGms"],
                      opp_bpf=row["p2_bpFaced"], opp_bps=row["p2_bpSaved"])
        _add_match(accs[(tour, p2, surface)],
                      svpt=row["p2_svpt"], ace=row["p2_ace"], df=row["p2_df"],
                      in1=row["p2_1stIn"], won1=row["p2_1stWon"],
                      won2=row["p2_2ndWon"], svgms=row["p2_SvGms"],
                      bpf=row["p2_bpFaced"], bps=row["p2_bpSaved"],
                      opp_svpt=row["p1_svpt"], opp_won1=row["p1_1stWon"],
                      opp_won2=row["p1_2ndWon"], opp_svgms=row["p1_SvGms"],
                      opp_bpf=row["p1_bpFaced"], opp_bps=row["p1_bpSaved"])

        if (i + 1) % 5000 == 0:
            print(f"  ... {i + 1:,} matches", file=sys.stderr)

    out = pd.DataFrame(rows_out)
    out.to_parquet(OUT_PATH, index=False)
    print(f"\nwrote {OUT_PATH}: {OUT_PATH.stat().st_size / 1024:.1f} KB  "
            f"({len(out):,} matches)", file=sys.stderr)

    # Sanity
    print("\nfeature summary (per-tour):", file=sys.stderr)
    for tour in ("atp", "wta"):
        sub = out[out["tour"] == tour]
        print(f"\n  --- {tour.upper()} (n={len(sub):,}) ---", file=sys.stderr)
        for c in ["career_serve_ptwon_surf_diff",
                    "career_ret_ptwon_surf_diff",
                    "career_holdpct_surf_diff",
                    "career_bp_save_surf_diff",
                    "career_n_matches_surf_min"]:
            s = pd.to_numeric(sub[c], errors="coerce")
            nn = s.notna().sum()
            if nn == 0:
                continue
            print(f"    {c:36}  n={nn:>6}  mean={s.mean():+.4f}  "
                    f"std={s.std():.4f}  min={s.min():.2f}  max={s.max():.2f}",
                    file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
