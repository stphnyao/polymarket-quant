#!/usr/bin/env python3
"""Per-match serve features (per-surface, walk-forward, leak-free).

Inputs:
  data/historical/matches.parquet   (canonical with p1_*/p2_* serve cols)

Output:
  data/historical/serve_features.parquet
    match_id, tour
    For each of {p1, p2}, the player's L20-matches-on-this-surface aggregates:
      serve_holdpct_l20_{p1,p2}      service games held %
      serve_brkpct_l20_{p1,p2}        return games broken % (against opp)
      serve_ptwon_l20_{p1,p2}         service points won %
      serve_retptwon_l20_{p1,p2}      return points won % (NEW — Sipko 2018)
      serve_1stin_l20_{p1,p2}         1st-serve in %
      serve_1stwon_l20_{p1,p2}        1st-serve points won %
      serve_2ndwon_l20_{p1,p2}        2nd-serve points won %
      serve_ace_rate_l20_{p1,p2}      aces / svpt
      serve_df_rate_l20_{p1,p2}       double faults / svpt
      serve_n_l20_{p1,p2}             matches counted in window
    Plus diff features (raw p1-p2) for the top three:
      serve_holdpct_diff_l20
      serve_brkpct_diff_l20
      serve_ptwon_diff_l20
    Plus literature-validated composites (Sipko 2018, Dryja 2025):
      serve_adv_p1, serve_adv_p2     SERVE_ADV = own_ptwon − opp_retptwon
      serve_adv_diff
      completeness_p1, completeness_p2  COMPLETENESS = ptwon × retptwon
      completeness_diff

Math (per Sackmann conventions):
  hold%       = (svgms - (bp_faced - bp_saved)) / svgms
  break%      = breaks_won / opp_svgms  (where breaks_won = opp_bpFaced - opp_bpSaved)
  pt_won%     = (1stWon + 2ndWon) / svpt
  ret_pt_won% = (opp.svpt - opp.1stWon - opp.2ndWon) / opp.svpt   # NEW
  1st_in%     = 1stIn / svpt
  1st_won%    = 1stWon / max(1stIn, 1)
  2nd_won%    = 2ndWon / max(svpt - 1stIn - df, 1)
  ace_rate    = ace / svpt
  df_rate     = df  / svpt

L20 aggregate is on rates derived per-match, then averaged equally over the
last 20 surface matches in which the player had non-zero svpt.
"""

from __future__ import annotations

import argparse
import sys
from collections import defaultdict, deque
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data" / "historical"
MATCHES_PATH = DATA / "matches.parquet"
OUT_PATH = DATA / "serve_features.parquet"

WINDOW = 20


def _per_match_serve_rates(svpt, ace, df, in1, won1, won2,
                              svgms, bp_faced, bp_saved,
                              opp_svpt, opp_in1, opp_won1, opp_won2,
                              opp_svgms, opp_bp_faced, opp_bp_saved) -> dict | None:
    """All serve+return rates for one player's perspective of one match.
    Returns None if svpt is missing/zero (no serve data).

    Now also computes return_pts_won from the opponent's serve stats:
      this player's return points won = opp.svpt − opp.1stWon − opp.2ndWon
    """
    if not svpt or svpt <= 0 or np.isnan(svpt):
        return None
    svpt = float(svpt)

    # Defensive: convert NaN to 0 for accumulators with sane fallback
    def _g(v, default=0.0):
        return default if (v is None or (isinstance(v, float) and np.isnan(v))) else float(v)

    ace   = _g(ace);   df_  = _g(df)
    in1   = _g(in1);   won1 = _g(won1); won2 = _g(won2)
    svgms = _g(svgms); bp_faced = _g(bp_faced); bp_saved = _g(bp_saved)
    opp_svpt = _g(opp_svpt); opp_in1 = _g(opp_in1)
    opp_won1 = _g(opp_won1); opp_won2 = _g(opp_won2)
    opp_svgms = _g(opp_svgms)
    opp_bp_faced = _g(opp_bp_faced); opp_bp_saved = _g(opp_bp_saved)

    # 2nd serves attempted ≈ svpt - 1stIn - df (df ends the 2nd serve attempt
    # but Sackmann counts df both in svpt and as a separate column)
    second_attempts = max(svpt - in1, 1.0)

    # ret_pts_won% — derived from opponent's serve stats this match
    if opp_svpt > 0:
        retptwon = (opp_svpt - opp_won1 - opp_won2) / opp_svpt
    else:
        retptwon = np.nan

    rates = {
        "ptwon": (won1 + won2) / svpt,
        "retptwon": retptwon,
        "in1":   in1 / svpt,
        "won1":  won1 / max(in1, 1.0),
        "won2":  won2 / second_attempts,
        "ace":   ace / svpt,
        "df":    df_ / svpt,
        # hold%: service games won / service games played
        "hold":  (svgms - (bp_faced - bp_saved)) / max(svgms, 1.0)
                  if svgms > 0 else np.nan,
        # break%: opp's service games broken / opp's service games
        "brk":   ((opp_bp_faced - opp_bp_saved) / max(opp_svgms, 1.0))
                  if opp_svgms > 0 else np.nan,
    }
    return rates


RATE_KEYS = ("ptwon", "retptwon", "in1", "won1", "won2", "ace", "df", "hold", "brk")

# Dual-horizon EWMA per Dryja 2025:
#   α = 0.18 → half-life ~3.5 matches (short-term form)
#   α = 0.05 → half-life ~14 matches  (sustained baseline)
EWMA_ALPHA_SHORT = 0.18
EWMA_ALPHA_LONG = 0.05


def _summarize(hist: deque) -> dict:
    """Mean of each rate over the L20 deque entries (entries that are None
    were filtered out before push)."""
    if not hist:
        return {k: np.nan for k in RATE_KEYS}
    out = {}
    for k in RATE_KEYS:
        vals = [h[k] for h in hist if h.get(k) is not None and not np.isnan(h[k])]
        out[k] = float(np.mean(vals)) if vals else np.nan
    return out


def _summarize_ewma(hist: deque, alpha: float) -> dict:
    """EWMA over the deque entries. Newest entries get higher weight.
    Iterates oldest→newest, applying ewma_t = (1-α)·ewma_{t-1} + α·obs_t.
    """
    if not hist:
        return {k: np.nan for k in RATE_KEYS}
    out = {k: None for k in RATE_KEYS}
    for h in hist:  # deques iterate oldest→newest
        for k in RATE_KEYS:
            v = h.get(k)
            if v is None or np.isnan(v):
                continue
            if out[k] is None:
                out[k] = v
            else:
                out[k] = (1 - alpha) * out[k] + alpha * v
    return {k: (float(v) if v is not None else np.nan) for k, v in out.items()}


def build() -> pd.DataFrame:
    matches = pd.read_parquet(MATCHES_PATH)
    matches = matches.sort_values(
        ["tour", "match_date", "tourney_id", "match_num"],
        kind="mergesort",
    ).reset_index(drop=True)

    # Per-(tour, player, surface) deque of per-match serve rate dicts
    surf_hist: dict[tuple[str, int, str], deque] = defaultdict(
        lambda: deque(maxlen=WINDOW))

    n = len(matches)
    cols = {
        "match_id": matches["match_id"].to_numpy(),
        "tour": matches["tour"].to_numpy(),
    }
    feat_keys = {
        "ptwon": "ptwon_l20", "retptwon": "retptwon_l20",
        "in1": "1stin_l20", "won1": "1stwon_l20",
        "won2": "2ndwon_l20", "ace": "ace_rate_l20", "df": "df_rate_l20",
        "hold": "holdpct_l20", "brk": "brkpct_l20",
    }
    # Dual-horizon EWMA — only on the highest-signal rates to avoid blowing up
    # feature count (16 extra features rather than 36).
    DUAL_EWMA_KEYS = ("ptwon", "retptwon", "hold", "brk")
    feat_keys_short = {k: f"{k}_ewma_s" for k in DUAL_EWMA_KEYS}
    feat_keys_long  = {k: f"{k}_ewma_l" for k in DUAL_EWMA_KEYS}
    for who in ("p1", "p2"):
        for k in RATE_KEYS:
            cols[f"serve_{feat_keys[k]}_{who}"] = np.full(n, np.nan, dtype="float32")
        for k in DUAL_EWMA_KEYS:
            cols[f"serve_{feat_keys_short[k]}_{who}"] = np.full(n, np.nan, dtype="float32")
            cols[f"serve_{feat_keys_long[k]}_{who}"] = np.full(n, np.nan, dtype="float32")
        cols[f"serve_n_l20_{who}"] = np.zeros(n, dtype="int16")

    tour_arr = matches["tour"].to_numpy()
    surf_arr = matches["surface"].to_numpy()
    p1_arr = matches["p1_id"].astype("int64").to_numpy()
    p2_arr = matches["p2_id"].astype("int64").to_numpy()

    p1_svpt = matches["p1_svpt"].to_numpy(); p2_svpt = matches["p2_svpt"].to_numpy()
    p1_ace = matches["p1_ace"].to_numpy(); p2_ace = matches["p2_ace"].to_numpy()
    p1_df = matches["p1_df"].to_numpy();   p2_df = matches["p2_df"].to_numpy()
    p1_1stIn = matches["p1_1stIn"].to_numpy(); p2_1stIn = matches["p2_1stIn"].to_numpy()
    p1_1stWon = matches["p1_1stWon"].to_numpy(); p2_1stWon = matches["p2_1stWon"].to_numpy()
    p1_2ndWon = matches["p1_2ndWon"].to_numpy(); p2_2ndWon = matches["p2_2ndWon"].to_numpy()
    p1_SvGms = matches["p1_SvGms"].to_numpy(); p2_SvGms = matches["p2_SvGms"].to_numpy()
    p1_bpSaved = matches["p1_bpSaved"].to_numpy(); p2_bpSaved = matches["p2_bpSaved"].to_numpy()
    p1_bpFaced = matches["p1_bpFaced"].to_numpy(); p2_bpFaced = matches["p2_bpFaced"].to_numpy()

    for i in range(n):
        tour = tour_arr[i]; surf = surf_arr[i]
        pid1, pid2 = int(p1_arr[i]), int(p2_arr[i])

        # SNAPSHOT pre-match L20 rates per player on this surface
        h1 = surf_hist[(tour, pid1, surf)]
        h2 = surf_hist[(tour, pid2, surf)]
        s1 = _summarize(h1); s2 = _summarize(h2)
        for k in RATE_KEYS:
            cols[f"serve_{feat_keys[k]}_p1"][i] = s1[k]
            cols[f"serve_{feat_keys[k]}_p2"][i] = s2[k]
        # Dual-horizon EWMA for the high-signal rates
        e1_s = _summarize_ewma(h1, EWMA_ALPHA_SHORT)
        e2_s = _summarize_ewma(h2, EWMA_ALPHA_SHORT)
        e1_l = _summarize_ewma(h1, EWMA_ALPHA_LONG)
        e2_l = _summarize_ewma(h2, EWMA_ALPHA_LONG)
        for k in DUAL_EWMA_KEYS:
            cols[f"serve_{feat_keys_short[k]}_p1"][i] = e1_s[k]
            cols[f"serve_{feat_keys_short[k]}_p2"][i] = e2_s[k]
            cols[f"serve_{feat_keys_long[k]}_p1"][i] = e1_l[k]
            cols[f"serve_{feat_keys_long[k]}_p2"][i] = e2_l[k]
        cols["serve_n_l20_p1"][i] = len(h1)
        cols["serve_n_l20_p2"][i] = len(h2)

        # UPDATE — compute THIS match's per-player rates and append
        # Now passes opp's svpt/1stWon/2ndWon for return_pts_won calc
        r1 = _per_match_serve_rates(
            p1_svpt[i], p1_ace[i], p1_df[i], p1_1stIn[i], p1_1stWon[i], p1_2ndWon[i],
            p1_SvGms[i], p1_bpFaced[i], p1_bpSaved[i],
            p2_svpt[i], p2_1stIn[i], p2_1stWon[i], p2_2ndWon[i],
            p2_SvGms[i], p2_bpFaced[i], p2_bpSaved[i])
        r2 = _per_match_serve_rates(
            p2_svpt[i], p2_ace[i], p2_df[i], p2_1stIn[i], p2_1stWon[i], p2_2ndWon[i],
            p2_SvGms[i], p2_bpFaced[i], p2_bpSaved[i],
            p1_svpt[i], p1_1stIn[i], p1_1stWon[i], p1_2ndWon[i],
            p1_SvGms[i], p1_bpFaced[i], p1_bpSaved[i])
        if r1 is not None:
            h1.append(r1)
        if r2 is not None:
            h2.append(r2)

    out = pd.DataFrame(cols)
    # Diff features for primary axes
    out["serve_holdpct_diff_l20"] = out["serve_holdpct_l20_p1"] - out["serve_holdpct_l20_p2"]
    out["serve_brkpct_diff_l20"] = out["serve_brkpct_l20_p1"] - out["serve_brkpct_l20_p2"]
    out["serve_ptwon_diff_l20"] = out["serve_ptwon_l20_p1"] - out["serve_ptwon_l20_p2"]

    # SERVE_ADV (Sipko 2018, validated Dryja 2025):
    #   matchup feature — own serve vs opponent's return effectiveness
    out["serve_adv_p1"] = out["serve_ptwon_l20_p1"] - out["serve_retptwon_l20_p2"]
    out["serve_adv_p2"] = out["serve_ptwon_l20_p2"] - out["serve_retptwon_l20_p1"]
    out["serve_adv_diff"] = out["serve_adv_p1"] - out["serve_adv_p2"]

    # COMPLETENESS (Sipko 2018):
    #   rewards all-around players (Federer archetype)
    out["completeness_p1"] = (out["serve_ptwon_l20_p1"]
                                * out["serve_retptwon_l20_p1"])
    out["completeness_p2"] = (out["serve_ptwon_l20_p2"]
                                * out["serve_retptwon_l20_p2"])
    out["completeness_diff"] = out["completeness_p1"] - out["completeness_p2"]

    # MOMENTUM (Dryja 2025): sign-weighted RMS of (short − long EWMA)
    # across the 4 dual-EWMA rates. Captures direction + magnitude of
    # short-term form trend relative to the player's stable baseline.
    for who in ("p1", "p2"):
        diffs = [out[f"serve_{k}_ewma_s_{who}"] - out[f"serve_{k}_ewma_l_{who}"]
                  for k in DUAL_EWMA_KEYS]
        # sign-weighted RMS: (mean of signs) × sqrt(mean of squares)
        signs_mean = sum(np.sign(d.fillna(0)) for d in diffs) / len(diffs)
        rms = np.sqrt(sum((d.fillna(0) ** 2) for d in diffs) / len(diffs))
        out[f"momentum_{who}"] = signs_mean * rms
    out["momentum_diff"] = out["momentum_p1"] - out["momentum_p2"]

    return out


def main() -> int:
    argparse.ArgumentParser(description=__doc__).parse_args()
    print("building serve features…", file=sys.stderr)
    df = build()
    df.to_parquet(OUT_PATH, index=False)
    print(f"wrote {OUT_PATH}: {len(df)} rows", file=sys.stderr)
    cov_hold = df["serve_holdpct_l20_p1"].notna().mean()
    cov_brk = df["serve_brkpct_l20_p1"].notna().mean()
    cov_ret = df["serve_retptwon_l20_p1"].notna().mean()
    print(f"  coverage hold%   L20: {cov_hold:.3f}", file=sys.stderr)
    print(f"  coverage brk%    L20: {cov_brk:.3f}", file=sys.stderr)
    print(f"  coverage retpwon L20: {cov_ret:.3f}", file=sys.stderr)
    print(f"  mean hold%   (p1):     {df['serve_holdpct_l20_p1'].mean():.3f}",
            file=sys.stderr)
    print(f"  mean brk%    (p1):     {df['serve_brkpct_l20_p1'].mean():.3f}",
            file=sys.stderr)
    print(f"  mean ptwon%  (p1):     {df['serve_ptwon_l20_p1'].mean():.3f}",
            file=sys.stderr)
    print(f"  mean retptwon%(p1):    {df['serve_retptwon_l20_p1'].mean():.3f}",
            file=sys.stderr)
    print(f"  mean serve_adv (p1):   {df['serve_adv_p1'].mean():.3f}",
            file=sys.stderr)
    print(f"  mean completeness(p1): {df['completeness_p1'].mean():.3f}",
            file=sys.stderr)
    print(f"  mean ace_rate(p1):     {df['serve_ace_rate_l20_p1'].mean():.4f}",
            file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
