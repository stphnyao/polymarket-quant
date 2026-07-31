#!/usr/bin/env python3
"""Per-match injury proxy features from raw Sackmann RET / W/O rows.

The canonical matches.parquet drops walkovers and early retirements (good —
they have unreliable labels). But the raw atp_matches.parquet /
wta_matches.parquet still contain them; they're real *injury* events even
if they're not real outcome events. This script extracts:

  recent_ret_p1, recent_ret_p2   1 if the player's most recent match
                                  (before this match, within RECENT_DAYS)
                                  ended in mid-match retirement (player was
                                  the loser of a RET-scored match)
  recent_wo_p1,  recent_wo_p2    1 if the player gave a walkover from a
                                  scheduled match (player was the loser of a
                                  W/O-scored match) within RECENT_DAYS

Plus continuous decay versions (linear from 1.0 at event → 0.0 at
RECENT_DAYS):
  decay_ret_p1, decay_ret_p2
  decay_wo_p1,  decay_wo_p2

Walk-forward / leak-free: each match's feature uses only incidents with
incident_date < this_match.date.

Inputs:
  data/historical/atp_matches.parquet    (raw, includes W/O and RET)
  data/historical/wta_matches.parquet
  data/historical/matches.parquet        (canonical, for the join key)

Output:
  data/historical/injury_proxy.parquet
"""

from __future__ import annotations

import argparse
import re
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data" / "historical"
OUT_PATH = DATA / "injury_proxy.parquet"

RECENT_DAYS = 60  # window in which a prior W/O or RET counts as a flag


_WO_RE = re.compile(r"\bW/O\b|^WO$|WALKOVER|^DEF$|^ABN$", re.IGNORECASE)
_RET_RE = re.compile(r"\bRET\b|RETIRED", re.IGNORECASE)


def _classify(score: str) -> str | None:
    """Return 'wo', 'ret', or None for a Sackmann score string."""
    if not isinstance(score, str) or not score.strip():
        return None
    if _WO_RE.search(score):
        return "wo"
    if _RET_RE.search(score):
        return "ret"
    return None


def _load_raw(tour: str) -> pd.DataFrame:
    path = DATA / f"{tour}_matches.parquet"
    if not path.exists():
        return pd.DataFrame()
    df = pd.read_parquet(path)
    df["tour"] = tour
    return df


def _build_incidents(raw: pd.DataFrame) -> dict[tuple[str, int], list]:
    """Per (tour, player_id) sorted list of (date_days, kind) where
    kind ∈ {'ret', 'wo'}. We attribute each incident to the LOSER:
      - W/O loser = player who withdrew (gave the walkover)
      - RET loser = player who retired mid-match
    """
    inc: dict[tuple[str, int], list] = defaultdict(list)
    if raw.empty:
        return inc
    # Vectorized classify
    scores = raw["score"].fillna("").astype(str)
    kinds = scores.map(_classify)
    mask = kinds.notna()
    sub = raw[mask].copy()
    sub["kind"] = kinds[mask].values
    sub["date_days"] = ((sub["tourney_date"] - pd.Timestamp("1970-01-01"))
                          .dt.days)
    # Attribute to loser
    for r in sub.itertuples(index=False):
        if pd.isna(r.loser_id):
            continue
        inc[(r.tour, int(r.loser_id))].append((int(r.date_days), r.kind))
    # Sort each list by date ascending (cheap insurance)
    for k in inc:
        inc[k].sort()
    return inc


def _most_recent_before(timeline: list, today: int, kind: str) -> int | None:
    """Days delta to the most recent incident of `kind` strictly before today.
    Returns None if no such incident in the timeline."""
    last_day: int | None = None
    for d, k in timeline:
        if d >= today:
            break  # timeline sorted ascending — done
        if k == kind:
            last_day = d
    return (today - last_day) if last_day is not None else None


def build() -> pd.DataFrame:
    raw_atp = _load_raw("atp")
    raw_wta = _load_raw("wta")
    raw = pd.concat([raw_atp, raw_wta], ignore_index=True)
    inc = _build_incidents(raw)
    n_inc = sum(len(v) for v in inc.values())
    print(f"loaded {len(inc)} (tour, player) timelines with {n_inc} incidents",
            file=sys.stderr)

    matches = pd.read_parquet(DATA / "matches.parquet")
    matches = matches.sort_values(
        ["tour", "match_date", "tourney_id", "match_num"],
        kind="mergesort",
    ).reset_index(drop=True)

    n = len(matches)
    tour_arr = matches["tour"].to_numpy()
    p1 = matches["p1_id"].astype("int64").to_numpy()
    p2 = matches["p2_id"].astype("int64").to_numpy()
    today_days = ((matches["match_date"] - pd.Timestamp("1970-01-01"))
                    .dt.days.to_numpy())

    out = {
        "match_id": matches["match_id"].to_numpy(),
        "tour": tour_arr,
        "recent_ret_p1": np.zeros(n, dtype="int8"),
        "recent_ret_p2": np.zeros(n, dtype="int8"),
        "recent_wo_p1": np.zeros(n, dtype="int8"),
        "recent_wo_p2": np.zeros(n, dtype="int8"),
        "decay_ret_p1": np.zeros(n, dtype="float32"),
        "decay_ret_p2": np.zeros(n, dtype="float32"),
        "decay_wo_p1": np.zeros(n, dtype="float32"),
        "decay_wo_p2": np.zeros(n, dtype="float32"),
    }

    for i in range(n):
        today = int(today_days[i])
        for tag, pid in (("p1", int(p1[i])), ("p2", int(p2[i]))):
            tl = inc.get((tour_arr[i], pid))
            if not tl:
                continue
            for kind in ("ret", "wo"):
                delta = _most_recent_before(tl, today, kind)
                if delta is None or delta > RECENT_DAYS:
                    continue
                out[f"recent_{kind}_{tag}"][i] = 1
                # Linear decay 1.0 → 0.0 over RECENT_DAYS
                out[f"decay_{kind}_{tag}"][i] = max(
                    0.0, 1.0 - delta / RECENT_DAYS)

    return pd.DataFrame(out)


def main() -> int:
    argparse.ArgumentParser(description=__doc__).parse_args()
    print(f"building injury-proxy features (window={RECENT_DAYS}d)…",
            file=sys.stderr)
    df = build()
    df.to_parquet(OUT_PATH, index=False)
    print(f"wrote {OUT_PATH}: {len(df)} rows", file=sys.stderr)
    print(f"  rate recent_ret (p1+p2): "
            f"{(df.recent_ret_p1 | df.recent_ret_p2).mean():.4f}",
            file=sys.stderr)
    print(f"  rate recent_wo  (p1+p2): "
            f"{(df.recent_wo_p1 | df.recent_wo_p2).mean():.4f}",
            file=sys.stderr)
    either = (df.recent_ret_p1 | df.recent_ret_p2
              | df.recent_wo_p1 | df.recent_wo_p2)
    print(f"  rate either (p1+p2):     {either.mean():.4f}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
