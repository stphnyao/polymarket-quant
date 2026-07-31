#!/usr/bin/env python3
"""Post a Discord embed summarizing what changed in the weekly retrain.

Compares:
  - rapm.parquet     vs rapm_prev.parquet      (top movers, player count)
  - artifact.pkl     vs artifact_prev.pkl      (alpha/gamma/n_train/date)

The *_prev files are written by build_rapm.py / train_artifact.py just
before they save the new artifact, so this script needs no extra state.

Movers are filtered to:
  - players with ≥ 300 possessions in the new run (skip noisy tail)
  - |delta_rapm| ≥ 1.0
  - sorted by absolute delta, top 6 each direction
"""

from __future__ import annotations

import argparse
import pickle
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data" / "historical"

sys.path.insert(0, str(ROOT / "scripts"))         # sibling imports
sys.path.insert(0, str(ROOT.parent / "shared"))   # cross-sport helpers
import _discord  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--min-poss", type=int, default=300,
                    help="ignore movers below this possession count")
    ap.add_argument("--min-delta", type=float, default=1.0,
                    help="ignore movers with |Δrapm| below this")
    args = ap.parse_args()

    # Prefer the season-vintage file (post-2026-05-07); fall back to legacy
    # rapm.parquet for older artifacts.
    rapm_path = DATA / "rapm_2025_26.parquet"
    if not rapm_path.exists():
        rapm_path = DATA / "rapm.parquet"
    rapm_prev = rapm_path.with_name(rapm_path.stem + "_prev" + rapm_path.suffix)
    art_path = DATA / "artifact.pkl"
    art_prev = DATA / "artifact_prev.pkl"

    new = pd.read_parquet(rapm_path)
    if rapm_prev.exists():
        old = pd.read_parquet(rapm_prev)
    else:
        print("no prior rapm — first retrain, posting baseline only", file=sys.stderr)
        old = pd.DataFrame(columns=new.columns)

    # Player movers
    merged = new.merge(
        old[["player_id", "rapm"]].rename(columns={"rapm": "rapm_old"}),
        on="player_id", how="left",
    )
    qual = merged[(merged["possessions"] >= args.min_poss)
                  & merged["rapm_old"].notna()].copy()
    qual["delta"] = qual["rapm"] - qual["rapm_old"]
    movers = qual[qual["delta"].abs() >= args.min_delta] \
                .sort_values("delta", key=lambda s: s.abs(), ascending=False)
    risers = movers[movers["delta"] > 0].head(6)
    fallers = movers[movers["delta"] < 0].head(6)

    # Artifact diffs
    with open(art_path, "rb") as f:
        a_new = pickle.load(f)
    if art_prev.exists():
        with open(art_prev, "rb") as f:
            a_old = pickle.load(f)
    else:
        a_old = {"alpha": 0.0, "gamma": 0.0, "n_train": 0, "cal_max_date": "—"}

    embed = _discord.retrain_embed(
        rapm_n_old=len(old), rapm_n_new=len(new),
        movers_up=[(r["player_name"], float(r["rapm_old"]), float(r["rapm"]))
                   for _, r in risers.iterrows()],
        movers_dn=[(r["player_name"], float(r["rapm_old"]), float(r["rapm"]))
                   for _, r in fallers.iterrows()],
        alpha_old=float(a_old["alpha"]), alpha_new=float(a_new["alpha"]),
        gamma_old=float(a_old["gamma"]), gamma_new=float(a_new["gamma"]),
        n_train_old=int(a_old["n_train"]), n_train_new=int(a_new["n_train"]),
        cal_max_old=str(a_old["cal_max_date"]),
        cal_max_new=str(a_new["cal_max_date"]),
    )
    _discord.post("", embeds=[embed])
    print(f"posted retrain summary: "
          f"{len(risers)} risers, {len(fallers)} fallers, "
          f"α {a_old['alpha']:+.3f}→{a_new['alpha']:+.3f}, "
          f"γ {a_old['gamma']:+.3f}→{a_new['gamma']:+.3f}",
          file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
