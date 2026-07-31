#!/usr/bin/env python3
"""Validate that the feature values used in recent predictions are correct.

For each row in paper_trades.csv:
  1. Reconstruct each player's state by querying the feature parquets
     the same way predict_today.py does
  2. Show p1 vs p2 side-by-side for the key features
  3. Compute days_since_last (freshness check)
  4. Flag suspicious values: stale dates, default values, NaN, wrong-tour

Optionally cross-check against a known-good reference (sample of stars
with their validate_elo.py top-N values).

Usage:
    python3 tennis/scripts/validate_inference_features.py
    python3 tennis/scripts/validate_inference_features.py --limit 5
    python3 tennis/scripts/validate_inference_features.py --snapshot embed-v3
"""

from __future__ import annotations

import argparse
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data" / "historical"
PAPER_CSV = ROOT / "data" / "paper_trades.csv"

sys.path.insert(0, str(ROOT / "scripts"))
from predict_today import (  # noqa: E402
    _build_player_state, _per_surface_state, _h2h_state,
    build_feature_row,
)

pd.set_option("display.width", 160)
pd.set_option("display.max_columns", 30)

# Known-good reference values from validate_elo.py top-N tables (2026-05-11).
# Used to detect mismatch when these stars appear in predictions.
KNOWN_ELO_REFERENCE = {
    ("atp", "Jannik Sinner"):   {"elo_overall": 2292, "elo_clay": 2149},
    ("atp", "Carlos Alcaraz"):  {"elo_overall": 2210, "elo_clay": 2183},
    ("atp", "Novak Djokovic"):  {"elo_overall": 2114, "elo_clay": 2073},
    ("atp", "Alexander Zverev"):{"elo_overall": 2021, "elo_clay": 2003},
    ("wta", "Aryna Sabalenka"): {"elo_overall": 2210, "elo_clay": 2107},
    ("wta", "Elena Rybakina"):  {"elo_overall": 2140, "elo_clay": 2021},
    ("wta", "Iga Swiatek"):     {"elo_overall": 2026, "elo_clay": 2108},
    ("wta", "Coco Gauff"):      {"elo_overall": 2023, "elo_clay": 2049},
    ("wta", "Mirra Andreeva"):  {"elo_overall": 1995, "elo_clay": 2015},
    ("wta", "Jessica Pegula"):  {"elo_overall": 2057, "elo_clay": 1900},
    ("wta", "Madison Keys"):    {"elo_overall": 1917, "elo_clay": 1924},
}


def load_states():
    matches = pd.read_parquet(DATA / "matches.parquet")
    elo = pd.read_parquet(DATA / "elo.parquet")
    rf  = pd.read_parquet(DATA / "rolling_form.parquet")
    h2h = pd.read_parquet(DATA / "h2h.parquet")
    fat = pd.read_parquet(DATA / "fatigue.parquet")
    sv  = pd.read_parquet(DATA / "serve_features.parquet")
    inj_path = DATA / "injury_proxy.parquet"
    inj = pd.read_parquet(inj_path) if inj_path.exists() else None
    mot_path = DATA / "motivation_features.parquet"
    mot = pd.read_parquet(mot_path) if mot_path.exists() else None
    ov = _build_player_state(matches, elo, rf, h2h, fat, sv, inj, mot)
    sf = _per_surface_state(matches, elo, rf, sv)
    h2 = _h2h_state(matches, h2h)
    return matches, ov, sf, h2


def show_one(row, ov, sf, h2, today):
    tour = row["tour"]
    surface = row["surface"]
    p1_id, p2_id = int(row["p1_id"]), int(row["p2_id"])
    p1_name, p2_name = row["p1_name"], row["p2_name"]
    pm_p1 = float(row["p_pm_p1"])

    ov1 = ov.get((tour, p1_id), {})
    ov2 = ov.get((tour, p2_id), {})
    sf1 = sf.get((tour, p1_id, surface), ov1)
    sf2 = sf.get((tour, p2_id, surface), ov2)

    # Days since last match (freshness)
    today_dt = pd.Timestamp(today.replace(tzinfo=None))
    def _days_idle(entry):
        d = entry.get("last_match_date") if entry else None
        return (today_dt - pd.Timestamp(d)).days if d is not None else None
    days_p1 = _days_idle(ov1)
    days_p2 = _days_idle(ov2)
    surf_days_p1 = _days_idle(sf1)
    surf_days_p2 = _days_idle(sf2)

    decision = row["decision"]
    side = row["side"]
    p_blend = float(row["p_blend"])
    p_pm = float(row["p_pm_p1"])
    edge = float(row["edge_p1"])
    stake = float(row["stake"])
    print(f"\n{'='*100}")
    print(f"  {decision}  {tour.upper()}/{surface}  {row['tournament_pm']}  ({row['snapshot']})")
    print(f"  {p1_name} (id={p1_id}) vs {p2_name} (id={p2_id})")
    print(f"  model blend={p_blend:.3f}  market={p_pm:.3f}  edge={edge:+.3f}  "
            f"side={side}  stake=${stake:.2f}")
    print(f"  match starts {row['gst_utc']}")
    print('='*100)

    # Freshness
    print(f"\n[freshness]")
    print(f"  p1 last match: {ov1.get('last_match_date')}  ({days_p1}d ago)  "
            f"surface={ov1.get('last_surface')}  event={ov1.get('last_tournament')}")
    print(f"  p2 last match: {ov2.get('last_match_date')}  ({days_p2}d ago)  "
            f"surface={ov2.get('last_surface')}  event={ov2.get('last_tournament')}")
    print(f"  p1 last on {surface}: {sf1.get('last_match_date')}  ({surf_days_p1}d ago)")
    print(f"  p2 last on {surface}: {sf2.get('last_match_date')}  ({surf_days_p2}d ago)")

    # Side-by-side feature table
    def _fmt(v, f=".2f"):
        if v is None:
            return "—"
        try:
            x = float(v)
            if x != x: return "—"
            return format(x, f)
        except (TypeError, ValueError):
            return str(v)

    rows = []
    rows.append(("elo_overall",  _fmt(ov1.get("elo_overall"), ".0f"),
                                   _fmt(ov2.get("elo_overall"), ".0f")))
    rows.append((f"elo_{surface.lower()}",
                 _fmt(sf1.get("elo_surf", ov1.get("elo_overall")), ".0f"),
                 _fmt(sf2.get("elo_surf", ov2.get("elo_overall")), ".0f")))
    rows.append(("n_overall",    _fmt(ov1.get("n_overall"), ".0f"),
                                   _fmt(ov2.get("n_overall"), ".0f")))
    rows.append(("n_surf",       _fmt(sf1.get("n_surf"), ".0f"),
                                   _fmt(sf2.get("n_surf"), ".0f")))
    rows.append(("rank",         _fmt(ov1.get("p1_rank"), ".0f"),
                                   _fmt(ov2.get("p1_rank"), ".0f")))
    rows.append(("age",          _fmt(ov1.get("p1_age"), ".1f"),
                                   _fmt(ov2.get("p1_age"), ".1f")))
    rows.append(("height",       _fmt(ov1.get("p1_ht"), ".0f"),
                                   _fmt(ov2.get("p1_ht"), ".0f")))
    rows.append(("hand",         ov1.get("p1_hand") or "?",
                                   ov2.get("p1_hand") or "?"))
    rows.append(("surf_winrate_l20", _fmt(sf1.get("surf_winrate_l20"), ".2f"),
                                       _fmt(sf2.get("surf_winrate_l20"), ".2f")))
    rows.append(("surf_setwin_l20",  _fmt(sf1.get("surf_setwin_l20"), ".2f"),
                                       _fmt(sf2.get("surf_setwin_l20"), ".2f")))
    rows.append(("overall_winrate_l20", _fmt(ov1.get("overall_winrate_l20"), ".2f"),
                                          _fmt(ov2.get("overall_winrate_l20"), ".2f")))
    rows.append(("serve_holdpct",    _fmt(sf1.get("serve_holdpct_l20"), ".3f"),
                                       _fmt(sf2.get("serve_holdpct_l20"), ".3f")))
    rows.append(("serve_ptwon",      _fmt(sf1.get("serve_ptwon_l20"), ".3f"),
                                       _fmt(sf2.get("serve_ptwon_l20"), ".3f")))
    rows.append(("serve_retptwon",   _fmt(sf1.get("serve_retptwon_l20"), ".3f"),
                                       _fmt(sf2.get("serve_retptwon_l20"), ".3f")))
    rows.append(("days_idle",        _fmt(days_p1, ".0f"),
                                       _fmt(days_p2, ".0f")))
    rows.append(("decay_ret",        _fmt(ov1.get("decay_ret"), ".3f"),
                                       _fmt(ov2.get("decay_ret"), ".3f")))
    rows.append(("decay_wo",         _fmt(ov1.get("decay_wo"), ".3f"),
                                       _fmt(ov2.get("decay_wo"), ".3f")))

    print(f"\n[features]")
    print(f"  {'feature':<24} {'p1='+p1_name:<32} {'p2='+p2_name:<32}")
    for label, v1, v2 in rows:
        print(f"  {label:<24} {v1:>30} {v2:>30}")

    # H2H lookup
    a, b = sorted((p1_id, p2_id))
    h_state = h2.get((tour, a, b), {})
    print(f"\n[h2h] n_total={h_state.get('h2h_n_total', 0)}  "
            f"p1_winrate={_fmt(h_state.get('h2h_p1_winrate'), '.3f')}  "
            f"last_meeting={h_state.get('last_match_date')}")

    # Sanity flags
    flags = []
    for who, name, days, st in (("p1", p1_name, days_p1, ov1),
                                  ("p2", p2_name, days_p2, ov2)):
        if days is None:
            flags.append(f"⚠️  {who} ({name}) has NO history in matches.parquet — feature defaults used")
        elif days > 60:
            flags.append(f"⚠️  {who} ({name}) last match was {days}d ago — Elo decay region")
        # Default-Elo check
        elo_o = st.get("elo_overall")
        if elo_o is None or (isinstance(elo_o, float) and (np.isnan(elo_o) or elo_o == 1500.0)):
            flags.append(f"⚠️  {who} ({name}) elo_overall is default 1500 — unseen or new player")
    # Reference cross-check
    for who, name, st in (("p1", p1_name, ov1), ("p2", p2_name, ov2)):
        ref = KNOWN_ELO_REFERENCE.get((tour, name))
        if ref:
            actual = st.get("elo_overall")
            if actual is not None:
                err = abs(actual - ref["elo_overall"])
                tag = "✓" if err < 20 else "⚠️"
                flags.append(f"{tag}  {who} {name}: elo_overall={actual:.0f} "
                              f"vs reference={ref['elo_overall']} (Δ={err:.0f})")
    if flags:
        print(f"\n[checks]")
        for f in flags:
            print(f"  {f}")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--limit", type=int, default=8)
    ap.add_argument("--snapshot", default=None,
                    help="Filter to a specific snapshot label")
    ap.add_argument("--tour", choices=("atp", "wta", "both"), default="both")
    ap.add_argument("--clay-only", action="store_true")
    ap.add_argument("--bet-only", action="store_true")
    args = ap.parse_args()

    df = pd.read_csv(PAPER_CSV)
    if args.snapshot:
        df = df[df["snapshot"] == args.snapshot]
    if args.tour != "both":
        df = df[df["tour"] == args.tour]
    if args.clay_only:
        df = df[df["surface"] == "Clay"]
    if args.bet_only:
        df = df[df["decision"] == "BET"]
    # Most recent first
    df = df.sort_values("predict_utc", ascending=False).head(args.limit)
    print(f"validating {len(df)} predictions")
    if df.empty:
        print("no matches found")
        return 0

    matches, ov, sf, h2 = load_states()
    today = datetime.now(timezone.utc)
    for _, row in df.iterrows():
        show_one(row, ov, sf, h2, today)

    return 0


if __name__ == "__main__":
    sys.exit(main())
