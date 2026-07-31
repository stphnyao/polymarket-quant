"""Mark non-pretip duplicate BET rows so the dashboard shows only one opp per game.

For each sport, group BET rows by opp key (gamePk+side+variant / slug+side / etc.).
Within each group:
  - Canonical row = earliest pretip* by timestamp if any pretip row exists,
    else earliest by timestamp.
  - All other rows in the group are marked SUPERSEDED (or bet=0 for LoL).

Run with --apply to actually write the CSVs; default is dry-run.
"""
from __future__ import annotations

import argparse
import pandas as pd
from pathlib import Path


CONFIGS = [
    {
        "sport": "mlb",
        "csv": "/opt/paper-mlb/data/paper_trades.csv",
        "decision_col": "decision",
        "bet_value": "BET",
        "opp_keys": ["gamePk", "side", "variant"],
        "snapshot_col": "snapshot",
        "pretip_match": lambda s: s == "pretip",
        "ts_col": "logged_at",
        "mark": "outcome",
    },
    {
        "sport": "nba",
        "csv": "/opt/paper-rapm/data/paper_trades.csv",
        "decision_col": "decision",
        "bet_value": "BET",
        "opp_keys": ["game_id", "side"],
        "snapshot_col": "snapshot",
        "pretip_match": lambda s: s == "pretip",
        "ts_col": "logged_at",
        "mark": "outcome",
    },
    {
        "sport": "wnba",
        "csv": "/opt/paper-wnba/data/paper_trades.csv",
        "decision_col": "decision",
        "bet_value": "BET",
        "opp_keys": ["gamePk", "side", "variant"],
        "snapshot_col": "snapshot",
        "pretip_match": lambda s: s == "pretip",
        "ts_col": "snapshot_ts",
        # WNBA has no outcome col → flip decision so BET filter excludes it.
        "mark": "decision",
    },
    {
        "sport": "tennis",
        "csv": "/opt/paper-tennis/data/paper_trades.csv",
        "decision_col": "decision",
        "bet_value": "BET",
        "opp_keys": ["match_date", "p1_id", "p2_id", "side"],
        "snapshot_col": "snapshot",
        # tennis uses pretip-08, pretip-11, etc. Treat all pretip-* as pretip.
        "pretip_match": lambda s: isinstance(s, str) and s.startswith("pretip"),
        "ts_col": "predict_utc",
        "mark": "outcome",
    },
    {
        # SC2's pretip job re-logs a still-upcoming match every day until it
        # is played, so one match could accumulate seven BET rows settling off
        # a single result (sc2-clem-lambo-2026-05-24 did exactly that). Same
        # latest-decision-wins rule as LoL, which also has no snapshot column.
        "sport": "sc2",
        "csv": "/opt/paper-sc2/data/paper_trades.csv",
        "decision_col": "decision",
        "bet_value": "BET",
        "opp_keys": ["pm_event_slug", "side"],
        "snapshot_col": None,
        "pretip_match": None,
        "ts_col": "decision_at_utc",
        "mark": "outcome",
    },
    {
        "sport": "lol",
        "csv": "/opt/paper-lol/data/paper_trades.csv",
        "decision_col": "bet",   # integer 1/0
        "bet_value": 1,
        "opp_keys": ["slug", "side"],
        "snapshot_col": None,    # no snapshot col — first-by-ts wins
        "pretip_match": None,
        "ts_col": "decision_at_utc",
        "mark": "bet",            # set bet=0 to exclude
    },
]


_SNAPSHOT_RANK = {
    "overnight": 0, "morning": 1, "manual": 2,
    "pretip": 3, "game_t15": 4, "final": 5,
}


def pick_canonical(group: pd.DataFrame, cfg: dict) -> int:
    """Return the index of the canonical row within a group.

    Canonical = LATEST snapshot (game_t15 > pretip > overnight), with
    ts tiebreak among same-rank rows. This MATCHES settle_paper.py's
    "_mark_superseded_rows" policy so the two scripts agree on which
    row survives.

    Earlier versions picked the EARLIEST pretip — cleaner in the
    dashboard "first read" view but it collided with settle_paper
    when multiple BET snapshots stacked on the same
    (gamePk, side, variant). dedup running AFTER settle would
    overwrite the W/L outcome with SUPERSEDED; running BEFORE settle
    would leave the row settle_paper expected to settle marked
    SUPERSEDED so settle skipped it. Five 2026-05-20 MLB D12 trades
    got stuck pending-forever this way. Fixed 2026-05-22 by making
    dedup's canonical = settle's canonical so both can mark the same
    earlier-snapshot rows SUPERSEDED without conflict.
    """
    if cfg["snapshot_col"]:
        snap_col = cfg["snapshot_col"]
        pretip_match = cfg.get("pretip_match")

        def _rank(s):
            if not isinstance(s, str):
                return -1
            # Direct match (mlb / nba / wnba use literal "pretip")
            if s in _SNAPSHOT_RANK:
                return _SNAPSHOT_RANK[s]
            # Tennis uses pretip-08, pretip-11, … — normalize via cfg
            if pretip_match and pretip_match(s):
                return _SNAPSHOT_RANK["pretip"]
            return -1

        ranks = group[snap_col].map(_rank)
        max_rank = ranks.max()
        latest = group[ranks == max_rank]
        return latest[cfg["ts_col"]].astype(str).idxmax()
    return group[cfg["ts_col"]].astype(str).idxmax()


def process_sport(cfg: dict, apply: bool) -> dict:
    csv = Path(cfg["csv"])
    if not csv.exists():
        return {"sport": cfg["sport"], "status": "skip (no csv)"}
    df = pd.read_csv(csv)
    decision_col = cfg["decision_col"]
    bet_val = cfg["bet_value"]
    # BET filter — exclude already-superseded rows
    if decision_col == "bet":
        bets = df[df[decision_col].fillna(0).astype(int) == bet_val]
    else:
        bets = df[df[decision_col] == bet_val]
        if "outcome" in df.columns:
            # Defensive: never overwrite SUPERSEDED OR any terminal
            # settled outcome. Without this, dedup running after settle
            # would corrupt a W/L row by marking it SUPERSEDED.
            bets = bets[~bets["outcome"].fillna("").isin(
                ["SUPERSEDED", "W", "L", "PUSH"])]
    # Group
    keys = cfg["opp_keys"]
    missing = [k for k in keys if k not in df.columns]
    if missing:
        return {"sport": cfg["sport"], "status": f"missing keys: {missing}"}
    # Make ts_col stable (string sort works for ISO timestamps)
    ts = cfg["ts_col"]
    if ts not in df.columns:
        return {"sport": cfg["sport"], "status": f"missing ts col {ts}"}

    n_before = len(bets)
    superseded_idx: list[int] = []
    canonical_idx: list[int] = []
    for _, group in bets.groupby(keys, dropna=False):
        if len(group) <= 1:
            canonical_idx.extend(group.index.tolist())
            continue
        canon = pick_canonical(group, cfg)
        canonical_idx.append(canon)
        for idx in group.index:
            if idx != canon:
                superseded_idx.append(idx)

    n_dedup = len(superseded_idx)
    # Apply
    mark_col = cfg["mark"]
    if apply and n_dedup:
        if mark_col == "outcome":
            if "outcome" not in df.columns:
                return {"sport": cfg["sport"], "status": "no outcome col, cannot mark"}
            # tennis: outcome may be float64 (all-NaN); coerce to object
            if df["outcome"].dtype != object:
                df["outcome"] = df["outcome"].astype(object)
            for idx in superseded_idx:
                df.at[idx, "outcome"] = "SUPERSEDED"
        elif mark_col == "decision":
            if df["decision"].dtype != object:
                df["decision"] = df["decision"].astype(object)
            for idx in superseded_idx:
                df.at[idx, "decision"] = "SUPERSEDED"
        elif mark_col == "bet":
            for idx in superseded_idx:
                df.at[idx, "bet"] = 0
        df.to_csv(csv, index=False)

    return {
        "sport": cfg["sport"],
        "csv": str(csv),
        "active_bets_before": n_before,
        "unique_opps": len(canonical_idx),
        "rows_marked_superseded": n_dedup,
        "applied": apply,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--apply", action="store_true", help="write changes; default dry-run")
    args = ap.parse_args()
    for cfg in CONFIGS:
        r = process_sport(cfg, apply=args.apply)
        print(r)


if __name__ == "__main__":
    main()
