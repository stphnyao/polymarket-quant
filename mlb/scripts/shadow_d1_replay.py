#!/usr/bin/env python3
"""D1 shadow replay — replays settled paper trades through artifact_D1.pkl.

Run after run_refresh.sh nightly. For each variant=D row in paper_trades.csv,
re-predicts the game with artifact_D1.pkl (D + 5 career L/R split features)
and writes a parallel paper_trades_d1.csv recording what D1 would have done.

Methodology:
  - Uses the recorded pretip PM price from the original D row (`p_pm_home`)
    — D1 sees the same market as D did.
  - Career splits are computed leak-free (shift+cumsum, see build_career_splits.py)
    so even though the parquet was rebuilt with this game's data, the row
    for game G encodes career-BEFORE-G.
  - Maintains a separate D1 bankroll starting at the same point D started.
  - Settles against the actual outcome recorded in the D row.

Re-entrant: skips rows already in paper_trades_d1.csv (by (logged_at, gamePk)).

Output: /opt/paper-mlb/data/paper_trades_d1.csv (same schema as paper_trades.csv).
"""
from __future__ import annotations
import argparse
import csv
import pickle
import sys
import warnings
from datetime import datetime
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.special import expit, logit
warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data" / "historical"
PAPER_CSV = ROOT / "data" / "paper_trades.csv"
SHADOW_CSV = ROOT / "data" / "paper_trades_d1.csv"
ARTIFACT_PATH = DATA / "artifact_D1.pkl"
FEATURES_PATH = DATA / "features.parquet"
CAREER_PATH = DATA / "career_splits_features.parquet"

START_BANKROLL = 100.0
TAKER_FEE = 0.01


def _load_bundle() -> dict:
    if not ARTIFACT_PATH.exists():
        raise FileNotFoundError(f"{ARTIFACT_PATH} not found")
    with ARTIFACT_PATH.open("rb") as f:
        return pickle.load(f)


def _kelly(p: float, fill: float, kf: float, cap: float = 0.90) -> float:
    p = min(p, cap)
    b = (1 - fill) / fill
    edge = p * b - (1 - p)
    if edge <= 0 or fill >= 0.99:
        return 0.0
    return kf * edge / b


def _build_feature_matrix(rows: pd.DataFrame, feats: list[str]) -> np.ndarray:
    """rows: paper_trades.csv slice for variant D. We look up each
    (gamePk, home_team_id) in features.parquet + career_splits_features.parquet
    and stack into a matrix matching the bundle's feature_set order."""
    f = pd.read_parquet(FEATURES_PATH)
    f["gamePk"] = f["gamePk"].astype(int)
    f["team_id"] = f["team_id"].astype(int)
    if CAREER_PATH.exists():
        cs = pd.read_parquet(CAREER_PATH)
        cs["gamePk"] = cs["gamePk"].astype(int)
        cs["team_id"] = cs["team_id"].astype(int)
        cs_cols = [c for c in cs.columns if c.startswith("lineup_career_")]
        f = f.merge(cs[["gamePk", "team_id"] + cs_cols],
                      on=["gamePk", "team_id"], how="left")

    # paper_trades.csv records HOME side as the team_id. We need the home-
    # perspective row from features.parquet (is_home=1).
    home_rows = f[f["is_home"] == 1].copy()
    home_rows["gamePk"] = home_rows["gamePk"].astype(int)

    # Index by gamePk for fast lookup
    by_pk = {int(r["gamePk"]): r for _, r in home_rows.iterrows()}

    X = np.full((len(rows), len(feats)), np.nan)
    found = 0
    for i, (_, row) in enumerate(rows.iterrows()):
        pk = int(row["gamePk"])
        fr = by_pk.get(pk)
        if fr is None:
            continue
        for j, fname in enumerate(feats):
            v = fr.get(fname)
            if v is not None and not pd.isna(v):
                X[i, j] = float(v)
        found += 1
    print(f"  feature rows resolved: {found}/{len(rows)}", file=sys.stderr)
    X = np.nan_to_num(X, nan=0.0)
    return X


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--date", default=None,
                       help="ISO date — replay only D rows logged on this date")
    ap.add_argument("--all", action="store_true",
                       help="replay every variant=D row, ignoring SHADOW_CSV state")
    args = ap.parse_args()

    if not PAPER_CSV.exists():
        print(f"ERROR: {PAPER_CSV} not found", file=sys.stderr)
        return 1
    bundle = _load_bundle()
    feats = bundle["feature_set"]
    model = bundle["model"]
    iso = bundle["iso"]
    use_iso = bundle.get("use_iso", True)
    alpha = bundle["alpha"]
    gamma = bundle["gamma"]
    cap = bundle.get("cap", 0.90)
    thr = bundle.get("edge_threshold", 0.02)
    kelly_frac = bundle.get("kelly_frac", 0.10)
    print(f"  D1 bundle: {len(feats)} feats  α={alpha:+.3f}  γ={gamma:+.3f}  "
            f"thr={thr}  kelly_frac={kelly_frac}", file=sys.stderr)

    df = pd.read_csv(PAPER_CSV)
    df = df[df["variant"] == "D"].copy()
    print(f"  variant=D rows in paper_trades.csv: {len(df):,}", file=sys.stderr)

    # Skip rows already replayed
    already: set[tuple[str, int]] = set()
    if SHADOW_CSV.exists() and not args.all:
        prev = pd.read_csv(SHADOW_CSV)
        for _, r in prev.iterrows():
            already.add((str(r["logged_at"]), int(r["gamePk"])))

    if args.date:
        df = df[df["game_date"] == args.date].copy()
    df = df[~df.apply(lambda r: (str(r["logged_at"]), int(r["gamePk"]))
                            in already, axis=1)].copy()
    df = df.sort_values(["logged_at", "gamePk"]).reset_index(drop=True)
    print(f"  to replay: {len(df):,} D rows", file=sys.stderr)
    if df.empty:
        print("  nothing to replay — exiting.", file=sys.stderr)
        return 0

    # Build feature matrix
    X = _build_feature_matrix(df, feats)
    p_raw = model.predict_proba(X)[:, 1]
    if use_iso:
        p_iso = np.clip(iso.predict(p_raw), 1 - cap, cap)
    else:
        p_iso = np.clip(p_raw, 1 - cap, cap)

    # Maintain D1 bankroll chronologically. Start at the same level as D
    # started (look at first row of the original D paper trades).
    first_d = pd.read_csv(PAPER_CSV)
    first_d = first_d[first_d["variant"] == "D"].sort_values("logged_at")
    if len(first_d):
        bk0 = float(first_d.iloc[0]["bankroll"])
    else:
        bk0 = START_BANKROLL

    # If SHADOW_CSV already has rows, resume bankroll from last
    if SHADOW_CSV.exists() and not args.all:
        prev = pd.read_csv(SHADOW_CSV)
        if len(prev):
            bk = float(prev.iloc[-1]["bankroll"])
        else:
            bk = bk0
    else:
        bk = bk0

    # Replay each game
    out_rows = []
    for i, (_, r) in enumerate(df.iterrows()):
        p_market = float(r["p_pm_home"])
        p_market_c = float(np.clip(p_market, 1e-3, 1 - 1e-3))
        p_blend = float(expit(alpha * logit(p_iso[i]) + gamma * logit(p_market_c)))
        edge_home = p_blend - p_market
        edge_away = -edge_home

        outcome = str(r.get("outcome", "")).upper()  # 'W'/'L'/'PASS' from D's side
        home_won_orig = None
        if outcome in ("W", "L"):
            d_side = str(r.get("side", "")).upper()
            if d_side == "HOME":
                home_won_orig = 1 if outcome == "W" else 0
            elif d_side == "AWAY":
                home_won_orig = 0 if outcome == "W" else 1

        if abs(edge_home) < thr:
            side = "PASS"
            stake = pnl = 0.0
            fill = float("nan")
        elif edge_home > 0:
            side = "HOME"; fill = min(p_market + TAKER_FEE, 0.99)
            stake = bk * _kelly(p_blend, fill, kelly_frac, cap)
            if stake < 0.5:
                side = "PASS"; stake = pnl = 0.0
            else:
                won = home_won_orig
                if won is None:
                    side = "PASS"; stake = pnl = 0.0
                else:
                    pnl = (stake / fill - stake) if won == 1 else -stake
        else:
            side = "AWAY"; fill = min((1 - p_market) + TAKER_FEE, 0.99)
            stake = bk * _kelly(1 - p_blend, fill, kelly_frac, cap)
            if stake < 0.5:
                side = "PASS"; stake = pnl = 0.0
            else:
                won = (1 - home_won_orig) if home_won_orig is not None else None
                if won is None:
                    side = "PASS"; stake = pnl = 0.0
                else:
                    pnl = (stake / fill - stake) if won == 1 else -stake

        bk += pnl
        out_rows.append({
            "logged_at": r["logged_at"],
            "game_date": r["game_date"],
            "gamePk": int(r["gamePk"]),
            "snapshot": r.get("snapshot", ""),
            "variant": "D1",
            "side": side,
            "home_abbr": r.get("home_abbr", ""),
            "away_abbr": r.get("away_abbr", ""),
            "home_sp": r.get("home_sp", ""),
            "away_sp": r.get("away_sp", ""),
            "p_raw": float(p_raw[i]),
            "p_cal": float(p_iso[i]),
            "p_pm_home": p_market,
            "p_blend_home": p_blend,
            "edge_home": edge_home,
            "edge_away": edge_away,
            "fill": fill,
            "kelly_frac": kelly_frac,
            "stake": stake,
            "bankroll": bk,
            "token_id": r.get("token_id", ""),
            "outcome": ("PASS" if side == "PASS"
                              else ("W" if pnl > 0 else "L")),
            "pnl": pnl,
            "closing_pm": r.get("closing_pm", ""),
            "clv": r.get("clv", ""),
            "decision": ("PASS" if side == "PASS" else "BET"),
        })

    # Append to SHADOW_CSV
    write_header = not SHADOW_CSV.exists() or args.all
    mode = "w" if args.all else "a"
    with SHADOW_CSV.open(mode, newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(out_rows[0].keys()))
        if write_header:
            w.writeheader()
        for ro in out_rows:
            w.writerow(ro)
    print(f"  wrote {len(out_rows):,} rows to {SHADOW_CSV}", file=sys.stderr)

    # Summary
    bets = [r for r in out_rows if r["side"] != "PASS"]
    wins = sum(1 for r in bets if r["pnl"] > 0)
    total_pnl = sum(r["pnl"] for r in bets)
    total_stake = sum(r["stake"] for r in bets)
    print(f"\n  shadow summary (this run):", file=sys.stderr)
    print(f"    rows replayed: {len(out_rows):,}", file=sys.stderr)
    print(f"    bets:          {len(bets):,}  "
            f"(hit {wins}/{len(bets) if bets else 1} = "
            f"{wins/max(1,len(bets))*100:.1f}%)", file=sys.stderr)
    print(f"    PnL:           ${total_pnl:+.2f}  "
            f"(stake ${total_stake:.2f}, "
            f"PnL/$ {total_pnl/total_stake*100:+.2f}%)" if total_stake
            else f"    PnL:           $0.00 (no bets)",
            file=sys.stderr)
    print(f"    end bankroll:  ${bk:.2f}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
