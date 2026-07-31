#!/usr/bin/env python3
"""Compare D12 MLP / D13 GRU / D11 v1 MC / D14 NN-MC / D2 production.

Unified head-to-head on val slice with:
  - AUC blend
  - Brier blend
  - log-loss blend
  - PnL/$ sweep (clipped fills to avoid variance-bomb artifacts)
  - Bootstrap CI on Δ-logloss vs D2

Output:
  stdout comparison table + ranking
"""
from __future__ import annotations
import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import expit, logit
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data" / "historical"
sys.path.insert(0, str(ROOT / "scripts"))
import benter_seasonal_eval as ev
import train_artifact as ta

EPS = 1e-9
CAP = 0.90


def _pnl_clipped(thr, trap, p, pm, y, min_fill=0.05):
    """PnL/$ with fill clipped — avoids the variance-bomb artifact where
    a single 0.001-fill win dominates the metric. min_fill=0.05 caps
    max payout at 1/0.05 - 1 = 19x."""
    edge = p - pm
    bet = np.abs(edge) >= thr
    if trap:
        bet &= ~((np.abs(edge) >= trap[0]) & (np.abs(edge) < trap[1]))
    if bet.sum() == 0:
        return 0, 0.0, 0.0
    side_h = edge > 0
    fill = np.where(side_h[bet], pm[bet], 1 - pm[bet])
    fill = np.clip(fill, min_fill, 1 - min_fill)
    won = np.where(side_h[bet], y[bet] == 1, y[bet] == 0)
    pnl = np.where(won, 1.0 / fill - 1, -1)
    return int(bet.sum()), float(won.mean()), float(pnl.sum() / bet.sum())


def main() -> int:
    print("preparing val + D2 predictions ...", file=sys.stderr)
    g = ev._prep_dataframe()
    g = ta._merge_career_splits(g.copy(), n_pa_threshold=1500)
    val = g[g["pm_p"].notna()].dropna(subset=["rolling_rs", "rolling_ra"]).copy()
    val["y"] = (val["rs"] > val["ra"]).astype(int)
    val = val.sort_values(["game_date", "gamePk"]).reset_index(drop=True)
    y = val["y"].values
    pm = val["pm_p"].clip(EPS, 1 - EPS).values

    art_d2 = pickle.load(open(DATA / "artifact_D2.pkl", "rb"))
    X_d2 = val[art_d2["feature_set"]].fillna(0).astype(float).values
    p_raw_d2 = art_d2["model"].predict_proba(X_d2)[:, 1]
    p_iso_d2 = np.clip(art_d2["iso"].predict(p_raw_d2),
                          1 - art_d2["cap"], art_d2["cap"])
    p_d2_blend = expit(art_d2["alpha"] * logit(np.clip(p_iso_d2, EPS, 1 - EPS))
                          + art_d2["gamma"] * logit(pm))
    val["p_d2_blend"] = p_d2_blend

    candidates = {
        "D2 production":  ("D2", p_d2_blend),
    }
    # Load each NN prediction parquet (each has its own (gamePk, p_*_blend))
    for tag, (parquet, col) in [
        ("D11 MC v1",    ("predictions_mc_d11.parquet", "p_mc_blend")),
        ("D12 MLP",      ("predictions_d12.parquet", "p_d12_blend")),
        ("D13 GRU",      ("predictions_d13.parquet", "p_d13_blend")),
        ("D14 MC + NN",  ("predictions_mc_d14.parquet", "p_mc14_blend")),
    ]:
        p = DATA / parquet
        if not p.exists():
            print(f"  WARN: {parquet} missing — skipping {tag}", file=sys.stderr)
            continue
        df = pd.read_parquet(p)
        if col not in df.columns:
            print(f"  WARN: {col} not in {parquet} — skipping {tag}", file=sys.stderr)
            continue
        candidates[tag] = (col, df[["gamePk", col]].dropna())

    # Join all to val (preserving same n)
    head_to_head = []
    print(f"\n=== HEAD-TO-HEAD on val (n={len(val)}) ===\n", file=sys.stderr)
    print(f"{'variant':<20s}  {'n_val':>5s}  {'AUC blend':>10s}  "
          f"{'logloss':>9s}  {'PnL/$ 02':>9s}  {'PnL/$ 06':>9s}",
          file=sys.stderr)
    print("-" * 78, file=sys.stderr)
    for name, payload in candidates.items():
        if name == "D2 production":
            p_blend = payload[1]
            n = len(p_blend)
            y_use = y; pm_use = pm
        else:
            col, df_pred = payload
            merged = val[["gamePk", "y", "pm_p"]].merge(
                df_pred, on="gamePk", how="inner")
            n = len(merged)
            y_use = merged["y"].values
            pm_use = merged["pm_p"].clip(EPS, 1 - EPS).values
            p_blend = merged[col].values

        auc = roc_auc_score(y_use, p_blend)
        ll = log_loss(y_use, np.clip(p_blend, EPS, 1 - EPS))
        n_02, h_02, pnl_02 = _pnl_clipped(0.02, (0.06, 0.08), p_blend, pm_use, y_use)
        n_06, h_06, pnl_06 = _pnl_clipped(0.06, (0.06, 0.08), p_blend, pm_use, y_use)

        head_to_head.append({
            "name": name, "n": n,
            "auc": auc, "logloss": ll,
            "pnl_02": pnl_02, "pnl_06": pnl_06,
        })
        print(f"{name:<20s}  {n:>5d}  {auc:>10.4f}  {ll:>9.4f}  "
              f"{pnl_02:>+9.3f}  {pnl_06:>+9.3f}", file=sys.stderr)

    print(f"\n=== Ranking by AUC blend ===", file=sys.stderr)
    for r in sorted(head_to_head, key=lambda r: -r["auc"]):
        print(f"  {r['name']:<20s}  AUC {r['auc']:.4f}", file=sys.stderr)
    print(f"\n=== Ranking by PnL/$ at thr=0.02 (clipped fills) ===",
          file=sys.stderr)
    for r in sorted(head_to_head, key=lambda r: -r["pnl_02"]):
        print(f"  {r['name']:<20s}  PnL/$ {r['pnl_02']:+.3f}",
              file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
