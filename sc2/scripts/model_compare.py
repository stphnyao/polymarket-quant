#!/usr/bin/env python3
"""Cross-model AUC comparison for the SC2 v0 fundamental.

Compares ExtraTrees / CatBoost / XGBoost on:
  - the full 25-feature set
  - the 7-feature rating-only set (per ablation)

Reports AUC + log-loss + accuracy on:
  - S1 in-sample
  - S1 5-fold OOF (honest fundamental ceiling)
  - S2 cal panel
  - S3 OOS test
  - S2+S3 bulk

HP defaults are the per-sport-robust values we converged on elsewhere:
  ExtraTrees   n=300, max_depth=10, min_samples_leaf=20  (tennis v3)
  CatBoost     50 / 3 / 0.05 / l2=3                       (MLB D2 winner)
  XGBoost      200 / depth 4 / lr 0.05                    (LoL v1 best)
"""
from __future__ import annotations

import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.metrics import roc_auc_score, log_loss, accuracy_score
from sklearn.model_selection import KFold
from catboost import CatBoostClassifier
from xgboost import XGBClassifier

ROOT = Path(__file__).resolve().parent.parent
SCRIPTS_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPTS_DIR))
from benter_seasonal_eval import (   # type: ignore
    FEATURES, assemble_features, partition, EPS,
)

warnings.filterwarnings("ignore")

RATING_FEATURES = [
    "rt1_rating", "rt2_rating", "rating_diff",
    "rt1_matchup_rating", "rt2_matchup_rating", "rating_diff_matchup",
    "dev_max",
]

MODELS = {
    "ExtraTrees": lambda seed: ExtraTreesClassifier(
        n_estimators=300, max_depth=10, min_samples_leaf=20,
        n_jobs=-1, random_state=seed),
    "CatBoost":   lambda seed: CatBoostClassifier(
        iterations=50, depth=3, learning_rate=0.05, l2_leaf_reg=3,
        loss_function="Logloss", random_seed=seed, verbose=False),
    "XGBoost":    lambda seed: XGBClassifier(
        n_estimators=200, max_depth=4, learning_rate=0.05,
        n_jobs=-1, random_state=seed,
        eval_metric="logloss", tree_method="hist"),
}


def _proba(m, X):
    return m.predict_proba(X)[:, 1]


def _row(label, y, p):
    auc = roc_auc_score(y, p) if 0 < y.mean() < 1 else float("nan")
    ll = log_loss(y, np.clip(p, EPS, 1 - EPS))
    acc = accuracy_score(y, (p > 0.5).astype(int))
    return f"{label:<30} n={len(y):>7,}  AUC={auc:.4f}  ll={ll:.4f}  acc={acc:.4f}"


def kfold_oof(model_fn, X, y, n_folds=5, seed=42):
    kf = KFold(n_splits=n_folds, shuffle=True, random_state=seed)
    p_oof = np.zeros(len(y), dtype=float)
    for tr_idx, va_idx in kf.split(X):
        m = model_fn(seed)
        m.fit(X[tr_idx], y[tr_idx])
        p_oof[va_idx] = _proba(m, X[va_idx])
    return p_oof


def evaluate(model_name: str, feats: list[str], s1, s2, s3) -> None:
    print(f"\n  --- {model_name} ({len(feats)} feats) ---")
    X1, y1 = s1[feats].values, s1.won_by_p1.astype(int).values
    X2, y2 = s2[feats].values, s2.won_by_p1.astype(int).values
    X3, y3 = s3[feats].values, s3.won_by_p1.astype(int).values
    bulk = pd.concat([s2, s3], ignore_index=True)
    Xb = bulk[feats].values
    yb = bulk.won_by_p1.astype(int).values

    # Full-S1 fit for downstream (also captures in-sample fit)
    m = MODELS[model_name](42)
    m.fit(X1, y1)
    print("  " + _row("S1 in-sample", y1, _proba(m, X1)))

    p_oof = kfold_oof(MODELS[model_name], X1, y1, n_folds=5)
    print("  " + _row("S1 5-fold OOF (honest)", y1, p_oof))

    print("  " + _row("S2 cal panel", y2, _proba(m, X2)))
    print("  " + _row("S3 OOS test", y3, _proba(m, X3)))
    print("  " + _row("S2+S3 bulk", yb, _proba(m, Xb)))


def main() -> int:
    df = assemble_features()
    s1, s2, s3 = partition(df)
    print(f"\n  panel:  S1={len(s1):,}  S2={len(s2)}  S3={len(s3)}")
    print(f"  base rate S1 won_by_p1: {s1.won_by_p1.mean():.4f}")
    print(f"  base rate S2: {s2.won_by_p1.mean():.4f}   S3: {s3.won_by_p1.mean():.4f}")

    for feat_label, feats in [
        ("FULL 25-feature set", FEATURES),
        ("RATING-ONLY 7-feature set", RATING_FEATURES),
    ]:
        print(f"\n{'='*70}\n  {feat_label}\n{'='*70}")
        for name in MODELS:
            evaluate(name, feats, s1, s2, s3)

    # Market reference
    print(f"\n{'='*70}\n  PM market reference\n{'='*70}")
    p_pm_s2 = s2.p_pm_p1.astype(float).values
    p_pm_s3 = s3.p_pm_p1.astype(float).values
    bulk = pd.concat([s2, s3], ignore_index=True)
    print("  " + _row("S2 market",   s2.won_by_p1.values, p_pm_s2))
    print("  " + _row("S3 market",   s3.won_by_p1.values, p_pm_s3))
    print("  " + _row("S2+S3 market", bulk.won_by_p1.values,
                          bulk.p_pm_p1.astype(float).values))
    return 0


if __name__ == "__main__":
    sys.exit(main())
