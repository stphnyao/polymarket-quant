#!/usr/bin/env python3
"""AUC / log-loss / accuracy of the SC2 v0 fundamental.

Reports the rating-only (7 feature) and full (25 feature) ExtraTrees
fundamentals on S1 (train, in-sample), a held-out S1 OOF slice, S2 (cal),
and S3 (test). Also reports PM market AUC on S2/S3 for comparison.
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


def fit_et(X, y, seed=42):
    return ExtraTreesClassifier(
        n_estimators=300, max_depth=10, min_samples_leaf=20,
        n_jobs=-1, random_state=seed).fit(X, y)


def metrics(y, p, label):
    n = len(y)
    auc = roc_auc_score(y, p) if 0 < y.mean() < 1 else float("nan")
    ll = log_loss(y, np.clip(p, EPS, 1 - EPS))
    acc = accuracy_score(y, (p > 0.5).astype(int))
    base = max(y.mean(), 1 - y.mean())
    return (f"  {label:<30} n={n:>6,}  AUC={auc:.4f}  "
            f"log-loss={ll:.4f}  acc={acc:.4f}  (base={base:.4f})")


def oof_auc(s1: pd.DataFrame, feats: list[str], n_folds: int = 5) -> tuple:
    """K-fold OOF AUC on Sample 1. KFold (not time-series) because S1 is
    only used to estimate generalization ceiling, not to mimic deploy."""
    X = s1[feats].values
    y = s1.won_by_p1.astype(int).values
    p_oof = np.zeros(len(y))
    kf = KFold(n_splits=n_folds, shuffle=True, random_state=42)
    for tr_idx, va_idx in kf.split(X):
        m = fit_et(X[tr_idx], y[tr_idx])
        p_oof[va_idx] = m.predict_proba(X[va_idx])[:, 1]
    auc = roc_auc_score(y, p_oof)
    ll = log_loss(y, np.clip(p_oof, EPS, 1 - EPS))
    acc = accuracy_score(y, (p_oof > 0.5).astype(int))
    return auc, ll, acc


def main() -> int:
    df = assemble_features()
    s1, s2, s3 = partition(df)
    print(f"\n  panel:   S1 train={len(s1):,}  S2 cal={len(s2)}  S3 test={len(s3)}\n")

    for feat_label, feats in [
        ("FULL 25-feature model", FEATURES),
        ("RATING-ONLY 7-feature model", RATING_FEATURES),
    ]:
        print(f"\n{'='*70}\n  {feat_label}\n{'='*70}")
        # Fit on full S1
        X1, y1 = s1[feats].values, s1.won_by_p1.astype(int).values
        m = fit_et(X1, y1)
        p1 = m.predict_proba(X1)[:, 1]
        print(metrics(y1, p1, "S1 in-sample (train)"))

        # K-fold OOF on S1 — the honest fundamental ceiling
        auc, ll, acc = oof_auc(s1, feats, n_folds=5)
        print(f"  {'S1 5-fold OOF (honest)':<30} n={len(s1):>6,}  "
              f"AUC={auc:.4f}  log-loss={ll:.4f}  acc={acc:.4f}")

        # S2 / S3 / bulk — using model trained on full S1
        X2, y2 = s2[feats].values, s2.won_by_p1.astype(int).values
        X3, y3 = s3[feats].values, s3.won_by_p1.astype(int).values
        p2 = m.predict_proba(X2)[:, 1]
        p3 = m.predict_proba(X3)[:, 1]
        print(metrics(y2, p2, "S2 cal panel"))
        print(metrics(y3, p3, "S3 OOS test"))

        bulk = pd.concat([s2, s3], ignore_index=True)
        Xb = bulk[feats].values
        yb = bulk.won_by_p1.astype(int).values
        pb = m.predict_proba(Xb)[:, 1]
        print(metrics(yb, pb, "S2+S3 bulk"))

    # Market AUC reference — same y, but p = p_pm_p1 (no model involved)
    print(f"\n{'='*70}\n  PM MARKET reference (pre-tip mid as classifier)\n{'='*70}")
    p_pm_s2 = s2.p_pm_p1.astype(float).values
    p_pm_s3 = s3.p_pm_p1.astype(float).values
    print(metrics(s2.won_by_p1.values, p_pm_s2, "S2 market"))
    print(metrics(s3.won_by_p1.values, p_pm_s3, "S3 market"))
    bulk = pd.concat([s2, s3], ignore_index=True)
    print(metrics(bulk.won_by_p1.values,
                    bulk.p_pm_p1.astype(float).values,
                    "S2+S3 market"))
    return 0


if __name__ == "__main__":
    sys.exit(main())
