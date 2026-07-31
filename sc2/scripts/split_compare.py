#!/usr/bin/env python3
"""Compare partitioning strategies for SC2 v0 — answers two questions:
  1. Is the 0.85 → 0.74 AUC drop on PM-covered events distribution shift
     or temporal drift?
  2. Does folding the cal panel into training boost AUC on the held-out
     PM-covered slice?
"""
from __future__ import annotations

import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from catboost import CatBoostClassifier
from sklearn.metrics import roc_auc_score, log_loss, accuracy_score
from sklearn.model_selection import KFold, train_test_split

ROOT = Path(__file__).resolve().parent.parent
SCRIPTS_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPTS_DIR))
from benter_seasonal_eval import (   # type: ignore
    assemble_features, partition, EPS,
)

warnings.filterwarnings("ignore")

RATING_FEATURES = [
    "rt1_rating", "rt2_rating", "rating_diff",
    "rt1_matchup_rating", "rt2_matchup_rating", "rating_diff_matchup",
    "dev_max",
]
CB = dict(iterations=50, depth=3, learning_rate=0.05, l2_leaf_reg=3,
            loss_function="Logloss", random_seed=42, verbose=False)


def _row(label, y, p):
    auc = roc_auc_score(y, p)
    ll = log_loss(y, np.clip(p, EPS, 1 - EPS))
    acc = accuracy_score(y, (p > 0.5).astype(int))
    return f"  {label:<48} n={len(y):>7,}  AUC={auc:.4f}  ll={ll:.4f}  acc={acc:.4f}"


def fit_predict(Xtr, ytr, Xte):
    m = CatBoostClassifier(**CB).fit(Xtr, ytr)
    return m.predict_proba(Xte)[:, 1]


def main() -> int:
    df = assemble_features()
    s1, s2, s3 = partition(df)
    bulk_pm = pd.concat([s2, s3], ignore_index=True)
    feats = RATING_FEATURES

    print(f"\n{'='*84}")
    print(f"  partition-strategy comparison — CatBoost, rating-only (7 feats)")
    print(f"{'='*84}")
    print(f"  S1 (pre-2026-02-01): {len(s1):,}")
    print(f"  S2 (2026-02 → 2026-04 cal, PM-covered): {len(s2)}")
    print(f"  S3 (2026-05 test, PM-covered): {len(s3)}")
    print(f"  all PM-covered (S2+S3): {len(bulk_pm)}")
    print()

    # ============================================================
    # BASELINE — current temporal split (S1 train, S2/S3 holdout)
    # ============================================================
    print(f"  --- BASELINE: current temporal split (train=S1) ---")
    X1, y1 = s1[feats].fillna(0).values, s1.won_by_p1.astype(int).values
    X2, y2 = s2[feats].fillna(0).values, s2.won_by_p1.astype(int).values
    X3, y3 = s3[feats].fillna(0).values, s3.won_by_p1.astype(int).values
    p3 = fit_predict(X1, y1, X3)
    p2 = fit_predict(X1, y1, X2)
    pb = fit_predict(X1, y1, pd.concat([s2, s3])[feats].fillna(0).values)
    yb = pd.concat([s2, s3]).won_by_p1.astype(int).values
    print(_row("S2 cal (temporal holdout)", y2, p2))
    print(_row("S3 test (temporal holdout)", y3, p3))
    print(_row("S2+S3 bulk (temporal holdout)", yb, pb))

    # ============================================================
    # OPTION B — random 80/20 on the WHOLE 304k pool
    # Tests: is the 0.85→0.74 drop due to distribution-shift to
    # Premier-tier matches, or temporal model drift?
    # ============================================================
    print(f"\n  --- OPTION B: random 80/20 on full 304k pool ---")
    print(f"  (if test AUC ≈ 0.85, the drop on PM-covered is distribution-shift)")
    all_df = df.copy()
    Xa = all_df[feats].fillna(0).values
    ya = all_df.won_by_p1.astype(int).values
    Xtr, Xte, ytr, yte = train_test_split(
        Xa, ya, test_size=0.20, random_state=42, stratify=ya)
    p = fit_predict(Xtr, ytr, Xte)
    print(_row("random-20% holdout AUC", yte, p))

    # ============================================================
    # OPTION C — fold S2 into training, hold out random 20% of S3 + S2 mix
    # Actually clearer: random 80/20 stratified split of S2+S3 PM-covered
    # (76 cal-in-train / 19 holdout), and add the 76 to the S1 training
    # ============================================================
    print(f"\n  --- OPTION C: include 80% of PM-covered in training ---")
    print(f"  (does cal-as-training help the model on PM-tier matches?)")
    pm_df = bulk_pm.copy().reset_index(drop=True)
    pm_idx = np.arange(len(pm_df))
    tr_idx, te_idx = train_test_split(
        pm_idx, test_size=0.20, random_state=42,
        stratify=pm_df.won_by_p1.astype(int).values)
    pm_train = pm_df.iloc[tr_idx]
    pm_test = pm_df.iloc[te_idx]
    print(f"    PM-train (added to S1): {len(pm_train)}")
    print(f"    PM-test holdout:        {len(pm_test)}")
    X_full_train = pd.concat([s1, pm_train])[feats].fillna(0).values
    y_full_train = pd.concat([s1, pm_train]).won_by_p1.astype(int).values
    X_pmtest = pm_test[feats].fillna(0).values
    y_pmtest = pm_test.won_by_p1.astype(int).values
    p = fit_predict(X_full_train, y_full_train, X_pmtest)
    print(_row("PM-test holdout AUC (with PM in training)", y_pmtest, p))

    # Compare to: same 19-row PM-test holdout but trained ONLY on S1
    p_baseline = fit_predict(X1, y1, X_pmtest)
    print(_row("Same holdout, S1-only training (comparator)", y_pmtest, p_baseline))

    # ============================================================
    # OPTION A — stratified 80/20 on PM-covered only, S1-only training
    # Same as Option C's "comparator" but reported with the 80% slice
    # used for iso/α/γ instead of as training input. This is what we'd
    # do in practice if we want more cal panel rows.
    # ============================================================
    print(f"\n  --- OPTION A: stratified 80/20 on PM-covered (76 cal / 19 test) ---")
    print(f"  (more rows for iso + α/γ; train fundamental still on S1 only)")
    print(f"    cal panel:     {len(pm_train)} PM rows for iso + α/γ")
    print(f"    test holdout:  {len(pm_test)} PM rows for Δρ²")

    # ============================================================
    # Suggestion — combine: train on S1 + 80% PM-covered, test on 20%
    # PM-covered, calibrate iso/α/γ on... train set? Or held-out?
    # In strict Benter, cal panel must not overlap with train. So if we
    # fold S2 into training, we LOSE the cal panel and α/γ can't be fit
    # properly. That's the tension.
    # ============================================================
    print(f"\n  --- TRADE-OFF ---")
    print(f"  Option C improves AUC if PM-tier is meaningfully different from")
    print(f"  the broader pool. BUT if we use 80% of PM-covered for training,")
    print(f"  the remaining 19 rows have to do double-duty as iso-fit AND test")
    print(f"  — violates Benter, and 19 rows isn't enough to fit α/γ reliably.")
    print(f"  Option A just gives iso + α/γ a slightly bigger panel (76 vs 74)")
    print(f"  — marginal because temporal-S2 already has 74 rows.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
