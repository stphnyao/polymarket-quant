#!/usr/bin/env python3
"""SHAP feature-importance diagnostic on the strict-Benter v16 feature set.

CatBoost is used as the SHAP donor model (TabPFN doesn't expose feature
attributions; SHAP via TreeExplainer is well-defined for boosted trees).
The feature space is shared between CatBoost and TabPFN, so the relative
importance ordering should transfer reasonably.

Computes SHAP values on the held-out 2025-26 test slice, reports:
  • Mean(|SHAP|) per feature — overall influence
  • Mean SHAP per feature — directional bias (does positive value of this
    feature push p_home_win up or down?)
  • Top-K features by influence

Use this to:
  - Confirm rapm_lineup_diff and darko_lineup_diff are doing real work
  - Spot dead features that contribute ~0 (candidates for removal)
  - Spot features with surprising sign (sanity check)
"""

from __future__ import annotations

import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))

from compare_models import build_dataframe  # noqa: E402
from walk_forward import (  # noqa: E402
    add_pm_prices, add_rapm_lineup_features, get_features,
)
from build_darko_features import add_darko_lineup_features  # noqa: E402

warnings.filterwarnings("ignore")


def _season_year(t: pd.Timestamp) -> int:
    return t.year if t.month >= 10 else t.year - 1


def main() -> int:
    print("building features...", file=sys.stderr)
    df, _ = build_dataframe()
    df = add_rapm_lineup_features(df)
    df = add_darko_lineup_features(df)
    df = add_pm_prices(df)
    df["date_dt"] = pd.to_datetime(df["game_date"])
    df = df[df["is_home"] == 1].copy()
    df = df.dropna(subset=["won", "prev_net_rating",
                           "opp_prev_net_rating"]).copy()
    df["y"] = df["won"].astype(int)
    df["season"] = df["date_dt"].apply(_season_year)
    df = df.sort_values("date_dt").reset_index(drop=True)

    features = [f for f in get_features(df, "rapm") if f != "is_home"]
    train = df[df["season"].isin([2019, 2020, 2021, 2022, 2023])].reset_index(drop=True)
    test = df[(df["season"] == 2025) & df["pm_p"].notna()].reset_index(drop=True)

    print(f"  train: {len(train)}  test: {len(test)}", file=sys.stderr)
    print(f"  features ({len(features)}):", features, file=sys.stderr)

    print("\nfitting CatBoost (tree donor for SHAP) ...", file=sys.stderr)
    import catboost as cb
    model = cb.CatBoostClassifier(
        iterations=400, learning_rate=0.03, depth=4,
        l2_leaf_reg=5, verbose=False,
    ).fit(train[features].fillna(0).values, train["y"].values)

    print("computing SHAP values on test slice ...", file=sys.stderr)
    import shap
    X_test = test[features].fillna(0).values
    explainer = shap.TreeExplainer(model)
    sv = explainer.shap_values(X_test)
    # CatBoost binary: returns single 2D array of shape (n_test, n_features)
    if isinstance(sv, list):
        sv = sv[1]  # P(class=1) contributions

    abs_mean = np.abs(sv).mean(axis=0)
    raw_mean = sv.mean(axis=0)
    rank = np.argsort(-abs_mean)

    print(f"\n{'rank':<5} {'feature':<32} {'|SHAP|':>8} {'SHAP':>8} {'note':<40}")
    print("-" * 100)
    for r, idx in enumerate(rank, 1):
        f = features[idx]
        am = abs_mean[idx]
        rm = raw_mean[idx]
        # Direction interpretation note (when |SHAP| meaningful, > 0.005)
        note = ""
        if am < 0.001:
            note = "DEAD (≈0 influence — candidate to drop)"
        elif rm > 0.01:
            note = "↑ feature value → predicts home wins"
        elif rm < -0.01:
            note = "↓ feature value → predicts home loses"
        print(f"{r:<5} {f:<32} {am:>8.4f} {rm:>+8.4f} {note}")

    # Group by family
    print("\n--- by feature family ---", file=sys.stderr)
    families = {
        "schedule": ["rest_days", "opp_rest_days", "is_b2b", "rest_diff",
                     "home_team_b2b"],
        "rolling": [f for f in features if "rolling_" in f and "darko" not in f],
        "prev_anchors": [f for f in features if f.startswith("prev_") or
                         f.startswith("opp_prev_") or "prev_" in f],
        "rapm": [f for f in features if "rapm_" in f and "darko" not in f],
        "darko": [f for f in features if "darko_" in f],
        "counters": ["n_prior", "opp_n_prior"],
    }
    for fam, fnames in families.items():
        idxs = [features.index(f) for f in fnames if f in features]
        if not idxs:
            continue
        am = float(np.abs(sv[:, idxs]).mean())
        print(f"  {fam:<14}: mean|SHAP|={am:.4f}  features={len(idxs)}")

    return 0


if __name__ == "__main__":
    sys.exit(main())
