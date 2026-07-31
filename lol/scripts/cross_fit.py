#!/usr/bin/env python3
"""Two-stage cross-fitting (Benter-style).

Stage 1: Fundamental model cross-fit
  - K=8 monthly folds across all PM-joined events
  - For each fold k:
      train fundamental model on (S1 ∪ PM_joined \ fold_k)
      predict p_solo on fold k
  - After all folds: every PM-joined event has an HONEST p_solo
    (the model that produced it never saw that row in training)

Stage 2: α/γ blend
  - Fit α/γ on the stacked OOS panel
  - Optionally: fold-wise α/γ fit + cross-fit for fully honest blend
  - Bootstrap CI on Δρ²(blend - market)

This uses ALL the PM-joined data for both training and evaluation, vs
the single-split partitions in v1/v2. Statistical power proportional
to n=392 instead of n=160 or n=180.

Run:
    python3 lol/scripts/cross_fit.py
    python3 lol/scripts/cross_fit.py --inner-cv  # cross-fit α/γ too
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data" / "historical"
LOG_PATH = DATA / "crossfit.log"
sys.path.insert(0, str(Path(__file__).resolve().parent))
from benter_seasonal_eval import load_pm, join_pm_to_series, logloss, rho2
from train_artifact import FEATURE_COLS

TRAIN_END_DATE = "2025-09-01"


def log(msg: str) -> None:
    line = f"{datetime.now(timezone.utc).isoformat(timespec='seconds')} {msg}"
    print(line, flush=True)
    with LOG_PATH.open("a") as f:
        f.write(line + "\n")


def logit(p):
    p = np.clip(p, 1e-9, 1 - 1e-9)
    return np.log(p / (1 - p))


def expit(x): return 1.0 / (1.0 + np.exp(-x))


def blend(p_solo, p_mkt, a, g):
    return expit(a * logit(p_solo) + g * logit(p_mkt))


def fit_ag(p_solo, p_mkt, y):
    def loss(t):
        return logloss(blend(p_solo, p_mkt, t[0], t[1]), y)
    res = minimize(loss, x0=[0.5, 0.5], method="Nelder-Mead",
                    options={"xatol": 1e-6, "fatol": 1e-7, "maxiter": 10000})
    return float(res.x[0]), float(res.x[1])


def bootstrap_ag(p_solo, p_mkt, y, n_boot=1000):
    rng = np.random.default_rng(42)
    n = len(y)
    alphas, gammas, deltas = [], [], []
    for _ in range(n_boot):
        idx = rng.integers(0, n, n)
        try:
            a, g = fit_ag(p_solo[idx], p_mkt[idx], y[idx])
            p_b = blend(p_solo[idx], p_mkt[idx], a, g)
            d = rho2(p_b, y[idx]) - rho2(p_mkt[idx], y[idx])
            alphas.append(a)
            gammas.append(g)
            if math.isfinite(d):
                deltas.append(d)
        except Exception:
            pass
    return {
        "a_lo": float(np.quantile(alphas, 0.025)),
        "a_hi": float(np.quantile(alphas, 0.975)),
        "a_med": float(np.median(alphas)),
        "g_lo": float(np.quantile(gammas, 0.025)),
        "g_hi": float(np.quantile(gammas, 0.975)),
        "g_med": float(np.median(gammas)),
        "d_lo": float(np.quantile(deltas, 0.025)),
        "d_hi": float(np.quantile(deltas, 0.975)),
    }


# Trainer factories — fresh model per fold (NOT loaded from artifact).
def make_logreg():
    return ("logreg",
            lambda X, y: _fit_logreg(X, y),
            lambda art, X: _predict_logreg(art, X))


def _fit_logreg(X, y):
    sc = StandardScaler().fit(X)
    clf = LogisticRegression(C=0.5, max_iter=2000, solver="lbfgs")
    clf.fit(sc.transform(X), y)
    return {"scaler": sc, "model": clf}


def _predict_logreg(art, X):
    return art["model"].predict_proba(art["scaler"].transform(X))[:, 1]


def make_et():
    return ("et",
            lambda X, y: {"model": ExtraTreesClassifier(
                n_estimators=500, max_depth=6, min_samples_leaf=30,
                max_features="sqrt", n_jobs=-1, random_state=42).fit(X, y)},
            lambda art, X: art["model"].predict_proba(X)[:, 1])


def make_catboost():
    from catboost import CatBoostClassifier
    return ("catboost",
            lambda X, y: {"model": CatBoostClassifier(
                iterations=500, depth=5, learning_rate=0.05, l2_leaf_reg=3,
                verbose=0, random_seed=42).fit(X, y)},
            lambda art, X: art["model"].predict_proba(X)[:, 1])


def make_lightgbm():
    import lightgbm as lgb
    return ("lightgbm",
            lambda X, y: {"model": lgb.LGBMClassifier(
                n_estimators=500, max_depth=6, learning_rate=0.05,
                num_leaves=31, min_child_samples=30, reg_lambda=1.0,
                random_state=42, verbose=-1).fit(X, y)},
            lambda art, X: art["model"].predict_proba(X)[:, 1])


def make_xgboost():
    import xgboost as xgb
    return ("xgboost",
            lambda X, y: {"model": xgb.XGBClassifier(
                n_estimators=500, max_depth=5, learning_rate=0.05,
                reg_lambda=1.0, min_child_weight=10, random_state=42,
                verbosity=0, objective="binary:logistic",
                eval_metric="logloss").fit(X, y)},
            lambda art, X: art["model"].predict_proba(X)[:, 1])


MODELS = [make_logreg, make_et, make_catboost, make_lightgbm, make_xgboost]


def cross_fit_p_solo(fm: pd.DataFrame, X: np.ndarray,
                     joined_mask: np.ndarray, fold_ids: np.ndarray,
                     trainer_factory) -> np.ndarray:
    """For each fold, train on (S1 ∪ joined \ fold), predict on fold."""
    name, fit_fn, predict_fn = trainer_factory()
    y = fm["won_by_team_a"].astype(int).values

    # S1 = always in training (no PM join required there)
    s1_mask = (fm["date"] < TRAIN_END_DATE).values

    p_solo = np.full(len(fm), np.nan)
    folds = sorted(np.unique(fold_ids[joined_mask]))
    for f in folds:
        train_mask = s1_mask | (joined_mask & (fold_ids != f) & ~s1_mask)
        test_mask = joined_mask & (fold_ids == f)
        if test_mask.sum() == 0:
            continue
        t0 = time.time()
        art = fit_fn(X[train_mask], y[train_mask])
        preds = predict_fn(art, X[test_mask])
        p_solo[test_mask] = preds
        log(f"  [{name}] fold={f} n_train={train_mask.sum():>5d} "
            f"n_test={test_mask.sum():>4d} dt={time.time()-t0:.1f}s")
    return p_solo


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--inner-cv", action="store_true",
                    help="Cross-fit α/γ too (more honest, slower)")
    args = ap.parse_args()

    log("=== cross_fit START ===")
    fm = pd.read_parquet(DATA / "feature_matrix.parquet")
    fm["date"] = pd.to_datetime(fm["date"])
    cols = json.loads((DATA / "feature_cols.json").read_text())
    X = fm[cols].fillna(0.0).astype(float).values

    series_elo = pd.read_parquet(DATA / "series_elo.parquet")
    pm = load_pm()
    joined = join_pm_to_series(pm, series_elo)
    joined_dedup = joined.drop_duplicates(subset=["series_id"])
    fm = fm.merge(joined_dedup[["series_id", "p_a_pm"]],
                   on="series_id", how="left")
    X = fm[cols].fillna(0.0).astype(float).values  # rebuild aligned X

    joined_mask = fm["p_a_pm"].notna().values
    # Fold = year-month, K = number of distinct months
    fold_ids = pd.to_datetime(fm["date"]).dt.strftime("%Y-%m").values
    months = sorted(np.unique(fold_ids[joined_mask]))
    log(f"PM-joined: {joined_mask.sum()}  months={months}")

    # Stage 1: cross-fit p_solo per model
    log("\n--- Stage 1: cross-fit fundamental models ---")
    p_solo_by_model: dict[str, np.ndarray] = {}
    for factory in MODELS:
        name, _, _ = factory()
        log(f"\nFitting {name}...")
        p_solo_by_model[name] = cross_fit_p_solo(fm, X, joined_mask,
                                                  fold_ids, factory)

    # Stage 2: fit α/γ on the OOS stacked panel
    log("\n--- Stage 2: α/γ on stacked OOS panel ---")
    results = []
    for name, p_solo in p_solo_by_model.items():
        mask = joined_mask & ~np.isnan(p_solo)
        p_s = p_solo[mask]
        p_m = fm.loc[mask, "p_a_pm"].values
        y = fm.loc[mask, "won_by_team_a"].astype(int).values
        lg = fm.loc[mask, "league"].values

        if args.inner_cv:
            # Per-fold α/γ fit on (panel \ fold), predict fold; stack blend.
            fold_ids_panel = fold_ids[mask]
            p_blend = np.full(len(p_s), np.nan)
            for f in np.unique(fold_ids_panel):
                train = fold_ids_panel != f
                test = fold_ids_panel == f
                if train.sum() < 20 or test.sum() == 0:
                    continue
                a, g = fit_ag(p_s[train], p_m[train], y[train])
                p_blend[test] = blend(p_s[test], p_m[test], a, g)
            mask_blend = ~np.isnan(p_blend)
            p_b = p_blend[mask_blend]
            p_m_e = p_m[mask_blend]; y_e = y[mask_blend]; lg_e = lg[mask_blend]
            # For headline α/γ: fit on the full panel
            a_full, g_full = fit_ag(p_s, p_m, y)
            stats = bootstrap_ag(p_s, p_m, y, n_boot=500)
        else:
            a_full, g_full = fit_ag(p_s, p_m, y)
            p_b = blend(p_s, p_m, a_full, g_full)
            p_m_e = p_m; y_e = y; lg_e = lg
            stats = bootstrap_ag(p_s, p_m, y, n_boot=1000)

        r2_solo = rho2(p_s, y)
        r2_mkt = rho2(p_m_e, y_e)
        r2_blend = rho2(p_b, y_e)
        d_blend_mkt = r2_blend - r2_mkt
        hit_blend = float(np.mean((p_b >= 0.5).astype(int) == y_e))
        hit_mkt = float(np.mean((p_m_e >= 0.5).astype(int) == y_e))

        # Bootstrap CI on Δρ²(blend - market) directly
        rng = np.random.default_rng(7)
        n = len(y_e)
        deltas = []
        for _ in range(2000):
            idx = rng.integers(0, n, n)
            d = rho2(p_b[idx], y_e[idx]) - rho2(p_m_e[idx], y_e[idx])
            if math.isfinite(d):
                deltas.append(d)
        d_lo_panel = float(np.quantile(deltas, 0.025))
        d_hi_panel = float(np.quantile(deltas, 0.975))

        # Per-league
        per_lg = {}
        for league in np.unique(lg_e):
            sel = lg_e == league
            if sel.sum() < 5:
                continue
            d_l = rho2(p_b[sel], y_e[sel]) - rho2(p_m_e[sel], y_e[sel])
            hit_l = float(np.mean((p_b[sel] >= 0.5).astype(int) == y_e[sel]))
            per_lg[league] = (int(sel.sum()), float(d_l), hit_l)

        results.append({
            "name": name, "a": a_full, "g": g_full,
            "a_lo": stats["a_lo"], "a_hi": stats["a_hi"],
            "g_lo": stats["g_lo"], "g_hi": stats["g_hi"],
            "r2_solo": r2_solo, "r2_mkt": r2_mkt, "r2_blend": r2_blend,
            "d_blend_mkt": d_blend_mkt,
            "d_lo": d_lo_panel, "d_hi": d_hi_panel,
            "n": int(n),
            "hit_blend": hit_blend, "hit_mkt": hit_mkt,
            "per_lg": per_lg,
        })

    # Print headline table
    inner = "  [inner-cv ON]" if args.inner_cv else "  [inner-cv off]"
    print(f"\n=== STACKED OOS PANEL (n={results[0]['n']}){inner} ===")
    hdr = f"{'model':<10s} {'α':>7s} {'γ':>7s} {'α 95% CI':>18s} "\
           f"{'gate':>5s} {'leak':>5s} {'Δρ²(blend-mkt)':>16s} {'CI':>20s} "\
           f"{'hit_blend':>9s} {'hit_mkt':>8s}"
    print(hdr)
    print("-" * len(hdr))
    for r in sorted(results, key=lambda x: -x["d_blend_mkt"]):
        gate = "PASS" if (r["a_lo"] > 0 or r["a_hi"] < 0) else "FAIL"
        leak = "ALRM" if r["g"] < -0.05 else "OK"
        ci_a = f"[{r['a_lo']:+.2f},{r['a_hi']:+.2f}]"
        ci_d = f"[{r['d_lo']:+.4f},{r['d_hi']:+.4f}]"
        print(f"{r['name']:<10s} {r['a']:+.4f} {r['g']:+.4f} {ci_a:>18s} "
              f"{gate:>5s} {leak:>5s} {r['d_blend_mkt']:+.4f}      {ci_d:>20s} "
              f"{r['hit_blend']:.3f}     {r['hit_mkt']:.3f}")

    # Per-league for top model
    top = sorted(results, key=lambda x: -x["d_blend_mkt"])[0]
    print(f"\nPer-league for top model: {top['name']}")
    print(f"{'league':<8s} {'n':>4s} {'Δρ²':>10s} {'hit_blend':>10s}")
    for lg, (n, d, h) in sorted(top["per_lg"].items(), key=lambda x: -x[1][1]):
        print(f"{lg:<8s} {n:>4d} {d:>+10.4f} {h:>10.3f}")

    # Per-league × per-model: which leagues show cross-model consensus?
    print(f"\nPer-league Δρ²(blend-mkt) across models (cross-model consensus check):")
    leagues = set()
    for r in results:
        leagues |= set(r["per_lg"].keys())
    print(f"{'model':<10s} " + " ".join(f"{lg:>10s}" for lg in sorted(leagues)))
    for r in sorted(results, key=lambda x: -x["d_blend_mkt"]):
        row = f"{r['name']:<10s} "
        for lg in sorted(leagues):
            if lg in r["per_lg"]:
                _, d, _ = r["per_lg"][lg]
                row += f"{d:>+10.4f} "
            else:
                row += f"{'—':>10s} "
        print(row)

    log("=== cross_fit DONE ===")
    return 0


if __name__ == "__main__":
    sys.exit(main())
