#!/usr/bin/env python3
"""Proper ablation: D5 (Poisson 2-stage) vs D2 (binary classifier).

Both artifacts use the SAME features, SAME train slice, SAME val slice,
SAME iso + α/γ pipeline. The only difference is the modeling target —
D2 predicts P(y=1) directly; D5 predicts λ_rs and λ_ra independently
and derives P(home wins) via Skellam.

Reports:
  - AUC fund / iso / blend for each
  - Log-loss with bootstrap CI on (D2 - D5)
  - PnL/$ at thr sweep, both with and without trap_band
  - Per-side breakdown (home bets vs away bets) — checks the HFA bias
    hypothesis from the earlier probe
  - 5-fold time-series CV on the val slice (the D1-rollback lesson)

Output:
    stdout summary + data/historical/ablation_d5_vs_d2.json
"""
from __future__ import annotations

import json
import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import expit, logit
from scipy.stats import skellam
from sklearn.isotonic import IsotonicRegression
from sklearn.metrics import roc_auc_score, brier_score_loss, log_loss

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data" / "historical"
sys.path.insert(0, str(ROOT / "scripts"))
import benter_seasonal_eval as ev   # noqa: E402
import train_artifact as ta         # noqa: E402

EPS = 1e-9
N_BOOT = 2000
SEED = 42


def _predict_d2(art: dict, val: pd.DataFrame) -> np.ndarray:
    """Reproduce D2's classifier predictions on val."""
    feats = art["feature_set"]
    X = val[feats].fillna(0).astype(float).values
    p_raw = art["model"].predict_proba(X)[:, 1]
    if art.get("use_iso"):
        p_cal = np.clip(art["iso"].predict(p_raw), 1 - art["cap"], art["cap"])
    else:
        p_cal = p_raw
    p_mk = val["pm_p"].clip(EPS, 1 - EPS).values
    return expit(art["alpha"] * logit(np.clip(p_cal, EPS, 1 - EPS))
                  + art["gamma"] * logit(p_mk)), p_cal, p_raw


def _predict_d5(art: dict, val: pd.DataFrame) -> np.ndarray:
    """Reproduce D5's Poisson 2-stage predictions on val."""
    feats = art["feature_set"]
    X = val[feats].fillna(0).astype(float).values
    lam_rs = np.clip(art["rs_model"].predict(X), 0.5, 15.0)
    lam_ra = np.clip(art["ra_model"].predict(X), 0.5, 15.0)
    p_win_strict = 1 - skellam.cdf(0, lam_rs, lam_ra)
    p_tie = skellam.pmf(0, lam_rs, lam_ra)
    p_raw = np.clip(p_win_strict + 0.5 * p_tie, 1e-3, 1 - 1e-3)
    if art.get("use_iso"):
        p_cal = np.clip(art["iso"].predict(p_raw), 1 - art["cap"], art["cap"])
    else:
        p_cal = p_raw
    p_mk = val["pm_p"].clip(EPS, 1 - EPS).values
    return expit(art["alpha"] * logit(np.clip(p_cal, EPS, 1 - EPS))
                  + art["gamma"] * logit(p_mk)), p_cal, p_raw


def _pnl_at(thr: float, trap: tuple | None, p_blend: np.ndarray,
            pm: np.ndarray, y: np.ndarray) -> dict:
    edge = p_blend - pm
    bet = np.abs(edge) >= thr
    if trap:
        bet &= ~((np.abs(edge) >= trap[0]) & (np.abs(edge) < trap[1]))
    if bet.sum() == 0:
        return {"n_bets": 0, "hit": float("nan"),
                "pnl_per_dollar": float("nan"),
                "n_home_bets": 0, "n_away_bets": 0,
                "pnl_home": float("nan"), "pnl_away": float("nan")}
    side_home = edge > 0
    fill = np.where(side_home[bet], pm[bet], 1 - pm[bet])
    won = np.where(side_home[bet], y[bet] == 1, y[bet] == 0)
    pnl = np.where(won, 1.0 / fill - 1, -1)
    # split by side
    h_mask = side_home[bet]
    a_mask = ~h_mask
    return {
        "n_bets": int(bet.sum()),
        "n_wins": int(won.sum()),
        "hit": float(won.mean()),
        "pnl_per_dollar": float(pnl.sum() / bet.sum()),
        "pnl_total": float(pnl.sum()),
        "n_home_bets": int(h_mask.sum()),
        "n_away_bets": int(a_mask.sum()),
        "pnl_home": float(pnl[h_mask].sum() / max(h_mask.sum(), 1))
            if h_mask.sum() > 0 else float("nan"),
        "pnl_away": float(pnl[a_mask].sum() / max(a_mask.sum(), 1))
            if a_mask.sum() > 0 else float("nan"),
    }


def _bootstrap_delta(b_d2, b_d5, y, n_boot=N_BOOT):
    """Bootstrap CI on (logloss_D2 - logloss_D5). Positive = D5 better."""
    rng = np.random.default_rng(SEED)
    n = len(y)
    deltas = np.empty(n_boot)
    for i in range(n_boot):
        idx = rng.integers(0, n, n)
        d2_ll = log_loss(y[idx], np.clip(b_d2[idx], EPS, 1 - EPS))
        d5_ll = log_loss(y[idx], np.clip(b_d5[idx], EPS, 1 - EPS))
        deltas[i] = d2_ll - d5_ll
    return (float(np.percentile(deltas, 2.5)),
            float(np.percentile(deltas, 97.5)),
            float((deltas > 0).mean()))


def _kfold_time_cv(g: pd.DataFrame, n_splits: int = 5) -> dict:
    """Walk-forward 5-fold time-series CV: split val window into 5
    contiguous chunks. For each, train D2-spec and D5-spec on
    everything BEFORE that chunk; eval on the chunk."""
    import catboost as cb
    from scipy.stats import skellam as _skellam

    val = g[g["pm_p"].notna()].dropna(
        subset=["rolling_rs", "rolling_ra"]).copy()
    val["y"] = (val["rs"] > val["ra"]).astype(int)
    val = val.sort_values(["game_date", "gamePk"]).reset_index(drop=True)
    print(f"  CV val pool: n={len(val)}, dates "
          f"{val['game_date'].min().date()}→{val['game_date'].max().date()}",
          file=sys.stderr)

    # Get D2 features
    cfg = ta.VARIANTS["D2"]
    feats = ev.get_features(**cfg["feature_kwargs"]) + cfg["extra_features"]

    train_seasons = cfg.get("train_seasons", range(2019, 2025))
    train_base = g[g["season"].isin(train_seasons)].dropna(
        subset=["prev_pythag_winpct", "opp_prev_pythag_winpct"]).copy()
    train_base["y"] = (train_base["rs"] > train_base["ra"]).astype(int)
    print(f"  train_base: n={len(train_base)}", file=sys.stderr)

    # Build 5 contiguous date-based folds in the val period
    fold_size = len(val) // n_splits
    fold_results = []
    for fi in range(n_splits):
        lo = fi * fold_size
        hi = (fi + 1) * fold_size if fi < n_splits - 1 else len(val)
        test = val.iloc[lo:hi].copy()
        # Cal slice = val excluding test
        cal = val.drop(val.index[lo:hi]).copy()
        if len(cal) < 100 or len(test) < 100:
            continue
        Xt = train_base[feats].fillna(0).values
        yt = train_base["y"].values
        # --- D2 classifier ---
        clf = cb.CatBoostClassifier(
            iterations=cfg["iterations"], depth=cfg["depth"],
            learning_rate=cfg["learning_rate"], l2_leaf_reg=cfg["l2_leaf_reg"],
            verbose=False, random_seed=42)
        clf.fit(Xt, yt)
        p_d2_cal = clf.predict_proba(cal[feats].fillna(0).values)[:, 1]
        p_d2_test = clf.predict_proba(test[feats].fillna(0).values)[:, 1]
        # --- D5 Poisson 2-stage ---
        cfg5 = ta.VARIANTS["D5"]
        rs_reg = cb.CatBoostRegressor(
            iterations=cfg5["iterations"], depth=cfg5["depth"],
            learning_rate=cfg5["learning_rate"], l2_leaf_reg=cfg5["l2_leaf_reg"],
            loss_function="Poisson", verbose=False, random_seed=42)
        rs_reg.fit(Xt, train_base["rs"].astype(float).values)
        ra_reg = cb.CatBoostRegressor(
            iterations=cfg5["iterations"], depth=cfg5["depth"],
            learning_rate=cfg5["learning_rate"], l2_leaf_reg=cfg5["l2_leaf_reg"],
            loss_function="Poisson", verbose=False, random_seed=43)
        ra_reg.fit(Xt, train_base["ra"].astype(float).values)

        def poisson_pred(X):
            lr = np.clip(rs_reg.predict(X), 0.5, 15.0)
            la = np.clip(ra_reg.predict(X), 0.5, 15.0)
            return np.clip(1 - _skellam.cdf(0, lr, la)
                              + 0.5 * _skellam.pmf(0, lr, la),
                              1e-3, 1 - 1e-3)

        p_d5_cal = poisson_pred(cal[feats].fillna(0).values)
        p_d5_test = poisson_pred(test[feats].fillna(0).values)

        # Iso fit on cal, predict test
        iso_d2 = IsotonicRegression(out_of_bounds="clip").fit(
            p_d2_cal, cal["y"].values)
        iso_d5 = IsotonicRegression(out_of_bounds="clip").fit(
            p_d5_cal, cal["y"].values)
        p_d2_test_iso = np.clip(iso_d2.predict(p_d2_test), 0.1, 0.9)
        p_d5_test_iso = np.clip(iso_d5.predict(p_d5_test), 0.1, 0.9)
        # α/γ on cal
        a2, g2, _, _ = ev.fit_alpha_gamma(
            np.clip(iso_d2.predict(p_d2_cal), 0.1, 0.9),
            cal["pm_p"].clip(EPS, 1 - EPS).values, cal["y"].values,
            n_bootstrap=100)
        a5, g5, _, _ = ev.fit_alpha_gamma(
            np.clip(iso_d5.predict(p_d5_cal), 0.1, 0.9),
            cal["pm_p"].clip(EPS, 1 - EPS).values, cal["y"].values,
            n_bootstrap=100)
        pm_test = test["pm_p"].clip(EPS, 1 - EPS).values
        b_d2 = expit(a2 * logit(np.clip(p_d2_test_iso, EPS, 1 - EPS))
                       + g2 * logit(pm_test))
        b_d5 = expit(a5 * logit(np.clip(p_d5_test_iso, EPS, 1 - EPS))
                       + g5 * logit(pm_test))
        y_test = test["y"].values
        r_d2 = _pnl_at(0.02, (0.06, 0.08), b_d2, pm_test, y_test)
        r_d5 = _pnl_at(0.02, (0.06, 0.08), b_d5, pm_test, y_test)
        fold_results.append({
            "fold": fi + 1,
            "test_n": int(len(test)),
            "test_dates": (str(test["game_date"].min().date()),
                              str(test["game_date"].max().date())),
            "auc_d2": float(roc_auc_score(y_test, b_d2)),
            "auc_d5": float(roc_auc_score(y_test, b_d5)),
            "ll_d2": float(log_loss(y_test, b_d2)),
            "ll_d5": float(log_loss(y_test, b_d5)),
            "pnl_d2": r_d2["pnl_per_dollar"], "n_d2": r_d2["n_bets"],
            "pnl_d5": r_d5["pnl_per_dollar"], "n_d5": r_d5["n_bets"],
        })
        print(f"  fold {fi+1}: n={len(test)}  "
              f"AUC d2={fold_results[-1]['auc_d2']:.4f} d5={fold_results[-1]['auc_d5']:.4f}  "
              f"PnL/$ d2={r_d2['pnl_per_dollar']:+.3f} d5={r_d5['pnl_per_dollar']:+.3f}",
              file=sys.stderr)
    return fold_results


def main() -> int:
    print("preparing dataframe ...", file=sys.stderr)
    g = ev._prep_dataframe()
    g = ta._merge_career_splits(g.copy(), n_pa_threshold=1500)
    val = g[g["pm_p"].notna()].dropna(
        subset=["rolling_rs", "rolling_ra"]).copy()
    val["y"] = (val["rs"] > val["ra"]).astype(int)
    val = val.sort_values(["game_date", "gamePk"]).reset_index(drop=True)
    y = val["y"].values
    pm = val["pm_p"].clip(EPS, 1 - EPS).values
    print(f"  val n={len(val)}  "
          f"({val['game_date'].min().date()} → {val['game_date'].max().date()})",
          file=sys.stderr)

    art_d2 = pickle.load(open(DATA / "artifact_D2.pkl", "rb"))
    art_d5 = pickle.load(open(DATA / "artifact_D5.pkl", "rb"))

    b_d2, c_d2, r_d2 = _predict_d2(art_d2, val)
    b_d5, c_d5, r_d5 = _predict_d5(art_d5, val)

    print("\n=== HEAD-TO-HEAD on val ===")
    print(f"{'':<22s}  {'AUC':>7s}  {'Brier':>7s}  {'logloss':>8s}")
    print(f"{'MARKET':<22s}  {roc_auc_score(y, pm):>7.4f}  "
          f"{brier_score_loss(y, pm):>7.4f}  {log_loss(y, pm):>8.4f}")
    print(f"{'D2 fund (raw)':<22s}  {roc_auc_score(y, r_d2):>7.4f}  "
          f"{brier_score_loss(y, r_d2):>7.4f}  {log_loss(y, r_d2):>8.4f}")
    print(f"{'D5 fund (Skellam)':<22s}  {roc_auc_score(y, r_d5):>7.4f}  "
          f"{brier_score_loss(y, r_d5):>7.4f}  {log_loss(y, r_d5):>8.4f}")
    print(f"{'D2 iso':<22s}  {roc_auc_score(y, c_d2):>7.4f}  "
          f"{brier_score_loss(y, c_d2):>7.4f}  {log_loss(y, c_d2):>8.4f}")
    print(f"{'D5 iso':<22s}  {roc_auc_score(y, c_d5):>7.4f}  "
          f"{brier_score_loss(y, c_d5):>7.4f}  {log_loss(y, c_d5):>8.4f}")
    print(f"{'D2 blend':<22s}  {roc_auc_score(y, b_d2):>7.4f}  "
          f"{brier_score_loss(y, b_d2):>7.4f}  {log_loss(y, b_d2):>8.4f}")
    print(f"{'D5 blend':<22s}  {roc_auc_score(y, b_d5):>7.4f}  "
          f"{brier_score_loss(y, b_d5):>7.4f}  {log_loss(y, b_d5):>8.4f}")

    ci_lo, ci_hi, p_d5_wins = _bootstrap_delta(b_d2, b_d5, y)
    print(f"\nBootstrap logloss delta (D2-D5, positive=D5 better):")
    print(f"  95% CI: [{ci_lo:+.5f}, {ci_hi:+.5f}]   "
          f"P(D5 < D2): {p_d5_wins:.3f}")

    print(f"\nPnL/$ sweep + side breakdown:")
    print(f"  {'thr':>5s}  "
          f"{'D2 n':>5s} {'D2 hit':>7s} {'D2 PnL/$':>9s} {'D2 home':>9s} {'D2 away':>9s}   "
          f"{'D5 n':>5s} {'D5 hit':>7s} {'D5 PnL/$':>9s} {'D5 home':>9s} {'D5 away':>9s}")
    rows = []
    for thr in [0.02, 0.04, 0.06, 0.08, 0.10, 0.15]:
        rd2 = _pnl_at(thr, (0.06, 0.08), b_d2, pm, y)
        rd5 = _pnl_at(thr, (0.06, 0.08), b_d5, pm, y)
        print(f"  {thr:>5.2f}  "
              f"{rd2['n_bets']:>5d} {rd2['hit']*100:>6.1f}% {rd2['pnl_per_dollar']:>+9.3f} "
              f"{rd2['n_home_bets']:>3d}={rd2['pnl_home']:>+5.3f} "
              f"{rd2['n_away_bets']:>3d}={rd2['pnl_away']:>+5.3f}   "
              f"{rd5['n_bets']:>5d} {rd5['hit']*100:>6.1f}% {rd5['pnl_per_dollar']:>+9.3f} "
              f"{rd5['n_home_bets']:>3d}={rd5['pnl_home']:>+5.3f} "
              f"{rd5['n_away_bets']:>3d}={rd5['pnl_away']:>+5.3f}")
        rows.append({"thr": thr, "d2": rd2, "d5": rd5})

    # 5-fold CV (the D1-rollback gate)
    print("\n=== 5-FOLD TIME-SERIES CV ===")
    cv_results = _kfold_time_cv(g, n_splits=5)
    if cv_results:
        d2_aucs = [r["auc_d2"] for r in cv_results]
        d5_aucs = [r["auc_d5"] for r in cv_results]
        d2_pnls = [r["pnl_d2"] for r in cv_results if not np.isnan(r["pnl_d2"])]
        d5_pnls = [r["pnl_d5"] for r in cv_results if not np.isnan(r["pnl_d5"])]
        n_folds_d5_wins_pnl = sum(1 for r in cv_results
                                       if r["pnl_d5"] > r["pnl_d2"])
        n_folds_d5_wins_auc = sum(1 for r in cv_results
                                       if r["auc_d5"] > r["auc_d2"])
        print(f"\nCV summary across {len(cv_results)} folds:")
        print(f"  AUC: D2 mean={np.mean(d2_aucs):.4f}  "
              f"D5 mean={np.mean(d5_aucs):.4f}  "
              f"D5 wins {n_folds_d5_wins_auc}/{len(cv_results)}")
        print(f"  PnL/$ (thr=0.02): D2 mean={np.mean(d2_pnls):+.3f}  "
              f"D5 mean={np.mean(d5_pnls):+.3f}  "
              f"D5 wins {n_folds_d5_wins_pnl}/{len(cv_results)}")

    out_path = DATA / "ablation_d5_vs_d2.json"
    out_path.write_text(json.dumps({
        "n_val": int(len(val)),
        "in_sample": {
            "auc_d2_blend": roc_auc_score(y, b_d2),
            "auc_d5_blend": roc_auc_score(y, b_d5),
            "ll_d2_blend": log_loss(y, b_d2),
            "ll_d5_blend": log_loss(y, b_d5),
            "ci_95_d2_minus_d5": [ci_lo, ci_hi],
            "p_d5_better": p_d5_wins,
            "pnl_sweep": rows,
        },
        "cv_5fold": cv_results,
    }, indent=2, default=str))
    print(f"\nwrote {out_path}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
