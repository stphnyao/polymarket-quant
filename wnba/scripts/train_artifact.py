#!/usr/bin/env python3
"""Train and freeze production WNBA artifact (variant A).

Variant A — current production (locked 2026-05-11 after v4 ablation):
  CatBoost prod HPs: iters=50, depth=3, lr=0.05, l2_leaf_reg=3
  68 features (see benter_seasonal_eval.get_features)
  Walk-forward panel α/γ on 2025 (5 monthly scaffolding fits May-Sep)
  Model B (deploy) trained on full 2018-2025 pool
  No iso calibration (raw probs feed α/γ)

Outputs:
  data/historical/artifact_A.pkl  — full bundle
  data/historical/artifact.pkl     — copy of A (back-compat alias)

Usage:
    python3 wnba/scripts/train_artifact.py            # train variant A
    python3 wnba/scripts/train_artifact.py --variant A
"""
from __future__ import annotations

import argparse
import pickle
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import expit, logit
import catboost as cb

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data" / "historical"
PRIMARY_OUT = DATA / "artifact.pkl"
PREV_PATH = DATA / "artifact_prev.pkl"

sys.path.insert(0, str(ROOT / "scripts"))
import benter_seasonal_eval as ev  # noqa: E402
import track_alpha_gamma as tag  # noqa: E402

CAP = 0.90
SEED = 42
# Edge threshold: 0.05 locked 2026-05-11 after threshold sweep.
# Sweep showed 0.05 maximizes total PnL on both panel (n=283) and the
# 9-game 2026 OOS slice. 0.07 has higher per-bet ratio (+55%) but
# fewer bets means lower total PnL. 0.05 sits in the sweet spot:
#   panel: 139 bets / +$67 PnL / +34% PnL-per-$
#   2026:  5 bets / 3-2 / +$3.04 PnL / +56% PnL-per-$
EDGE_THRESHOLD = 0.05
KELLY_FRAC = 0.10
SCAFF_MONTHS = [5, 6, 7, 8, 9]
# WNBA 2025 regular season ≈ 286 games — used to annualize the panel Sharpe.
GAMES_PER_SEASON = 286


def _panel_bet_sim(panel: pd.DataFrame, p_blend: np.ndarray,
                     edge_thr: float = EDGE_THRESHOLD,
                     kelly_frac: float = KELLY_FRAC,
                     cap: float = CAP) -> dict:
    """Kelly bankroll sim over the walk-forward panel → holdout benchmark.

    panel has columns y / p_fund / p_mk (home perspective). Mirrors the
    production bet logic: edge ≥ thr on either side, fill = p_mk + 1c taker
    fee, fractional-Kelly stake. Returns {hit_rate, pnl_per_dollar, sharpe,
    n_bets} — the holdout metrics surfaced on the dashboard.
    """
    bankroll = 100.0
    curve = [bankroll]
    wins = bets = 0
    pnl_sum = stake_sum = 0.0
    y_arr = panel.y.values
    p_mk_arr = panel.p_mk.values
    for i in range(len(panel)):
        p_mk_h = float(p_mk_arr[i])
        p_bl_h = float(p_blend[i])
        y = int(y_arr[i])
        edge_h = p_bl_h - p_mk_h
        if edge_h >= edge_thr:
            fill = p_mk_h + 0.01
            won = y
            p_kelly = min(p_bl_h, cap)
        elif -edge_h >= edge_thr:
            fill = (1 - p_mk_h) + 0.01
            won = 1 - y
            p_kelly = min(1 - p_bl_h, cap)
        else:
            continue
        if fill >= 0.99 or fill <= 0:
            continue
        b = (1 - fill) / fill
        f = max(0.0, (p_kelly * b - (1 - p_kelly)) / b)
        stake = bankroll * kelly_frac * f
        if stake < 0.5:
            continue
        pnl = (stake / fill - stake) if won else -stake
        bankroll += pnl
        curve.append(bankroll)
        bets += 1
        wins += won
        pnl_sum += pnl
        stake_sum += stake
    if bets == 0:
        return {"hit_rate": None, "pnl_per_dollar": None,
                  "sharpe": None, "n_bets": 0}
    curve_arr = np.array(curve)
    rets = np.diff(curve_arr) / curve_arr[:-1]
    sharpe = (float(rets.mean() / rets.std() * np.sqrt(GAMES_PER_SEASON))
                  if rets.std() > 0 else None)
    return {
        "hit_rate": round(wins / bets, 4),
        "pnl_per_dollar": round(pnl_sum / stake_sum, 4) if stake_sum else None,
        "sharpe": round(sharpe, 2) if sharpe is not None else None,
        "n_bets": bets,
    }

VARIANTS = {
    "A": {
        "model_type": "catboost",
        "iterations": 50, "depth": 3, "learning_rate": 0.05,
        "l2_leaf_reg": 3,
        "use_iso": False,
        "train_seasons": range(2018, 2025),
        "cal_source": "walk_forward_panel_2025",
        "notes": "production v1: CatBoost 50/3/0.05/l2=3, 68 features, "
                    "walk-forward panel α/γ on 2025",
    },
}


def fit_cb(X, y, cfg):
    return cb.CatBoostClassifier(
        iterations=cfg["iterations"], depth=cfg["depth"],
        learning_rate=cfg["learning_rate"],
        l2_leaf_reg=cfg["l2_leaf_reg"],
        loss_function="Logloss", verbose=0, random_seed=SEED,
    ).fit(X, y)


def train_one(variant: str) -> Path:
    cfg = VARIANTS[variant]
    out_path = DATA / f"artifact_{variant}.pkl"
    prev_path = DATA / f"artifact_{variant}_prev.pkl"

    print(f"\n=== variant {variant} ({cfg['notes']}) ===", file=sys.stderr)
    print("preparing dataframe ...", file=sys.stderr)
    df = ev._prep_dataframe()
    df = df[df["is_home"] == 1].copy()
    df["game_date"] = pd.to_datetime(df["game_date"])
    df["month"] = df["game_date"].dt.month

    ANCHORS = ["prev_year_winpct", "opp_prev_year_winpct",
                  "rolling_net_rating_ewma", "opp_rolling_net_rating_ewma"]
    df_clean = df.dropna(subset=ANCHORS).copy()
    # Drop scheduled/not-yet-played games (won is NaN) — CatBoost can't
    # train with NaN labels. These rows are placeholders for predict_today.
    df_clean = df_clean.dropna(subset=["won"]).copy()
    feats = ev.get_features()
    print(f"  features: {len(feats)}", file=sys.stderr)

    train_seasons = list(cfg["train_seasons"])
    train = df_clean[df_clean.season.isin(train_seasons)].copy()
    pm_2025 = df_clean[(df_clean.season == 2025)
                                & df_clean.pm_p.notna()].copy().reset_index(drop=True)
    print(f"  train (2018-2024): {len(train):,} rows", file=sys.stderr)
    print(f"  cal panel pool (2025 PM): {len(pm_2025)} rows", file=sys.stderr)

    # === Walk-forward panel α/γ ===
    print("\nfitting walk-forward panel ...", file=sys.stderr)
    t0 = time.time()
    oos_blocks = []
    for tm in SCAFF_MONTHS:
        cal_prev = pm_2025[pm_2025.month < tm]
        test = pm_2025[pm_2025.month == tm]
        if len(test) == 0:
            continue
        pool = pd.concat([train, cal_prev], ignore_index=True)
        m = fit_cb(pool[feats].fillna(0).values, pool.won.values, cfg)
        p_fund = np.clip(
            m.predict_proba(test[feats].fillna(0).values)[:, 1],
            1e-2, 1 - 1e-2)
        p_mk = np.clip(test.pm_p.values, 1e-3, 1 - 1e-3)
        oos_blocks.append(pd.DataFrame({
            "y": test.won.values, "p_fund": p_fund, "p_mk": p_mk,
            "month": tm}))
        print(f"  fit month {tm}: train={len(pool):,} test={len(test)}",
                  file=sys.stderr)
    panel = pd.concat(oos_blocks, ignore_index=True)
    print(f"  panel: {len(panel)} rows  ({time.time()-t0:.1f}s)", file=sys.stderr)

    a, gm, a_lo, a_hi = ev.fit_alpha_gamma(panel.p_fund.values,
                                                            panel.p_mk.values,
                                                            panel.y.values,
                                                            n_bootstrap=300)
    excl = "✓" if (a_lo > 0 or a_hi < 0) else "✗"
    print(f"  α = {a:+.3f}  [95% CI {a_lo:+.3f}, {a_hi:+.3f}]  {excl}",
              file=sys.stderr)
    print(f"  γ = {gm:+.3f}", file=sys.stderr)

    p_blend_panel = np.clip(
        expit(a * logit(panel.p_fund.values) + gm * logit(panel.p_mk.values)),
        1e-3, 1 - 1e-3)
    _, _, drho_panel, _ = ev.compute_delta_rho2(panel.p_mk.values,
                                                              p_blend_panel,
                                                              panel.y.values)
    lo, hi = ev.bootstrap_delta_rho2(panel.p_mk.values, p_blend_panel,
                                                      panel.y.values)
    print(f"  Δρ²(panel) = {drho_panel:+.4f}  [{lo:+.4f}, {hi:+.4f}]",
              file=sys.stderr)

    # Dump panel CSV (p_pm/p_blend/y) for shared threshold-sweep tooling.
    # Aligned with MLB/NBA holdout_panel_*.csv schema.
    panel_csv = DATA / "holdout_panel_wnba.csv"
    pd.DataFrame({
        "p_pm": panel.p_mk.values,
        "p_blend": p_blend_panel,
        "y": panel.y.astype(int).values,
    }).to_csv(panel_csv, index=False)

    # === Holdout bet-sim on the walk-forward panel ===
    panel_bench = _panel_bet_sim(panel, p_blend_panel)
    print(f"  holdout: hit={panel_bench['hit_rate']}  "
              f"pnl/$={panel_bench['pnl_per_dollar']}  "
              f"sharpe={panel_bench['sharpe']}  n={panel_bench['n_bets']}",
              file=sys.stderr)

    # === Cumulative α/γ-vs-n trace (for the dashboard convergence chart) ===
    # panel is chronologically ordered (built month-by-month). Refit α/γ on
    # the first n rows for n = 20 .. len(panel) and dump (n, alpha, gamma).
    from scipy.optimize import minimize as _minimize

    def _fit_ag_point(p_fund, p_mk, y):
        pf = logit(np.clip(p_fund, 1e-6, 1 - 1e-6))
        pm = logit(np.clip(p_mk, 1e-6, 1 - 1e-6))
        def _nll(params):
            pa, pg = params
            p = np.clip(expit(pa * pf + pg * pm), 1e-9, 1 - 1e-9)
            return -np.mean(y * np.log(p) + (1 - y) * np.log(1 - p))
        r = _minimize(_nll, [0.5, 0.5], method="Nelder-Mead")
        return float(r.x[0]), float(r.x[1])

    ag_rows = []
    for n in range(20, len(panel) + 1, max(1, len(panel) // 120)):
        sub = panel.iloc[:n]
        an, gn = _fit_ag_point(sub.p_fund.values, sub.p_mk.values,
                                 sub.y.values)
        ag_rows.append({"n": n, "alpha": round(an, 4),
                          "gamma": round(gn, 4)})
    ag_path = DATA / "panel_ag_trace.csv"
    pd.DataFrame(ag_rows).to_csv(ag_path, index=False)
    print(f"  wrote α/γ trace: {len(ag_rows)} points → {ag_path.name}",
              file=sys.stderr)

    # === Log this fit to the α/γ history (per-season tracking) ===
    panel_seasons_logged = sorted(set(int(s) for s in
                                                          pm_2025.season.unique()))
    panel_through = str(pm_2025["game_date"].max().date())
    per_month_drho = tag.compute_per_month_drho(panel, a, gm)
    tag.append_fit(
        panel=panel, alpha=a, alpha_lo=a_lo, alpha_hi=a_hi, gamma=gm,
        drho_panel=drho_panel, drho_lo=lo, drho_hi=hi,
        variant=variant, n_features=len(feats),
        panel_seasons=panel_seasons_logged, panel_through=panel_through,
        per_month_drho=per_month_drho,
        notes=cfg["notes"],
    )

    # === Train Model B on full 2018-2025 pool ===
    print("\ntraining Model B (deploy) on 2018-2025 pool ...", file=sys.stderr)
    pool_b = pd.concat([train, pm_2025], ignore_index=True)
    model_b = fit_cb(pool_b[feats].fillna(0).values, pool_b.won.values, cfg)
    print(f"  Model B fit on {len(pool_b):,} rows", file=sys.stderr)

    # === Bundle + save ===
    if out_path.exists():
        if prev_path.exists():
            prev_path.unlink()
        out_path.rename(prev_path)
        print(f"  rotated {out_path.name} → {prev_path.name}", file=sys.stderr)

    bundle = {
        "variant": variant,
        "model_type": "catboost",
        "feature_set": feats,
        "model": model_b,
        "iso": None,                # not used in WNBA v1
        "use_iso": False,
        "alpha": a, "gamma": gm,
        "alpha_ci": (a_lo, a_hi),
        "drho_panel": drho_panel,
        "drho_panel_ci": (lo, hi),
        "panel_hit_rate": panel_bench["hit_rate"],
        "panel_pnl_per_dollar": panel_bench["pnl_per_dollar"],
        "panel_sharpe": panel_bench["sharpe"],
        "panel_n_bets": panel_bench["n_bets"],
        "cap": CAP,
        "edge_threshold": EDGE_THRESHOLD,
        "kelly_frac": KELLY_FRAC,
        "trained_thru": str(pool_b["game_date"].max().date()),
        "val_thru": str(pm_2025["game_date"].max().date()),
        "meta": {
            "model_class": "CatBoost",
            "iterations": cfg["iterations"],
            "depth": cfg["depth"],
            "lr": cfg["learning_rate"],
            "l2_leaf_reg": cfg["l2_leaf_reg"],
            "seed": SEED,
            "use_iso": False,
            "n_pool": len(pool_b),
            "n_panel": len(panel),
            "n_features": len(feats),
            "scaffolding_months": SCAFF_MONTHS,
            "variant_notes": cfg["notes"],
        },
    }
    with out_path.open("wb") as f:
        pickle.dump(bundle, f, protocol=pickle.HIGHEST_PROTOCOL)
    size_mb = out_path.stat().st_size / 1e6
    print(f"\nwrote {out_path.name} ({size_mb:.2f} MB)", file=sys.stderr)
    return out_path


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", choices=["A", "all"], default="all")
    args = ap.parse_args()

    variants = ["A"] if args.variant in ("A", "all") else []
    paths = {}
    for v in variants:
        paths[v] = train_one(v)

    if "A" in paths:
        if PRIMARY_OUT.exists() or PRIMARY_OUT.is_symlink():
            if PREV_PATH.exists():
                PREV_PATH.unlink()
            try:
                PRIMARY_OUT.rename(PREV_PATH)
            except OSError:
                PRIMARY_OUT.unlink()
        shutil.copyfile(paths["A"], PRIMARY_OUT)
        print(f"\nartifact.pkl → copy of variant A", file=sys.stderr)

    print(f"\n  edge_threshold = {EDGE_THRESHOLD}, kelly_frac = {KELLY_FRAC}",
          file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
