#!/usr/bin/env python3
"""Comprehensive feature audit for MLB CatBoost model.

Three audit components:

  1. CatBoost feature importance (gain-based + SHAP) on full canonical
     feature set. Identifies what the model actually uses.

  2. LEAVE-ONE-OUT simulator: drop each feature individually, re-run
     walk-forward + simulator at deployment threshold (0.04). Features
     whose removal IMPROVES PnL/$ are dragging the model down.

  3. ADD-ONE-IN simulator: for each previously-rejected feature group
     (Phase C starter, Statcast prev-year, bullpen), add it back and
     re-test. CatBoost may handle these better than TabPFN did.

Output: ranked list of features by net effect on simulator PnL/$.
        Use this to lock in a cleaner feature set.

Run:
    python3 mlb/scripts/feature_audit.py
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit, logit
from sklearn.isotonic import IsotonicRegression
from sklearn.metrics import log_loss
import catboost as cb

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data" / "historical"
sys.path.insert(0, str(ROOT / "scripts"))
import benter_seasonal_eval as ev  # noqa: E402

CAP = 0.90
MIN_CAL = 600
TAKER_COST = 0.01
KELLY_FRAC = 0.10
THRESHOLD = 0.04


def kelly(p, q):
    if q >= 0.99 or q <= 0.01:
        return 0.0
    return max(0.0, min(1.0, (p - q) / (1 - q)))


def simulate(p_blend, p_mk, y, threshold=THRESHOLD):
    bets = []
    bankroll = 100.0
    for i in range(len(y)):
        bl = float(p_blend[i]); mm = float(p_mk[i])
        eh = bl - mm; ea = -eh
        if eh >= threshold:
            edge = eh; fill = mm + TAKER_COST; won = int(y[i]); pk = bl
        elif ea >= threshold:
            edge = ea; fill = (1 - mm) + TAKER_COST; won = 1 - int(y[i]); pk = 1 - bl
        else:
            continue
        if fill >= 0.99 or fill <= 0.05:
            continue
        stake = bankroll * KELLY_FRAC * kelly(pk, fill)
        if stake < 0.50:
            continue
        pnl = (stake / fill - stake) if won else -stake
        bankroll += pnl
        bets.append({"won": won, "pnl": pnl, "stake": stake})
    if not bets:
        return None
    rets = np.array([b["pnl"] / b["stake"] for b in bets])
    sh = ((rets.mean() / rets.std(ddof=1)) * math.sqrt(162)
          if len(rets) >= 2 and rets.std(ddof=1) > 0 else 0)
    return {
        "n": len(bets),
        "hit": sum(b["won"] for b in bets) / len(bets),
        "pnl_per_$": sum(b["pnl"] for b in bets) /
                      sum(b["stake"] for b in bets),
        "sharpe": sh, "br": bankroll,
    }


def walk_forward_blend(p_pm_raw, pm, p_mk_full):
    months = sorted(pm.ym.unique())
    cum_blend = np.full(len(pm), np.nan)
    cum_solo = np.full(len(pm), np.nan)
    for i, mo in enumerate(months):
        cal_mask = pm.ym.isin(months[:i]); te_mask = pm.ym == mo
        if int(cal_mask.sum()) < MIN_CAL or int(te_mask.sum()) < 30:
            continue
        ci = np.where(cal_mask)[0]; ti = np.where(te_mask)[0]
        iso = IsotonicRegression(out_of_bounds="clip").fit(
            p_pm_raw[ci], pm["y"].values[ci])
        p_cal_cal = np.clip(iso.predict(p_pm_raw[ci]), 1 - CAP, CAP)
        a, g_, *_ = ev.fit_alpha_gamma(
            p_cal_cal, p_mk_full[ci], pm["y"].values[ci], n_bootstrap=50)
        p_te_solo = np.clip(iso.predict(p_pm_raw[ti]), 1 - CAP, CAP)
        cum_solo[ti] = p_te_solo
        cum_blend[ti] = np.clip(
            expit(a * logit(p_te_solo) + g_ * logit(p_mk_full[ti])),
            1e-3, 1 - 1e-3)
    return cum_solo, cum_blend


def run_with_features(feats, train, pm, p_mk_full, label="", silent=False):
    X_tr = train[feats].fillna(0).values
    y_tr = train["y"].values
    X_pm = pm[feats].fillna(0).values
    m = cb.CatBoostClassifier(iterations=50, depth=3, learning_rate=0.05,
                                loss_function="Logloss", verbose=0)
    m.fit(X_tr, y_tr)
    p_pm_raw = m.predict_proba(X_pm)[:, 1]
    cum_solo, cum_blend = walk_forward_blend(p_pm_raw, pm, p_mk_full)
    keep = ~np.isnan(cum_blend)
    p_blend = cum_blend[keep]; p_solo = cum_solo[keep]
    p_mk = p_mk_full[keep]; y = pm["y"].values[keep]
    a, g_ = (lambda r: (float(r.x[0]), float(r.x[1])))(
        minimize(
            lambda p: -np.mean(
                y*np.log(np.clip(expit(p[0]*logit(np.clip(p_solo,1e-6,1-1e-6))
                                        +p[1]*logit(np.clip(p_mk,1e-6,1-1e-6))),
                                  1e-9, 1-1e-9)) +
                (1-y)*np.log(np.clip(1-expit(p[0]*logit(np.clip(p_solo,1e-6,1-1e-6))
                                               +p[1]*logit(np.clip(p_mk,1e-6,1-1e-6))),
                                       1e-9, 1-1e-9))),
            [1.0, 1.0], method="Nelder-Mead"))
    sim = simulate(p_blend, p_mk, y)
    ll_bl = log_loss(y, p_blend)
    return {
        "label": label, "n_feat": len(feats),
        "alpha": a, "gamma": g_, "ll_bl": ll_bl,
        "sim": sim, "model": m, "feats": feats,
    }


def main() -> int:
    print("preparing ...", file=sys.stderr)
    g = ev._prep_dataframe()
    train = g[g.season.isin(range(2019, 2025))].dropna(
        subset=["prev_pythag_winpct", "opp_prev_pythag_winpct"]).copy()
    pm = g[(g.season.isin([2025, 2026])) & g.pm_p.notna()].copy()
    pm = pm.sort_values(["game_date", "gamePk"]).reset_index(drop=True)
    pm["ym"] = pm.game_date.dt.to_period("M").astype(str)
    pm["y"] = pm["y"].astype(int)
    p_mk_full = np.clip(pm["pm_p"].values, 1e-3, 1 - 1e-3)

    canonical = ev.get_features()
    print(f"  canonical feature set: {len(canonical)} features", file=sys.stderr)

    # =====================================================================
    # 1. Baseline + CatBoost feature importance
    # =====================================================================
    print(f"\n{'='*80}\n1. BASELINE + FEATURE IMPORTANCE\n{'='*80}")
    baseline = run_with_features(canonical, train, pm, p_mk_full,
                                   label="baseline (canonical)")
    s = baseline["sim"]
    print(f"  canonical: n_feat={baseline['n_feat']}  "
          f"α={baseline['alpha']:+.3f}  γ={baseline['gamma']:+.3f}  "
          f"ll_bl={baseline['ll_bl']:.4f}")
    if s:
        print(f"    @threshold {THRESHOLD}: n={s['n']}  hit={s['hit']*100:.1f}%  "
              f"pnl/$={s['pnl_per_$']*100:+.2f}%  Sharpe={s['sharpe']:+.2f}")

    # CatBoost feature importance (gain-based)
    fi = baseline["model"].get_feature_importance(prettified=True)
    fi.columns = ["feature", "importance"]
    print(f"\n  --- TOP 20 features by CatBoost gain importance ---")
    for _, r in fi.head(20).iterrows():
        print(f"    {r['feature']:<40} {r['importance']:>6.2f}")
    print(f"\n  --- BOTTOM 10 features by CatBoost gain importance ---")
    for _, r in fi.tail(10).iterrows():
        print(f"    {r['feature']:<40} {r['importance']:>6.2f}")

    # =====================================================================
    # 2. Leave-one-out simulator
    # =====================================================================
    print(f"\n{'='*80}\n2. LEAVE-ONE-OUT (drop each feature, re-run sim)\n{'='*80}")
    print(f"  Baseline pnl/$: {s['pnl_per_$']*100:+.2f}%, Sharpe={s['sharpe']:+.2f}")
    print(f"  Δ vs baseline POSITIVE = feature was hurting; NEGATIVE = feature was helping")
    print()
    drop_results = []
    for feat in canonical:
        sub = [f for f in canonical if f != feat]
        r = run_with_features(sub, train, pm, p_mk_full, silent=True)
        if r["sim"]:
            delta = r["sim"]["pnl_per_$"] - s["pnl_per_$"]
            drop_results.append({
                "dropped": feat,
                "pnl_$": r["sim"]["pnl_per_$"],
                "delta_pnl": delta,
                "n_bets": r["sim"]["n"],
                "sharpe": r["sim"]["sharpe"],
            })
    dr = pd.DataFrame(drop_results).sort_values("delta_pnl", ascending=False)
    print(f"  --- TOP 10 features WHOSE REMOVAL HELPS PnL (drag candidates) ---")
    print(f"  {'feature':<40} {'Δ pnl/$':>10} {'new pnl/$':>10} {'sharpe':>8} {'n_bets':>6}")
    for _, r in dr.head(10).iterrows():
        print(f"  {r['dropped']:<40} {r['delta_pnl']*100:>+9.2f}% "
              f"{r['pnl_$']*100:>+9.2f}% {r['sharpe']:>+7.2f} {int(r['n_bets']):>6}")
    print(f"\n  --- BOTTOM 10 features WHOSE REMOVAL HURTS PnL (keep these!) ---")
    for _, r in dr.tail(10).iloc[::-1].iterrows():
        print(f"  {r['dropped']:<40} {r['delta_pnl']*100:>+9.2f}% "
              f"{r['pnl_$']*100:>+9.2f}% {r['sharpe']:>+7.2f} {int(r['n_bets']):>6}")

    # Save full LOO table
    dr.to_csv(DATA / "feature_loo_results.csv", index=False)

    # =====================================================================
    # 3. Add-one-in: rejected feature groups
    # =====================================================================
    print(f"\n{'='*80}\n3. ADD-ONE-IN previously-rejected feature groups\n{'='*80}")
    rejected_groups = {
        "Phase C starter (12 features)": [
            "sp_pre_era", "sp_pre_k_minus_bb_per_bf", "sp_pre_hr_per_bf",
            "sp_recent_era_l6", "sp_n_prior_starts", "sp_days_rest",
            "opp_sp_pre_era", "opp_sp_pre_k_minus_bb_per_bf",
            "opp_sp_pre_hr_per_bf", "opp_sp_recent_era_l6",
            "opp_sp_n_prior_starts", "opp_sp_days_rest",
        ],
        "Statcast prev-year SP (3 features)": [
            "sp_prev_year_xera", "sp_prev_year_xwoba",
            "sp_has_prev_year_statcast",
        ],
        "Bullpen (10 features)": [
            "bp_recent_era_l14d", "bp_recent_k_per_bf_l14d",
            "bp_recent_bb_per_bf_l14d", "bp_yesterday_pitches",
            "bp_active_arms_l3",
            "opp_bp_recent_era_l14d", "opp_bp_recent_k_per_bf_l14d",
            "opp_bp_recent_bb_per_bf_l14d", "opp_bp_yesterday_pitches",
            "opp_bp_active_arms_l3",
        ],
    }
    for label, group_feats in rejected_groups.items():
        # Filter to features actually present in the dataframe
        present = [f for f in group_feats
                    if f in train.columns and f in pm.columns]
        if not present:
            print(f"  {label}: features not in dataframe, skipping")
            continue
        sub = canonical + present
        r = run_with_features(sub, train, pm, p_mk_full, silent=True)
        if r["sim"]:
            d = r["sim"]["pnl_per_$"] - s["pnl_per_$"]
            print(f"  + {label}: n_feat={r['n_feat']}  "
                  f"pnl/$={r['sim']['pnl_per_$']*100:+.2f}% "
                  f"(Δ={d*100:+.2f}%)  Sharpe={r['sim']['sharpe']:+.2f}  "
                  f"n_bets={r['sim']['n']}")

    return 0


if __name__ == "__main__":
    sys.exit(main())
