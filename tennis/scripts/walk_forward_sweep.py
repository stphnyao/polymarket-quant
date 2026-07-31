#!/usr/bin/env python3
"""Compare three walk-forward cross-fit partition variants for tennis,
each respecting Benter's 500-OOS minimum (or violating it in Variant C
for visibility).

Variants (per tour):
  V2 — current baseline. Single ET on S1 (2018→2025-08), iso+α/γ on S2
       (Sep–Dec 2025 PM-covered slice). Test S3 (Jan–Apr 2026).

  A — walk-forward methodology, same data shape as V2.
       Cal folds: 4 monthly OOF (Sep, Oct, Nov, Dec 2025).
       Production fundamental trained on S1+S2.
       Test S3 unchanged.

  B — bigger cal panel, smaller test.
       Cal folds: 5 monthly OOF (Sep, Oct, Nov, Dec 2025, Jan 2026).
       Production fundamental trained on data <2026-02-01.
       Test: Feb–Apr 2026 (~520 rows, just above Benter's 500 floor).

  C — maximum cal panel, violates Benter's 500 floor for visibility.
       Cal folds: 6 monthly OOF (Sep 2025 → Feb 2026).
       Production fundamental trained on data <2026-03-01.
       Test: Mar–Apr 2026 (~300 rows, BELOW Benter floor).

Per variant + tour:
  - α, γ + bootstrap CI95 on α
  - log-loss(blend), log-loss(market), Δρ² on test
  - forward-simulator PnL/$, final_bk, Sharpe, MaxDD at threshold=0.08
  - same on WTA Clay slice
"""

from __future__ import annotations

import argparse
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit, logit
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.isotonic import IsotonicRegression
from sklearn.metrics import log_loss

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
from benter_seasonal_eval import (  # noqa: E402
    assemble_features, _impute_and_drop, FEATURES, EPS,
)

warnings.filterwarnings("ignore")

CAP = 0.999          # NO CAP (locked 2026-05-12)
THRESHOLD = 0.08     # locked 2026-05-12
KELLY_FRAC = 0.10
TAKER_FEE = 0.01
START_BK = 100.0
MIN_STAKE = 0.50
MATCHES_PER_YEAR = 50
SEED = 42


# Box bounds for the log-pool weights. alpha is the model's weight, gamma the
# market's. Anything beyond these is a diverged fit, not a strong signal.
ALPHA_BOUNDS = (0.0, 1.5)
GAMMA_BOUNDS = (0.0, 2.0)
L2_LAMBDA = 0.01


def fit_alpha_gamma(p_fund, p_mk, y, n_boot=300):
    """Joint α/γ fit by Nelder-Mead + α-bootstrap CI."""
    def neg_ll(params, lf, lm, yy):
        a, g = params
        p = expit(a*lf + g*lm)
        p = np.clip(p, EPS, 1-EPS)
        return float(-np.mean(yy*np.log(p) + (1-yy)*np.log(1-p)))
    lf = logit(np.clip(p_fund, EPS, 1-EPS))
    lm = logit(np.clip(p_mk, EPS, 1-EPS))

    # Bounded + L2-regularised. Unconstrained Nelder-Mead on a small,
    # near-separable window diverges: the likelihood keeps improving as the
    # coefficients grow, so gamma ran to 39 in production and p_blend
    # saturated to exactly 0/1. L-BFGS-B with box bounds and a light ridge
    # penalty keeps the fit in a region where the blend is a probability
    # rather than a step function.
    def pen_ll(params, lf_, lm_, yy_):
        a_, g_ = params
        return neg_ll(params, lf_, lm_, yy_) + L2_LAMBDA * (a_*a_ + g_*g_)

    res = minimize(pen_ll, [0.0, 1.0], args=(lf, lm, y),
                   method="L-BFGS-B",
                   bounds=[ALPHA_BOUNDS, GAMMA_BOUNDS])
    a, g = float(res.x[0]), float(res.x[1])
    rng = np.random.default_rng(SEED)
    boots = []
    n = len(y)
    for _ in range(n_boot):
        idx = rng.integers(0, n, n)
        rb = minimize(pen_ll, [0.0, 1.0],
                      args=(lf[idx], lm[idx], y[idx]),
                      method="L-BFGS-B",
                      bounds=[ALPHA_BOUNDS, GAMMA_BOUNDS])
        boots.append(rb.x[0])
    return a, g, float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))


def _train_et(X, y):
    et = ExtraTreesClassifier(
        n_estimators=500, max_depth=6, min_samples_leaf=30,
        max_features="sqrt", random_state=SEED, n_jobs=-1)
    et.fit(X, y)
    return et


def walk_forward_oof(df: pd.DataFrame, cal_months: list[str]) -> pd.DataFrame:
    """Generate OOF predictions for each cal_month, training the fundamental
    on data strictly before that month each time. Returns the cal_months'
    rows with an added column `p_fund_oof`.

    cal_months is a list of 'YYYY-MM' strings, in chronological order.
    """
    parts = []
    for ym in cal_months:
        fold_start = pd.Timestamp(ym + "-01")
        fold_end = (fold_start + pd.offsets.MonthBegin(1))
        train_mask = df["match_date"] < fold_start
        test_mask = (df["match_date"] >= fold_start) & (df["match_date"] < fold_end)
        n_train = int(train_mask.sum())
        n_test = int(test_mask.sum())
        if n_test == 0:
            continue
        Xtr = df.loc[train_mask, FEATURES].to_numpy()
        ytr = df.loc[train_mask, "won_by_p1"].to_numpy()
        Xte = df.loc[test_mask, FEATURES].to_numpy()
        et = _train_et(Xtr, ytr)
        p_oof = et.predict_proba(Xte)[:, 1]
        fold_df = df.loc[test_mask].copy()
        fold_df["p_fund_oof"] = p_oof
        fold_df["fold"] = ym
        parts.append(fold_df)
    return pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()


def simulate(df: pd.DataFrame, p_blend_col="p_blend"):
    """Forward Kelly simulation on df sorted chronologically."""
    df = df.sort_values(["match_date", "tourney_id", "match_num"]).reset_index(drop=True)
    bk = START_BK
    curve = [bk]
    bets = []
    for r in df.itertuples(index=False):
        p_blend = getattr(r, p_blend_col)
        p_pm = r.p_pm_p1
        edge = p_blend - p_pm
        if abs(edge) < THRESHOLD:
            continue
        if edge > 0:
            fill = min(p_pm + TAKER_FEE, 0.99)
            p_my = p_blend
            side1 = True
        else:
            fill = min((1 - p_pm) + TAKER_FEE, 0.99)
            p_my = 1 - p_blend
            side1 = False
        if fill >= 0.99:
            continue
        kelly_pct = max(0.0, (p_my - fill) / (1 - fill))
        stake = bk * KELLY_FRAC * kelly_pct
        if stake < MIN_STAKE:
            continue
        won = int(r.won_by_p1) if side1 else int(1 - r.won_by_p1)
        pnl = stake * (1.0/fill - 1.0) if won else -stake
        bk += pnl
        curve.append(bk)
        bets.append({"won": won, "stake": stake, "pnl": pnl, "fill": fill})
    if not bets:
        return None
    df_b = pd.DataFrame(bets)
    curve = np.array(curve)
    returns = np.diff(curve) / curve[:-1]
    sharpe = (returns.mean() / returns.std() * np.sqrt(MATCHES_PER_YEAR)
                if len(returns) > 1 and returns.std() > 0 else float("nan"))
    running_max = np.maximum.accumulate(curve)
    max_dd = float(((curve - running_max) / running_max).min())
    return {
        "n_bets": len(df_b),
        "hit_rate": float(df_b["won"].mean()),
        "pnl_per_dollar": float(df_b["pnl"].sum() / df_b["stake"].sum()),
        "final_bk": float(bk),
        "sharpe": sharpe,
        "max_dd": max_dd,
    }


def run_variant(tour: str, variant: str,
                 cal_months: list[str],
                 test_start: str, test_end: str):
    """Returns dict of metrics for this variant on this tour."""
    df = assemble_features(tour)
    df = _impute_and_drop(df, FEATURES + ["p_pm_p1"])

    # Train pool = all data strictly before test_start
    train_pool = df[df["match_date"] < test_start].copy()
    test = df[(df["match_date"] >= test_start)
                & (df["match_date"] < test_end)
                & df["p_pm_p1"].notna()].copy()

    # 1. Walk-forward OOF panel over cal_months
    panel = walk_forward_oof(train_pool, cal_months)
    panel = panel[panel["p_pm_p1"].notna()].copy()
    n_cal = len(panel)
    n_test = len(test)

    if n_cal < 50:
        return {"variant": variant, "tour": tour, "n_cal": n_cal,
                  "n_test": n_test, "note": "cal panel too small"}

    # 2. Fit iso on the OOF panel
    iso = IsotonicRegression(out_of_bounds="clip").fit(
        panel["p_fund_oof"].to_numpy(), panel["won_by_p1"].to_numpy())
    panel["p_cal"] = np.clip(iso.predict(panel["p_fund_oof"].to_numpy()),
                                1 - CAP, CAP)

    # 3. Fit α/γ on the OOF panel (post-iso)
    a, g, a_lo, a_hi = fit_alpha_gamma(
        panel["p_cal"].to_numpy(),
        panel["p_pm_p1"].clip(EPS, 1-EPS).to_numpy(),
        panel["won_by_p1"].to_numpy())

    # 4. Train PRODUCTION fundamental on full train_pool
    et_prod = _train_et(train_pool[FEATURES].to_numpy(),
                          train_pool["won_by_p1"].to_numpy())

    # 5. Score test
    p_raw_test = et_prod.predict_proba(test[FEATURES].to_numpy())[:, 1]
    p_cal_test = np.clip(iso.predict(p_raw_test), 1 - CAP, CAP)
    p_pm_test = test["p_pm_p1"].clip(EPS, 1-EPS).to_numpy()
    p_blend_test = expit(a*logit(p_cal_test) + g*logit(p_pm_test))

    test = test.copy()
    test["p_blend"] = p_blend_test
    test["p_cal"] = p_cal_test
    y_test = test["won_by_p1"].to_numpy()

    # log-losses + Δρ²
    ll_blend = log_loss(y_test, np.clip(p_blend_test, EPS, 1-EPS))
    ll_market = log_loss(y_test, p_pm_test)
    ll_solo = log_loss(y_test, np.clip(p_cal_test, EPS, 1-EPS))
    p_bar = float(np.clip(y_test.mean(), EPS, 1-EPS))
    null_ll = -(p_bar*np.log(p_bar) + (1-p_bar)*np.log(1-p_bar))
    rho_mkt   = 1 - ll_market / null_ll
    rho_blend = 1 - ll_blend / null_ll
    drho2 = rho_blend - rho_mkt

    # Forward simulator on test
    sim_all = simulate(test, "p_blend")
    sim_clay = simulate(test[test.surface == "Clay"].reset_index(drop=True), "p_blend") \
                  if (test.surface == "Clay").sum() >= 20 else None

    return {
        "variant": variant, "tour": tour,
        "n_cal": n_cal, "n_test": n_test,
        "alpha": a, "alpha_lo": a_lo, "alpha_hi": a_hi,
        "gamma": g,
        "ll_solo": ll_solo, "ll_market": ll_market, "ll_blend": ll_blend,
        "drho2": drho2,
        "sim_all": sim_all, "sim_clay": sim_clay,
    }


def run_variant_d_test600(tour: str, target_test_n: int = 600):
    """Variant D: take the chronologically last `target_test_n` PM-covered
    rows as the test set; walk-forward calibrate on everything earlier."""
    df = assemble_features(tour)
    df = _impute_and_drop(df, FEATURES + ["p_pm_p1"])

    pm = df[df["p_pm_p1"].notna()].sort_values("match_date").reset_index(drop=True)
    # Test = last target_test_n rows; rest = cal pool
    if len(pm) <= target_test_n:
        return {"variant": "D", "tour": tour, "note": "not enough PM rows"}
    cal_pool_pm = pm.iloc[:-target_test_n]
    test = pm.iloc[-target_test_n:].copy()

    # Test_start_date is the match_date of the first test row
    test_start = test["match_date"].min()
    # Train pool for OOF = all data (PM or not) strictly before test_start
    train_pool = df[df["match_date"] < test_start].copy()

    # Determine cal months = unique YYYY-MM in cal_pool_pm chronologically
    cal_pool_pm = cal_pool_pm.copy()
    cal_pool_pm["ym"] = cal_pool_pm["match_date"].dt.strftime("%Y-%m")
    cal_months = sorted(cal_pool_pm["ym"].unique())

    panel = walk_forward_oof(train_pool, cal_months)
    panel = panel[panel["p_pm_p1"].notna()].copy()
    n_cal = len(panel)
    n_test = len(test)

    iso = IsotonicRegression(out_of_bounds="clip").fit(
        panel["p_fund_oof"].to_numpy(), panel["won_by_p1"].to_numpy())
    panel["p_cal"] = np.clip(iso.predict(panel["p_fund_oof"].to_numpy()),
                                1 - CAP, CAP)
    a, g, a_lo, a_hi = fit_alpha_gamma(
        panel["p_cal"].to_numpy(),
        panel["p_pm_p1"].clip(EPS, 1-EPS).to_numpy(),
        panel["won_by_p1"].to_numpy())

    # Production fundamental on full train_pool
    et_prod = _train_et(train_pool[FEATURES].to_numpy(),
                          train_pool["won_by_p1"].to_numpy())

    p_raw_test = et_prod.predict_proba(test[FEATURES].to_numpy())[:, 1]
    p_cal_test = np.clip(iso.predict(p_raw_test), 1 - CAP, CAP)
    p_pm_test = test["p_pm_p1"].clip(EPS, 1-EPS).to_numpy()
    p_blend = expit(a*logit(p_cal_test) + g*logit(p_pm_test))
    test = test.copy()
    test["p_blend"] = p_blend
    test["p_cal"] = p_cal_test
    y = test["won_by_p1"].to_numpy()

    ll_blend = log_loss(y, np.clip(p_blend, EPS, 1-EPS))
    ll_market = log_loss(y, p_pm_test)
    ll_solo = log_loss(y, np.clip(p_cal_test, EPS, 1-EPS))
    p_bar = float(np.clip(y.mean(), EPS, 1-EPS))
    null_ll = -(p_bar*np.log(p_bar) + (1-p_bar)*np.log(1-p_bar))
    drho2 = (1 - ll_blend/null_ll) - (1 - ll_market/null_ll)

    sim_all = simulate(test, "p_blend")
    sim_clay = simulate(test[test.surface == "Clay"].reset_index(drop=True), "p_blend") \
                  if (test.surface == "Clay").sum() >= 20 else None

    return {
        "variant": "D", "tour": tour,
        "n_cal": n_cal, "n_test": n_test,
        "test_start_date": str(test_start.date()),
        "alpha": a, "alpha_lo": a_lo, "alpha_hi": a_hi, "gamma": g,
        "ll_solo": ll_solo, "ll_market": ll_market, "ll_blend": ll_blend,
        "drho2": drho2,
        "sim_all": sim_all, "sim_clay": sim_clay,
    }


def run_v2_baseline(tour: str):
    """V2 = single ET on S1, iso+α/γ on S2 (no walk-forward)."""
    df = assemble_features(tour)
    df = _impute_and_drop(df, FEATURES + ["p_pm_p1"])
    s1 = df[df["match_date"] < "2025-09-01"]
    s2 = df[(df["match_date"] >= "2025-09-01") & (df["match_date"] < "2026-01-01")
              & df["p_pm_p1"].notna()]
    test = df[(df["match_date"] >= "2026-01-01") & df["p_pm_p1"].notna()]

    et = _train_et(s1[FEATURES].to_numpy(), s1["won_by_p1"].to_numpy())
    p_raw_s2 = et.predict_proba(s2[FEATURES].to_numpy())[:, 1]
    iso = IsotonicRegression(out_of_bounds="clip").fit(p_raw_s2, s2["won_by_p1"].to_numpy())
    p_cal_s2 = np.clip(iso.predict(p_raw_s2), 1-CAP, CAP)
    a, g, a_lo, a_hi = fit_alpha_gamma(
        p_cal_s2, s2["p_pm_p1"].clip(EPS, 1-EPS).to_numpy(),
        s2["won_by_p1"].to_numpy())

    p_raw_test = et.predict_proba(test[FEATURES].to_numpy())[:, 1]
    p_cal_test = np.clip(iso.predict(p_raw_test), 1-CAP, CAP)
    p_pm_test = test["p_pm_p1"].clip(EPS, 1-EPS).to_numpy()
    p_blend = expit(a*logit(p_cal_test) + g*logit(p_pm_test))
    test = test.copy()
    test["p_blend"] = p_blend
    test["p_cal"] = p_cal_test
    y = test["won_by_p1"].to_numpy()

    ll_blend = log_loss(y, np.clip(p_blend, EPS, 1-EPS))
    ll_market = log_loss(y, p_pm_test)
    ll_solo = log_loss(y, np.clip(p_cal_test, EPS, 1-EPS))
    p_bar = float(np.clip(y.mean(), EPS, 1-EPS))
    null_ll = -(p_bar*np.log(p_bar) + (1-p_bar)*np.log(1-p_bar))
    drho2 = (1 - ll_blend/null_ll) - (1 - ll_market/null_ll)

    sim_all = simulate(test, "p_blend")
    sim_clay = simulate(test[test.surface == "Clay"].reset_index(drop=True), "p_blend") \
                  if (test.surface == "Clay").sum() >= 20 else None

    return {
        "variant": "V2", "tour": tour,
        "n_cal": len(s2), "n_test": len(test),
        "alpha": a, "alpha_lo": a_lo, "alpha_hi": a_hi, "gamma": g,
        "ll_solo": ll_solo, "ll_market": ll_market, "ll_blend": ll_blend,
        "drho2": drho2,
        "sim_all": sim_all, "sim_clay": sim_clay,
    }


def fmt_sim(s):
    if s is None:
        return "—"
    return (f"n={s['n_bets']:>3} hit={s['hit_rate']*100:>4.1f}% "
            f"PnL/$={s['pnl_per_dollar']*100:>+5.1f}% "
            f"bk=${s['final_bk']:>6.2f} "
            f"Sh={s['sharpe']:>+4.2f} DD={s['max_dd']*100:>+5.1f}%")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--tour", choices=("atp", "wta", "both"), default="both")
    args = ap.parse_args()

    VARIANTS = [
        ("A", ["2025-09", "2025-10", "2025-11", "2025-12"],
                "2026-01-01", "2026-05-01"),
        ("B", ["2025-09", "2025-10", "2025-11", "2025-12", "2026-01"],
                "2026-02-01", "2026-05-01"),
        ("C", ["2025-09", "2025-10", "2025-11", "2025-12", "2026-01", "2026-02"],
                "2026-03-01", "2026-05-01"),
    ]

    print(f"\n{'='*120}")
    print(f"  WALK-FORWARD CROSS-FIT SWEEP — V2 baseline vs A/B/C variants")
    print(f"  config: cap={CAP}, threshold={THRESHOLD}, kelly_frac={KELLY_FRAC}")
    print(f"{'='*120}\n")

    tours = ("atp", "wta") if args.tour == "both" else (args.tour,)
    for tour in tours:
        print(f"\n--- TOUR {tour.upper()} ---\n")
        results = [run_v2_baseline(tour)]
        for name, cal_months, ts, te in VARIANTS:
            print(f"  computing variant {name} ({len(cal_months)} folds)…",
                    file=sys.stderr)
            results.append(run_variant(tour, name, cal_months, ts, te))
        print(f"  computing variant D (test=last 600 rows)…", file=sys.stderr)
        results.append(run_variant_d_test600(tour))

        print(f"{'variant':<3} {'n_cal':>5} {'n_test':>6} {'α':>7} {'α CI95':>16} "
                f"{'γ':>6} {'Δρ²':>8} {'log-loss(blend/mkt)':>20}")
        for r in results:
            ci = f"[{r['alpha_lo']:+.2f},{r['alpha_hi']:+.2f}]"
            pass_mark = "✓" if r['alpha_lo'] > 0 else "✗"
            print(f"{r['variant']:<3} {r['n_cal']:>5} {r['n_test']:>6} "
                    f"{r['alpha']:>+7.3f} {ci:>16} {pass_mark} "
                    f"{r['gamma']:>+6.3f} {r['drho2']:>+8.4f} "
                    f"{r['ll_blend']:.4f} / {r['ll_market']:.4f}")

        print(f"\n  Forward-simulator (threshold={THRESHOLD}):")
        for r in results:
            print(f"    {r['variant']} all:  {fmt_sim(r['sim_all'])}")
            print(f"    {r['variant']} clay: {fmt_sim(r['sim_clay'])}")
            print()

    return 0


if __name__ == "__main__":
    sys.exit(main())
