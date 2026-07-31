#!/usr/bin/env python3
"""Online walk-forward simulation — refit iso + α/γ before every bet.

Setup:
  1. Train fundamental ExtraTrees ONCE on data before 2025-09-01 (pre-PM era)
  2. Order all PM-covered matches chronologically
  3. Initial calibration: first INIT_CAL_N rows (default 500)
  4. For each subsequent row i:
       a. Fit iso + α/γ on rows 1..i-1 (all prior PM data + outcomes)
       b. Use fitted iso + α/γ to predict row i's p_blend
       c. Simulate bet decision at threshold=0.08, kelly=0.10
       d. Record outcome and PnL
       e. Add row i (with true outcome) to calibration data
       f. Move to row i+1

This is the GOLD-STANDARD methodology: every bet is OOS at decision time,
no peeking, maximum data efficiency. The trade-off is compute cost — we
refit calibration ~600 times per tour.

To keep runtime reasonable: α/γ fit uses single Nelder-Mead solve (no
bootstrap CI per step — we can compute bootstrap CI on final cal panel
at the end).
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit, logit
from catboost import CatBoostClassifier
from sklearn.isotonic import IsotonicRegression
from sklearn.metrics import log_loss

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
from benter_seasonal_eval import (assemble_features, _impute_and_drop,
                                                              FEATURES, EPS, compute_delta_rho2)

# Per-tour init_cal_n from /tmp/tennis_alpha_gamma_walkforward.py (May 12, 2026):
# α/γ stabilize within ±0.10 of their final values from these prefix sizes onward.
# Below the stabilization point, daily-refit α/γ swing wildly and bet sizing
# would be driven by noise. Above it, the parameters settle and live bets become
# trustworthy.
#   WTA: N≈480 (early Jan 2026, ~4 months of PM data)
#   ATP: N≈730 (mid Feb 2026, ~5 months of PM data)
INIT_CAL_N_PER_TOUR = {"wta": 480, "atp": 730}
INIT_CAL_N = 500  # legacy default; only used if tour not in INIT_CAL_N_PER_TOUR
THRESHOLD = 0.08
KELLY_FRAC = 0.10
TAKER_FEE = 0.01
START_BK = 100.0
MIN_STAKE = 0.50
CAP = 0.999
MATCHES_PER_YEAR = 50
SEED = 42

# How often to refit (1 = per match; 5 = every 5 matches; etc).
# Per-match is rigorous but slow; daily is fine; weekly is rough.
REFIT_EVERY = 1

# Production freshness gates — mirror predict_today.py.
# Gated path applies these; raw path ignores them. Both run in parallel so
# we can quantify what the gates cost (or save) in OOS PnL.
STALE_HARD_DAYS = 180        # >this: PASS (decline to bet)
STALE_SOFT_DAYS = 60         # >this but ≤hard: halve the Kelly stake
MIN_OVERALL_MATCHES = 20     # below this: PASS (thin history)
# Added 2026-05-18 to mirror predict_today MAX_OPP_RANK + TIER_MIN_ORD.
# Without these the benchmark cohort includes Challenger/unranked bets
# that production now blocks, producing dashboard-vs-live drift.
MAX_OPP_RANK = 250           # >=this: PASS (unranked / Challenger-level)
TIER_MIN_ORD = 3             # tier_ord <this: PASS (below ATP 250)


def gate_action(days_idle_p1: float, days_idle_p2: float,
                       n_overall_p1: int, n_overall_p2: int,
                       p1_rank: float = None, p2_rank: float = None,
                       tourney_level_ord: int = None,
                       *,
                       stale_hard_days: int = STALE_HARD_DAYS,
                       stale_soft_days: int = STALE_SOFT_DAYS,
                       min_overall_matches: int = MIN_OVERALL_MATCHES,
                       max_opp_rank: int = MAX_OPP_RANK,
                       tier_min_ord: int = TIER_MIN_ORD,
                       thin_history_blocks: bool = True
                       ) -> tuple[str, float]:
    """Return (gate_reason, stake_multiplier).
    stake_multiplier ∈ {0.0, 0.5, 1.0}. Empty reason means no gate fired.

    Thresholds are kwargs so the --sweep-stale mode can vary just the
    stale-data cutoff while holding the rest constant. `thin_history_blocks`
    lets us isolate the stale gate from the thin-history gate.
    """
    max_idle = max(days_idle_p1 or 0.0, days_idle_p2 or 0.0)
    min_history = min(n_overall_p1 or 0, n_overall_p2 or 0)
    max_rank = max(p1_rank or 0, p2_rank or 0)
    tier = tourney_level_ord if tourney_level_ord is not None else 99
    if max_idle > stale_hard_days:
        return f"stale_data:{int(max_idle)}d", 0.0
    if thin_history_blocks and min_history < min_overall_matches:
        return f"thin_history:n={int(min_history)}", 0.0
    if max_rank >= max_opp_rank:
        return f"unranked:{int(max_rank)}", 0.0
    if tier < tier_min_ord:
        return f"low_tier:{int(tier)}", 0.0
    if max_idle > stale_soft_days:
        return f"soft_stale:{int(max_idle)}d_half_stake", 0.5
    return "", 1.0


def simulate_bet(bk: float, edge: float, p_blend: float, p_pm_t: float,
                          y: int, threshold: float, stake_mult: float = 1.0
                          ) -> tuple[bool, str, float, float, float, float]:
    """Single-path bet simulator. Returns (bet_made, side, stake, kelly_pct,
    pnl, new_bk). stake_mult of 0.0 forces PASS; 0.5 halves stake; 1.0 full."""
    if abs(edge) < threshold or stake_mult == 0.0:
        return False, "", 0.0, 0.0, 0.0, bk
    if edge > 0:
        fill = min(p_pm_t + TAKER_FEE, 0.99)
        p_my = p_blend
        side = "p1"
    else:
        fill = min((1 - p_pm_t) + TAKER_FEE, 0.99)
        p_my = 1 - p_blend
        side = "p2"
    if fill >= 0.99:
        return False, side, 0.0, 0.0, 0.0, bk
    kelly_pct = max(0.0, (p_my - fill) / (1 - fill)) * stake_mult
    stake = bk * KELLY_FRAC * kelly_pct
    if stake < MIN_STAKE:
        return False, side, 0.0, kelly_pct, 0.0, bk
    won = y if side == "p1" else (1 - y)
    pnl = stake * (1.0 / fill - 1.0) if won else -stake
    return True, side, stake, kelly_pct, pnl, bk + pnl


def fit_ag_point(p_fund, p_mk, y):
    """Single Nelder-Mead α/γ fit — no bootstrap (we do that on final panel)."""
    lf = logit(np.clip(p_fund, EPS, 1-EPS))
    lm = logit(np.clip(p_mk, EPS, 1-EPS))
    def neg_ll(params):
        a, g = params
        p = expit(a*lf + g*lm)
        p = np.clip(p, EPS, 1-EPS)
        return float(-np.mean(y*np.log(p) + (1-y)*np.log(1-p)))
    res = minimize(neg_ll, [0.0, 1.0], method="Nelder-Mead",
                   options={"maxiter": 200, "xatol": 1e-3})
    return float(res.x[0]), float(res.x[1])


def run_online(tour: str, init_cal_n: int = INIT_CAL_N,
                threshold: float = THRESHOLD,
                refit_every: int = REFIT_EVERY,
                *,
                stale_hard_days: int = STALE_HARD_DAYS,
                thin_history_blocks: bool = True) -> dict:
    print(f"\n=== {tour.upper()} online walk-forward ===", file=sys.stderr)
    df = assemble_features(tour)
    df = _impute_and_drop(df, FEATURES + ["p_pm_p1"])

    # Fundamental trained ONCE on pre-PM data. Per-tour CatBoost HPs
    # imported from train_artifact (single source of truth, 2026-05-18) —
    # previously hardcoded copy went stale when Optuna shipped new HPs.
    pre_pm = df[df["match_date"] < "2025-09-01"].copy()
    print(f"  training fundamental on {len(pre_pm)} pre-PM rows…", file=sys.stderr)
    from train_artifact import CATBOOST_HPS_PER_TOUR  # noqa: E402
    _hps = CATBOOST_HPS_PER_TOUR[tour]
    et = CatBoostClassifier(
        random_seed=SEED, verbose=False, allow_writing_files=False, **_hps)
    et.fit(pre_pm[FEATURES].to_numpy(), pre_pm["won_by_p1"].to_numpy())

    # All PM-covered rows in chronological order
    pm = df[df["p_pm_p1"].notna()].sort_values(
        ["match_date", "tourney_id", "match_num"]).reset_index(drop=True)
    print(f"  PM-covered rows: {len(pm)}  init_cal={init_cal_n}", file=sys.stderr)

    # Pre-compute fundamental predictions for all PM rows (fixed)
    p_fund = et.predict_proba(pm[FEATURES].to_numpy())[:, 1]
    pm["p_fund"] = p_fund

    if init_cal_n >= len(pm):
        return {"tour": tour, "error": "init_cal_n >= n_pm"}

    # Online simulation — parallel RAW (no gates) and GATED paths.
    # Both use the same predictions but maintain independent bankrolls.
    bk_raw = START_BK
    bk_gated = START_BK
    curve_raw = [bk_raw]
    curve_gated = [bk_gated]
    bets = []
    alpha_path = []
    gamma_path = []
    gate_counts: dict[str, int] = {"clean": 0, "soft_stale": 0,
                                                      "stale_data": 0, "thin_history": 0,
                                                      "unranked": 0, "low_tier": 0}

    iso = None
    alpha = None
    gamma = None

    for i in range(init_cal_n, len(pm)):
        # Refit calibration on rows 0..i-1
        if (i - init_cal_n) % refit_every == 0:
            cal = pm.iloc[:i]
            iso = IsotonicRegression(out_of_bounds="clip").fit(
                cal["p_fund"].to_numpy(), cal["won_by_p1"].to_numpy())
            p_cal_cal = np.clip(iso.predict(cal["p_fund"].to_numpy()),
                                  1-CAP, CAP)
            alpha, gamma = fit_ag_point(
                p_cal_cal,
                cal["p_pm_p1"].clip(EPS, 1-EPS).to_numpy(),
                cal["won_by_p1"].to_numpy())
        alpha_path.append(alpha)
        gamma_path.append(gamma)

        # Predict row i
        target = pm.iloc[i]
        p_cal_t = float(np.clip(iso.predict([target["p_fund"]])[0], 1-CAP, CAP))
        p_pm_t = float(np.clip(target["p_pm_p1"], EPS, 1-EPS))
        p_blend = float(expit(alpha*logit(p_cal_t) + gamma*logit(p_pm_t)))
        edge = p_blend - p_pm_t
        y = int(target["won_by_p1"])

        # Compute gate state for this match (mirrors predict_today gates)
        reason, mult = gate_action(
            float(target.get("days_since_last_p1", 0) or 0),
            float(target.get("days_since_last_p2", 0) or 0),
            int(target.get("n_overall_p1", 0) or 0),
            int(target.get("n_overall_p2", 0) or 0),
            p1_rank=float(target.get("p1_rank") or 0),
            p2_rank=float(target.get("p2_rank") or 0),
            tourney_level_ord=int(target.get("tourney_level_ord") or 0),
            stale_hard_days=stale_hard_days,
            thin_history_blocks=thin_history_blocks)
        if reason.startswith("stale_data"):
            gate_counts["stale_data"] += 1
        elif reason.startswith("thin_history"):
            gate_counts["thin_history"] += 1
        elif reason.startswith("unranked"):
            gate_counts["unranked"] += 1
        elif reason.startswith("low_tier"):
            gate_counts["low_tier"] += 1
        elif reason.startswith("soft_stale"):
            gate_counts["soft_stale"] += 1
        else:
            gate_counts["clean"] += 1

        # RAW path — no gate (current behavior)
        bet_r, side_r, stake_r, kpct_r, pnl_r, bk_raw = simulate_bet(
            bk_raw, edge, p_blend, p_pm_t, y, threshold, stake_mult=1.0)
        if bet_r:
            curve_raw.append(bk_raw)

        # GATED path — production gates applied
        bet_g, side_g, stake_g, kpct_g, pnl_g, bk_gated = simulate_bet(
            bk_gated, edge, p_blend, p_pm_t, y, threshold, stake_mult=mult)
        if bet_g:
            curve_gated.append(bk_gated)

        bets.append({
            "match_date": target["match_date"],
            "tour": tour,
            "surface": target["surface"],
            "i": i,
            "p_fund": target["p_fund"],
            "p_cal": p_cal_t,
            "p_pm": p_pm_t,
            "p_blend": p_blend,
            "edge": edge,
            "alpha": alpha, "gamma": gamma,
            "y": y,
            "gate_reason": reason,
            "stake_mult": mult,
            # raw path
            "bet_raw": bet_r, "side_raw": side_r,
            "stake_raw": stake_r, "kelly_pct_raw": kpct_r,
            "pnl_raw": pnl_r, "bk_after_raw": bk_raw,
            # gated path
            "bet_gated": bet_g, "side_gated": side_g,
            "stake_gated": stake_g, "kelly_pct_gated": kpct_g,
            "pnl_gated": pnl_g, "bk_after_gated": bk_gated,
            # legacy aliases (raw) for back-compat with prior CSV consumers
            "bet": bet_r, "side": side_r, "stake": stake_r,
            "won": (y if side_r == "p1" else (1 - y)) if bet_r else None,
            "pnl": pnl_r, "bk_after": bk_raw,
        })

    bets_df = pd.DataFrame(bets)
    actual_bets = bets_df[bets_df["bet"]]            # raw (legacy alias)
    actual_raw = bets_df[bets_df["bet_raw"]]
    actual_gated = bets_df[bets_df["bet_gated"]]

    # === Honest OOS Δρ² across all post-warmup predictions ===
    # Every row's p_blend was computed using α/γ fit ONLY on prior rows, so
    # this is genuinely OOS for both the fundamental (trained on pre-PM data)
    # AND the α/γ blend. Bootstrap CI by row resampling (n=500).
    y_oos = bets_df["y"].values.astype(int)
    p_mk_oos = np.clip(bets_df["p_pm"].values.astype(float), EPS, 1 - EPS)
    p_cal_oos = np.clip(bets_df["p_cal"].values.astype(float), EPS, 1 - EPS)
    p_blend_oos = np.clip(bets_df["p_blend"].values.astype(float), EPS, 1 - EPS)
    rho_mk, rho_blend, drho_blend = compute_delta_rho2(p_mk_oos, p_blend_oos,
                                                                                  y_oos)
    _, rho_model, drho_model = compute_delta_rho2(p_mk_oos, p_cal_oos, y_oos)
    rng_d = np.random.default_rng(137)
    n_oos = len(y_oos)
    boots_b, boots_m = [], []
    for _ in range(500):
        idx = rng_d.integers(0, n_oos, n_oos)
        _, _, db = compute_delta_rho2(p_mk_oos[idx], p_blend_oos[idx], y_oos[idx])
        _, _, dm = compute_delta_rho2(p_mk_oos[idx], p_cal_oos[idx], y_oos[idx])
        boots_b.append(db); boots_m.append(dm)
    drho_blend_ci = (float(np.percentile(boots_b, 2.5)),
                              float(np.percentile(boots_b, 97.5)))
    drho_model_ci = (float(np.percentile(boots_m, 2.5)),
                              float(np.percentile(boots_m, 97.5)))

    n_total = len(bets_df)

    def _path_metrics(actual, pnl_col, stake_col, side_col, curve):
        """Aggregate stats for one path (raw or gated)."""
        n_bets = len(actual)
        if n_bets == 0:
            return {"n_bet": 0, "n_wins": 0, "hit_rate": float("nan"),
                          "pnl_total": 0.0, "staked_total": 0.0,
                          "pnl_per_dollar": float("nan"),
                          "final_bk": curve[-1] if curve else START_BK,
                          "growth_pct": (curve[-1] - START_BK) / START_BK
                                              if curve else 0.0,
                          "sharpe": float("nan"), "max_dd": 0.0, "by_surface": {}}
        won_series = actual.apply(
            lambda r: int(r["y"]) if r[side_col] == "p1"
                          else int(1 - r["y"]), axis=1)
        n_wins = int(won_series.sum())
        hit_rate = n_wins / n_bets
        pnl_total = float(actual[pnl_col].sum())
        staked_total = float(actual[stake_col].sum())
        pnl_per_dollar = (pnl_total / staked_total) if staked_total > 0 else float("nan")
        curve_arr = np.array(curve)
        if len(curve_arr) > 1:
            returns = np.diff(curve_arr) / curve_arr[:-1]
            sharpe = (returns.mean() / returns.std() * np.sqrt(MATCHES_PER_YEAR)
                            if returns.std() > 0 else float("nan"))
        else:
            sharpe = float("nan")
        running_max = np.maximum.accumulate(curve_arr)
        max_dd = float(((curve_arr - running_max) / running_max).min()) \
                  if len(curve_arr) > 1 else 0.0
        # per-surface
        by_surf = {}
        actual2 = actual.copy()
        actual2["_won_int"] = won_series
        for surf in ("Hard", "Clay", "Grass"):
            s_bets = actual2[actual2.surface == surf]
            if len(s_bets) == 0:
                continue
            s_wins = int(s_bets["_won_int"].sum())
            s_pnl = float(s_bets[pnl_col].sum())
            s_staked = float(s_bets[stake_col].sum())
            by_surf[surf] = {
                "n": len(s_bets), "wins": s_wins,
                "hit": s_wins / len(s_bets),
                "pnl": s_pnl, "staked": s_staked,
                "pnl_per_dollar": s_pnl / s_staked if s_staked > 0 else float("nan"),
            }
        return {"n_bet": n_bets, "n_wins": n_wins, "hit_rate": hit_rate,
                      "pnl_total": pnl_total, "staked_total": staked_total,
                      "pnl_per_dollar": pnl_per_dollar,
                      "final_bk": float(curve_arr[-1]),
                      "growth_pct": (curve_arr[-1] - START_BK) / START_BK,
                      "sharpe": sharpe, "max_dd": max_dd, "by_surface": by_surf}

    raw_m = _path_metrics(actual_raw, "pnl_raw", "stake_raw", "side_raw",
                                          curve_raw)
    gated_m = _path_metrics(actual_gated, "pnl_gated", "stake_gated",
                                              "side_gated", curve_gated)
    # legacy aliases (back-compat with prior consumers)
    n_bets = raw_m["n_bet"]; n_wins = raw_m["n_wins"]
    hit_rate = raw_m["hit_rate"]; pnl_total = raw_m["pnl_total"]
    staked_total = raw_m["staked_total"]
    pnl_per_dollar = raw_m["pnl_per_dollar"]
    sharpe = raw_m["sharpe"]; max_dd = raw_m["max_dd"]
    by_surf = raw_m["by_surface"]; bk = raw_m["final_bk"]

    return {
        "tour": tour,
        "n_pm": len(pm), "n_init_cal": init_cal_n,
        "n_predicted": n_total, "n_bet": n_bets, "n_wins": n_wins,
        "hit_rate": hit_rate,
        "pnl_total": pnl_total, "staked_total": staked_total,
        "pnl_per_dollar": pnl_per_dollar,
        "final_bk": float(bk),
        "growth_pct": (bk - START_BK) / START_BK,
        "sharpe": sharpe, "max_dd": max_dd,
        "by_surface": by_surf,
        "alpha_first": alpha_path[0] if alpha_path else None,
        "alpha_last": alpha_path[-1] if alpha_path else None,
        "gamma_first": gamma_path[0] if gamma_path else None,
        "gamma_last": gamma_path[-1] if gamma_path else None,
        "rho_market": rho_mk, "rho_model": rho_model, "rho_blend": rho_blend,
        "drho_model": drho_model, "drho_model_ci": drho_model_ci,
        "drho_blend": drho_blend, "drho_blend_ci": drho_blend_ci,
        "raw": raw_m, "gated": gated_m,
        "gate_counts": gate_counts,
        "bets_df": bets_df,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--init-cal", type=int, default=None,
                          help="Override INIT_CAL_N (default: per-tour stabilization "
                                "N — WTA=480, ATP=730)")
    ap.add_argument("--threshold", type=float, default=0.08)
    ap.add_argument("--refit-every", type=int, default=1,
                    help="Refit cal every N matches (1=per-match, slow)")
    ap.add_argument("--tour", choices=("atp", "wta", "both"), default="both")
    ap.add_argument("--sweep-thresh", action="store_true",
                          help="Sweep thresholds [0.04, 0.06, 0.08, 0.10, 0.12] "
                                "instead of running a single config")
    ap.add_argument("--sweep-stale", action="store_true",
                          help="Sweep stale_hard_days [180, 365, 730, 1095, off] "
                                "with thin_history gate DISABLED. Use to validate "
                                "the stale-data cutoff in isolation.")
    args = ap.parse_args()

    tours = ("atp", "wta") if args.tour == "both" else (args.tour,)

    if args.sweep_stale:
        stale_options = [
            ("180d   (legacy)", 180),
            ("365d   (proposed)", 365),
            ("730d   (very conservative)", 730),
            ("1095d  (3yr off-tour)", 1095),
            ("off    (no gate)",       10 ** 6),
        ]
        for tour in tours:
            init_cal = (args.init_cal if args.init_cal is not None
                              else INIT_CAL_N_PER_TOUR.get(tour, INIT_CAL_N))
            print("\n" + "=" * 100)
            print(f"  {tour.upper()} STALE-DATA SWEEP  (init_cal={init_cal}, "
                      f"thr={args.threshold}, thin_history gate DISABLED)")
            print("=" * 100)
            print(f"  {'cutoff':<24}  "
                      f"{'n_gate':>6}  "
                      f"{'BETS n':>6}{'hit':>6}{'PnL/$':>8}{'growth':>9}"
                      f"{'Shrp':>6}{'MDD':>6}  "
                      f"{'Clay BETs n':>11}{'hit':>6}{'PnL/$':>8}  "
                      f"{'Hard BETs n':>11}{'hit':>6}{'PnL/$':>8}")
            print(f"  {'-' * 24}  {'-' * 6}  "
                      f"{'-' * 6}{'-' * 6}{'-' * 8}{'-' * 9}{'-' * 6}{'-' * 6}  "
                      f"{'-' * 11}{'-' * 6}{'-' * 8}  "
                      f"{'-' * 11}{'-' * 6}{'-' * 8}")
            for label, days in stale_options:
                r = run_online(tour, init_cal_n=init_cal,
                                          threshold=args.threshold,
                                          refit_every=args.refit_every,
                                          stale_hard_days=days,
                                          thin_history_blocks=False)
                if "error" in r:
                    print(f"  {label:<24}  ERROR: {r['error']}")
                    continue
                gtd = r["gated"]
                clay = gtd["by_surface"].get("Clay", {"n": 0, "hit": 0, "pnl_per_dollar": 0})
                hard = gtd["by_surface"].get("Hard", {"n": 0, "hit": 0, "pnl_per_dollar": 0})
                n_stale = r["gate_counts"].get("stale_data", 0)
                print(f"  {label:<24}  "
                          f"{n_stale:>6}  "
                          f"{gtd['n_bet']:>6}{gtd['hit_rate']*100:>5.1f}%"
                          f"{gtd['pnl_per_dollar']*100:>+7.1f}%"
                          f"{gtd['growth_pct']*100:>+8.1f}%"
                          f"{gtd['sharpe']:>+6.2f}{gtd['max_dd']*100:>+6.1f}%  "
                          f"{clay['n']:>11}{clay['hit']*100:>5.1f}%"
                          f"{clay['pnl_per_dollar']*100:>+7.1f}%  "
                          f"{hard['n']:>11}{hard['hit']*100:>5.1f}%"
                          f"{hard['pnl_per_dollar']*100:>+7.1f}%")
        return 0

    if args.sweep_thresh:
        thresholds = [0.04, 0.06, 0.08, 0.10, 0.12]
        for tour in tours:
            init_cal = (args.init_cal if args.init_cal is not None
                              else INIT_CAL_N_PER_TOUR.get(tour, INIT_CAL_N))
            print("\n" + "=" * 100)
            print(f"  {tour.upper()} THRESHOLD SWEEP  (init_cal={init_cal}, "
                      f"refit_every={args.refit_every})")
            print("=" * 100)
            print(f"  {'thr':<5}  "
                      f"{'RAW n':>5}{'PnL/$':>8}{'growth':>9}{'Shrp':>6}{'MDD':>6}  "
                      f"{'GTD n':>5}{'PnL/$':>8}{'growth':>9}{'Shrp':>6}{'MDD':>6}  "
                      f"{'Δρ²(blend)':>14}")
            print(f"  {'-' * 5}  "
                      f"{'-' * 5}{'-' * 8}{'-' * 9}{'-' * 6}{'-' * 6}  "
                      f"{'-' * 5}{'-' * 8}{'-' * 9}{'-' * 6}{'-' * 6}  "
                      f"{'-' * 14}")
            for thr in thresholds:
                r = run_online(tour, init_cal_n=init_cal, threshold=thr,
                                          refit_every=args.refit_every)
                if "error" in r:
                    print(f"  {thr:<5}  ERROR: {r['error']}")
                    continue
                raw = r['raw']; gtd = r['gated']
                drho_str = (f"{r['drho_blend']:+.4f}"
                                  f"[{r['drho_blend_ci'][0]:+.2f},"
                                  f"{r['drho_blend_ci'][1]:+.2f}]")
                print(f"  {thr:<5}  "
                          f"{raw['n_bet']:>5}{raw['pnl_per_dollar']:>+8.3f}"
                          f"{raw['growth_pct']:>+9.1%}{raw['sharpe']:>+6.2f}"
                          f"{raw['max_dd']:>+6.1%}  "
                          f"{gtd['n_bet']:>5}{gtd['pnl_per_dollar']:>+8.3f}"
                          f"{gtd['growth_pct']:>+9.1%}{gtd['sharpe']:>+6.2f}"
                          f"{gtd['max_dd']:>+6.1%}  "
                          f"{drho_str:>14}")
        return 0

    # Single-config run
    init_cal_label = ("per-tour stabilized N (WTA=480, ATP=730)"
                              if args.init_cal is None else str(args.init_cal))
    print("=" * 100)
    print(f"  ONLINE WALK-FORWARD — refit_every={args.refit_every}  "
              f"init_cal={init_cal_label}  thr={args.threshold}")
    print("=" * 100)

    for tour in tours:
        init_cal = (args.init_cal if args.init_cal is not None
                          else INIT_CAL_N_PER_TOUR.get(tour, INIT_CAL_N))
        r = run_online(tour, init_cal_n=init_cal,
                         threshold=args.threshold,
                         refit_every=args.refit_every)
        if "error" in r:
            print(f"  {tour}: {r['error']}")
            continue
        print(f"\n--- TOUR {tour.upper()} ---")
        print(f"  PM-covered rows: {r['n_pm']}  init_cal: {r['n_init_cal']}  "
                f"predicted: {r['n_predicted']}")
        print(f"  α path: {r['alpha_first']:+.3f} → {r['alpha_last']:+.3f}  "
                f"γ path: {r['gamma_first']:+.3f} → {r['gamma_last']:+.3f}")
        print(f"  HONEST OOS Δρ² (every row OOS for both fund and α/γ):")
        print(f"    ρ²(market) = {r['rho_market']:+.4f}   "
                  f"ρ²(model) = {r['rho_model']:+.4f}   "
                  f"ρ²(blend) = {r['rho_blend']:+.4f}")
        d_mlo, d_mhi = r['drho_model_ci']
        d_blo, d_bhi = r['drho_blend_ci']
        print(f"    Δρ²(model − market) = {r['drho_model']:+.4f}  "
                  f"[{d_mlo:+.4f}, {d_mhi:+.4f}]")
        print(f"    Δρ²(blend − market) = {r['drho_blend']:+.4f}  "
                  f"[{d_blo:+.4f}, {d_bhi:+.4f}]")
        gc = r['gate_counts']
        print(f"  GATE breakdown (across {r['n_predicted']} predictions):")
        print(f"    clean       = {gc['clean']:>4}")
        print(f"    soft_stale  = {gc['soft_stale']:>4}  (60–180d idle → ½ stake)")
        print(f"    stale_data  = {gc['stale_data']:>4}  (>180d idle → PASS)")
        print(f"    thin_hist   = {gc['thin_history']:>4}  (<20 career matches → PASS)")
        for label, m in (("RAW   (no gates)", r['raw']),
                                  ("GATED (production)", r['gated'])):
            print(f"\n  {label} —")
            if m['n_bet'] == 0:
                print(f"    no bets")
                continue
            print(f"    BETS: n={m['n_bet']}  hit={m['hit_rate']*100:.1f}%  "
                      f"PnL/$={m['pnl_per_dollar']*100:+.1f}%  "
                      f"final=${m['final_bk']:.2f} "
                      f"({m['growth_pct']*100:+.1f}%)  "
                      f"Sharpe={m['sharpe']:+.2f}  MaxDD={m['max_dd']*100:+.1f}%")
            if m['by_surface']:
                surf_strs = [f"{s} n={d['n']} hit={d['hit']*100:.0f}% "
                                    f"PnL/$={d['pnl_per_dollar']*100:+.1f}%"
                                    for s, d in m['by_surface'].items()]
                print(f"    by surface: " + "  |  ".join(surf_strs))

        # Save bets log for further inspection
        out_dir = ROOT / "data"
        out_dir.mkdir(parents=True, exist_ok=True)
        out_path = out_dir / f"online_walkforward_{tour}.csv"
        r["bets_df"].to_csv(out_path, index=False)
        print(f"  → wrote bets log to {out_path.relative_to(ROOT)}")

    return 0


if __name__ == "__main__":
    sys.exit(main())
