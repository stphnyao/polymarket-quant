#!/usr/bin/env python3
"""Train and freeze production tennis artifacts (per-tour) — v3 config.

CURRENT PRODUCTION (locked 2026-05-12 night — config v3):
  - Per-tour ExtraTrees (500 / depth 6 / min_samples_leaf 30 / sqrt features)
  - Cap = 0.999 effective (NO CAP) — overfit at threshold=0.06 (see
    feedback_cap_was_overfit.md). Threshold subsumes the heavy-favorite
    calibration fix.
  - edge_threshold = 0.04 — selected from online walk-forward sweep
    (see feedback_threshold_sweep.md). At threshold=0.04 on WTA Clay:
    n=69 bets / 5mo (vs 23 at 0.08), PnL/$ +17.4%, Sharpe +1.41 —
    more action volume with similar risk-adjusted return.
  - **Walk-forward OOF calibration panel** — per Benter (1994):
      1. For each PM-covered month, train ExtraTrees on data STRICTLY
         before that month, predict the month → OOF predictions
      2. Stack monthly OOF predictions into a calibration panel
      3. Fit iso + α/γ on the full OOF panel (more data, more honest)
  - Production fundamental: trained on ALL data including settled PM
    rows (latest snapshot of skill). At INFERENCE time, the iso + α/γ
    fit from the OOF panel is applied to live predictions.
  - 67-feature set (matches benter_seasonal_eval.py FEATURES — surface,
    Elo, rank, attributes, rolling form, h2h, fatigue, serve, composites,
    injury proxy)

Why walk-forward OOF for cal:
  - V2 (single-S1-train, S2-cal-only) overfit α/γ on 350 rows
  - V3 walk-forward gets 1,000+ rows per tour, α/γ much more honest
  - Online walk-forward (per-row refit) confirmed α stays stable for WTA,
    decays for ATP → ATP edge is small but WTA is real

Outputs:
  data/historical/artifact_atp.pkl
  data/historical/artifact_wta.pkl
  data/historical/artifact.pkl       (combined: {atp, wta, meta})
  data/historical/artifact_prev.pkl  (previous version, rotated)

Usage:
    python3 tennis/scripts/train_artifact.py            # both tours
    python3 tennis/scripts/train_artifact.py --tour wta
"""

from __future__ import annotations

import argparse
import json
import pickle
import shutil
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import expit, logit
from catboost import CatBoostClassifier
from sklearn.isotonic import IsotonicRegression
from sklearn.metrics import log_loss

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data" / "historical"
sys.path.insert(0, str(ROOT / "scripts"))
from benter_seasonal_eval import (  # noqa: E402
    assemble_features, _impute_and_drop,
    FEATURES, fit_alpha_gamma, compute_delta_rho2, EPS,
)

CAP_PER_TOUR = {"atp": 0.999, "wta": 0.999}
SEED = 42
EDGE_THRESHOLD = 0.04   # locked 2026-05-12 from threshold sweep on online walk-forward
KELLY_FRAC = 0.10
TAKER_FEE = 0.01

# CatBoost HPs locked 2026-05-17 from Optuna search with Clay-PnL objective:
#   - 30 trials × 3 seeds averaged on walk-forward OOF Clay-slice PnL/$
#     (NOT bulk log-loss — earlier bulk-objective Optuna picked HPs that
#     improved bulk by 0.005 but regressed Clay PnL by 4-5pp; classic
#     wrong-objective trap).
#   - 5-seed held-out validation:
#       WTA: Clay PnL/$ +19.0%±3.0% → +23.7%±3.2% (+4.6pp);
#            Sharpe +2.13 → +2.43; Δρ² +0.0171 → +0.0203.
#       ATP: Clay PnL/$ +22.4%±2.1% → +23.2%±1.2% (+0.7pp, but variance
#            halved); Sharpe +2.55±0.47 → +2.76±0.17.
#   - Both tours: bulk blend_ll ALSO improved (cross-objective validation).
#   - Key pattern: deeper trees (WTA 3→6, ATP 4→5) with much slower lr
#     (WTA 0.04→0.013, ATP 0.06→0.020). Depth needs slow lr to generalize.
#   - Top-5 trials cluster tightly (depth=6, lr=0.013-0.016 for WTA),
#     confirming this is a local optimum, not a single-seed artifact.
CATBOOST_HPS_PER_TOUR = {
    "wta": dict(
        iterations=300, depth=6, learning_rate=0.013409793330848267,
        l2_leaf_reg=1.660561088579197,
        random_strength=4.494788773360624,
        bagging_temperature=3.8077713103022317,
        border_count=217,
        leaf_estimation_iterations=7),
    "atp": dict(
        iterations=400, depth=5, learning_rate=0.019750336742850056,
        l2_leaf_reg=5.681377484892856,
        random_strength=2.968828369238591,
        bagging_temperature=3.169875826710118,
        border_count=148,
        leaf_estimation_iterations=5),
}


def _train_model(X, y, tour: str):
    hps = CATBOOST_HPS_PER_TOUR[tour]
    m = CatBoostClassifier(
        random_seed=SEED,
        verbose=False,
        allow_writing_files=False,
        **hps)
    m.fit(X, y)
    return m


# Back-compat alias — keeps imports working while we transition.
def _train_et(X, y):
    raise NotImplementedError(
        "_train_et was removed when tennis migrated to CatBoost. "
        "Call _train_model(X, y, tour=...) instead.")


def walk_forward_oof_panel(df: pd.DataFrame, pm_months: list[str],
                                  tour: str) -> pd.DataFrame:
    """For each PM-covered month, train fundamental on data STRICTLY before
    that month, predict on the month. Stack predictions into a panel.

    df must include match_date, all FEATURES, won_by_p1, p_pm_p1 already
    populated for PM-covered rows. `tour` selects per-tour CatBoost HPs.
    """
    parts = []
    for ym in pm_months:
        fold_start = pd.Timestamp(ym + "-01")
        fold_end = (fold_start + pd.offsets.MonthBegin(1))
        train_mask = df["match_date"] < fold_start
        test_mask = ((df["match_date"] >= fold_start)
                       & (df["match_date"] < fold_end)
                       & df["p_pm_p1"].notna())
        n_train = int(train_mask.sum())
        n_test = int(test_mask.sum())
        if n_test == 0:
            continue
        # Cast to float64 — pandas Int64 with pd.NA throws CatBoost (it can
        # consume np.nan but not pandas NAType). Forcing float64 makes pd.NA
        # become np.nan which CatBoost handles natively.
        Xtr = df.loc[train_mask, FEATURES].astype("float64").to_numpy()
        ytr = df.loc[train_mask, "won_by_p1"].to_numpy()
        m = _train_model(Xtr, ytr, tour=tour)
        Xte = df.loc[test_mask, FEATURES].astype("float64").to_numpy()
        p_oof = m.predict_proba(Xte)[:, 1]
        fold_df = df.loc[test_mask].copy()
        fold_df["p_fund_oof"] = p_oof
        fold_df["fold"] = ym
        print(f"  fold {ym}: train={n_train:>5}  test={n_test:>4}",
                file=sys.stderr)
        parts.append(fold_df)
    return pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()


def train_one_tour(tour: str) -> dict:
    print(f"\n=== TRAINING {tour.upper()} ===", file=sys.stderr)
    cap = CAP_PER_TOUR[tour]
    df = assemble_features(tour)
    df = _impute_and_drop(df, FEATURES + ["p_pm_p1"])

    # All PM-covered months (calibration panel pool)
    pm = df[df["p_pm_p1"].notna()].copy()
    pm_months = sorted(pm["match_date"].dt.strftime("%Y-%m").unique())
    print(f"  total rows={len(df)}  PM-covered rows={len(pm)}  "
            f"cal months={len(pm_months)}", file=sys.stderr)

    # 1. Walk-forward OOF panel for calibration
    print(f"  building walk-forward OOF panel…", file=sys.stderr)
    panel = walk_forward_oof_panel(df, pm_months, tour=tour)
    panel = panel[panel["p_pm_p1"].notna()].copy()
    print(f"  panel size: {len(panel)} rows", file=sys.stderr)

    # 2. Iso fit on the OOF panel
    iso = IsotonicRegression(out_of_bounds="clip").fit(
        panel["p_fund_oof"].to_numpy(), panel["won_by_p1"].to_numpy())
    panel["p_cal"] = np.clip(iso.predict(panel["p_fund_oof"].to_numpy()),
                                1-cap, cap)

    # 3. α/γ fit on the OOF panel (bootstrap CIs on both α and γ).
    # shared/benter.fit_alpha_gamma returns a 6-tuple — Phase 3b migration
    # 2026-05-18.
    a, g, a_lo, a_hi, _g_lo, _g_hi = fit_alpha_gamma(
        panel["p_cal"].to_numpy(),
        panel["p_pm_p1"].clip(EPS, 1-EPS).to_numpy(),
        panel["won_by_p1"].to_numpy(),
        n_bootstrap=300)
    gate_pass = a_lo > 0
    # SAFETY: refuse to ship a pathological calibration. Added 2026-05-25
    # after the gamma-cache wipe (2026-05-22 wrong-market fix) collapsed
    # the PM-covered panel from ~2,200 → 9-20 rows, producing γ < 0
    # ("LEAK") and α with huge bootstrap CI. The trainer logged "γ=LEAK"
    # but shipped the artifact anyway → 3 days of live tennis trading on
    # broken calibration. These gates make that impossible.
    MIN_PANEL = 200          # require ≥200 OOF rows to fit α/γ
    MAX_ALPHA_CI_WIDTH = 2.0  # if CI on α spans > 2.0, the fit is unstable
    safety_violations = []
    if len(panel) < MIN_PANEL:
        safety_violations.append(
            f"panel size {len(panel)} < {MIN_PANEL} (calibration unstable)")
    if g < 0:
        safety_violations.append(
            f"γ = {g:+.3f} < 0 (market signal inversion — likely leak)")
    if (a_hi - a_lo) > MAX_ALPHA_CI_WIDTH:
        safety_violations.append(
            f"α CI width {a_hi - a_lo:.2f} > {MAX_ALPHA_CI_WIDTH} "
            f"(bootstrap can't pin α down)")
    if not gate_pass:
        safety_violations.append(
            f"α CI {a_lo:+.3f} → {a_hi:+.3f} crosses 0 (not stat sig)")
    if safety_violations:
        print(f"  ⛔ SAFETY: refusing to ship pathological calibration "
                  f"for {tour.upper()}:", file=sys.stderr)
        for v in safety_violations:
            print(f"    - {v}", file=sys.stderr)
        print(f"    Keeping previous artifact_{tour}.pkl unchanged.",
                  file=sys.stderr)
        # Mark the result so the caller can skip the write.
        return {"tour": tour, "_safety_abort": True,
                      "_safety_violations": safety_violations,
                      "alpha": a, "gamma": g, "n_panel": len(panel)}
    print(f"  α = {a:+.3f}  CI95 = [{a_lo:+.3f}, {a_hi:+.3f}]  "
            f"{'PASS' if gate_pass else 'FAIL'}", file=sys.stderr)
    print(f"  γ = {g:+.3f}  "
            f"{'clean' if 0 < g < 1.2 else 'LEAK' if g < 0 else 'unusual'}",
            file=sys.stderr)

    # Informational: Δρ² on the panel itself (in-sample but useful diagnostic)
    p_blend_panel = expit(a*logit(panel["p_cal"].to_numpy())
                             + g*logit(panel["p_pm_p1"].clip(EPS, 1-EPS).to_numpy()))
    ll_blend = log_loss(panel["won_by_p1"].to_numpy(),
                          np.clip(p_blend_panel, EPS, 1-EPS))
    ll_mkt = log_loss(panel["won_by_p1"].to_numpy(),
                        panel["p_pm_p1"].clip(EPS, 1-EPS).to_numpy())
    print(f"  panel log-loss: blend={ll_blend:.4f}  market={ll_mkt:.4f}",
            file=sys.stderr)

    # 4. PRODUCTION fundamental — train on ALL data (incl PM rows)
    print(f"  training production fundamental on full data…", file=sys.stderr)
    et_prod = _train_model(df[FEATURES].astype("float64").to_numpy(),
                                  df["won_by_p1"].to_numpy(), tour=tour)

    return {
        "tour": tour,
        "model": et_prod,
        "iso": iso,
        "alpha": a, "gamma": g,
        "alpha_ci": (a_lo, a_hi),
        "cap": cap,
        "features": FEATURES,
        "edge_threshold": EDGE_THRESHOLD,
        "kelly_frac": KELLY_FRAC,
        "taker_fee": TAKER_FEE,
        "meta": {
            "trained_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "n_pm_panel": int(len(panel)),
            "n_total_train": int(len(df)),
            "pm_months": pm_months,
            "panel_ll_blend": float(ll_blend),
            "panel_ll_market": float(ll_mkt),
            "config": (
                f"v4 CatBoost per-tour HPs, "
                f"{CATBOOST_HPS_PER_TOUR[tour]}, "
                f"NaN-through, walk-forward OOF cal panel, "
                f"threshold={EDGE_THRESHOLD}"),
        },
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--tour", choices=("atp", "wta", "both"), default="both")
    args = ap.parse_args()

    prev_path = DATA / "artifact.pkl"
    if prev_path.exists():
        shutil.copy(prev_path, DATA / "artifact_prev.pkl")
        print(f"archived {prev_path.name} → artifact_prev.pkl", file=sys.stderr)

    bundle = {}
    tours = ("atp", "wta") if args.tour == "both" else (args.tour,)
    for tour in tours:
        b = train_one_tour(tour)
        if b.get("_safety_abort"):
            # Preserve previous artifact in `bundle` so the combined
            # archive doesn't lose this tour. Read the existing pkl.
            out_path = DATA / f"artifact_{tour}.pkl"
            if out_path.exists():
                with out_path.open("rb") as f:
                    prev = pickle.load(f)
                bundle[tour] = prev
                print(f"  preserved previous artifact_{tour}.pkl "
                          f"(age = {(out_path.stat().st_mtime)} secs)",
                          file=sys.stderr)
            else:
                # No previous artifact + safety violation = can't ship anything
                bundle[tour] = b
                print(f"  WARN: no previous artifact_{tour}.pkl to fall back to",
                          file=sys.stderr)
            continue   # skip the write below
        bundle[tour] = b
        out_path = DATA / f"artifact_{tour}.pkl"
        with out_path.open("wb") as f:
            pickle.dump(b, f, protocol=pickle.HIGHEST_PROTOCOL)
        size_kb = out_path.stat().st_size / 1024
        print(f"  wrote {out_path.name} ({size_kb:.0f} KB)", file=sys.stderr)
        # JSON sidecar — dashboard reads this when its Python venv lacks
        # CatBoost (the pickle.load fails with "No module named 'catboost'").
        # Keep this in lockstep with shared/dashboard_export.py
        # _read_artifact_metadata.
        meta_path = DATA / f"artifact_{tour}.meta.json"
        with meta_path.open("w") as f:
            json.dump({
                "tour": tour,
                "alpha": float(b["alpha"]),
                "gamma": float(b["gamma"]),
                "alpha_ci": [float(x) for x in b.get("alpha_ci", [None, None])],
                "cap": float(b["cap"]),
                "edge_threshold": float(b["edge_threshold"]),
                "kelly_frac": float(b["kelly_frac"]),
                "features": b["features"],
                "meta": b["meta"],
            }, f, indent=2)
        print(f"  wrote {meta_path.name}", file=sys.stderr)

    bundle["meta"] = {
        "trained_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "tours": list(tours),
        "config": "v3 walk-forward OOF cal panel, threshold=0.04, cap=0.999 (no cap)",
    }
    with prev_path.open("wb") as f:
        pickle.dump(bundle, f, protocol=pickle.HIGHEST_PROTOCOL)
    print(f"\nwrote combined {prev_path.name} "
            f"({prev_path.stat().st_size/1024:.0f} KB)", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
