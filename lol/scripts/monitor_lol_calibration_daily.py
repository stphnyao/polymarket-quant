#!/usr/bin/env python3
"""Daily monitor of α / γ / optimal threshold for the deployed LoL model.

The deployed v8c artifact has FROZEN α, γ, and threshold (per the
v9_cadence_sweep finding that refit-on-cadence HURTS). But we still
want to watch whether the deployed values drift away from what a fresh
fit would produce on the latest data — that's the early-warning signal
to consider a manual rebuild.

What this writes daily:

    data/historical/lol_calibration_monitor.parquet
    columns:
      date                  — when this snapshot was taken (UTC)
      n_pm_total            — total PM-matched rows so far
      n_cal_orig            — rows in the original cal window (frozen)
      n_extended            — rows in expanded cal (cal start → today)
      alpha_deployed        — what the production artifact uses
      gamma_deployed        — what the production artifact uses
      alpha_refit_extended  — α refit on expanded cal slice (what α "should be")
      gamma_refit_extended  — γ refit on expanded cal slice
      best_thr_30d          — threshold giving best PnL/$ on trailing 30d
      best_thr_pnl_30d      — that best PnL/$
      thr_06_pnl_30d        — PnL/$ at deployed thr=0.06 (legacy) on trailing 30d
      thr_10_pnl_30d        — PnL/$ at deployed thr=0.10 (v8c) on trailing 30d
      alert_alpha_drift     — abs(alpha_refit - alpha_deployed) > 0.15
      alert_gamma_drift     — abs(gamma_refit - gamma_deployed) > 0.15
      alert_thr_pnl_neg_30d — thr_10_pnl_30d < -0.05

Also writes a Discord summary if any alert fires.

Run via:
    /opt/paper-lol/.venv/bin/python3 scripts/monitor_lol_calibration_daily.py
"""
from __future__ import annotations

import json
import os
import pickle
import sys
import warnings
from datetime import datetime, timezone
from pathlib import Path

warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit, logit
from sklearn.isotonic import IsotonicRegression

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data" / "historical"
OUT_PATH = DATA / "lol_calibration_monitor.parquet"

EPS = 1e-9
ISO_CAP = 0.90
CAL_START = "2025-09-01"
CAL_END_FROZEN = "2026-03-01"

ALERT_AG_DELTA = 0.15
ALERT_THR_PNL = -0.05


def fit_ag(p_solo, p_mkt, y):
    lf = logit(np.clip(p_solo, EPS, 1 - EPS))
    lm = logit(np.clip(p_mkt, EPS, 1 - EPS))
    def neg(params):
        a, g = params
        p = np.clip(expit(a * lf + g * lm), EPS, 1 - EPS)
        return -np.mean(y * np.log(p) + (1 - y) * np.log(1 - p))
    res = minimize(neg, [0.0, 1.0], method="Nelder-Mead",
                    options={"maxiter": 500, "xatol": 1e-5})
    return float(res.x[0]), float(res.x[1])


def post_discord(msg: str):
    url = os.environ.get("LOL_DISCORD_WEBHOOK", "")
    if not url:
        return
    import urllib.request
    try:
        req = urllib.request.Request(url,
            data=json.dumps({"content": msg}).encode("utf-8"),
            headers={"Content-Type": "application/json"})
        urllib.request.urlopen(req, timeout=10)
    except Exception:
        pass


def main() -> int:
    # Locate the deployed artifact + matching feature matrix
    if (DATA / "production_artifact_v8c.pkl").exists():
        art_path = DATA / "production_artifact_v8c.pkl"
        fm_path = DATA / "feature_matrix_v8b.parquet"
        fc_path = DATA / "feature_cols_v8b.json"
    else:
        art_path = DATA / "production_artifact.pkl"
        fm_path = DATA / "feature_matrix.parquet"
        fc_path = DATA / "feature_cols.json"
    print(f"  using artifact: {art_path.name}", file=sys.stderr)

    with art_path.open("rb") as f:
        bundle = pickle.load(f)
    clf = bundle["model"]
    iso = bundle["iso"]
    alpha_dep = bundle["alpha"]
    gamma_dep = bundle["gamma"]
    thr_dep = bundle.get("metadata", {}).get("deploy_threshold", 0.06)

    fm = pd.read_parquet(fm_path)
    fm["date"] = pd.to_datetime(fm["date"])
    # Use the artifact's OWN feature list, not the sidecar JSON. The v8c
    # artifact is a 98-feature model but feature_cols_v8b.json lists 104
    # (it adds h2h_* , side_blue_g1_a and bestof_* ), so pairing them raised
    # "Number of columns does not match number of features in booster
    # (98 vs. 104)" and this monitor had been dead since 2026-07-20 — through
    # exactly the window LoL's returns needed watching. The artifact is
    # self-consistent by construction; the sidecar is only a fallback.
    cols = bundle.get("feature_cols") or json.loads(fc_path.read_text())

    # Bring in PM market data + realistic ask
    sys.path.insert(0, str(ROOT / "scripts"))
    from benter_seasonal_eval import load_pm, join_pm_to_series

    if "p_a_pm" not in fm.columns:
        pm = load_pm()
        series_elo = pd.read_parquet(DATA / "series_elo.parquet")
        joined = join_pm_to_series(pm, series_elo).drop_duplicates(
            subset=["series_id"])
        fm = fm.merge(joined[["series_id", "p_a_pm"]],
                        on="series_id", how="left")

    ask_path = DATA / "series_dataset_with_ask.parquet"
    if ask_path.exists():
        ask = pd.read_parquet(ask_path)
        fm = fm.merge(ask[["series_id", "best_ask_a"]],
                        on="series_id", how="left")

    pm_mask = fm["p_a_pm"].notna().values
    cal_start_ts = pd.Timestamp(CAL_START)
    cal_end_frozen_ts = pd.Timestamp(CAL_END_FROZEN)
    today = pd.Timestamp.utcnow().tz_localize(None)

    # Predict on everything
    X = fm[cols].fillna(0.0).astype(float).values
    y = fm["won_by_team_a"].astype(int).values
    p_fund = clf.predict_proba(X)[:, 1]
    p_iso = np.clip(iso.predict(p_fund), 1 - ISO_CAP, ISO_CAP)

    # ---- Refit α/γ on EXPANDED cal (cal_start → today) ----
    extended_mask = pm_mask & (fm["date"] >= cal_start_ts).values
    n_extended = int(extended_mask.sum())
    orig_cal_mask = pm_mask & (fm["date"] >= cal_start_ts).values & (fm["date"] < cal_end_frozen_ts).values
    n_cal_orig = int(orig_cal_mask.sum())

    if n_extended >= 50:
        p_pm_ext = fm["p_a_pm"][extended_mask].values
        y_ext = y[extended_mask]
        p_iso_ext = p_iso[extended_mask]
        alpha_refit, gamma_refit = fit_ag(p_iso_ext, p_pm_ext, y_ext)
    else:
        alpha_refit = float("nan")
        gamma_refit = float("nan")

    # ---- PnL/$ on trailing 30d ----
    has_ask = "best_ask_a" in fm.columns and fm["best_ask_a"].notna().any()
    thirty_d_ago = today - pd.Timedelta(days=30)
    settled_mask = pm_mask & (fm["won_by_team_a"].isin([0, 1])).values
    recent_mask = settled_mask & (fm["date"] >= thirty_d_ago).values & (fm["date"] < today).values
    if has_ask:
        recent_mask = recent_mask & fm["best_ask_a"].notna().values

    def pnl_at(thr, mask):
        if mask.sum() < 3:
            return float("nan"), 0
        p_pm_h = np.clip(fm["p_a_pm"][mask].values, EPS, 1 - EPS)
        p_iso_h = p_iso[mask]
        p_blend = expit(alpha_dep * logit(np.clip(p_iso_h, EPS, 1-EPS))
                          + gamma_dep * logit(p_pm_h))
        if has_ask:
            fill = np.clip(fm["best_ask_a"][mask].values, EPS, 1 - EPS)
        else:
            fill = p_pm_h
        bet = p_blend > fill + thr
        n = int(bet.sum())
        if n == 0:
            return 0.0, 0
        y_h = y[mask][bet]
        f = fill[bet]
        pnl = np.where(y_h == 1, 1/f - 1, -1)
        return float(pnl.sum() / n), n

    best_thr = thr_dep
    best_pnl = float("-inf")
    for thr in np.arange(0.04, 0.21, 0.01):
        ppd, n = pnl_at(thr, recent_mask)
        if n >= 3 and ppd > best_pnl:
            best_pnl = ppd
            best_thr = float(thr)
    if best_pnl == float("-inf"):
        best_pnl = float("nan")

    thr_06_pnl, _ = pnl_at(0.06, recent_mask)
    thr_10_pnl, _ = pnl_at(0.10, recent_mask)

    # ---- Alerts ----
    alpha_drift = abs(alpha_refit - alpha_dep) if not np.isnan(alpha_refit) else 0
    gamma_drift = abs(gamma_refit - gamma_dep) if not np.isnan(gamma_refit) else 0
    alert_a = alpha_drift > ALERT_AG_DELTA
    alert_g = gamma_drift > ALERT_AG_DELTA
    alert_pnl = (not np.isnan(thr_10_pnl)) and thr_10_pnl < ALERT_THR_PNL

    row = {
        "date": today,
        "n_pm_total": int(pm_mask.sum()),
        "n_cal_orig": n_cal_orig,
        "n_extended": n_extended,
        "alpha_deployed": float(alpha_dep),
        "gamma_deployed": float(gamma_dep),
        "alpha_refit_extended": alpha_refit,
        "gamma_refit_extended": gamma_refit,
        "alpha_drift": alpha_drift,
        "gamma_drift": gamma_drift,
        "best_thr_30d": best_thr,
        "best_thr_pnl_30d": best_pnl,
        "thr_06_pnl_30d": thr_06_pnl,
        "thr_10_pnl_30d": thr_10_pnl,
        "alert_alpha_drift": alert_a,
        "alert_gamma_drift": alert_g,
        "alert_thr_pnl_neg_30d": alert_pnl,
    }

    # Append to history parquet
    if OUT_PATH.exists():
        hist = pd.read_parquet(OUT_PATH)
        hist = pd.concat([hist, pd.DataFrame([row])], ignore_index=True)
    else:
        hist = pd.DataFrame([row])
    hist.to_parquet(OUT_PATH, index=False)

    # Console summary
    print(f"\n{'-'*70}")
    print(f"LoL calibration monitor — {today.strftime('%Y-%m-%d %H:%M UTC')}")
    print(f"{'-'*70}")
    print(f"  artifact:           {art_path.name}")
    print(f"  n_extended:         {n_extended} (cal start → today)")
    print(f"  α deployed:         {alpha_dep:+.4f}")
    print(f"  α refit (extended): {alpha_refit:+.4f}  drift={alpha_drift:+.4f}  "
          f"{'⚠ ALERT' if alert_a else 'ok'}")
    print(f"  γ deployed:         {gamma_dep:+.4f}")
    print(f"  γ refit (extended): {gamma_refit:+.4f}  drift={gamma_drift:+.4f}  "
          f"{'⚠ ALERT' if alert_g else 'ok'}")
    print(f"\n  trailing-30d PnL/$ at deployed thr={thr_dep:.2f}: {thr_10_pnl:+.3f}  "
          f"{'⚠ ALERT (negative)' if alert_pnl else 'ok'}")
    print(f"  best thr (trailing 30d): {best_thr:.2f} → PnL/$ {best_pnl:+.3f}")

    if alert_a or alert_g or alert_pnl:
        alerts = []
        if alert_a:
            alerts.append(f"α drift: {alpha_dep:+.3f} → refit {alpha_refit:+.3f} (Δ {alpha_drift:+.3f})")
        if alert_g:
            alerts.append(f"γ drift: {gamma_dep:+.3f} → refit {gamma_refit:+.3f} (Δ {gamma_drift:+.3f})")
        if alert_pnl:
            alerts.append(f"PnL/$ neg @ deployed thr: {thr_10_pnl:+.3f}")
        msg = "**LoL calibration alert**\n" + "\n".join(f"- {a}" for a in alerts) + (
              f"\n\nbest thr (trailing 30d): {best_thr:.2f} → PnL/$ {best_pnl:+.3f}"
              f"\n_review and consider manual rebuild_")
        post_discord(msg)
        print(f"\n  → Discord alert posted")

    print(f"\n  wrote {OUT_PATH}  ({len(hist)} rows total)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
