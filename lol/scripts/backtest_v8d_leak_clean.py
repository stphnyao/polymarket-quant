#!/usr/bin/env python3
"""Leak-clean v8d-style LoL series backtest.

This is intentionally non-production: it trains an XGBoost model with the
v8c hyperparameters, but builds each historical row the same way live
inference does:

  * side-specific team features come from each team's most recent prior
    completed series, not the current series starters
  * actual game-1 side and realized series length are removed
  * h2h features are removed because predict_today.py does not populate them

It reports both:
  * static forward holdout: one frozen model + isotonic calibrator
  * online calibration: same frozen fundamental model, but iso + alpha/gamma
    refit before each holdout row using only earlier PM-covered rows

Output:
    data/historical/v8d_leak_clean_backtest.json
"""
from __future__ import annotations

import json
import sys
import time
import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
import xgboost as xgb
from scipy.optimize import minimize
from scipy.special import expit, logit
from sklearn.isotonic import IsotonicRegression
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data" / "historical"

TRAIN_CUTOFF = pd.Timestamp("2025-09-01")
TRAIN_WINDOW_DAYS = 365
PATCH_MIN_RECENT = 5
CAL_END = pd.Timestamp("2026-03-01")
ISO_CAP = 0.90
EPS = 1e-9
V8_ALPHA = 0.7411
V8_GAMMA = 0.4362
DEPLOY_LEAGUES = {"LCK", "LPL", "LEC", "LCS"}
MIN_GAMES_GATE = 30
THRESHOLDS = (0.00, 0.04, 0.06, 0.08, 0.10, 0.12, 0.15, 0.20)

DROP_FEATURES = {
    # Realized series length, not scheduled best-of.
    "bestof_3", "bestof_5",
    # Actual game-1 side assignment; live inference currently defaults it.
    "side_blue_g1_a",
    # These are walk-forward in the historical builder, but live inference
    # does not populate them, so including them overstates production signal.
    "h2h_a_winrate", "h2h_recent_a_winrate", "h2h_n_priors",
}
INTL_LEAGUES = {"MSI", "WLDs", "WORLDS", "Worlds", "WCS", "FS",
                "First Stand", "EWC"}


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--ask-file", default="series_dataset_with_ask.parquet",
                    help="ASK/top-book Parquet file under data/historical, or absolute path.")
    ap.add_argument("--out", default="v8d_leak_clean_backtest.json",
                    help="Output JSON under data/historical, or absolute path.")
    return ap.parse_args()


def data_path(value: str) -> Path:
    path = Path(value)
    if path.is_absolute():
        return path
    return DATA / path


def column_a_b_map(cols: list[str]) -> dict[str, dict[str, str | None]]:
    """Same feature-name interpretation used by predict_today.py."""
    info: dict[str, dict[str, str | None]] = {}
    suffix_a = {c[:-2] for c in cols if c.endswith("_a")}
    suffix_b = {c[:-2] for c in cols if c.endswith("_b")}
    suffix_paired = suffix_a & suffix_b
    prefix_a = {c[len("team_a_"):] for c in cols
                if c.startswith("team_a_")}
    prefix_b = {c[len("team_b_"):] for c in cols
                if c.startswith("team_b_")}
    prefix_paired = prefix_a & prefix_b
    short_a = {c[2:] for c in cols if c.startswith("a_")}
    short_b = {c[2:] for c in cols if c.startswith("b_")}
    short_paired = short_a & short_b

    for c in cols:
        if c.endswith("_a") and c[:-2] in suffix_paired:
            base = c[:-2]
            info[c] = {"side": "a", "base": base,
                       "a_src": base + "_a", "b_src": base + "_b"}
        elif c.endswith("_b") and c[:-2] in suffix_paired:
            base = c[:-2]
            info[c] = {"side": "b", "base": base,
                       "a_src": base + "_a", "b_src": base + "_b"}
        elif c.startswith("team_a_") and c[len("team_a_"):] in prefix_paired:
            stripped = c[len("team_a_"):]
            info[c] = {"side": "a", "base": "team_" + stripped,
                       "a_src": c, "b_src": "team_b_" + stripped}
        elif c.startswith("team_b_") and c[len("team_b_"):] in prefix_paired:
            stripped = c[len("team_b_"):]
            info[c] = {"side": "b", "base": "team_" + stripped,
                       "a_src": "team_a_" + stripped, "b_src": c}
        elif c.startswith("a_") and c[2:] in short_paired:
            base = c[2:]
            info[c] = {"side": "a", "base": base,
                       "a_src": c, "b_src": "b_" + base}
        elif c.startswith("b_") and c[2:] in short_paired:
            base = c[2:]
            info[c] = {"side": "b", "base": base,
                       "a_src": "a_" + base, "b_src": c}
        elif c.endswith("_diff"):
            base = c[:-5]
            if base in suffix_paired:
                info[c] = {"side": "diff", "base": base,
                           "a_src": base + "_a", "b_src": base + "_b"}
            elif base.startswith("team_") and base[len("team_"):] in prefix_paired:
                stripped = base[len("team_"):]
                info[c] = {"side": "diff", "base": base,
                           "a_src": "team_a_" + stripped,
                           "b_src": "team_b_" + stripped}
            else:
                info[c] = {"side": "static", "base": None,
                           "a_src": None, "b_src": None}
        elif c.startswith("diff_"):
            base = c[len("diff_"):]
            if base in short_paired:
                info[c] = {"side": "diff", "base": base,
                           "a_src": "a_" + base, "b_src": "b_" + base}
            elif base + "_mean" in short_paired:
                mean_base = base + "_mean"
                info[c] = {"side": "diff", "base": mean_base,
                           "a_src": "a_" + mean_base,
                           "b_src": "b_" + mean_base}
            else:
                info[c] = {"side": "static", "base": None,
                           "a_src": None, "b_src": None}
        else:
            info[c] = {"side": "static", "base": None,
                       "a_src": None, "b_src": None}
    return info


def _finite(v) -> float:
    try:
        f = float(v)
    except Exception:
        return 0.0
    return f if np.isfinite(f) else 0.0


def build_inference_matrix(fm: pd.DataFrame,
                           feature_cols: list[str]) -> tuple[pd.DataFrame, list[str]]:
    """Rebuild rows using only each team's prior completed state."""
    cols = [c for c in feature_cols if c not in DROP_FEATURES]
    cmap = column_a_b_map(cols)
    bases = {i["base"]: (i["a_src"], i["b_src"])
             for i in cmap.values()
             if i["side"] in {"a", "b", "diff"} and i["base"]}
    required_career = [c for c in cols if c.startswith(("a_career_", "b_career_"))]

    fm = fm.sort_values(["date", "series_id"]).reset_index(drop=True)
    rows: list[dict] = []
    state: dict[str, dict[str, float]] = {}

    def val(team_state: dict[str, float] | None, base: str | None) -> float:
        if team_state is None or base is None:
            return 0.0
        return _finite(team_state.get(base))

    for _, group in fm.groupby("date", sort=False):
        pending_updates: list[tuple[str, dict[str, float]]] = []
        for _, r in group.iterrows():
            tid_a = str(r["team_a_id"])
            tid_b = str(r["team_b_id"])
            state_a = state.get(tid_a)
            state_b = state.get(tid_b)
            feat = {c: 0.0 for c in cols}

            for c in cols:
                m = cmap[c]
                if m["side"] == "a":
                    feat[c] = val(state_a, m["base"])
                elif m["side"] == "b":
                    feat[c] = val(state_b, m["base"])
                elif m["side"] == "diff":
                    feat[c] = val(state_a, m["base"]) - val(state_b, m["base"])

            league = str(r.get("league", ""))
            for c in cols:
                if c.startswith("league_"):
                    lg = c[len("league_"):].replace("_", " ")
                    feat[c] = 1.0 if lg.upper() == league.upper() else 0.0
            if "is_international" in feat:
                feat["is_international"] = 1.0 if league in INTL_LEAGUES else 0.0
            if "is_fearless_era" in feat:
                feat["is_fearless_era"] = 1.0 if r["date"] >= pd.Timestamp("2025-01-01") else 0.0
            if "tourney_stage_ord" in feat:
                feat["tourney_stage_ord"] = _finite(r.get("playoffs"))
            if "patch_age_days" in feat:
                # Match live inference, which currently uses a neutral default.
                feat["patch_age_days"] = 7.0

            feature_ok = True
            for c in required_career:
                if abs(feat.get(c, 0.0)) <= EPS:
                    feature_ok = False
                    break

            rows.append({
                "series_id": r["series_id"],
                "date": r["date"],
                "league": league,
                "team_a_id": tid_a,
                "team_b_id": tid_b,
                "team_a_name": r.get("team_a_name", ""),
                "team_b_name": r.get("team_b_name", ""),
                "won_by_team_a": int(r["won_by_team_a"]),
                "patch": r.get("patch", ""),
                "state_ok": bool(state_a is not None and state_b is not None),
                "feature_ok": bool(feature_ok),
                **feat,
            })

            entry_a: dict[str, float] = {}
            entry_b: dict[str, float] = {}
            for base, (a_src, b_src) in bases.items():
                if a_src and a_src in r:
                    entry_a[str(base)] = _finite(r[a_src])
                if b_src and b_src in r:
                    entry_b[str(base)] = _finite(r[b_src])
            pending_updates.append((tid_a, entry_a))
            pending_updates.append((tid_b, entry_b))

        for tid, entry in pending_updates:
            state[tid] = entry

    return pd.DataFrame(rows), cols


def rho2(p: np.ndarray, y: np.ndarray) -> float:
    p = np.clip(p, EPS, 1 - EPS)
    return float(1 - (-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))
                 / np.log(2))


def fit_ag(p_cal: np.ndarray, p_mkt: np.ndarray,
           y: np.ndarray) -> tuple[float, float]:
    lf = logit(np.clip(p_cal, EPS, 1 - EPS))
    lm = logit(np.clip(p_mkt, EPS, 1 - EPS))

    def neg(params):
        a, g = params
        p = np.clip(expit(a * lf + g * lm), EPS, 1 - EPS)
        return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))

    res = minimize(neg, [V8_ALPHA, V8_GAMMA], method="Nelder-Mead",
                   options={"maxiter": 300, "xatol": 1e-4})
    return float(res.x[0]), float(res.x[1])


def sim_thresholds(df: pd.DataFrame, mask: np.ndarray, p_blend: np.ndarray,
                   p_mkt: np.ndarray) -> list[dict]:
    y = df["won_by_team_a"].astype(int).to_numpy()
    ask_a = df["best_ask_a"].to_numpy(float)
    ask_b = df["best_ask_b"].to_numpy(float)
    edge = p_blend - p_mkt
    out: list[dict] = []
    for thr in THRESHOLDS:
        bet_a = mask & (edge >= thr)
        bet_b = mask & (edge <= -thr)
        bet = bet_a | bet_b
        idx = np.where(bet)[0]
        if len(idx) == 0:
            out.append({"threshold": thr, "n_bets": 0, "n_wins": 0,
                        "hit_rate": None, "pnl_per_dollar": 0.0,
                        "n_a": 0, "n_b": 0, "avg_edge": None})
            continue
        fills = np.where(bet_a[idx], ask_a[idx], ask_b[idx])
        wins = np.where(bet_a[idx], y[idx] == 1, y[idx] == 0)
        pnl = np.where(wins, (1.0 / fills) - 1.0, -1.0)
        out.append({
            "threshold": thr,
            "n_bets": int(len(idx)),
            "n_wins": int(wins.sum()),
            "hit_rate": float(wins.mean()),
            "pnl_per_dollar": float(pnl.mean()),
            "n_a": int(bet_a.sum()),
            "n_b": int(bet_b.sum()),
            "avg_edge": float(np.abs(edge[idx]).mean()),
            "avg_fill": float(np.mean(fills)),
        })
    return out


def calibration_metrics(y: np.ndarray, p_fund: np.ndarray,
                        p_blend: np.ndarray, p_mkt: np.ndarray) -> dict:
    return {
        "n": int(len(y)),
        "auc_fund": float(roc_auc_score(y, p_fund)),
        "auc_blend": float(roc_auc_score(y, p_blend)),
        "auc_market": float(roc_auc_score(y, p_mkt)),
        "rho2_blend": rho2(p_blend, y),
        "rho2_market": rho2(p_mkt, y),
        "delta_rho2": rho2(p_blend, y) - rho2(p_mkt, y),
    }


def main() -> int:
    args = parse_args()
    t0 = time.time()
    fm = pd.read_parquet(DATA / "feature_matrix_v8b.parquet")
    fm["date"] = pd.to_datetime(fm["date"])
    base_cols = json.loads((DATA / "feature_cols_v8b.json").read_text())
    clean, cols = build_inference_matrix(fm, base_cols)

    ask_path = data_path(args.ask_file)
    ask = pd.read_parquet(ask_path)
    ask["date"] = pd.to_datetime(ask["date"])
    book_cols = ["series_id", "slug", "p_a_pm", "best_ask_a", "best_ask_b", "mid_a"]
    df = clean.merge(ask[book_cols], on="series_id", how="left")

    X = df[cols].fillna(0.0).astype(float).to_numpy()
    y = df["won_by_team_a"].astype(int).to_numpy()

    cutoff = TRAIN_CUTOFF
    window_start = cutoff - pd.Timedelta(days=TRAIN_WINDOW_DAYS)
    s1 = (df["date"] < cutoff).to_numpy()
    recent = s1 & (df["date"] >= window_start).to_numpy()
    pcs = df.loc[recent, "patch"].value_counts()
    valid_patches = set(pcs[pcs >= PATCH_MIN_RECENT].index)
    usable = df["state_ok"].to_numpy() & df["feature_ok"].to_numpy()
    train_mask = recent & df["patch"].isin(valid_patches).to_numpy() & usable
    full_counts = df.loc[s1, "patch"].value_counts()
    sw = df.loc[train_mask, "patch"].map(
        lambda p: 1.0 / full_counts.get(p, 1)).to_numpy()
    sw = sw / sw.mean()

    model = xgb.XGBClassifier(
        n_estimators=500, max_depth=6, learning_rate=0.05,
        reg_lambda=1.0, random_state=42, eval_metric="logloss")
    model.fit(X[train_mask], y[train_mask], sample_weight=sw)
    p_fund = model.predict_proba(X)[:, 1]

    cal_mask = ((df["date"] >= cutoff).to_numpy()
                & (df["date"] < CAL_END).to_numpy()
                & usable)
    iso = IsotonicRegression(out_of_bounds="clip").fit(
        p_fund[cal_mask], y[cal_mask])
    p_cal = np.clip(iso.predict(p_fund), 1 - ISO_CAP, ISO_CAP)

    have_book = (df["mid_a"].notna().to_numpy()
                 & df["best_ask_a"].notna().to_numpy()
                 & df["best_ask_b"].notna().to_numpy())
    deploy_ok = df["league"].astype(str).isin(DEPLOY_LEAGUES).to_numpy()
    min_games = np.minimum(
        df.get("team_a_n_games_min", pd.Series(0, index=df.index)).astype(float).to_numpy(),
        df.get("team_b_n_games_min", pd.Series(0, index=df.index)).astype(float).to_numpy(),
    )
    thick_ok = min_games >= MIN_GAMES_GATE
    hold_mask = ((df["date"] >= CAL_END).to_numpy()
                 & have_book & usable & deploy_ok & thick_ok)
    p_mkt = np.clip(df["mid_a"].astype(float).to_numpy(), EPS, 1 - EPS)
    p_blend_static = np.clip(
        expit(V8_ALPHA * logit(np.clip(p_cal, EPS, 1 - EPS))
              + V8_GAMMA * logit(p_mkt)),
        EPS, 1 - EPS,
    )

    static = {
        "calibration": calibration_metrics(
            y[hold_mask], p_fund[hold_mask],
            p_blend_static[hold_mask], p_mkt[hold_mask]),
        "threshold_sweep": sim_thresholds(df, hold_mask, p_blend_static, p_mkt),
    }

    # Online walk-forward calibration over PM/book rows. Fundamental model is
    # frozen; iso and alpha/gamma are refit before each holdout row.
    book_ix = np.where(have_book & usable)[0]
    book_ix = book_ix[np.argsort(df.iloc[book_ix]["date"].to_numpy())]
    p_blend_online = np.full(len(df), np.nan)
    alpha_gamma_trace = []
    for idx in book_ix:
        if df.at[idx, "date"] < CAL_END:
            continue
        prior = book_ix[df.iloc[book_ix]["date"].to_numpy() < df.at[idx, "date"]]
        if len(prior) < 50:
            continue
        iso_i = IsotonicRegression(out_of_bounds="clip").fit(
            p_fund[prior], y[prior])
        p_cal_prior = np.clip(iso_i.predict(p_fund[prior]), 1 - ISO_CAP, ISO_CAP)
        alpha_i, gamma_i = fit_ag(p_cal_prior, p_mkt[prior], y[prior])
        p_cal_i = float(np.clip(iso_i.predict([p_fund[idx]])[0],
                                1 - ISO_CAP, ISO_CAP))
        p_blend_online[idx] = float(np.clip(
            expit(alpha_i * logit(np.clip(p_cal_i, EPS, 1 - EPS))
                  + gamma_i * logit(p_mkt[idx])),
            EPS, 1 - EPS))
        alpha_gamma_trace.append({
            "date": str(df.at[idx, "date"]),
            "n_prior": int(len(prior)),
            "alpha": alpha_i,
            "gamma": gamma_i,
        })

    online_mask = hold_mask & np.isfinite(p_blend_online)
    online = {
        "calibration": calibration_metrics(
            y[online_mask], p_fund[online_mask],
            p_blend_online[online_mask], p_mkt[online_mask]),
        "threshold_sweep": sim_thresholds(df, online_mask, p_blend_online, p_mkt),
        "alpha_gamma_trace_sample": (
            alpha_gamma_trace[::max(1, len(alpha_gamma_trace) // 8)]
            if alpha_gamma_trace else []
        ),
    }

    out = {
        "spec": "v8d_leak_clean_inference_style_nonproduction",
        "ask_file": str(ask_path),
        "dropped_features": sorted(DROP_FEATURES),
        "n_features": len(cols),
        "feature_matrix_rows": int(len(fm)),
        "feature_matrix_date_min": str(fm["date"].min()),
        "feature_matrix_date_max": str(fm["date"].max()),
        "ask_rows": int(len(ask)),
        "ask_date_min": str(ask["date"].min()),
        "ask_date_max": str(ask["date"].max()),
        "n_train": int(train_mask.sum()),
        "n_cal": int(cal_mask.sum()),
        "n_holdout_deploy": int(hold_mask.sum()),
        "n_state_ok": int(df["state_ok"].sum()),
        "n_feature_ok": int(df["feature_ok"].sum()),
        "deploy_leagues": sorted(DEPLOY_LEAGUES),
        "min_games_gate": MIN_GAMES_GATE,
        "static_forward_holdout": static,
        "online_walkforward_calibration_holdout": online,
        "runtime_s": time.time() - t0,
    }
    out_path = data_path(args.out)
    out_path.write_text(json.dumps(out, indent=2))

    print("V8D LEAK-CLEAN BACKTEST")
    print(f"features={len(cols)} dropped={sorted(DROP_FEATURES)}")
    print(f"n_train={out['n_train']} n_cal={out['n_cal']} "
          f"n_holdout_deploy={out['n_holdout_deploy']}")
    for label, block in (("static", static), ("online", online)):
        cal = block["calibration"]
        print(f"\n{label} calibration: auc_blend={cal['auc_blend']:.4f} "
              f"auc_mkt={cal['auc_market']:.4f} "
              f"delta_rho2={cal['delta_rho2']:+.4f}")
        print("thr  bets wins hit    pnl/$  A/B")
        for r in block["threshold_sweep"]:
            if r["threshold"] not in {0.06, 0.08, 0.10, 0.12, 0.15}:
                continue
            hit = "-" if r["hit_rate"] is None else f"{r['hit_rate']:.3f}"
            print(f"{r['threshold']:.2f} {r['n_bets']:5d} {r['n_wins']:4d} "
                  f"{hit:>5s} {r['pnl_per_dollar']:+8.3f} "
                  f"{r['n_a']:2d}/{r['n_b']:2d}")
    print(f"\nwrote {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
