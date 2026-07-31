"""Compute edge-band performance for MLB variant D2 on:
  - LIVE: D2 paper_trades.csv rolling 30/all (sample size permitting)
  - HOLDOUT: 5-fold CV panel (the structural expectation)

Outputs `edge_band_breakdown` for the dashboard snapshot. Helps detect
when the trap zone shifts over time."""
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit, logit
from sklearn.isotonic import IsotonicRegression
from sklearn.metrics import log_loss

MLB_ROOT = Path("/opt/paper-mlb")
SHARED_DIR = Path("/opt/shared")
sys.path.insert(0, str(MLB_ROOT / "scripts"))
import benter_seasonal_eval as ev
from train_artifact import _merge_career_splits

EPS, CAP, N_FOLDS = 1e-9, 0.90, 5
D2_EXTRAS = [
    "lineup_career_ops_vs_oppSP", "lineup_career_k_pct_vs_oppSP",
    "lineup_career_bb_pct_vs_oppSP", "lineup_career_hr_rate_vs_oppSP",
    "lineup_career_n_pa_vs_oppSP",
]

# Standard edge bands for monitoring.
BANDS = [
    (0.00, 0.02, "0.00-0.02"),
    (0.02, 0.04, "0.02-0.04"),
    (0.04, 0.06, "0.04-0.06"),
    (0.06, 0.08, "0.06-0.08 ⚠"),   # trap zone — flagged
    (0.08, 0.10, "0.08-0.10"),
    (0.10, 0.15, "0.10-0.15"),
    (0.15, 1.00, "0.15+"),
]


def _band(edge):
    a = abs(edge)
    for lo, hi, label in BANDS:
        if lo <= a < hi:
            return label
    return None


def fit_ag(p_fund, p_mk, y):
    lf = logit(np.clip(p_fund, EPS, 1-EPS))
    lm = logit(np.clip(p_mk, EPS, 1-EPS))
    def nll(params):
        a, gg = params
        p = np.clip(expit(a*lf + gg*lm), EPS, 1-EPS)
        return float(-np.mean(y*np.log(p) + (1-y)*np.log(1-p)))
    res = minimize(nll, [0.0, 1.0], method='Nelder-Mead',
                    options={"maxiter": 200, "xatol": 1e-3})
    return float(res.x[0]), float(res.x[1])


def holdout_5fold():
    g = ev._prep_dataframe()
    g = _merge_career_splits(g, n_pa_threshold=1500)
    feats = ev.get_features() + D2_EXTRAS
    pre_pm = g[g.season.isin(range(2019, 2025))].dropna(
        subset=["prev_pythag_winpct","opp_prev_pythag_winpct"]).copy()
    pm = g[g.pm_p.notna()].copy().sort_values(
        ["game_date","gamePk"]).reset_index(drop=True)
    n = len(pm); fold_size = n // N_FOLDS
    edges = [i*fold_size for i in range(N_FOLDS)] + [n]
    rows = []
    for k in range(N_FOLDS):
        lo, hi = edges[k], edges[k+1]
        train_pre = pre_pm[feats + ["y"]]
        train_pm = pm.iloc[:lo][feats + ["y"]]
        train = pd.concat([train_pre, train_pm], ignore_index=True)
        model = ev.fit_catboost(train[feats].fillna(0).values, train.y.values)
        if len(train_pm):
            p_tp = model.predict_proba(train_pm[feats].fillna(0).values)[:, 1]
            iso = IsotonicRegression(out_of_bounds="clip").fit(p_tp, train_pm.y.values)
            p_cal_t = np.clip(iso.predict(p_tp), 1-CAP, CAP)
            a, gm = fit_ag(p_cal_t, np.clip(pm.iloc[:lo].pm_p.values, EPS, 1-EPS),
                              train_pm.y.values)
        else:
            iso, a, gm = None, 1.0, 0.0
        test = pm.iloc[lo:hi]
        p_fund = model.predict_proba(test[feats].fillna(0).values)[:, 1]
        p_cal = (np.clip(iso.predict(p_fund), 1-CAP, CAP)
                    if iso is not None else np.clip(p_fund, 1e-2, 1-1e-2))
        p_pm = np.clip(test.pm_p.values, EPS, 1-EPS)
        p_blend = np.clip(expit(a*logit(p_cal) + gm*logit(p_pm)), EPS, 1-EPS)
        for j, (_, r) in enumerate(test.iterrows()):
            rows.append({"y": int(r.y), "p_pm": float(p_pm[j]),
                            "p_blend": float(p_blend[j])})
    return pd.DataFrame(rows)


def panel_to_bets(panel: pd.DataFrame) -> pd.DataFrame:
    """Apply Kelly+fill mechanics so we can compute per-band PnL the same way."""
    TAKER = 0.01
    panel = panel.copy()
    panel["raw_edge"] = panel.p_blend - panel.p_pm
    panel["abs_edge"] = panel.raw_edge.abs()
    panel["side_home"] = panel.raw_edge > 0
    panel["fill"] = np.where(panel.side_home,
                                 np.minimum(panel.p_pm + TAKER, 0.99),
                                 np.minimum((1 - panel.p_pm) + TAKER, 0.99))
    panel["won"] = np.where(panel.side_home, panel.y, 1 - panel.y).astype(int)
    # per-unit PnL (1$ stake): (1/fill - 1) on win, -1 on loss.
    panel["pnl_per_unit"] = np.where(panel.won == 1,
                                            1.0/panel.fill - 1, -1.0)
    panel["band"] = panel.raw_edge.apply(_band)
    return panel


def band_breakdown(bets: pd.DataFrame) -> list[dict]:
    out = []
    for lo, hi, label in BANDS:
        sub = bets[bets.band == label]
        if len(sub) == 0:
            out.append({"band": label, "n": 0})
            continue
        out.append({
            "band": label, "n": int(len(sub)),
            "hit_rate": round(float(sub.won.mean()), 4),
            "fill_mean": round(float(sub.fill.mean()), 4),
            "edge_vs_be": round(float(sub.won.mean() - sub.fill.mean()), 4),
            "pnl_per_unit": round(float(sub.pnl_per_unit.mean()), 4),
        })
    return out


def live_bets_d2() -> pd.DataFrame:
    """Read D2 live bets from paper_trades.csv. Returns same schema as
    holdout panel: y, p_pm, p_blend."""
    csv = MLB_ROOT / "data" / "paper_trades.csv"
    if not csv.exists():
        return pd.DataFrame()
    df = pd.read_csv(csv)
    df = df[(df.variant == "D2") & (df.outcome.isin(["W","L"]))].copy()
    if not len(df):
        return df
    df["y"] = (df.outcome == "W").astype(int)  # NOTE: outcome is from BET-side perspective
    # But we want home-perspective y for band breakdown consistency.
    # paper_trades has p_pm_home + p_blend_home. Use those.
    df["p_pm"] = df["p_pm_home"]
    df["p_blend"] = df["p_blend_home"]
    # y from game outcome — derive from "side" + "outcome":
    # side=home, outcome=W → home won (y=1)
    # side=home, outcome=L → home lost (y=0)
    # side=away, outcome=W → home lost (y=0)
    # side=away, outcome=L → home won (y=1)
    df["y_home"] = np.where(df.side == "home",
                                  (df.outcome == "W").astype(int),
                                  (df.outcome == "L").astype(int))
    df["y"] = df["y_home"]
    return df[["y", "p_pm", "p_blend"]]


def main():
    print("computing holdout band breakdown (5-fold CV) ...", file=sys.stderr)
    holdout_panel = holdout_5fold()
    holdout_bets = panel_to_bets(holdout_panel)
    holdout_bd = band_breakdown(holdout_bets)

    print("reading live D2 bets ...", file=sys.stderr)
    live_panel = live_bets_d2()
    if len(live_panel):
        live_bets = panel_to_bets(live_panel)
        live_bd = band_breakdown(live_bets)
    else:
        live_bd = [{"band": b[2], "n": 0} for b in BANDS]

    # Combine into rows with both columns
    combined = []
    for h, l in zip(holdout_bd, live_bd):
        combined.append({
            "band": h["band"],
            "holdout_n": h.get("n", 0),
            "holdout_hit": h.get("hit_rate"),
            "holdout_edge_vs_be": h.get("edge_vs_be"),
            "holdout_pnl_per_unit": h.get("pnl_per_unit"),
            "live_n": l.get("n", 0),
            "live_hit": l.get("hit_rate"),
            "live_edge_vs_be": l.get("edge_vs_be"),
            "live_pnl_per_unit": l.get("pnl_per_unit"),
        })
    print(json.dumps({
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "variant": "D2",
        "bands": combined,
    }, indent=2))

    print("\n=== Edge-band monitor ===\n", file=sys.stderr)
    print(f"  {'band':<14} {'holdout n':>9} {'h_hit':>6} {'h_be':>7} {'h_pnl/u':>8}  "
            f"{'live n':>6} {'l_hit':>6} {'l_be':>7} {'l_pnl/u':>8}", file=sys.stderr)
    for r in combined:
        h_hit = f"{r['holdout_hit']*100:.1f}%" if r.get('holdout_hit') is not None else "—"
        h_be = f"{r['holdout_edge_vs_be']*100:+.1f}%" if r.get('holdout_edge_vs_be') is not None else "—"
        h_pnl = f"{r['holdout_pnl_per_unit']*100:+.1f}%" if r.get('holdout_pnl_per_unit') is not None else "—"
        l_hit = f"{r['live_hit']*100:.1f}%" if r.get('live_hit') is not None else "—"
        l_be = f"{r['live_edge_vs_be']*100:+.1f}%" if r.get('live_edge_vs_be') is not None else "—"
        l_pnl = f"{r['live_pnl_per_unit']*100:+.1f}%" if r.get('live_pnl_per_unit') is not None else "—"
        print(f"  {r['band']:<14} {r['holdout_n']:>9} {h_hit:>6} {h_be:>7} {h_pnl:>8}  "
                f"{r['live_n']:>6} {l_hit:>6} {l_be:>7} {l_pnl:>8}",
                file=sys.stderr)

    # Write JSON for dashboard consumption
    out = SHARED_DIR / "mlb_edge_band_monitor.json"
    out.write_text(json.dumps({
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "variant": "D2",
        "bands": combined,
    }, indent=2))
    print(f"\nwrote {out}", file=sys.stderr)


if __name__ == "__main__":
    main()
