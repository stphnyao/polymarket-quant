#!/usr/bin/env python3
"""Regenerate shared/holdout_benchmarks.json — static holdout/walk-forward
benchmark metrics shown on the dashboard.

Per sport, runs the online walk-forward eval (the most rigorous OOS — every
bet is honest at decision time) and records:
  hit_rate        — fraction of placed bets that won
  pnl_per_dollar  — total PnL / total staked
  sharpe          — annualized Sharpe of the bankroll curve
  delta_rho2      — Δρ²(blend − market): Benter's model-edge metric
  n_bets, threshold, source

Run after a model retrains. NOT on the 5-min export timer (evals are slow).

Per-sport source:
  mlb     online_walk_forward.py — parse thr=0.02 sweep row + Δρ² from bets CSV
  nba     holdout_eval.py — frozen artifact on 2025 PM panel, parse HOLDOUT_JSON
  wnba    train_artifact.py — reads panel_* keys from the freshly-written artifact
  atp/wta online_walk_forward.py — parse per-tour GATED block + Δρ² line
  lol     train_cal_test_eval.py — parse frozen v8 BETS line

Usage:
  python3 shared/compute_holdout_benchmarks.py            # run + write JSON
  python3 shared/compute_holdout_benchmarks.py --dry-run  # print only
"""
from __future__ import annotations

import argparse
import json
import pickle
import re
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

SHARED_DIR = Path(__file__).resolve().parent
OUT = SHARED_DIR / "holdout_benchmarks.json"

MLB_ROOT = Path("/opt/paper-mlb")
NBA_ROOT = Path("/opt/paper-rapm")
WNBA_ROOT = Path("/opt/paper-wnba")
TENNIS_ROOT = Path("/opt/paper-tennis")
LOL_ROOT = Path("/opt/paper-lol")
MLB_PY = "/opt/paper-rapm/.venv/bin/python"
NBA_PY = "/opt/paper-rapm/.venv/bin/python"
TENNIS_PY = "/opt/paper-tennis/.venv/bin/python"
LOL_PY = "/opt/paper-lol/.venv/bin/python"


def _rho2(p, y, null_ll):
    p = np.clip(np.asarray(p, float), 1e-9, 1 - 1e-9)
    y = np.asarray(y, float)
    ll = -np.mean(y * np.log(p) + (1 - y) * np.log(1 - p))
    return 1.0 - ll / null_ll if null_ll > 0 else 0.0


def delta_rho2(p_market, p_blend, y) -> float:
    """Δρ²(blend − market): McFadden pseudo-R² gain over the market."""
    y = np.asarray(y, float)
    base = np.clip(y.mean(), 1e-9, 1 - 1e-9)
    null_ll = -(base * np.log(base) + (1 - base) * np.log(1 - base))
    return round(_rho2(p_blend, y, null_ll) - _rho2(p_market, y, null_ll), 4)


def run(cmd: list[str], cwd: Path) -> str:
    res = subprocess.run(cmd, cwd=cwd, capture_output=True, text=True,
                            timeout=2400)
    return res.stdout + "\n" + res.stderr


def _kelly_sim_panel(panel: pd.DataFrame, thr: float,
                        kelly: float = 0.10, taker: float = 0.01,
                        min_stake: float = 0.50,
                        ann_factor: float = 162.0,
                        p_pm_col: str = "p_pm",
                        p_blend_col: str = "p_blend",
                        y_col: str = "y") -> dict:
    """Replay Kelly bets on an OOS panel at a given threshold. Generic across
    sports — caller provides column names if non-default. ann_factor is the
    Sharpe annualization (162 for baseball-style daily cadence; pass a
    different value per sport if desired)."""
    bk = 100.0; curve = [bk]; rows = []
    for _, r in panel.iterrows():
        p_pm = float(r[p_pm_col]); p_bl = float(r[p_blend_col])
        edge = p_bl - p_pm
        if abs(edge) < thr: continue
        if edge > 0:
            fill = min(p_pm + taker, 0.99); p_my = p_bl; bh = True
        else:
            fill = min((1 - p_pm) + taker, 0.99); p_my = 1 - p_bl; bh = False
        if fill >= 0.99: continue
        kpct = max(0.0, (p_my - fill) / (1 - fill))
        stake = bk * kelly * kpct
        if stake < min_stake: continue
        won = int(r[y_col]) if bh else int(1 - r[y_col])
        pnl = stake * (1/fill - 1) if won else -stake
        bk += pnl; curve.append(bk)
        rows.append({"won": won, "stake": stake, "pnl": pnl, "fill": fill})
    if not rows:
        return {"thr": thr, "n_bets": 0}
    b = pd.DataFrame(rows); curve = np.array(curve)
    rets = np.diff(curve) / curve[:-1] if len(curve) > 1 else np.array([])
    sh = (float(rets.mean() / rets.std() * np.sqrt(ann_factor))
            if (len(rets) > 1 and rets.std() > 0) else None)
    rmax = np.maximum.accumulate(curve)
    maxdd = float(((curve - rmax) / rmax).min())
    return {
        "thr": thr,
        "n_bets": len(b),
        "hit_rate": round(float(b.won.mean()), 4),
        "avg_fill": round(float(b.fill.mean()), 4),
        "edge_vs_be": round(float(b.won.mean() - b.fill.mean()), 4),
        "stake_total": round(float(b.stake.sum()), 2),
        "pnl_total": round(float(b.pnl.sum()), 2),
        "pnl_per_dollar": round(float(b.pnl.sum() / b.stake.sum()), 4),
        "final_bk": round(float(bk), 2),
        "growth_pct": round(float((bk - 100) / 100), 4),
        "sharpe": round(sh, 2) if sh is not None else None,
        "max_dd": round(maxdd, 4),
    }


def threshold_sweep(panel: pd.DataFrame, thresholds: list[float],
                       **kwargs) -> list[dict]:
    """Convenience: run _kelly_sim_panel at multiple thresholds."""
    return [_kelly_sim_panel(panel, thr, **kwargs) for thr in thresholds]


SWEEP_THRESHOLDS = [0.00, 0.02, 0.04, 0.06, 0.08, 0.10, 0.12, 0.15]


def _load_panel_and_sweep(panel_csv: Path, sport: str, ann_factor: int,
                            thresholds: list[float] = SWEEP_THRESHOLDS
                            ) -> tuple[list[dict] | None, int | None]:
    """Common pattern: read a dumped holdout panel CSV and run the
    threshold sweep on it. Returns (sweep_rows, n_holdout) or
    (None, None) if the panel CSV is missing / unreadable.
    Used by compute_nba / compute_wnba / compute_lol / compute_tennis."""
    if not panel_csv.exists():
        return None, None
    try:
        df = pd.read_csv(panel_csv)
        return (threshold_sweep(df, thresholds, ann_factor=ann_factor),
                  len(df))
    except Exception as exc:
        print(f"  {sport}: sweep failed: {exc}", file=sys.stderr)
        return None, None


def _print_benchmark_summary(sport: str, r: dict) -> None:
    """Common one-line summary print. Robust to missing keys."""
    bits = []
    if r.get("hit_rate") is not None:
        bits.append(f"hit={r['hit_rate']:.1%}")
    if r.get("pnl_per_dollar") is not None:
        bits.append(f"pnl/$={r['pnl_per_dollar']:+.1%}")
    if r.get("sharpe") is not None:
        bits.append(f"sharpe={r['sharpe']:+.2f}")
    if r.get("delta_rho2") is not None:
        bits.append(f"Δρ²={r['delta_rho2']}")
    print(f"  {sport.upper()}: {'  '.join(bits)}", file=sys.stderr)


# Backwards-compat alias
_mlb_kelly_sim = _kelly_sim_panel


def compute_mlb() -> dict | None:
    """MLB variant D2 holdout via 5-fold time-series CV.

    D2 = D HPs (50/3/0.05) + 5 lineup-career-vs-oppSP features with
    n_pa>=1500 shrinkage (promoted 2026-05-17 PM — see
    feedback_mlb_d1_rollback.md). Methodology unchanged across the
    D→D1→D→D2 saga: 5-fold time-series CV with expanding window.
    """
    print("running MLB D2 5-fold time-series CV ...", file=sys.stderr)
    from sklearn.isotonic import IsotonicRegression
    from sklearn.metrics import log_loss
    from scipy.special import expit, logit
    from scipy.optimize import minimize
    sys.path.insert(0, str(MLB_ROOT / "scripts"))
    import benter_seasonal_eval as mlb_ev  # noqa: E402
    from train_artifact import _merge_career_splits  # noqa: E402
    D2_EXTRAS = [
        "lineup_career_ops_vs_oppSP", "lineup_career_k_pct_vs_oppSP",
        "lineup_career_bb_pct_vs_oppSP", "lineup_career_hr_rate_vs_oppSP",
        "lineup_career_n_pa_vs_oppSP",
    ]
    EPS, CAP = 1e-9, 0.90
    N_FOLDS = 5

    g = mlb_ev._prep_dataframe()
    g = _merge_career_splits(g, n_pa_threshold=1500)  # D2 shrinkage
    feats = mlb_ev.get_features() + D2_EXTRAS

    pre_pm = g[g.season.isin(range(2019, 2025))].dropna(
        subset=["prev_pythag_winpct","opp_prev_pythag_winpct"]).copy()
    pm = g[g.pm_p.notna()].copy().sort_values(
        ["game_date","gamePk"]).reset_index(drop=True)
    n = len(pm)
    fold_size = n // N_FOLDS
    fold_edges = [i * fold_size for i in range(N_FOLDS)] + [n]
    print(f"  MLB D2: pre-PM={len(pre_pm)}  PM={n}  feats={len(feats)}",
            file=sys.stderr)

    def fit_ag_local(p_fund, p_mk, y):
        lf = logit(np.clip(p_fund, EPS, 1-EPS))
        lm = logit(np.clip(p_mk, EPS, 1-EPS))
        def nll(params):
            a, gg = params
            p = np.clip(expit(a*lf + gg*lm), EPS, 1-EPS)
            return float(-np.mean(y*np.log(p) + (1-y)*np.log(1-p)))
        res = minimize(nll, [0.0, 1.0], method='Nelder-Mead',
                        options={"maxiter": 200, "xatol": 1e-3})
        return float(res.x[0]), float(res.x[1])

    bets = []
    for k in range(N_FOLDS):
        lo, hi = fold_edges[k], fold_edges[k+1]
        train_pre = pre_pm[feats + ["y"]]
        train_pm = pm.iloc[:lo][feats + ["y"]]
        train = pd.concat([train_pre, train_pm], ignore_index=True)
        model = mlb_ev.fit_catboost(train[feats].fillna(0).values, train.y.values)
        if len(train_pm):
            p_train_pm = model.predict_proba(
                train_pm[feats].fillna(0).values)[:, 1]
            iso = IsotonicRegression(out_of_bounds="clip").fit(
                p_train_pm, train_pm.y.values)
            p_cal_train = np.clip(iso.predict(p_train_pm), 1-CAP, CAP)
            p_pm_train = np.clip(pm.iloc[:lo].pm_p.values, EPS, 1-EPS)
            a, gm = fit_ag_local(p_cal_train, p_pm_train, train_pm.y.values)
        else:
            iso, a, gm = None, 1.0, 0.0
        test = pm.iloc[lo:hi]
        p_fund_test = model.predict_proba(test[feats].fillna(0).values)[:, 1]
        p_cal_test = (np.clip(iso.predict(p_fund_test), 1-CAP, CAP)
                          if iso is not None
                          else np.clip(p_fund_test, 1e-2, 1-1e-2))
        p_pm_test = np.clip(test.pm_p.values, EPS, 1-EPS)
        p_blend = np.clip(expit(a*logit(p_cal_test) + gm*logit(p_pm_test)),
                            EPS, 1-EPS)
        for j, (_, r) in enumerate(test.iterrows()):
            bets.append({"game_date": r.game_date, "y": int(r.y),
                            "p_pm": float(p_pm_test[j]),
                            "p_blend": float(p_blend[j])})
    panel = pd.DataFrame(bets)
    panel["game_date"] = pd.to_datetime(panel["game_date"])

    # Δρ² + bootstrap CI
    drho = delta_rho2(panel.p_pm, panel.p_blend, panel.y)
    rng = np.random.default_rng(42)
    drhos = []
    for _ in range(500):
        idx = rng.integers(0, len(panel), len(panel))
        ys = panel.y.values[idx]; bs = ys.mean()
        if not 0 < bs < 1: continue
        ll_null = log_loss(ys, np.full(len(ys), bs))
        if ll_null <= 0: continue
        drhos.append((1 - log_loss(ys, np.clip(panel.p_blend.values[idx], EPS, 1-EPS)) / ll_null) -
                       (1 - log_loss(ys, np.clip(panel.p_pm.values[idx], EPS, 1-EPS)) / ll_null))
    drho_ci = ([round(float(np.percentile(drhos, 2.5)), 4),
                  round(float(np.percentile(drhos, 97.5)), 4)] if drhos else None)
    sweep = threshold_sweep(panel, SWEEP_THRESHOLDS)
    headline = next((s for s in sweep if s["thr"] == 0.02 and s["n_bets"] > 0),
                     sweep[0])
    print(f"  MLB D2: Δρ²={drho:+.4f}  CI={drho_ci}  n_test={len(panel)}  "
            f"n_bets@0.02={headline.get('n_bets')}", file=sys.stderr)
    return {
        "hit_rate": headline.get("hit_rate"),
        "pnl_per_dollar": headline.get("pnl_per_dollar"),
        "sharpe": headline.get("sharpe"),
        "delta_rho2": round(drho, 4),
        "delta_rho2_ci": drho_ci,
        "n_bets": headline.get("n_bets"),
        "n_holdout": len(panel),
        "threshold": 0.02,
        "threshold_sweep": sweep,
        "source": (f"variant D2 (D HPs + 5 lineup features w/ n_pa>=1500 "
                     f"shrinkage) — 5-fold time-series CV across "
                     f"{panel.game_date.min().date()} → "
                     f"{panel.game_date.max().date()} PM "
                     f"(n_test={len(panel)}, n_bets={headline.get('n_bets')})"),
        "model_hps": "catboost iter=50 depth=3 lr=0.05 l2=3 + iso + α/γ refit per fold; lineup features NaN when n_pa<1500",
    }


def compute_tennis() -> dict:
    """Run tennis walk-forward (both tours); parse GATED block + Δρ² per tour.

    Threshold 0.04 matches production (see train_artifact EDGE_THRESHOLD).
    Was 0.08 (online_walk_forward default) which under-counted bets and
    skewed the dashboard holdout view vs live performance. Aligned 2026-05-18.
    """
    print("running tennis online_walk_forward.py --tour both --threshold 0.04 ...",
            file=sys.stderr)
    text = run([TENNIS_PY, "scripts/online_walk_forward.py",
                  "--tour", "both", "--threshold", "0.04"], TENNIS_ROOT)
    out: dict = {}
    cur = None
    drho_by_tour: dict = {}
    drho_ci_by_tour: dict = {}
    for line in text.splitlines():
        tm = re.search(r"--- TOUR (ATP|WTA) ---", line)
        if tm:
            cur = tm.group(1).lower()
            continue
        # Δρ²(blend − market) = +0.0143  [+0.0021, +0.0265]
        dm = re.search(
            r"Δρ²\(blend . market\)\s*=\s*([+\-][\d.]+)"
            r"(?:\s*\[\s*([+\-][\d.]+)\s*,\s*([+\-][\d.]+)\s*\])?", line)
        if dm and cur:
            drho_by_tour[cur] = round(float(dm.group(1)), 4)
            if dm.group(2) and dm.group(3):
                drho_ci_by_tour[cur] = [round(float(dm.group(2)), 4),
                                              round(float(dm.group(3)), 4)]
        # GATED block BETS line:
        # "    BETS: n=NN  hit=XX.X%  PnL/$=+X.X%  final=$.. (..)  Sharpe=+X.XX ..."
        bm = re.search(r"BETS:\s*n=(\d+)\s+hit=([\d.]+)%\s+"
                         r"PnL/\$=([+\-][\d.]+)%.*Sharpe=([+\-][\d.]+)", line)
        if bm and cur and cur not in out:
            # first BETS line after TOUR header is RAW; we want GATED (2nd).
            # Track: store RAW then overwrite with GATED.
            entry = {
                "hit_rate": round(float(bm.group(2)) / 100, 4),
                "pnl_per_dollar": round(float(bm.group(3)) / 100, 4),
                "sharpe": round(float(bm.group(4)), 2),
                "n_bets": int(bm.group(1)),
            }
            # stash; the LAST BETS line per tour is GATED (production)
            out.setdefault(f"_{cur}_lines", []).append(entry)
    benchmarks = {}
    for tour in ("atp", "wta"):
        lines = out.get(f"_{tour}_lines", [])
        if not lines:
            continue
        gated = lines[-1]  # GATED is printed after RAW
        # Threshold sweep from per-tour CSV (if present). Tennis Sharpe is
        # annualized differently (~70 ATP / WTA tour matches per typical week).
        sweep = None
        n_holdout = None
        tour_csv = TENNIS_ROOT / "data" / f"online_walkforward_{tour}.csv"
        if tour_csv.exists():
            try:
                df = pd.read_csv(tour_csv)
                # Tennis CSV labels y per row in canonical (p1) perspective.
                # p_pm / p_blend / y are present (see schema).
                df = df.dropna(subset=["p_pm", "p_blend", "y"]).copy()
                sweep = threshold_sweep(df, SWEEP_THRESHOLDS, ann_factor=70)
                n_holdout = len(df)
            except Exception as exc:
                print(f"  tennis {tour}: sweep failed: {exc}", file=sys.stderr)
        benchmarks[tour] = {
            "hit_rate": gated["hit_rate"],
            "pnl_per_dollar": gated["pnl_per_dollar"],
            "sharpe": gated["sharpe"],
            "delta_rho2": drho_by_tour.get(tour),
            "delta_rho2_ci": drho_ci_by_tour.get(tour),
            "n_bets": gated["n_bets"],
            "n_holdout": n_holdout,
            "threshold": 0.04,
            "threshold_sweep": sweep,
            "source": "online_walk_forward.py GATED path @ thr=0.04 (production-aligned 2026-05-18)",
        }
        g = benchmarks[tour]
        print(f"  {tour.upper()}: hit={g['hit_rate']:.1%} "
                f"pnl/$={g['pnl_per_dollar']:+.1%} sharpe={g['sharpe']:+.2f} "
                f"Δρ²={g['delta_rho2']}", file=sys.stderr)
    return benchmarks


def compute_nba() -> dict | None:
    """Run holdout_eval.py (frozen artifact on 2025 panel); parse HOLDOUT_JSON
    + run a threshold sweep on the dumped panel CSV."""
    print("running NBA holdout_eval.py ...", file=sys.stderr)
    text = run([NBA_PY, "scripts/holdout_eval.py"], NBA_ROOT)
    r: dict | None = None
    for line in text.splitlines():
        if line.startswith("HOLDOUT_JSON "):
            r = json.loads(line[len("HOLDOUT_JSON "):])
            break
    if r is None:
        print("  NBA: no HOLDOUT_JSON line found", file=sys.stderr)
        return None
    # Sweep on the eval-dumped panel. ann_factor=82 ≈ 82 games / team
    # / season (NBA daily-style annualization).
    sweep, n = _load_panel_and_sweep(
        NBA_ROOT / "data" / "historical" / "holdout_panel_nba.csv",
        "nba", ann_factor=82)
    if sweep is not None:
        r["threshold_sweep"] = sweep
        r["n_holdout"] = r.get("n_holdout") or n
    _print_benchmark_summary("nba", r)
    return r


def compute_wnba() -> dict | None:
    """Retrain WNBA (rebuilds the panel + bet-sim) then read panel_* keys."""
    print("running WNBA train_artifact.py ...", file=sys.stderr)
    run([NBA_PY, "scripts/train_artifact.py"], WNBA_ROOT)
    art_path = WNBA_ROOT / "data" / "historical" / "artifact.pkl"
    if not art_path.exists():
        print("  WNBA: artifact.pkl missing", file=sys.stderr)
        return None
    art = pickle.load(open(art_path, "rb"))
    if art.get("panel_hit_rate") is None:
        print("  WNBA: artifact has no panel_* keys (stale trainer?)",
                file=sys.stderr)
        return None
    ci = art.get("drho_panel_ci")
    # WNBA: ~40 games/team/season. Annualize Sharpe ×√40.
    sweep, n_holdout = _load_panel_and_sweep(
        WNBA_ROOT / "data" / "historical" / "holdout_panel_wnba.csv",
        "wnba", ann_factor=40)
    r = {
        "hit_rate": art["panel_hit_rate"],
        "pnl_per_dollar": art["panel_pnl_per_dollar"],
        "sharpe": art["panel_sharpe"],
        "delta_rho2": round(float(art["drho_panel"]), 4),
        "delta_rho2_ci": ([round(float(ci[0]), 4), round(float(ci[1]), 4)]
                              if ci and len(ci) == 2 else None),
        "n_bets": art["panel_n_bets"],
        "n_holdout": n_holdout,
        "threshold": art.get("edge_threshold", 0.05),
        "threshold_sweep": sweep,
        "source": "train_artifact.py walk-forward panel bet-sim",
    }
    _print_benchmark_summary("wnba", r)
    return r


def compute_lol() -> dict | None:
    """Run train_cal_test_eval.py; parse the frozen v8 BETS line."""
    print("running LoL train_cal_test_eval.py ...", file=sys.stderr)
    text = run([LOL_PY, "scripts/train_cal_test_eval.py"], LOL_ROOT)
    # last "[frozen] bets=N/M  hit=X%  PnL=$..  staked=$..  PnL/$=X%" line
    frozen = None
    for line in text.splitlines():
        m = re.search(r"\[frozen\]\s*bets=(\d+)/\d+\s+hit=([\d.]+)%.*"
                        r"PnL/\$=([+\-][\d.]+)%", line)
        if m:
            frozen = m
    if not frozen:
        print("  LoL: no [frozen] line found", file=sys.stderr)
        return None
    r = {
        "hit_rate": round(float(frozen.group(2)) / 100, 4),
        "pnl_per_dollar": round(float(frozen.group(3)) / 100, 4),
        "sharpe": None,
        "delta_rho2": None,
        "n_bets": int(frozen.group(1)),
        "threshold": 0.06,
        "source": "train_cal_test_eval.py frozen v8 @ boundary 2026-03-01",
    }
    _print_benchmark_summary("lol", r)
    return r


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--sport", default="all",
                     choices=["all", "mlb", "nba", "wnba", "tennis", "lol"],
                     help="Restrict regeneration to one sport (preserves "
                          "other sports' existing entries). Default: all.")
    args = ap.parse_args()

    # Load existing JSON so per-sport runs don't clobber unrelated entries.
    if OUT.exists() and args.sport != "all":
        existing = json.loads(OUT.read_text())
        benchmarks = existing.get("benchmarks", {})
    else:
        benchmarks = {"mlb": None, "nba": None, "wnba": None,
                        "atp": None, "wta": None, "lol": None}

    run_set = {args.sport} if args.sport != "all" else {
        "mlb", "nba", "wnba", "tennis", "lol"}

    for name, fn, key in (
        ("MLB", compute_mlb, "mlb"),
        ("NBA", compute_nba, "nba"),
        ("WNBA", compute_wnba, "wnba"),
        ("LoL", compute_lol, "lol"),
    ):
        if key not in run_set: continue
        try:
            res = fn()
            if res:
                benchmarks[key] = res
        except Exception as exc:
            print(f"  {name} FAILED: {exc}", file=sys.stderr)
    if "tennis" in run_set:
        try:
            benchmarks.update(compute_tennis())
        except Exception as exc:
            print(f"  tennis FAILED: {exc}", file=sys.stderr)

    payload = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "_note": "Static holdout/walk-forward benchmark metrics. Regenerate "
                   "with shared/compute_holdout_benchmarks.py after model "
                   "retrains. null fields = metric not produced by that "
                   "sport's eval.",
        "benchmarks": benchmarks,
    }
    if args.dry_run:
        print(json.dumps(payload, indent=2))
    else:
        OUT.write_text(json.dumps(payload, indent=2) + "\n")
        print(f"wrote {OUT}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
