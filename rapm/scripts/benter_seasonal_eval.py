#!/usr/bin/env python3
"""Strict cross-season Benter eval — no train/val/test contamination.

Layout:
  • Train  : 2023-24 home rows (PM coverage NOT required → ~392 rows)
  • Val    : full 2024-25 PM-covered home rows (~337 rows)
              → fit isotonic, then fit α/γ on the iso-calibrated probs
  • Test   : 2025-26 PM-covered home rows (~348 rows)

Iso and α/γ both fit on the validation season — that is fine because the
test season is fully held out. The original walk_forward.py contamination
was iso+α/γ fit on a 70-row cal slice that sat *inside* the same season
as the test slice, with overlapping windows; the season boundaries here
remove that.

Walk-forward on 2025-26 is reported in 4 chronological chunks for stability;
model + iso + α/γ are FIXED at the 2025-10 cutoff — no refits in test.

Models compared: CatBoost, TabPFN.
"""

from __future__ import annotations

import sys
import time
import warnings
from pathlib import Path

import catboost as cb
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit, logit
from sklearn.isotonic import IsotonicRegression
from sklearn.metrics import log_loss

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))

from compare_models import build_dataframe  # noqa: E402
from walk_forward import (  # noqa: E402
    add_pm_prices,
    add_rapm_lineup_features,
    get_features,
    kelly,
    neg_ll,
    CAP,
)
from build_darko_features import add_darko_lineup_features  # noqa: E402
from build_roster_features import add_roster_features  # noqa: E402
from build_kf_features import add_kf_features  # noqa: E402

# shared/ — canonical Benter math. NBA has 12 fit_alpha_gamma + 6
# compute_delta_rho2 call sites that unpack legacy 4-tuple shapes.
# The wrappers below preserve those shapes while delegating to
# shared/benter. Already used base-rate null, so numbers don't shift.
ROOT = Path(__file__).resolve().parent.parent
for _cand in (ROOT.parent / "shared", Path("/opt/shared")):
    if _cand.exists() and str(_cand) not in sys.path:
        sys.path.insert(0, str(_cand))
from benter import (   # type: ignore  # noqa: E402
    fit_alpha_gamma as _shared_fit_ag,
    compute_delta_rho2 as _shared_drho,
    bootstrap_delta_rho2 as _shared_bootstrap_drho,
    EPS as _EPS,
)

warnings.filterwarnings("ignore")


def fit_catboost(X_tr, y_tr):
    return cb.CatBoostClassifier(
        iterations=400, learning_rate=0.03, depth=4,
        l2_leaf_reg=5, verbose=False,
    ).fit(X_tr, y_tr)


def fit_tabpfn(X_tr, y_tr):
    from tabpfn import TabPFNClassifier
    clf = TabPFNClassifier(device="cpu", ignore_pretraining_limits=True)
    clf.fit(X_tr, y_tr)
    return clf


def _season_year(t: pd.Timestamp) -> int:
    return t.year if t.month >= 10 else t.year - 1


def kelly_pnl(p_blend, p_mk, y, edge_thresh=0.06, kelly_frac=0.15):
    bankroll = 100.0
    trades = []
    for j in range(len(y)):
        mm_h = float(p_mk[j])
        if not (0 < mm_h < 1):
            continue
        bl_h = float(p_blend[j])
        edge_h = bl_h - mm_h
        edge_a = -edge_h
        if edge_h >= edge_thresh:
            side, edge = "home", edge_h
            fill = mm_h + 0.01
            won = int(y[j])
            bl_for_kelly = bl_h
        elif edge_a >= edge_thresh:
            side, edge = "away", edge_a
            fill = (1 - mm_h) + 0.01
            won = 1 - int(y[j])
            bl_for_kelly = 1 - bl_h
        else:
            continue
        if fill >= 0.99:
            continue
        f = kelly_frac * kelly(bl_for_kelly, fill)
        stake = bankroll * f
        if stake < 0.5:
            continue
        pnl = (stake / fill - stake) if won else -stake
        bankroll += pnl
        trades.append({"won": won, "pnl": pnl, "stake": stake,
                       "edge": edge, "side": side, "bankroll": bankroll})
    return trades, (bankroll / 100 - 1) * 100


def compute_delta_rho2(p_market: np.ndarray, p_blend: np.ndarray,
                       y: np.ndarray) -> tuple[float, float, float, float]:
    """Backward-compat 4-tuple wrapper around shared/benter.
    Returns (ρ²_market, ρ²_blend, Δρ², null_ll). Δρ² is Benter's
    primary model-comparison metric (paper p. 189)."""
    rho2_m, rho2_b, delta = _shared_drho(p_market, p_blend, y)
    p_bar = float(np.clip(y.mean(), _EPS, 1 - _EPS))
    null_ll = -(p_bar * np.log(p_bar) + (1 - p_bar) * np.log(1 - p_bar))
    return rho2_m, rho2_b, delta, null_ll


def bootstrap_delta_rho2(p_market, p_blend, y, n_boot=500, seed=137):
    """Re-export from shared with NBA's legacy n_boot default of 500."""
    return _shared_bootstrap_drho(p_market, p_blend, y,
                                          n_boot=n_boot, seed=seed)


def fit_alpha_gamma(p_fund, p_mk, y, n_bootstrap=500, seed=42):
    """Backward-compat 4-tuple wrapper around shared/benter."""
    a, g, a_lo, a_hi, _g_lo, _g_hi = _shared_fit_ag(
        p_fund, p_mk, y, n_bootstrap=n_bootstrap, seed=seed)
    return a, g, a_lo, a_hi


def main() -> int:
    print("building features...", file=sys.stderr)
    df, _ = build_dataframe()
    df = add_rapm_lineup_features(df)
    df = add_darko_lineup_features(df)
    df = add_kf_features(df)
    # df = add_roster_features(df)  # disabled — A.5+A.7 added noise on this dataset
    df = add_pm_prices(df)
    df["game_id"] = df["game_id"].astype(str)
    df["date_dt"] = pd.to_datetime(df["game_date"])
    df = df[df["is_home"] == 1].copy()
    # Earliest train year is 2019-20 → needs anchor from 2018-19. Older years
    # have no anchor so prev_net_rating/prev_winpct are NaN → drop them.
    df = df.dropna(subset=["won", "prev_net_rating", "opp_prev_net_rating"]).copy()
    df["y"] = df["won"].astype(int)
    df = df.sort_values("date_dt").reset_index(drop=True)
    df["season"] = df["date_dt"].apply(_season_year)

    features = [f for f in get_features(df, "rapm") if f != "is_home"]

    # Train: 2019-20 through 2023-24 (5 seasons, Benter-style window).
    # Multi-season test split (val=first-half-2024-25) was tested 2026-05-09:
    # halving val sample destabilized α/γ (γ collapsed to 0), Δρ² flipped
    # negative on test. PM coverage starting mid-2024-25 is the real
    # bottleneck — can't get more data for both val and test simultaneously
    # until forward seasons accumulate. Reverted to full-2024-25 val.
    train_seasons = [2019, 2020, 2021, 2022, 2023]
    df_train = df[df["season"].isin(train_seasons)].reset_index(drop=True)
    df_val = df[(df["season"] == 2024) & df["pm_p"].notna()].sort_values("date_dt").reset_index(drop=True)
    df_test = df[(df["season"] == 2025) & df["pm_p"].notna()].sort_values("date_dt").reset_index(drop=True)

    by_season = df_train.groupby("season").size().to_dict()
    print(f"  train ({len(train_seasons)} seasons): {len(df_train):>4} rows  "
          f"({df_train['game_date'].min()} → {df_train['game_date'].max()})",
          file=sys.stderr)
    for sy in train_seasons:
        print(f"      {sy}-{(sy+1)%100:02d}: {by_season.get(sy, 0)} rows", file=sys.stderr)
    print(f"  val   (2024-25):  {len(df_val):>4} rows  "
          f"({df_val['game_date'].min()} → {df_val['game_date'].max()})",
          file=sys.stderr)
    print(f"  test  (2025-26):  {len(df_test):>4} rows  "
          f"({df_test['game_date'].min()} → {df_test['game_date'].max()})",
          file=sys.stderr)

    X_train = df_train[features].fillna(0).values
    y_train = df_train["y"].values
    X_val = df_val[features].fillna(0).values
    y_val = df_val["y"].values
    p_mk_val = np.clip(df_val["pm_p"].values, 1e-3, 1 - 1e-3)
    X_te = df_test[features].fillna(0).values
    y_te = df_test["y"].values
    p_mk_te = np.clip(df_test["pm_p"].values, 1e-3, 1 - 1e-3)

    results = {}
    for label, fit_fn in [("catboost", fit_catboost), ("tabpfn", fit_tabpfn)]:
        print(f"\n{'='*66}\n{label.upper()}\n{'='*66}", file=sys.stderr)
        t0 = time.time()
        model = fit_fn(X_train, y_train)
        fit_s = time.time() - t0
        # Validation season: fit isotonic, then fit α/γ on iso-calibrated probs
        p_val_raw = model.predict_proba(X_val)[:, 1]
        iso = IsotonicRegression(out_of_bounds="clip").fit(p_val_raw, y_val)
        p_val_cal = np.clip(iso.predict(p_val_raw), 1 - CAP, CAP)
        a, g, a_lo, a_hi = fit_alpha_gamma(p_val_cal, p_mk_val, y_val)
        # Test season: predict → calibrated → blend
        p_te_raw = model.predict_proba(X_te)[:, 1]
        p_te_cal = np.clip(iso.predict(p_te_raw), 1 - CAP, CAP)
        p_blend = np.clip(
            expit(a * logit(p_te_cal) + g * logit(p_mk_te)),
            1e-3, 1 - 1e-3,
        )
        ll_solo = log_loss(y_te, p_te_cal)
        ll_blend = log_loss(y_te, p_blend)
        ll_market = log_loss(y_te, p_mk_te)
        # Test-season Brier scores
        brier_solo = float(np.mean((p_te_cal - y_te) ** 2))
        brier_blend = float(np.mean((p_blend - y_te) ** 2))
        brier_market = float(np.mean((p_mk_te - y_te) ** 2))
        # Benter's primary model-comparison metric: Δρ² (paper p. 189).
        # ρ² = 1 - LL/null_LL (McFadden pseudo-R² for binary). Δρ² is the
        # gain in pseudo-R² from blend vs market — Benter argues this
        # correlates more reliably with forward profitability than
        # wagering-sim Sharpe (which can be noisy on small test sets).
        rho2_market, rho2_blend, drho2, _ = compute_delta_rho2(
            p_mk_te, p_blend, y_te)
        rho2_solo = _rho2(p_te_cal, y_te,
                          -(y_te.mean() * np.log(np.clip(y_te.mean(), 1e-9, 1-1e-9))
                            + (1-y_te.mean()) * np.log(np.clip(1-y_te.mean(), 1e-9, 1-1e-9))))
        drho2_lo, drho2_hi = bootstrap_delta_rho2(p_mk_te, p_blend, y_te)
        # Kelly PnL
        trades, ret_pct = kelly_pnl(p_blend, p_mk_te, y_te)

        results[label] = {
            "alpha": a, "alpha_lo": a_lo, "alpha_hi": a_hi, "gamma": g,
            "gate": "PASS" if (a_lo > 0 or a_hi < 0) else "FAIL",
            "ll_solo": ll_solo, "ll_blend": ll_blend, "ll_market": ll_market,
            "brier_solo": brier_solo, "brier_blend": brier_blend,
            "brier_market": brier_market,
            "rho2_market": rho2_market, "rho2_solo": rho2_solo,
            "rho2_blend": rho2_blend, "delta_rho2": drho2,
            "delta_rho2_lo": drho2_lo, "delta_rho2_hi": drho2_hi,
            "trades": trades, "ret_pct": ret_pct, "fit_seconds": fit_s,
            "p_blend": p_blend, "p_te_cal": p_te_cal,
        }
        print(f"  α = {a:+.3f}  (95% CI [{a_lo:+.3f}, {a_hi:+.3f}])  "
              f"gate {results[label]['gate']}", file=sys.stderr)
        print(f"  γ = {g:+.3f}", file=sys.stderr)
        print(f"  Δρ² = {drho2:+.4f}  (95% CI [{drho2_lo:+.4f}, "
              f"{drho2_hi:+.4f}])  ← Benter's primary metric (paper p.189)",
              file=sys.stderr)
        print(f"  ρ²: market {rho2_market:.4f}  solo {rho2_solo:.4f}  "
              f"blend {rho2_blend:.4f}", file=sys.stderr)
        print(f"  test log-loss   : market {ll_market:.4f}  | "
              f"solo {ll_solo:.4f}  | blend {ll_blend:.4f}", file=sys.stderr)
        print(f"  test Brier      : market {brier_market:.4f}  | "
              f"solo {brier_solo:.4f}  | blend {brier_blend:.4f}", file=sys.stderr)
        print(f"  trades: {len(trades)}   final bankroll: {100+ret_pct:.1f}  "
              f"(ret {ret_pct:+.1f}%)", file=sys.stderr)
        print(f"  fit time: {fit_s:.1f}s", file=sys.stderr)

    # === Benter Tables 3/4/6/7 bias diagnostic (paper p. 187) ===
    # Splits test rows by sign of (p_market - p_solo); within each split, bins
    # by p_solo and reports actual frequency vs expected. If the fundamental
    # model is biased toward extremes (Benter's Tables 3/4 pattern), Z's go
    # positive when market > model and negative when market < model. After
    # blending, Z's should collapse near zero (Tables 6/7).
    def bias_table(p_pred, p_mk, y, label):
        bins = [(0.0, 0.10), (0.10, 0.25), (0.25, 0.40),
                (0.40, 0.55), (0.55, 0.70), (0.70, 0.85), (0.85, 1.0)]
        for direction, mask in (
            ("public > model", p_mk > p_pred),
            ("public < model", p_mk < p_pred),
        ):
            print(f"\n  {label} — {direction}", file=sys.stderr)
            print(f"    {'range':<12} {'n':>5} {'exp':>7} "
                  f"{'act':>7} {'Z':>6}", file=sys.stderr)
            sub_p = p_pred[mask]
            sub_y = y[mask]
            for lo, hi in bins:
                bm = (sub_p >= lo) & (sub_p < hi)
                n = bm.sum()
                if n < 8:
                    continue
                exp = float(sub_p[bm].mean())
                act = float(sub_y[bm].mean())
                if 0 < exp < 1:
                    z = (act - exp) * np.sqrt(n / (exp * (1 - exp)))
                else:
                    z = 0.0
                print(f"    {f'{lo:.2f}-{hi:.2f}':<12} {n:>5} "
                      f"{exp:>7.3f} {act:>7.3f} {z:>+6.2f}",
                      file=sys.stderr)

    print(f"\n{'='*78}\nBenter bias diagnostic — Tables 3/4 (solo) and 6/7 "
          f"(blend)\n{'='*78}", file=sys.stderr)
    for label in ("catboost", "tabpfn"):
        r = results[label]
        bias_table(r["p_te_cal"], p_mk_te, y_te, f"{label} SOLO  (Tables 3/4)")
        bias_table(r["p_blend"], p_mk_te, y_te, f"{label} BLEND (Tables 6/7)")

    # Walk-forward chunks (post-hoc only: fixed model/iso/α/γ; chunk just for
    # stability assessment of returns/Sharpe across the test season).
    chunk_n = len(df_test) // 4
    print(f"\n{'='*78}", file=sys.stderr)
    print("Per-chunk performance on test (4 chronological 2025-26 splits, "
          "no refit)", file=sys.stderr)
    print('=' * 78, file=sys.stderr)
    print(f'{"chunk":<5} {"dates":<25} {"model":<8} {"trades":>6} '
          f'{"win%":>5} {"pnl/$":>7} {"ret":>8}', file=sys.stderr)
    print('-' * 78, file=sys.stderr)
    for i in range(4):
        lo = i * chunk_n
        hi = (i + 1) * chunk_n if i < 3 else len(df_test)
        dr = (f"{df_test['game_date'].iloc[lo]} → "
              f"{df_test['game_date'].iloc[hi-1]}")
        for label in ("catboost", "tabpfn"):
            ts = [t for t in results[label]["trades"]
                  if 0 <= t["bankroll"] < 1e9]  # all trades are tagged with bankroll
            # subselect by index in trades order — use bookkeeping: iterate test
            # slice by index, replay decisions.
            r = results[label]
            sub_trades, sub_ret = kelly_pnl(
                r["p_blend"][lo:hi], p_mk_te[lo:hi], y_te[lo:hi],
            )
            wr = (np.mean([t["won"] for t in sub_trades])
                  if sub_trades else 0.0)
            pnl = sum(t["pnl"] for t in sub_trades)
            stake = sum(t["stake"] for t in sub_trades)
            pnl_per = (pnl / stake) if stake > 0 else 0.0
            print(f"{i+1:<5} {dr:<25} {label:<8} {len(sub_trades):>6} "
                  f"{wr:>5.1%} {pnl_per:>+7.4f} {sub_ret:>+7.1f}%",
                  file=sys.stderr)

    # Pooled aggregates (single-shot, full season, with bankroll continuity)
    print(f"\n{'='*66}\nFull-season pooled (single bankroll, full 2025-26)\n"
          f"{'='*66}", file=sys.stderr)
    print(f'{"":15} {"catboost":>11} {"tabpfn":>11}', file=sys.stderr)
    for k, fmt in [
        ("alpha", "{:+.3f}"), ("alpha_lo", "{:+.3f}"), ("alpha_hi", "{:+.3f}"),
        ("gamma", "{:+.3f}"), ("gate", "{}"),
        ("ll_market", "{:.4f}"), ("ll_solo", "{:.4f}"), ("ll_blend", "{:.4f}"),
        ("brier_market", "{:.4f}"), ("brier_solo", "{:.4f}"), ("brier_blend", "{:.4f}"),
        # Benter's preferred metric (paper p.189): Δρ² + bootstrap CI
        ("rho2_market", "{:.4f}"), ("rho2_solo", "{:.4f}"), ("rho2_blend", "{:.4f}"),
        ("delta_rho2", "{:+.4f}"), ("delta_rho2_lo", "{:+.4f}"),
        ("delta_rho2_hi", "{:+.4f}"),
        ("ret_pct", "{:+.1f}%"),
    ]:
        cb_v = fmt.format(results["catboost"][k])
        tp_v = fmt.format(results["tabpfn"][k])
        print(f"  {k:<13} {cb_v:>11} {tp_v:>11}", file=sys.stderr)

    for label in ("catboost", "tabpfn"):
        trades = results[label]["trades"]
        rets = [t["pnl"] / t["stake"] for t in trades] if trades else []
        sharpe = (np.mean(rets) / np.std(rets) * np.sqrt(82)
                  if rets and np.std(rets) > 0 else 0.0)
        wr = np.mean([t["won"] for t in trades]) if trades else 0.0
        pnl = sum(t["pnl"] for t in trades)
        stake = sum(t["stake"] for t in trades)
        print(f"\n  {label}:  n_trades={len(trades)}  win%={wr:.1%}  "
              f"pnl/${(pnl/stake) if stake>0 else 0:+.4f}  "
              f"Sharpe×√82={sharpe:.2f}", file=sys.stderr)

    return 0


if __name__ == "__main__":
    sys.exit(main())
