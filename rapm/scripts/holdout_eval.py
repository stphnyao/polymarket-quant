#!/usr/bin/env python3
"""NBA holdout eval — frozen deployed artifact on the 2025-season PM panel.

Why standalone: benter_seasonal_eval.py / walk_forward.py both break on the
current data pipeline (box-score caches were truncated to 2023-10+, so the
2019-2023 train build yields 0 rows; walk_forward expects kf_strength_* join
columns that no longer exist). The deployed artifact.pkl was trained on the
now-gone historical data — so the honest move is to run it FROZEN on the
held-out PM panel rather than retrain.

Setup:
  1. Rebuild the feature df via the same functions benter_seasonal_eval uses
     (these work fine for the 2024/2025 seasons — only the 2019-2023 train
     build was broken).
  2. Filter to season 2025, is_home, pm_p present — the held-out test panel.
  3. Load artifact.pkl: booster (TabPFN) + isotonic + frozen α/γ.
  4. p_fund = iso(booster.predict_proba); p_blend = logit-pool(p_fund, p_mk).
  5. Kelly sim at edge≥THRESHOLD → hit / pnl_per_dollar / sharpe.
  6. Δρ²(blend − market) on the full panel.

Prints a HOLDOUT_JSON line that compute_holdout_benchmarks.py parses.
"""
from __future__ import annotations

import json
import pickle
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import expit, logit

warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))

from compare_models import build_dataframe  # noqa: E402
from walk_forward import (  # noqa: E402
    add_pm_prices, add_rapm_lineup_features, kelly,
)
from build_darko_features import add_darko_lineup_features  # noqa: E402
from build_kf_features import add_kf_features  # noqa: E402

ARTIFACT = ROOT / "data" / "historical" / "artifact.pkl"
THRESHOLD = 0.06       # NBA production edge threshold (kelly_pnl default)
KELLY_FRAC = 0.15
GAMES_PER_YEAR = 82
EPS = 1e-6


def _season_year(t: pd.Timestamp) -> int:
    """NBA season starts in October — Oct-Dec belongs to that calendar year."""
    return t.year if t.month >= 10 else t.year - 1


def _delta_rho2(p_market, p_blend, y) -> float:
    y = np.asarray(y, float)
    base = np.clip(y.mean(), EPS, 1 - EPS)
    null_ll = -(base * np.log(base) + (1 - base) * np.log(1 - base))
    def rho2(p):
        p = np.clip(np.asarray(p, float), EPS, 1 - EPS)
        ll = -np.mean(y * np.log(p) + (1 - y) * np.log(1 - p))
        return 1.0 - ll / null_ll if null_ll > 0 else 0.0
    return round(rho2(p_blend) - rho2(p_market), 4)


def _delta_rho2_ci(p_market, p_blend, y, n_boot: int = 500,
                       seed: int = 42) -> tuple[float, float] | None:
    """Bootstrap 95% CI for Δρ² (blend − market). Returns None if CI undefined."""
    y = np.asarray(y, float)
    p_market = np.clip(np.asarray(p_market, float), EPS, 1 - EPS)
    p_blend = np.clip(np.asarray(p_blend, float), EPS, 1 - EPS)
    rng = np.random.default_rng(seed)
    drhos: list[float] = []
    for _ in range(n_boot):
        idx = rng.integers(0, len(y), len(y))
        ys = y[idx]
        bs = ys.mean()
        if not 0 < bs < 1:
            continue
        null_ll = -(bs * np.log(bs) + (1 - bs) * np.log(1 - bs))
        if null_ll <= 0:
            continue
        ll_mk = -np.mean(ys * np.log(p_market[idx]) + (1 - ys) * np.log(1 - p_market[idx]))
        ll_bl = -np.mean(ys * np.log(p_blend[idx]) + (1 - ys) * np.log(1 - p_blend[idx]))
        drhos.append((1 - ll_bl / null_ll) - (1 - ll_mk / null_ll))
    if not drhos:
        return None
    return (round(float(np.percentile(drhos, 2.5)), 4),
              round(float(np.percentile(drhos, 97.5)), 4))


def _kelly_sim(p_blend, p_mk, y) -> dict:
    """Kelly bankroll sim mirroring benter_seasonal_eval.kelly_pnl."""
    bankroll = 100.0
    curve = [bankroll]
    wins = bets = 0
    pnl_sum = stake_sum = 0.0
    for i in range(len(y)):
        mm_h = float(p_mk[i])
        bl_h = float(p_blend[i])
        if not (0 < mm_h < 1):
            continue
        edge_h = bl_h - mm_h
        if edge_h >= THRESHOLD:
            fill = mm_h + 0.01
            won = int(y[i])
            bl_for_kelly = bl_h
        elif -edge_h >= THRESHOLD:
            fill = (1 - mm_h) + 0.01
            won = 1 - int(y[i])
            bl_for_kelly = 1 - bl_h
        else:
            continue
        if fill >= 0.99:
            continue
        f = KELLY_FRAC * kelly(bl_for_kelly, fill)
        stake = bankroll * f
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
    sharpe = (float(rets.mean() / rets.std() * np.sqrt(GAMES_PER_YEAR))
                  if rets.std() > 0 else None)
    return {
        "hit_rate": round(wins / bets, 4),
        "pnl_per_dollar": round(pnl_sum / stake_sum, 4) if stake_sum else None,
        "sharpe": round(sharpe, 2) if sharpe is not None else None,
        "n_bets": bets,
    }


def main() -> int:
    print("building feature dataframe ...", file=sys.stderr)
    df, _ = build_dataframe()
    df = add_rapm_lineup_features(df)
    df = add_darko_lineup_features(df)
    df = add_kf_features(df)
    df = add_pm_prices(df)
    df["date_dt"] = pd.to_datetime(df["game_date"])
    df = df[df["is_home"] == 1].copy()
    df["season"] = df["date_dt"].apply(_season_year)
    df = df[df["won"].notna() & df["pm_p"].notna()].copy()

    test = df[df["season"] == 2025].sort_values("date_dt").reset_index(drop=True)
    print(f"  test panel (season 2025, PM-covered, is_home): {len(test)} rows",
            file=sys.stderr)
    if len(test) < 20:
        print("  too few test rows — aborting", file=sys.stderr)
        return 1

    art = pickle.load(open(ARTIFACT, "rb"))
    feats = art["features"]
    booster = art["booster"]
    iso = art["isotonic"]
    alpha, gamma = art["alpha"], art["gamma"]
    cap = art.get("cap", 0.9)

    missing = [f for f in feats if f not in test.columns]
    if missing:
        print(f"  ERROR: artifact features missing from panel: {missing}",
                file=sys.stderr)
        return 1

    X = test[feats].fillna(0).values
    p_raw = booster.predict_proba(X)[:, 1]
    p_fund = np.clip(iso.predict(p_raw), 1 - cap, cap)
    p_mk = np.clip(test["pm_p"].values, 1e-3, 1 - 1e-3)
    p_blend = np.clip(expit(alpha * logit(p_fund) + gamma * logit(p_mk)),
                        1e-3, 1 - 1e-3)
    y = test["won"].astype(int).values

    sim = _kelly_sim(p_blend, p_mk, y)
    drho = _delta_rho2(p_mk, p_blend, y)
    ci = _delta_rho2_ci(p_mk, p_blend, y)

    # Dump the panel for downstream threshold-sweep computation in
    # shared/compute_holdout_benchmarks.py. Keep schema aligned with MLB
    # (p_pm/p_blend/y).
    panel_csv = Path(__file__).resolve().parent.parent / "data" / "historical" \
                  / "holdout_panel_nba.csv"
    pd.DataFrame({
        "p_pm": p_mk, "p_blend": p_blend, "y": y.astype(int),
    }).to_csv(panel_csv, index=False)

    result = {
        "hit_rate": sim["hit_rate"],
        "pnl_per_dollar": sim["pnl_per_dollar"],
        "sharpe": sim["sharpe"],
        "delta_rho2": drho,
        "delta_rho2_ci": list(ci) if ci else None,
        "n_bets": sim["n_bets"],
        "n_holdout": int(len(y)),
        "threshold": THRESHOLD,
        "source": "holdout_eval.py — frozen artifact on 2025 PM panel",
    }
    print(f"  hit={sim['hit_rate']}  pnl/$={sim['pnl_per_dollar']}  "
            f"sharpe={sim['sharpe']}  Δρ²={drho}  n={sim['n_bets']}",
            file=sys.stderr)
    print("HOLDOUT_JSON " + json.dumps(result))
    return 0


if __name__ == "__main__":
    sys.exit(main())
