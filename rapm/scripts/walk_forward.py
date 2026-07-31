#!/usr/bin/env python3
"""Walk-forward Phase 2-5 backtest with the RAPM-vs-BPM lineup comparison.

For each of N non-overlapping forward windows:
  1. Train CatBoost on all data prior to t1
  2. Calibrate (isotonic) on cal window [t1, t2]
  3. Fit log-pool blend with PM market (α, γ) + bootstrap α 95% CI
  4. Kelly-size simulated trades on test window [t2, t3] with realistic
     1¢ taker cost and 0.15 fractional Kelly (lowered from 0.25 on 2026-05-07
     after the expanded 1356-row dataset showed Sharpe ~0.4-1.0, not 1.79)
  5. Aggregate gate verdicts, log-loss, returns, Sharpe

Run:
    python3 scripts/walk_forward.py
    python3 scripts/walk_forward.py --feature-set bpm   # fall back
    python3 scripts/walk_forward.py --market dk         # use DK as comparator
"""

from __future__ import annotations

import argparse
import json
import sys
import warnings
from collections import defaultdict
from datetime import datetime
from pathlib import Path

import catboost as cb
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit, logit
from sklearn.isotonic import IsotonicRegression
from sklearn.metrics import log_loss

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data" / "historical"
sys.path.insert(0, str(ROOT / "scripts"))
from compare_models import build_dataframe  # noqa: E402

warnings.filterwarnings("ignore")


# ---------------------------------------------------------------------------
# Polymarket tip-time price + name normalization
# ---------------------------------------------------------------------------

ABBR_TO_NAME = {
    "LAL": "lakers", "GS": "warriors", "BOS": "celtics", "NY": "knicks",
    "MIA": "heat", "PHX": "suns", "DEN": "nuggets", "DAL": "mavericks",
    "DET": "pistons", "TOR": "raptors", "CLE": "cavaliers", "HOU": "rockets",
    "SA": "spurs", "PHI": "76ers", "MIL": "bucks", "MEM": "grizzlies",
    "CHA": "hornets", "MIN": "timberwolves", "NO": "pelicans", "ORL": "magic",
    "IND": "pacers", "OKC": "thunder", "UTAH": "jazz", "POR": "trail blazers",
    "LAC": "clippers", "WSH": "wizards", "BKN": "nets", "CHI": "bulls",
    "ATL": "hawks", "SAC": "kings",
}
PM_TO_ESPN = {
    "gsw": "GS", "sas": "SA", "nop": "NO", "nyk": "NY", "was": "WSH",
    "uta": "UTAH", "phx": "PHX", "phi": "PHI", "sac": "SAC", "tor": "TOR",
    "det": "DET", "lac": "LAC", "mil": "MIL", "mem": "MEM", "min": "MIN",
    "orl": "ORL", "ind": "IND", "okc": "OKC", "por": "POR", "chi": "CHI",
    "atl": "ATL", "bos": "BOS", "dal": "DAL", "den": "DEN", "hou": "HOU",
    "mia": "MIA", "cle": "CLE", "bkn": "BKN", "cha": "CHA", "lal": "LAL",
}
ESPN_TO_PM = {v: k for k, v in PM_TO_ESPN.items()}


def add_pm_prices(df: pd.DataFrame) -> pd.DataFrame:
    """Merge Polymarket tip-time moneyline prices into df."""
    pm_prices = json.loads((DATA / "pm_prices.json").read_text())
    gamma = json.loads((DATA / "gamma_events.json").read_text())

    slug_to_pmprob = {}
    for slug, ev in gamma.items():
        if not ev:
            continue
        for m in (ev.get("markets") or []):
            q = (m.get("question") or "")
            if not (" vs." in q or " vs " in q):
                continue
            if "Spread" in q or "O/U" in q or "Will the" in q:
                continue
            gst = m.get("gameStartTime")
            if not gst:
                continue
            try:
                tokens = json.loads(m.get("clobTokenIds") or "[]")
                outcomes = json.loads(m.get("outcomes") or "[]")
            except (TypeError, json.JSONDecodeError):
                continue
            if len(tokens) < 2:
                continue
            try:
                gst_unix = int(pd.to_datetime(gst, utc=True).timestamp())
            except Exception:
                continue
            prices = {}
            for tid, oc in zip(tokens, outcomes):
                hist = pm_prices.get(f"{tid}@{gst_unix}", [])
                pre = [p for p in hist if p["t"] <= gst_unix]
                if pre:
                    prices[oc.lower().strip()] = pre[-1]["p"]
            slug_to_pmprob[slug] = prices
            break

    def derive_slug(r):
        home = r["team_abbr"] if r["is_home"] == 1 else r["opp_abbr"]
        away = r["opp_abbr"] if r["is_home"] == 1 else r["team_abbr"]
        return f"nba-{ESPN_TO_PM.get(away, away.lower())}-{ESPN_TO_PM.get(home, home.lower())}-{r['game_date']}"

    def get_pm_p(slug, abbr):
        name = ABBR_TO_NAME.get(abbr, "").lower()
        if not name:
            return None
        prices = slug_to_pmprob.get(slug, {})
        for out_name, price in prices.items():
            if name in out_name or out_name in name:
                return price
        return None

    df["pm_slug2"] = df.apply(derive_slug, axis=1)
    df["pm_p"] = df.apply(lambda r: get_pm_p(r["pm_slug2"], r["team_abbr"]), axis=1)
    return df


# ---------------------------------------------------------------------------
# RAPM-based lineup-impact features
# ---------------------------------------------------------------------------

def _season_year_of(d) -> int:
    """NBA season year for a given date. Oct-Jul of season N+1 belongs to N."""
    return d.year if d.month >= 10 else d.year - 1


def add_rapm_lineup_features(df: pd.DataFrame) -> pd.DataFrame:
    """Replace the box-score lineup_impact with RAPM × rolling minutes.

    Season-aware: each row is routed to a RAPM file that was built only
    from games strictly BEFORE that row's season started (no future leak).
    Naming convention: rapm_<sy>_<sy+1>.parquet covers stints used to
    rate players entering season sy.
        season 2019-20 row → rapm_2019_20.parquet  (from 2018-19 stints)
        season 2020-21 row → rapm_2020_21.parquet
        ... etc through ...
        season 2025-26 row → rapm_2025_26.parquet  (from up to 2024-25)
    Missing files for a given season → that season's RAPM falls back to
    legacy rapm.parquet if present, else 0.
    """
    fallback_path = DATA / "rapm.parquet"
    season_files = {
        sy: DATA / f"rapm_{sy}_{str(sy + 1)[-2:]}.parquet"
        for sy in range(2019, 2026)
    }
    season_lookups: dict[int, dict] = {}
    for sy, path in season_files.items():
        if path.exists():
            d = pd.read_parquet(path)
            season_lookups[sy] = dict(zip(d["player_id"].astype(str), d["rapm"]))

    if season_lookups:
        legacy_lookup = None
    elif fallback_path.exists():
        rapm = pd.read_parquet(fallback_path)
        legacy_lookup = dict(zip(rapm["player_id"].astype(str), rapm["rapm"]))
    else:
        raise SystemExit("No RAPM files found — run scripts/build_rapm.py first")

    def lookup_for(player_id: str, game_date) -> float:
        if legacy_lookup is not None:
            return legacy_lookup.get(player_id, 0)
        sy = _season_year_of(game_date)
        lookup = season_lookups.get(sy)
        return lookup.get(player_id, 0) if lookup else 0

    # Read pre-cached plog (built by scripts/cache_summaries.py). Falls back
    # to streaming espn_summaries.json via ijson if the cache is missing —
    # but the JSON path is bounded-memory only via streaming, never via
    # json.loads (which OOM'd at 13+ GB on 4 GB summaries cache).
    plog_path = DATA / "plog_cache.parquet"
    if plog_path.exists():
        plog = pd.read_parquet(plog_path,
                               columns=["gid", "date", "pid", "team",
                                        "min", "dnp"])
        plog = plog.sort_values(["pid", "date"]).reset_index(drop=True)
    else:
        raise SystemExit(
            "plog_cache.parquet missing — run scripts/cache_summaries.py")

    rolling_min = {}
    for pid, grp in plog.groupby("pid"):
        grp = grp.sort_values("date").reset_index(drop=True)
        for i, row in grp.iterrows():
            prior = grp.iloc[:i]
            if len(prior) < 3:
                rolling_min[(pid, row["date"])] = 0
                continue
            rolling_min[(pid, row["date"])] = float(prior.tail(10)["min"].mean())

    # Minute-weighted aggregation (A.3 from EXPERIMENTS_ROADMAP):
    #   rapm_lineup_impact = Σ(min × RAPM) / 48  (normalized so playoff
    #   rotation tightening doesn't blow the feature up — the team that
    #   plays its 8 best players for 30+ min each gets a similar value to
    #   the team that uses all 12 for 20 min, controlling for skill).
    team_impact = defaultdict(lambda: {"rapm_min": 0.0, "min_total": 0.0,
                                       "n_active": 0})
    for _, r in plog.iterrows():
        if r["dnp"]:
            continue
        proj_min = rolling_min.get((r["pid"], r["date"]), 0)
        rapm_score = lookup_for(r["pid"], r["date"])
        slot = team_impact[(r["gid"], r["team"])]
        slot["rapm_min"] += rapm_score * proj_min
        slot["min_total"] += proj_min
        slot["n_active"] += 1

    def _normalized(gid: str, team: str) -> float:
        slot = team_impact.get((gid, team))
        if not slot:
            return 0.0
        # Normalize to per-48-minutes equivalent. Falls back to raw sum
        # when min_total is too low (avoids divide-by-zero amplification).
        if slot["min_total"] < 24:
            return 0.0
        return slot["rapm_min"] / 48.0

    df["rapm_lineup_impact"] = df.apply(
        lambda r: _normalized(str(r["game_id"]), r["team_abbr"]), axis=1)
    df["opp_rapm_lineup_impact"] = df.apply(
        lambda r: _normalized(str(r["game_id"]), r["opp_abbr"]), axis=1)
    df["rapm_lineup_diff"] = df["rapm_lineup_impact"] - df["opp_rapm_lineup_impact"]
    df["rapm_n_active"] = df.apply(
        lambda r: team_impact.get((str(r["game_id"]), r["team_abbr"]), {}).get("n_active", 0),
        axis=1)
    df["opp_rapm_n_active"] = df.apply(
        lambda r: team_impact.get((str(r["game_id"]), r["opp_abbr"]), {}).get("n_active", 0),
        axis=1)
    return df


# ---------------------------------------------------------------------------
# Walk-forward backtest
# ---------------------------------------------------------------------------

LGBM_PARAMS = dict(iterations=400, learning_rate=0.03, depth=4,
                   l2_leaf_reg=5, verbose=False)

# Isotonic calibration cap. Picked by 5-fold CV on the cal slice across all
# 4 walk-forward windows — minimum log-loss at 0.90-0.95 in every window.
# Symmetric clip to [1-CAP, CAP] prevents thin-tail extrapolation
# (raw=0.94 → cal=1.00 is a saturation artifact when cal slice has only
# 8 samples in that bin). See diagnostic in MODELING_NOTES.md.
CAP = 0.90


def neg_ll(params, lm, lp, y):
    a, g = params
    p = np.clip(expit(a * lm + g * lp), 1e-9, 1 - 1e-9)
    return -np.mean(y * np.log(p) + (1 - y) * np.log(1 - p))


def kelly(p_blend, p_market):
    if p_market <= 0 or p_market >= 1:
        return 0.0
    return max(0.0, (1 / p_market * p_blend - 1) / (1 / p_market - 1))


def run_window(df, features, market, t1, t2, t3, n_bootstrap=500, seed=42):
    X = df[features].fillna(0).values
    y = df["y"].values
    booster = cb.CatBoostClassifier(**LGBM_PARAMS).fit(X[:t1], y[:t1])
    p_cal_raw = booster.predict_proba(X[t1:t2])[:, 1]
    p_te_raw = booster.predict_proba(X[t2:t3])[:, 1]
    iso = IsotonicRegression(out_of_bounds="clip").fit(p_cal_raw, y[t1:t2])
    p_cal = np.clip(iso.predict(p_cal_raw), 1 - CAP, CAP)
    p_te = np.clip(iso.predict(p_te_raw), 1 - CAP, CAP)
    p_mk_cal = np.clip(df[market].values[t1:t2], 1e-3, 1 - 1e-3)
    p_mk_te = np.clip(df[market].values[t2:t3], 1e-3, 1 - 1e-3)
    y_cal, y_te = y[t1:t2], y[t2:t3]

    res = minimize(neg_ll, [0.0, 1.0],
                   args=(logit(p_cal), logit(p_mk_cal), y_cal),
                   method="Nelder-Mead")
    a, g = res.x
    rng = np.random.default_rng(seed)
    boots = []
    for _ in range(n_bootstrap):
        idx = rng.integers(0, len(y_cal), len(y_cal))
        rb = minimize(neg_ll, [0.0, 1.0],
                      args=(logit(p_cal[idx]), logit(p_mk_cal[idx]), y_cal[idx]),
                      method="Nelder-Mead",
                      options={"maxiter": 150, "xatol": 1e-3})
        boots.append(rb.x[0])
    a_lo, a_hi = np.percentile(boots, [2.5, 97.5])

    p_blend = np.clip(expit(a * logit(p_te) + g * logit(p_mk_te)), 1e-3, 1 - 1e-3)

    # Kelly backtest. Benter principle: probabilities for both sides of a
    # binary market sum to 1 by construction. We hold p_blend = P(home wins)
    # from the home-only-trained model; p_blend(away) = 1 - p_blend(home).
    # Bet whichever side has positive edge (one bet per game maximum).
    # 1c taker cost, 0.15 Kelly, 1c edge threshold.
    bankroll = 100.0
    trades = []
    for j in range(len(y_te)):
        mm_h = float(p_mk_te[j])  # PM home probability
        if not (0 < mm_h < 1):
            continue
        bl_h = float(p_blend[j])  # blend home probability
        edge_h = bl_h - mm_h
        edge_a = -edge_h  # by construction
        if edge_h >= 0.06:
            side, edge = "home", edge_h
            fill = mm_h + 0.01
            won = int(y_te[j])
            bl_for_kelly = bl_h
        elif edge_a >= 0.06:
            side, edge = "away", edge_a
            fill = (1 - mm_h) + 0.01
            won = 1 - int(y_te[j])
            bl_for_kelly = 1 - bl_h
        else:
            continue
        if fill >= 0.99:
            continue
        f = 0.15 * kelly(bl_for_kelly, fill)
        stake = bankroll * f
        if stake < 0.5:
            continue
        pnl = (stake / fill - stake) if won else -stake
        bankroll += pnl
        trades.append({"won": won, "pnl": pnl, "stake": stake,
                        "edge": edge, "side": side})

    return {
        "alpha": a, "alpha_lo": a_lo, "alpha_hi": a_hi, "gamma": g,
        "gate": "PASS" if (a_lo > 0 or a_hi < 0) else "FAIL",
        "ll_market": log_loss(y_te, p_mk_te),
        "ll_blend": log_loss(y_te, p_blend),
        "n_trades": len(trades),
        "return": (bankroll / 100 - 1) * 100,
        "win_rate": np.mean([t["won"] for t in trades]) if trades else 0.0,
        "trades": trades,
    }


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

FEATURE_SETS = {
    "rapm": "intrinsic + prev-season + RAPM-based lineup impact",
}


def get_features(df, feature_set: str = "rapm") -> list[str]:
    """Production feature list. Schedule + recent rolling team form +
    prev-season anchors + RAPM-weighted lineup impact.

    Removed in 2026-05-07 cleanup:
      - inactives_count (OOD at inference: train ~7, infer always 0)
      - 'bpm' feature_set option (box-score lineup_impact superseded by RAPM)
    """
    if feature_set != "rapm":
        raise ValueError(f"unknown feature set {feature_set!r}; only 'rapm' is supported")
    # v20 (2026-05-09): dropped DARKO features. Direct ablation showed
    # DARKO was redundant with KF team-strength + EWMA rolling + min-weighted
    # RAPM lineup-impact. Removing all 9 DARKO features improved Δρ² from
    # +0.015 to +0.027, Sharpe 0.84 → 0.90, pnl/$ +22.5 → +26.8.
    # DARKO add-functions stay (predict_today still computes for reference)
    # but model no longer trains/predicts on them.
    return [
        "is_home", "rest_days", "opp_rest_days", "is_b2b",
        "rolling_ppg_off", "rolling_ppg_def", "rolling_efg",
        # A.1+A.2: consolidate form to [margin_20 level, margin_velocity = m10-m20].
        # Dropped: rolling_winpct_20, rolling_winpct_10 (correlated 0.85+ with
        # margin in NBA), rolling_margin_10 (replaced by velocity component).
        "rolling_margin_20", "rolling_margin_velocity",
        "opp_rolling_ppg_off", "opp_rolling_ppg_def", "opp_rolling_efg",
        "opp_rolling_margin_20", "opp_rolling_margin_velocity",
        "n_prior", "opp_n_prior",
        "prev_net_rating", "prev_winpct", "opp_prev_net_rating", "opp_prev_winpct",
        "prev_net_rating_diff", "prev_winpct_diff", "rest_diff", "home_team_b2b",
        # Home-built ridge-RAPM (multi-year aggregate over our stints)
        "rapm_lineup_impact", "opp_rapm_lineup_impact", "rapm_lineup_diff",
        "rapm_n_active", "opp_rapm_n_active",
        # Kalman filter team-strength latent state (C.16). State updated
        # post-game; pre-game lookup is leak-free.
        "kf_strength_team", "kf_strength_opp", "kf_strength_diff",
        "kf_uncertainty_team", "kf_uncertainty_opp", "kf_uncertainty_sum",
    ]


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--bootstrap", type=int, default=500,
                        help="bootstrap iterations for α 95% CI")
    args = parser.parse_args()

    print("building features...", file=sys.stderr)
    df, _ = build_dataframe()

    if not (DATA / "rapm_2025_26.parquet").exists() and not (DATA / "rapm.parquet").exists():
        raise SystemExit("RAPM file missing — run scripts/build_rapm.py first")
    df = add_rapm_lineup_features(df)

    df = add_pm_prices(df)
    df["game_id"] = df["game_id"].astype(str)
    df = df.dropna(subset=["pm_p", "won"]).copy()
    # Home-side only (Benter): one prediction per game, P(home wins). The
    # away-side decision is derived from 1 - p_home in run_window's bet loop.
    df = df[df["is_home"] == 1].copy()
    df["y"] = df["won"].astype(int)
    df["date_dt"] = pd.to_datetime(df["game_date"])
    df = df.sort_values("date_dt").reset_index(drop=True)
    market_col = "pm_p"

    # Drop is_home (now constant)
    features = [f for f in get_features(df, "rapm") if f != "is_home"]
    n = len(df)
    # Proportional 4-window walk-forward (rolling 10pp test slices over the
    # last 40% of the data). Replaces the old hardcoded windows that only
    # worked for n=526.
    windows = [
        (int(n * 0.55), int(n * 0.65), int(n * 0.75)),
        (int(n * 0.65), int(n * 0.75), int(n * 0.85)),
        (int(n * 0.75), int(n * 0.85), int(n * 0.95)),
        (int(n * 0.85), int(n * 0.95), n),
    ]
    print(f"rows: {n}  | feature-set=rapm  market=pm",
          file=sys.stderr)
    print(f"windows: {windows}", file=sys.stderr)

    print(f'\n{"W":<3} {"alpha":>7} {"a_lo":>7} {"a_hi":>8} '
          f'{"gamma":>5} {"gate":>4} {"mk_ll":>7} {"bl_ll":>7} '
          f'{"n_tr":>5} {"ret":>8} {"win%":>5}')
    print("-" * 90)

    rows = []
    all_trades = []
    for i, (t1, t2, t3) in enumerate(windows):
        r = run_window(df, features, market_col, t1, t2, t3,
                       n_bootstrap=args.bootstrap, seed=42 + i)
        rows.append(r)
        all_trades.extend(r["trades"])
        print(f'{i+1:<3} {r["alpha"]:>+7.3f} {r["alpha_lo"]:>+7.3f} '
              f'{r["alpha_hi"]:>+8.2f} {r["gamma"]:>5.2f} {r["gate"]:>4} '
              f'{r["ll_market"]:>7.4f} {r["ll_blend"]:>7.4f} '
              f'{r["n_trades"]:>5} {r["return"]:>+7.1f}% {r["win_rate"]:>5.1%}')

    print(f'\n=== Aggregate ===')
    print(f'  gates passing:        {sum(1 for r in rows if r["gate"]=="PASS")}/{len(rows)}')
    print(f'  mean α:               {np.mean([r["alpha"] for r in rows]):+.3f}')
    print(f'  mean Δ blend-market:  {np.mean([r["ll_blend"]-r["ll_market"] for r in rows]):+.4f}')
    print(f'  mean return/window:   {np.mean([r["return"] for r in rows]):+.1f}% '
          f'(σ={np.std([r["return"] for r in rows]):.1f}%)')
    if all_trades:
        rets = [t["pnl"] / t["stake"] for t in all_trades]
        sharpe = np.mean(rets) / np.std(rets) * np.sqrt(82) if np.std(rets) > 0 else 0
        total_pnl = sum(t["pnl"] for t in all_trades)
        total_stake = sum(t["stake"] for t in all_trades)
        print(f'  pooled trades:        {len(all_trades)}')
        print(f'  pooled pnl/$ staked:  {total_pnl/total_stake:+.4f}')
        print(f'  pooled Sharpe (×√82): {sharpe:.2f}')
        print(f'  pooled win rate:      {np.mean([t["won"] for t in all_trades]):.1%}')
    return 0


if __name__ == "__main__":
    sys.exit(main())
