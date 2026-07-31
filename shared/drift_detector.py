#!/usr/bin/env python3
"""Page-Hinkley drift detector for cross-sport paper-trade pipelines.

The Page-Hinkley (PH) test is a sequential change-detection algorithm.
Given a stream of residuals (here: predicted_p - actual_outcome for
each settled bet), it tracks a cumulative sum:

  m_T = Σ_{t=1..T} (x_t − x̄ − δ)
  v_T = min(m_1, m_2, ..., m_T)
  alert when (m_T − v_T) > λ

x_t = (1 − won_t) − p_blend_t   for a bet on team_a (or 1 − …)
  i.e., the *signed error* of the model's predicted win probability.
  When the model is well-calibrated, E[x] = 0.

We run TWO PH passes:
  - upper (detects: model OVER-predicts win prob → losses pile up)
  - lower (detects: model UNDER-predicts → wins pile up beyond expected)

A drift alert is fired when EITHER crosses λ. The detector reports
the bet index (and date) where the drift first triggered.

Per-sport residual extraction handles the schema differences:
  - mlb/nba: outcome ∈ {W, L}, p_blend column, side ∈ {home, away}
  - wnba:    won ∈ {0, 1}, p_blend_home, side ∈ {home, away}
  - tennis:  outcome ∈ {W, L}, p_blend, side ∈ {p1, p2}
  - lol:     won ∈ {0, 1}, p_blend (p_a), side ∈ {team_a, team_b}

Default parameters (tunable per sport via env):
  delta = 0.005   (per-bet noise tolerance; below this is "no drift")
  lambda = 0.20   (alert threshold on PH statistic)

These defaults assume ~30 bets to trigger on a sustained -10pp
miscalibration. Tune via backtest once each sport has 50+ settled bets.

Run:
    python3 shared/drift_detector.py
    python3 shared/drift_detector.py --no-discord    # CI / dry-run
    python3 shared/drift_detector.py --delta 0.01 --lambda 0.5
"""
from __future__ import annotations

import argparse
import os
import sys
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import requests


PASS_GREEN = 0x2ECC71
WARN_YELLOW = 0xF39C12
FAIL_RED = 0xE74C3C

# Defaults tuned for binary win/loss residuals with high per-bet variance.
# For residuals (p_bet - won) where won ∈ {0, 1} and p ∈ [0.1, 0.9]:
#   - per-bet variance ≈ p(1-p) ≈ 0.16-0.25
#   - to avoid triggering on ~50-100 bet binomial streaks, λ must be
#     a couple of standard deviations above the natural random-walk
#     amplitude: √(N × σ²) ≈ √(50 × 0.25) ≈ 3.5
#   - λ = 2.0 gives ~30-bet sensitivity at ~3σ; tune higher for less
#     sensitivity / lower FPR
DEFAULT_DELTA = 0.05
DEFAULT_LAMBDA = 2.0
MIN_BETS_FOR_DETECTION = 10   # below this, no drift signal possible

MLB_ROOT = Path(os.environ.get("MLB_ROOT", "/opt/paper-mlb"))
NBA_ROOT = Path(os.environ.get("NBA_ROOT", "/opt/paper-rapm"))
WNBA_ROOT = Path(os.environ.get("WNBA_ROOT", "/opt/paper-wnba"))
TENNIS_ROOT = Path(os.environ.get("TENNIS_ROOT", "/opt/paper-tennis"))
LOL_ROOT = Path(os.environ.get("LOL_ROOT", "/opt/paper-lol"))


@dataclass
class DriftResult:
    sport: str
    n_bets: int
    n_settled: int
    drift_detected: bool
    direction: str | None      # "model OVER-predicts" / "model UNDER-predicts"
    bet_index_when_triggered: int | None
    date_when_triggered: str | None
    cumulative_residual: float
    max_ph_statistic: float
    threshold: float


def page_hinkley(residuals: np.ndarray, delta: float, lam: float,
                  direction: str = "upper",
                  mu_0: float = 0.0) -> tuple[bool, int | None, float]:
    """Run a single-sided Page-Hinkley test on `residuals`.

    Reference value μ_0 = 0 (well-calibrated residuals have mean 0).
    The PH statistic is the cumulative drift from this reference, minus
    a per-step tolerance δ to absorb noise.

    Algorithm (per Page 1954 / Hinkley 1971):
      U_t = Σ_{i≤t} (x_i − μ_0 − δ)
      m_t = min(U_1, U_2, ..., U_t)
      alert when (U_t − m_t) > λ
    """
    if direction == "lower":
        residuals = -residuals
    if len(residuals) == 0:
        return False, None, 0.0
    U_t = 0.0          # cumulative shifted sum against fixed μ_0
    m_t = 0.0          # running minimum of U
    max_diff = 0.0
    trigger_idx = None
    for i, r in enumerate(residuals):
        U_t += (r - mu_0 - delta)
        if U_t < m_t:
            m_t = U_t
        diff = U_t - m_t
        if diff > max_diff:
            max_diff = diff
        if diff > lam and trigger_idx is None:
            trigger_idx = i
    alert = trigger_idx is not None
    return alert, trigger_idx, max_diff


def _residuals_for_sport(sport: str, csv: Path) -> tuple[np.ndarray, pd.DataFrame]:
    """Extract per-bet residuals from each sport's paper_trades.csv.

    Residual = predicted_win_prob - actual_win (1 if won, 0 if lost).
    Positive residual = model predicted higher win prob than reality
    → "model OVER-predicts" the betting side.

    Returns (residuals_array, dataframe_of_bets_used).
    """
    if not csv.exists():
        return np.array([]), pd.DataFrame()
    df = pd.read_csv(csv)

    if sport in ("mlb", "nba", "tennis", "atp", "wta"):
        if "outcome" not in df.columns or "decision" not in df.columns:
            return np.array([]), pd.DataFrame()
        # atp/wta: filter the shared tennis CSV down to one tour
        if sport in ("atp", "wta") and "tour" in df.columns:
            df = df[df["tour"].astype(str).str.lower() == sport].copy()
        # Settled BET rows only
        bets = df[(df["decision"] == "BET")
                    & df["outcome"].isin(["W", "L"])].copy()
        if "p_blend" not in bets.columns:
            return np.array([]), pd.DataFrame()
        bets["won"] = (bets["outcome"] == "W").astype(int)
        # We bet on `side`; predicted p is for canonical-A or home.
        # Convert to "model's predicted p for the team we bet on".
        if sport in ("mlb", "nba"):
            # side ∈ {home, away}; p_blend is p_home
            bets["p_blend_bet_side"] = bets.apply(
                lambda r: float(r["p_blend"]) if r["side"] == "home"
                else 1 - float(r["p_blend"]), axis=1)
        else:  # tennis / atp / wta
            bets["p_blend_bet_side"] = bets.apply(
                lambda r: float(r["p_blend"]) if r["side"] == "p1"
                else 1 - float(r["p_blend"]), axis=1)
        # Residual: p (model predicted bet wins) - actual (1 if won)
        residuals = (bets["p_blend_bet_side"] - bets["won"]).to_numpy()
        return residuals, bets

    if sport == "wnba":
        if "won" not in df.columns:
            return np.array([]), pd.DataFrame()
        bets = df[(df["decision"] == "BET") & df["won"].notna()].copy()
        if "p_blend_home" not in bets.columns:
            return np.array([]), pd.DataFrame()
        bets["p_blend_bet_side"] = bets.apply(
            lambda r: float(r["p_blend_home"]) if r["side"] == "home"
            else 1 - float(r["p_blend_home"]), axis=1)
        residuals = (bets["p_blend_bet_side"] - bets["won"].astype(int)).to_numpy()
        return residuals, bets

    if sport == "lol":
        if "won" not in df.columns or "bet" not in df.columns:
            return np.array([]), pd.DataFrame()
        bets = df[(df["bet"] == 1) & df["won"].notna()].copy()
        if "p_blend" not in bets.columns:
            return np.array([]), pd.DataFrame()
        bets["p_blend_bet_side"] = bets.apply(
            lambda r: float(r["p_blend"]) if r["side"] == "team_a"
            else 1 - float(r["p_blend"]), axis=1)
        residuals = (bets["p_blend_bet_side"] - bets["won"].astype(int)).to_numpy()
        return residuals, bets

    return np.array([]), pd.DataFrame()


def detect_drift_for_sport(sport: str, csv: Path, delta: float,
                              lam: float) -> DriftResult:
    residuals, bets = _residuals_for_sport(sport, csv)
    n_total = 0
    if csv.exists():
        df = pd.read_csv(csv)
        # n_bets here means "tagged as bet=1 / decision=BET"
        if "bet" in df.columns:
            n_total = int(df["bet"].fillna(0).astype(int).sum())
        elif "decision" in df.columns:
            n_total = int((df["decision"] == "BET").sum())
    n_settled = len(residuals)
    if n_settled < MIN_BETS_FOR_DETECTION:
        return DriftResult(
            sport=sport, n_bets=n_total, n_settled=n_settled,
            drift_detected=False, direction=None,
            bet_index_when_triggered=None, date_when_triggered=None,
            cumulative_residual=float(np.nansum(residuals)) if n_settled else 0,
            max_ph_statistic=0.0, threshold=lam,
        )

    # Run BOTH directions
    upper_alert, upper_idx, upper_max = page_hinkley(
        residuals, delta, lam, direction="upper")
    lower_alert, lower_idx, lower_max = page_hinkley(
        residuals, delta, lam, direction="lower")

    if upper_alert and lower_alert:
        # Pick the one that triggered first
        if (upper_idx or 1e9) < (lower_idx or 1e9):
            direction = "model OVER-predicts win prob (losses piling up)"
            idx = upper_idx; mx = upper_max
        else:
            direction = "model UNDER-predicts win prob (wins piling up)"
            idx = lower_idx; mx = lower_max
    elif upper_alert:
        direction = "model OVER-predicts win prob (losses piling up)"
        idx = upper_idx; mx = upper_max
    elif lower_alert:
        direction = "model UNDER-predicts win prob (wins piling up)"
        idx = lower_idx; mx = lower_max
    else:
        direction = None
        idx = None
        mx = max(upper_max, lower_max)

    # Date when triggered
    date_str = None
    if idx is not None and len(bets) > idx:
        bet_row = bets.iloc[idx]
        for date_col in ("decision_at_utc", "game_date", "match_date", "tip_utc"):
            if date_col in bet_row.index and pd.notna(bet_row[date_col]):
                date_str = str(bet_row[date_col])[:10]
                break

    return DriftResult(
        sport=sport, n_bets=n_total, n_settled=n_settled,
        drift_detected=(upper_alert or lower_alert),
        direction=direction,
        bet_index_when_triggered=idx,
        date_when_triggered=date_str,
        cumulative_residual=float(np.sum(residuals)),
        max_ph_statistic=mx, threshold=lam,
    )


def collect_all(delta: float, lam: float) -> dict[str, DriftResult]:
    return {
        "mlb": detect_drift_for_sport(
            "mlb", MLB_ROOT / "data" / "paper_trades.csv", delta, lam),
        "nba": detect_drift_for_sport(
            "nba", NBA_ROOT / "data" / "paper_trades.csv", delta, lam),
        "wnba": detect_drift_for_sport(
            "wnba", WNBA_ROOT / "data" / "paper_trades.csv", delta, lam),
        "tennis": detect_drift_for_sport(
            "tennis", TENNIS_ROOT / "data" / "paper_trades.csv", delta, lam),
        "lol": detect_drift_for_sport(
            "lol", LOL_ROOT / "data" / "paper_trades.csv", delta, lam),
    }


def format_row(d: DriftResult) -> str:
    if d.n_settled < MIN_BETS_FOR_DETECTION:
        return (f"`n_settled={d.n_settled}` — too few bets "
                f"(need ≥{MIN_BETS_FOR_DETECTION})")
    if d.drift_detected:
        return (f"⚠️ DRIFT: {d.direction}\n"
                f"  triggered at bet #{d.bet_index_when_triggered + 1}/"
                f"{d.n_settled} ({d.date_when_triggered})  "
                f"PH={d.max_ph_statistic:.3f} > λ={d.threshold:.2f}")
    return (f"✅ no drift  (PH max={d.max_ph_statistic:.3f} / "
            f"λ={d.threshold:.2f}, n_settled={d.n_settled})")


def build_embed(results: dict[str, DriftResult],
                  delta: float, lam: float) -> dict:
    any_drift = any(r.drift_detected for r in results.values())
    color = FAIL_RED if any_drift else PASS_GREEN
    emoji = "⚠️" if any_drift else "✅"
    title = f"{emoji} Drift detector (PH δ={delta:.3f} λ={lam:.2f})"
    fields = []
    for sport, r in results.items():
        fields.append({
            "name": sport,
            "value": format_row(r),
            "inline": False,
        })
    return {
        "title": title,
        "color": color,
        "fields": fields,
        "footer": {"text": datetime.now(timezone.utc).strftime(
            "%Y-%m-%d %H:%M UTC")},
    }


def discord_post(embed: dict) -> None:
    webhook = (os.environ.get("DRIFT_DISCORD_WEBHOOK")
                or os.environ.get("PERF_DISCORD_WEBHOOK")
                or os.environ.get("HEALTH_DISCORD_WEBHOOK")
                or os.environ.get("MLB_DISCORD_WEBHOOK")
                or "")
    if not webhook:
        print("[discord] no webhook configured", file=sys.stderr)
        return
    prefix = os.environ.get("DRIFT_DISCORD_PREFIX", "[drift]")
    body = {"content": prefix, "embeds": [embed]}
    try:
        r = requests.post(webhook, json=body, timeout=10)
        if not r.ok:
            print(f"[discord] {r.status_code}: {r.text[:300]}",
                  file=sys.stderr)
    except Exception as exc:
        print(f"[discord] post failed: {exc}", file=sys.stderr)


def load_env() -> None:
    for env_path in (MLB_ROOT / ".env", NBA_ROOT / ".env",
                       WNBA_ROOT / ".env", TENNIS_ROOT / ".env",
                       LOL_ROOT / ".env"):
        if env_path.exists():
            for line in env_path.read_text().splitlines():
                line = line.strip()
                if not line or line.startswith("#") or "=" not in line:
                    continue
                k, v = line.split("=", 1)
                os.environ.setdefault(k.strip(), v.strip())


def main() -> int:
    load_env()
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--delta", type=float, default=DEFAULT_DELTA,
                    help=f"per-bet noise tolerance (default {DEFAULT_DELTA})")
    ap.add_argument("--lambda", "--threshold", type=float,
                    dest="lam", default=DEFAULT_LAMBDA,
                    help=f"PH alert threshold (default {DEFAULT_LAMBDA})")
    ap.add_argument("--no-discord", action="store_true")
    ap.add_argument("--only", default=None,
                    help="comma-separated sport names (e.g. lol,tennis)")
    args = ap.parse_args()

    results = collect_all(args.delta, args.lam)
    if args.only:
        wanted = set(s.strip() for s in args.only.split(","))
        results = {k: v for k, v in results.items() if k in wanted}

    print(f"=== Drift detector (δ={args.delta} λ={args.lam}) "
          f"@ {datetime.now(timezone.utc).isoformat()} ===")
    for sport, r in results.items():
        print(f"  {sport:<7s}  {format_row(r)}")

    n_drift = sum(1 for r in results.values() if r.drift_detected)
    print(f"\n=== {n_drift} sport(s) with drift detected ===")

    if not args.no_discord:
        discord_post(build_embed(results, args.delta, args.lam))

    return 0


if __name__ == "__main__":
    sys.exit(main())
