"""Regime monitor — detect when the model's recent live behavior diverges
from training conditions.

The bleed pattern we want to catch ASAP (without waiting for n=50 of
settled bets):
  1. Daily refit producing pathological α/γ (γ<0, panel too small)
  2. Recent live PnL deeply below holdout's bootstrap floor
  3. Recent reliability degraded (ECE on last N settled >> training ECE)
  4. α/γ parameters drifting away from training values

When ANY signal trips, the monitor returns regime_ok=False with a
human-readable reason. Callers should:
  - predict_today: force PASS on all bets when not ok (or post a warning)
  - daily refresh: post a Discord alert
  - dashboard: surface a regime-health badge

The monitor reads only files (paper_trades.csv + artifact pkl). It does
NOT mutate state. It does NOT require network access.

Usage:
    from shared.regime_monitor import check_regime
    status = check_regime(sport="tennis", tour="atp")
    if not status["ok"]:
        # force PASS, alert operator, etc.

Sport configs are declared at the bottom — adding a new sport is
~10 lines of config.
"""
from __future__ import annotations
import json
import os
import pickle
from dataclasses import dataclass, asdict, field
from datetime import datetime, timezone, timedelta
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd

# ============================================================== sport configs

RESET_PATH = Path(os.environ.get("REGIME_RESET_PATH", "/opt/shared/regime_resets.json"))

@dataclass
class SportConfig:
    """Where to look up data for one sport's regime check."""
    sport: str
    paper_csv: str
    artifact_paths: dict[str, str]    # {variant_label: path}
    # Holdout reference values (from the training panel)
    holdout_ece: float                 # benchmark ECE we expect to maintain
    holdout_alpha_range: tuple[float, float]   # acceptable α range
    holdout_gamma_range: tuple[float, float]   # acceptable γ range
    # Tunable thresholds
    recent_window_days: int = 14       # how far back to read settled bets
    min_settled_for_check: int = 10    # below this, regime check returns
                                              # "insufficient_data" (not unhealthy)
    ece_warn_multiplier: float = 5.0   # ECE > 5× holdout → warn.
    # Bumped 2026-05-25 from 3.0 to 5.0 after initial deploy over-fired
    # on small-sample noise. 5× still catches catastrophic miscal (the
    # tennis gamma-wipe drove ECE to 10-20× holdout) but is loose
    # enough that ordinary bad-luck streaks don't trip it.
    parameter_drift_alpha: float = 0.5  # |Δα| > this → warn
    parameter_drift_gamma: float = 0.5  # |Δγ| > this → warn
    # Sport-specific data filters
    outcome_col: str = "outcome"
    ts_col: str = "logged_at"
    pred_col: str = "p_blend"           # canonical p_blend
    extra_filter: Optional[dict] = None  # e.g. {"variant": "D12"}


# Pre-registered configs. Edit here when sports onboard.
SPORTS: dict[str, SportConfig] = {
    "tennis-atp": SportConfig(
        sport="tennis-atp",
        paper_csv="/opt/paper-tennis/data/paper_trades.csv",
        artifact_paths={"production": "/opt/paper-tennis/data/historical/artifact_atp.pkl"},
        holdout_ece=0.0184,
        holdout_alpha_range=(0.10, 0.50),
        holdout_gamma_range=(0.50, 1.00),
        ts_col="predict_utc",
        pred_col="p_blend",
        outcome_col="outcome",
        extra_filter={"tour": "atp", "surface": "Clay"},
    ),
    "tennis-wta": SportConfig(
        sport="tennis-wta",
        paper_csv="/opt/paper-tennis/data/paper_trades.csv",
        artifact_paths={"production": "/opt/paper-tennis/data/historical/artifact_wta.pkl"},
        holdout_ece=0.0219,
        holdout_alpha_range=(0.10, 0.50),
        holdout_gamma_range=(0.50, 1.00),
        ts_col="predict_utc",
        pred_col="p_blend",
        outcome_col="outcome",
        extra_filter={"tour": "wta", "surface": "Clay"},
    ),
    "mlb-d12": SportConfig(
        sport="mlb-d12",
        paper_csv="/opt/paper-mlb/data/paper_trades.csv",
        artifact_paths={"production": "/opt/paper-mlb/data/historical/artifact_D12.pkl"},
        holdout_ece=0.0069,
        holdout_alpha_range=(0.60, 0.95),
        holdout_gamma_range=(0.15, 0.40),
        ts_col="logged_at",
        pred_col="p_blend_home",   # MLB is home-side
        outcome_col="outcome",
        extra_filter={"variant": "D12"},
    ),
    "mlb-d2": SportConfig(
        sport="mlb-d2",
        paper_csv="/opt/paper-mlb/data/paper_trades.csv",
        artifact_paths={"production": "/opt/paper-mlb/data/historical/artifact_D2.pkl"},
        holdout_ece=0.0069,
        holdout_alpha_range=(0.60, 0.95),
        holdout_gamma_range=(0.15, 0.40),
        ts_col="logged_at",
        pred_col="p_blend_home",
        outcome_col="outcome",
        extra_filter={"variant": "D2"},
    ),
}

EPS = 1e-9


def _reset_after_ts(sport: str) -> pd.Timestamp | None:
    """Optional operator reset timestamp for regime checks.

    Used when production policy changes intentionally retire prior paper/live
    rows. The reset file is a simple JSON object:
        {"tennis-wta": "2026-06-03T08:30:00+00:00"}
    """
    try:
        if not RESET_PATH.exists():
            return None
        raw = json.loads(RESET_PATH.read_text())
        ts = raw.get(sport)
        if not ts:
            return None
        return pd.to_datetime(ts, utc=True, errors="coerce")
    except Exception:
        return None


# ============================================================== probes
def _read_recent_settled(cfg: SportConfig) -> pd.DataFrame:
    """Recent settled bets filtered to the sport's slice.

    Robust to corrupt rows (mismatched col counts). If the CSV cannot be
    read cleanly we attempt skipping bad lines and emit a warning. We
    NEVER swallow a tokenize error silently — silent fail here once
    allowed 5 D12 BETs through the regime gate (2026-05-26)."""
    p = Path(cfg.paper_csv)
    if not p.exists():
        return pd.DataFrame()
    try:
        df = pd.read_csv(p)
    except pd.errors.ParserError as exc:
        # Fallback: skip malformed rows but surface a loud warning so
        # the caller can decide whether to trust the result.
        import sys
        print(f"  ⚠ regime_monitor: CSV parse error in {p} ({exc}); "
              f"falling back to on_bad_lines='skip'", file=sys.stderr)
        df = pd.read_csv(p, on_bad_lines="skip", engine="python")
    # Filter to actual BETs only — settle_paper sets outcome=W/L on PASS
    # rows too (for analytics), but those rows have no real bet side, so
    # their "bet-side prediction" is the home-side default and pollutes
    # the calibration bias. Added 2026-05-26 — was causing D2 to look
    # like bias=-0.22 (unfavorable) when actual BET bias was +0.05
    # (favorable). All sports' paper_trades.csv use stake>0 as the
    # canonical "did we bet" signal.
    if "stake" in df.columns:
        df = df[pd.to_numeric(df["stake"], errors="coerce") > 0]
    df[cfg.outcome_col] = df.get(cfg.outcome_col, "").fillna("").astype(str)
    df = df[df[cfg.outcome_col].isin(["W", "L"])]
    df[cfg.ts_col] = pd.to_datetime(df[cfg.ts_col], utc=True, errors="coerce")
    cutoff = pd.Timestamp.now("UTC") - pd.Timedelta(days=cfg.recent_window_days)
    df = df[df[cfg.ts_col] >= cutoff]
    reset_ts = _reset_after_ts(cfg.sport)
    if reset_ts is not None and not pd.isna(reset_ts):
        df = df[df[cfg.ts_col] >= reset_ts]
    if cfg.extra_filter:
        for k, v in cfg.extra_filter.items():
            if k in df.columns:
                df = df[df[k] == v]
    return df


def _load_artifact(path: str) -> dict | None:
    p = Path(path)
    if not p.exists():
        return None
    try:
        with p.open("rb") as f:
            return pickle.load(f)
    except Exception as exc:
        # Sidecar fallback for catboost-pickle-without-import case
        meta = p.with_suffix(".meta.json")
        if meta.exists():
            try:
                return json.loads(meta.read_text())
            except Exception:
                pass
        return None


def _ece(y: np.ndarray, p: np.ndarray, n_bins: int = 10) -> float:
    if len(y) < 5:
        return float("nan")
    y = np.asarray(y); p = np.clip(np.asarray(p), 0, 1)
    edges = np.linspace(0, 1, n_bins + 1)
    total = len(y); ece_val = 0.0
    for i in range(n_bins):
        lo = edges[i]; hi = edges[i + 1]
        mask = ((p >= lo) & (p < hi)) if i < n_bins - 1 else ((p >= lo) & (p <= hi))
        n = int(mask.sum())
        if n == 0: continue
        ece_val += (n / total) * abs(y[mask].mean() - p[mask].mean())
    return float(ece_val)


def _bet_side_won(row: pd.Series, cfg: SportConfig) -> Optional[bool]:
    """Did the BET side actually win? Needs to handle the home/away
    and p1/p2 sport conventions."""
    side = str(row.get("side", "")).lower()
    out = str(row.get(cfg.outcome_col, ""))
    if out not in ("W", "L"):
        return None
    return out == "W"


def _bet_side_pred(row: pd.Series, cfg: SportConfig) -> Optional[float]:
    """Model's prob on the BET side."""
    side = str(row.get("side", "")).lower()
    p_canon = row.get(cfg.pred_col)
    if p_canon is None or (isinstance(p_canon, float) and np.isnan(p_canon)):
        return None
    p_canon = float(p_canon)
    # MLB: p_blend_home — bet side is "home" or "away"
    # Tennis: p_blend (canonical p1) — bet side is "p1" or "p2"
    if side in ("home", "p1"):
        return p_canon
    if side in ("away", "p2"):
        return 1.0 - p_canon
    return p_canon


# ============================================================== probes (signals)
def _probe_artifact_health(cfg: SportConfig) -> dict:
    """Check the production artifact's α/γ are within sane ranges."""
    results = {}
    for label, path in cfg.artifact_paths.items():
        art = _load_artifact(path)
        if not art:
            results[label] = {"ok": False, "reason": "artifact_unloadable"}
            continue
        a = float(art.get("alpha", float("nan")))
        g = float(art.get("gamma", float("nan")))
        a_lo, a_hi = cfg.holdout_alpha_range
        g_lo, g_hi = cfg.holdout_gamma_range
        reasons = []
        if not (a_lo <= a <= a_hi):
            reasons.append(f"α={a:+.3f} outside expected [{a_lo:+.2f}, {a_hi:+.2f}]")
        if not (g_lo <= g <= g_hi):
            reasons.append(f"γ={g:+.3f} outside expected [{g_lo:+.2f}, {g_hi:+.2f}]")
        if g < 0:
            reasons.append(f"γ<0 (market signal inversion)")
        # Optional bootstrap CI check if available
        a_ci = art.get("alpha_ci")
        if a_ci and isinstance(a_ci, (list, tuple)) and len(a_ci) >= 2:
            ci_w = float(a_ci[1]) - float(a_ci[0])
            if ci_w > 2.0:
                reasons.append(f"α CI width {ci_w:.2f} > 2.0 (unstable fit)")
        results[label] = {
            "ok": not reasons, "reason": "; ".join(reasons) if reasons else "ok",
            "alpha": a, "gamma": g, "alpha_ci": a_ci,
        }
    return results


def _probe_recent_calibration(cfg: SportConfig) -> dict:
    """ECE on the rolling window."""
    df = _read_recent_settled(cfg)
    if len(df) < cfg.min_settled_for_check:
        return {"ok": True, "reason": "insufficient_data",
                      "n": len(df), "min_required": cfg.min_settled_for_check}
    # Compute bet-side prob + outcome per row
    preds = []
    wons = []
    for _, r in df.iterrows():
        pp = _bet_side_pred(r, cfg)
        ww = _bet_side_won(r, cfg)
        if pp is None or ww is None: continue
        preds.append(pp); wons.append(int(ww))
    if not preds:
        return {"ok": True, "reason": "no_usable_rows", "n": 0}
    arr_pred = np.array(preds)
    arr_won = np.array(wons)
    recent_ece = _ece(arr_won, arr_pred, n_bins=5)
    threshold = cfg.holdout_ece * cfg.ece_warn_multiplier
    # Signed bias = actual_hit_rate - expected_rate
    # Positive bias = model is UNDER-confident (winning more than predicted);
    # Negative bias = model is OVER-confident (losing more than predicted).
    # ECE-only gating would suppress BOTH directions equally, but only the
    # OVER-confident direction loses money. So: gate fires ONLY when
    # ECE > threshold AND bias is meaningfully negative.
    # Added 2026-05-26 after finding D2 was being gated for favorable
    # miscalibration (52.5% hit vs 47.8% expected on n=61 BETs in 14d).
    # See feedback-d12-ensemble-overtilts-vs-d2 + the parent investigation.
    bias = float(arr_won.mean() - arr_pred.mean())
    BIAS_TOL = 0.02   # within 2pp = "calibrated direction, just noisy"
    is_ece_high = (not np.isnan(recent_ece)) and recent_ece > threshold
    is_favorable = bias >= -BIAS_TOL   # at or above expected → no gate
    ok = (not is_ece_high) or is_favorable
    if is_ece_high and is_favorable:
        reason = (f"recent ECE {recent_ece:.4f} > {threshold:.4f} but bias "
                  f"{bias:+.3f} is favorable (informational only)")
    elif is_ece_high:
        reason = (f"recent ECE {recent_ece:.4f} > {threshold:.4f} "
                  f"AND bias {bias:+.3f} unfavorable "
                  f"(holdout × {cfg.ece_warn_multiplier})")
    else:
        reason = "ok"
    return {
        "ok": ok, "n": len(preds),
        "recent_ece": recent_ece,
        "holdout_ece": cfg.holdout_ece,
        "threshold": threshold,
        "bias": bias,
        "is_favorable": is_favorable,
        "reason": reason,
    }


def _probe_recent_pnl(cfg: SportConfig) -> dict:
    """Compare recent PnL/$ to a bootstrap floor.

    Bootstrap floor: simulate breakeven outcomes on the same fills
    (true p_win = fill). If actual PnL is below the bootstrap 1st
    percentile of that distribution, signal regime warning."""
    df = _read_recent_settled(cfg)
    if len(df) < cfg.min_settled_for_check:
        return {"ok": True, "reason": "insufficient_data", "n": len(df)}
    if "stake" not in df.columns or "pnl" not in df.columns:
        return {"ok": True, "reason": "missing_stake_or_pnl", "n": len(df)}
    df["stake"] = pd.to_numeric(df["stake"], errors="coerce")
    df["pnl"] = pd.to_numeric(df["pnl"], errors="coerce")
    df = df.dropna(subset=["stake", "pnl"])
    df = df[df["stake"] > 0]
    if not len(df):
        return {"ok": True, "reason": "no_staked_rows"}
    stake_total = df["stake"].sum()
    pnl_total = df["pnl"].sum()
    realized_ppd = pnl_total / stake_total
    # Bootstrap: 1000 sims of breakeven outcomes
    n = len(df)
    fills = pd.to_numeric(df.get("fill", 0.5), errors="coerce").fillna(0.5).clip(0.02, 0.98).values
    stakes = df["stake"].values
    rng = np.random.default_rng(42)
    sims = np.empty(1000)
    for i in range(1000):
        u = rng.random(n)
        won = u < fills   # breakeven outcomes
        per_bet = np.where(won, stakes * (1 - fills) / fills, -stakes)
        sims[i] = per_bet.sum() / stakes.sum()
    p1 = float(np.percentile(sims, 1))
    ok = realized_ppd >= p1
    return {
        "ok": ok, "n": n,
        "realized_ppd": realized_ppd,
        "bootstrap_1pct_floor": p1,
        "reason": ("ok" if ok else
                       f"realized PnL/$ {realized_ppd*100:+.1f}% "
                       f"< 1st pct floor {p1*100:+.1f}%"),
    }


# ============================================================== main API
def check_regime(sport_key: str) -> dict:
    """Run all probes for a sport. Returns dict with:
      - ok: bool
      - probes: dict of probe_name → {ok, reason, ...}
      - summary: human-readable one-liner
    """
    cfg = SPORTS.get(sport_key)
    if cfg is None:
        return {"ok": True, "sport": sport_key,
                      "summary": f"unknown sport {sport_key!r}",
                      "probes": {}}

    probes = {
        "artifact_health": _probe_artifact_health(cfg),
        "recent_calibration": _probe_recent_calibration(cfg),
        "recent_pnl": _probe_recent_pnl(cfg),
    }

    # Roll up
    art_ok = all(v["ok"] for v in probes["artifact_health"].values())
    cal_ok = probes["recent_calibration"]["ok"]
    pnl_ok = probes["recent_pnl"]["ok"]
    overall = art_ok and cal_ok and pnl_ok

    reasons = []
    if not art_ok:
        for label, v in probes["artifact_health"].items():
            if not v["ok"]:
                reasons.append(f"artifact[{label}]: {v['reason']}")
    if not cal_ok:
        reasons.append(f"recent_cal: {probes['recent_calibration']['reason']}")
    if not pnl_ok:
        reasons.append(f"recent_pnl: {probes['recent_pnl']['reason']}")

    warmup_reasons = []
    if overall:
        for probe_name in ("recent_calibration", "recent_pnl"):
            probe = probes.get(probe_name, {})
            reason = str(probe.get("reason", ""))
            if reason in {"insufficient_data", "no_usable_rows",
                          "no_staked_rows", "missing_stake_or_pnl"}:
                n = probe.get("n")
                min_required = probe.get("min_required")
                if min_required is not None:
                    warmup_reasons.append(
                        f"{probe_name}:{reason} n={n}/{min_required}")
                elif n is not None:
                    warmup_reasons.append(f"{probe_name}:{reason} n={n}")
                else:
                    warmup_reasons.append(f"{probe_name}:{reason}")

    state = "warn"
    summary = "; ".join(reasons)
    if overall:
        if warmup_reasons:
            state = "warmup"
            summary = "warmup: " + "; ".join(warmup_reasons)
        else:
            state = "ok"
            summary = "ok"

    return {
        "ok": overall,
        "state": state,
        "sport": sport_key,
        "summary": summary,
        "probes": probes,
        "checked_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }


def check_all() -> dict[str, dict]:
    return {k: check_regime(k) for k in SPORTS}


if __name__ == "__main__":
    import sys
    sport = sys.argv[1] if len(sys.argv) > 1 else None
    results = {sport: check_regime(sport)} if sport else check_all()
    for k, r in results.items():
        badge = ("… WARMUP" if r.get("state") == "warmup"
                 else ("✓ OK" if r["ok"] else "⚠ WARN"))
        print(f"\n{badge}  {k}")
        print(f"  summary: {r['summary']}")
        for probe_name, probe in r.get("probes", {}).items():
            if isinstance(probe, dict) and "ok" not in probe:
                # nested (artifact_health has per-variant)
                for sub_label, sub in probe.items():
                    badge_p = "  ✓" if sub.get("ok") else "  ⚠"
                    print(f"  {badge_p} {probe_name}/{sub_label}: {sub.get('reason')}")
            else:
                badge_p = "  ✓" if probe.get("ok") else "  ⚠"
                print(f"  {badge_p} {probe_name}: {probe.get('reason')}")
