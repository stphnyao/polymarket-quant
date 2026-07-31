"""Calibration diagnostics — reusable across all sports.

Provides:
  * reliability_curve  — equal-frequency or equal-width binned predicted vs
                         actual hit rate per bin
  * brier_decomp       — Murphy decomposition: Brier = Rel − Res + Unc
  * ece, mce            — Expected / Maximum Calibration Error
  * tail_ece            — ECE conditioned on p ≥ threshold (where over-
                         confidence concentrates)
  * bootstrap_metric    — bootstrap CI on any (y, p) → scalar metric
  * log_loss_per_row    — per-row log loss vector (for paired bootstrap)
  * compute_gates       — runs the full gate table (see callable docstring)

All metrics operate on y ∈ {0, 1} and p ∈ (0, 1). Functions clip
extreme p values to EPS / 1−EPS internally.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from typing import Callable

EPS = 1e-9


# ---------------------------------------------------------------- core
def reliability_curve(y: np.ndarray, p: np.ndarray,
                                  n_bins: int = 10,
                                  strategy: str = "uniform") -> pd.DataFrame:
    """Reliability table: predicted vs actual hit rate per bin.

    strategy = 'uniform' → equal-width [0, 0.1, 0.2, ...]
    strategy = 'quantile' → equal-frequency (≈ n/n_bins per bin)
    """
    y = np.asarray(y); p = np.clip(np.asarray(p), 0, 1)
    if strategy == "uniform":
        edges = np.linspace(0, 1, n_bins + 1)
    else:
        edges = np.unique(np.quantile(p, np.linspace(0, 1, n_bins + 1)))
    rows = []
    for i in range(len(edges) - 1):
        lo = edges[i]; hi = edges[i + 1]
        # Right-edge inclusive on last bin
        mask = (p >= lo) & (p < hi) if i < len(edges) - 2 else (p >= lo) & (p <= hi)
        n = int(mask.sum())
        if n == 0:
            rows.append({"bin_lo": lo, "bin_hi": hi, "n": 0,
                                "pred_avg": np.nan, "actual": np.nan,
                                "gap": np.nan, "abs_gap": 0.0})
            continue
        pa = float(p[mask].mean())
        ar = float(y[mask].mean())
        rows.append({"bin_lo": lo, "bin_hi": hi, "n": n,
                            "pred_avg": pa, "actual": ar,
                            "gap": ar - pa, "abs_gap": abs(ar - pa)})
    return pd.DataFrame(rows)


def ece(y: np.ndarray, p: np.ndarray, n_bins: int = 10,
            strategy: str = "uniform") -> float:
    """Expected Calibration Error — bin-size-weighted mean |pred − actual|."""
    rd = reliability_curve(y, p, n_bins=n_bins, strategy=strategy)
    rd = rd[rd["n"] > 0]
    if not len(rd):
        return float("nan")
    w = rd["n"] / rd["n"].sum()
    return float((rd["abs_gap"] * w).sum())


def mce(y: np.ndarray, p: np.ndarray, n_bins: int = 10,
            strategy: str = "uniform") -> float:
    """Maximum Calibration Error — worst-case |pred − actual| across bins
    with non-trivial n."""
    rd = reliability_curve(y, p, n_bins=n_bins, strategy=strategy)
    rd = rd[rd["n"] >= 5]   # require at least 5 obs to count
    if not len(rd):
        return float("nan")
    return float(rd["abs_gap"].max())


def tail_ece(y: np.ndarray, p: np.ndarray, threshold: float = 0.70,
                  side: str = "upper", n_bins: int = 4) -> float:
    """ECE conditional on p ≥ threshold (upper tail — over-confidence) or
    p ≤ 1−threshold (lower tail — under-confidence on dogs).

    Returns NaN if fewer than 10 obs in the tail (statistically unreliable)."""
    y = np.asarray(y); p = np.asarray(p)
    if side == "upper":
        mask = p >= threshold
    else:
        mask = p <= (1.0 - threshold)
    if mask.sum() < 10:
        return float("nan")
    return ece(y[mask], p[mask], n_bins=n_bins, strategy="uniform")


def brier_decomp(y: np.ndarray, p: np.ndarray,
                          n_bins: int = 10) -> dict[str, float]:
    """Murphy's Brier decomposition.

      Brier = Reliability − Resolution + Uncertainty

    Where:
      Reliability = Σ (n_b / N) (pred_b − actual_b)²    [lower = better]
      Resolution  = Σ (n_b / N) (actual_b − overall_rate)²  [higher = better]
      Uncertainty = overall_rate × (1 − overall_rate)   [constant for sample]
    """
    y = np.asarray(y).astype(float)
    p = np.clip(np.asarray(p), EPS, 1 - EPS)
    overall = y.mean()
    brier = float(((p - y) ** 2).mean())
    rd = reliability_curve(y, p, n_bins=n_bins, strategy="uniform")
    rd = rd[rd["n"] > 0]
    N = rd["n"].sum()
    reliability = float(((rd["pred_avg"] - rd["actual"]) ** 2
                                  * rd["n"] / N).sum())
    resolution = float(((rd["actual"] - overall) ** 2
                                  * rd["n"] / N).sum())
    uncertainty = float(overall * (1 - overall))
    return {
        "brier": brier,
        "reliability": reliability,
        "resolution": resolution,
        "uncertainty": uncertainty,
        # Sanity: brier ≈ reliability − resolution + uncertainty
        "decomp_residual": brier - (reliability - resolution + uncertainty),
    }


def log_loss_per_row(y: np.ndarray, p: np.ndarray) -> np.ndarray:
    """Per-row log loss — useful for paired bootstrap on Δ-LL."""
    y = np.asarray(y); p = np.clip(np.asarray(p), EPS, 1 - EPS)
    return -(y * np.log(p) + (1 - y) * np.log(1 - p))


# ---------------------------------------------------------------- bootstrap
def bootstrap_metric(y: np.ndarray, p: np.ndarray,
                                metric_fn: Callable[[np.ndarray, np.ndarray], float],
                                n_boot: int = 2000,
                                seed: int = 42) -> dict[str, float]:
    """Bootstrap CI for an arbitrary metric.

    metric_fn signature: (y_sample, p_sample) → float
    Returns {mean, lo (2.5%), hi (97.5%)}."""
    y = np.asarray(y); p = np.asarray(p)
    n = len(y)
    rng = np.random.default_rng(seed)
    samples = np.zeros(n_boot)
    for i in range(n_boot):
        idx = rng.integers(0, n, n)
        try:
            samples[i] = metric_fn(y[idx], p[idx])
        except Exception:
            samples[i] = np.nan
    samples = samples[~np.isnan(samples)]
    return {
        "mean": float(samples.mean()),
        "lo": float(np.percentile(samples, 2.5)),
        "hi": float(np.percentile(samples, 97.5)),
    }


def paired_bootstrap_delta(y: np.ndarray,
                                       p_a: np.ndarray, p_b: np.ndarray,
                                       metric_fn: Callable[[np.ndarray, np.ndarray], float],
                                       n_boot: int = 2000,
                                       seed: int = 42) -> dict[str, float]:
    """Paired bootstrap on Δ = metric_fn(y, p_b) − metric_fn(y, p_a).

    Critical that the resampling uses the SAME indices for both predictions
    so paired comparison preserves correlations.

    Returns {mean, lo (2.5%), hi (97.5%), p_b_wins} where p_b_wins is the
    fraction of bootstrap samples where p_b's metric was BETTER (lower).
    """
    y = np.asarray(y); p_a = np.asarray(p_a); p_b = np.asarray(p_b)
    n = len(y)
    rng = np.random.default_rng(seed)
    deltas = np.zeros(n_boot)
    for i in range(n_boot):
        idx = rng.integers(0, n, n)
        try:
            m_a = metric_fn(y[idx], p_a[idx])
            m_b = metric_fn(y[idx], p_b[idx])
            deltas[i] = m_b - m_a
        except Exception:
            deltas[i] = np.nan
    deltas = deltas[~np.isnan(deltas)]
    return {
        "mean": float(deltas.mean()),
        "lo": float(np.percentile(deltas, 2.5)),
        "hi": float(np.percentile(deltas, 97.5)),
        "b_better_pct": float((deltas < 0).mean()),
    }


# ---------------------------------------------------------------- gates
def compute_gates(y: np.ndarray, p_base: np.ndarray, p_cand: np.ndarray,
                          fold_id: np.ndarray | None = None,
                          half_id: np.ndarray | None = None) -> dict:
    """Compute the calibration-fix gate table.

    All gates evaluated as candidate vs base:
      G1: bootstrap Δ-LL < 0 with 95% CI excluding 0
      G2: Brier(cand) < Brier(base) AND Reliability(cand) < Reliability(base)
      G3: AUC degradation ≤ 0.005
      G4: Resolution(cand) ≥ Resolution(base) − 0.001
      G5: tail_ece(cand, p≥0.70) ≤ tail_ece(base) × 0.70  (30% drop in tail)
      G6: MCE(cand) ≤ MCE(base)
      G7: cand wins ≥ 4 of 5 folds on log-loss (if fold_id given)
      G8: cand wins in both first-half and second-half (if half_id given)

    Returns dict per gate with pass/fail + numeric detail.
    """
    from sklearn.metrics import log_loss, roc_auc_score

    y = np.asarray(y).astype(int)
    p_base = np.clip(np.asarray(p_base), EPS, 1 - EPS)
    p_cand = np.clip(np.asarray(p_cand), EPS, 1 - EPS)

    gates = {}

    # G1: paired bootstrap on Δ-LL
    boot = paired_bootstrap_delta(y, p_base, p_cand,
                                                  lambda yy, pp: log_loss(yy, pp, labels=[0, 1]),
                                                  n_boot=2000)
    gates["G1_logloss_bootstrap"] = {
        "delta_mean": boot["mean"],
        "ci_lo": boot["lo"],
        "ci_hi": boot["hi"],
        "pct_cand_better": boot["b_better_pct"],
        # Pass if ENTIRE CI is below 0 (cand strictly better)
        "pass": boot["hi"] < 0,
    }

    # G2: Brier + Reliability both drop
    bd_base = brier_decomp(y, p_base)
    bd_cand = brier_decomp(y, p_cand)
    gates["G2_brier_and_reliability"] = {
        "brier_base": bd_base["brier"],
        "brier_cand": bd_cand["brier"],
        "brier_delta": bd_cand["brier"] - bd_base["brier"],
        "rel_base": bd_base["reliability"],
        "rel_cand": bd_cand["reliability"],
        "rel_delta": bd_cand["reliability"] - bd_base["reliability"],
        "pass": (bd_cand["brier"] < bd_base["brier"]
                      and bd_cand["reliability"] < bd_base["reliability"]),
    }

    # G3: AUC degradation
    auc_base = roc_auc_score(y, p_base) if len(set(y)) > 1 else float("nan")
    auc_cand = roc_auc_score(y, p_cand) if len(set(y)) > 1 else float("nan")
    gates["G3_auc_preserved"] = {
        "auc_base": auc_base, "auc_cand": auc_cand,
        "auc_delta": auc_cand - auc_base,
        "pass": (auc_cand - auc_base) >= -0.005,
    }

    # G4: Resolution preserved
    gates["G4_resolution_preserved"] = {
        "res_base": bd_base["resolution"],
        "res_cand": bd_cand["resolution"],
        "res_delta": bd_cand["resolution"] - bd_base["resolution"],
        "pass": (bd_cand["resolution"] - bd_base["resolution"]) >= -0.001,
    }

    # G5: Tail ECE drop ≥ 30%
    tail_base = tail_ece(y, p_base, threshold=0.70)
    tail_cand = tail_ece(y, p_cand, threshold=0.70)
    if np.isnan(tail_base) or np.isnan(tail_cand) or tail_base == 0:
        gates["G5_tail_ece"] = {"tail_base": tail_base, "tail_cand": tail_cand,
                                            "drop_pct": float("nan"), "pass": None}
    else:
        drop = (tail_base - tail_cand) / tail_base
        gates["G5_tail_ece"] = {
            "tail_base": tail_base, "tail_cand": tail_cand,
            "drop_pct": drop, "pass": drop >= 0.30,
        }

    # G6: MCE doesn't worsen
    mce_base = mce(y, p_base)
    mce_cand = mce(y, p_cand)
    gates["G6_mce_no_worse"] = {
        "mce_base": mce_base, "mce_cand": mce_cand,
        "mce_delta": mce_cand - mce_base,
        "pass": (np.isnan(mce_base) or np.isnan(mce_cand)
                      or mce_cand <= mce_base),
    }

    # G7: Per-fold log-loss wins
    if fold_id is not None:
        folds = np.unique(fold_id)
        wins = 0; total = 0
        per_fold = []
        for f in folds:
            mask = fold_id == f
            if mask.sum() < 5 or len(set(y[mask])) < 2:
                continue
            ll_b = log_loss(y[mask], p_base[mask], labels=[0, 1])
            ll_c = log_loss(y[mask], p_cand[mask], labels=[0, 1])
            per_fold.append({"fold": int(f), "ll_base": ll_b,
                                    "ll_cand": ll_c,
                                    "cand_won": ll_c < ll_b})
            wins += int(ll_c < ll_b); total += 1
        gates["G7_per_fold_wins"] = {
            "wins": wins, "total": total,
            "win_rate": wins / total if total else float("nan"),
            "per_fold": per_fold,
            "pass": total > 0 and wins >= (total - 1),   # ≥ N-1 of N folds
        }

    # G8: First half / second half consistency
    if half_id is not None:
        halves = []
        for h in (0, 1):
            mask = half_id == h
            if mask.sum() < 50 or len(set(y[mask])) < 2:
                continue
            ll_b = log_loss(y[mask], p_base[mask], labels=[0, 1])
            ll_c = log_loss(y[mask], p_cand[mask], labels=[0, 1])
            halves.append({"half": h, "ll_base": ll_b, "ll_cand": ll_c,
                              "cand_won": ll_c < ll_b})
        gates["G8_temporal_stability"] = {
            "halves": halves,
            "pass": len(halves) == 2 and all(h["cand_won"] for h in halves),
        }

    # Overall pass = all defined gates pass
    pass_count = sum(1 for g in gates.values()
                              if isinstance(g.get("pass"), bool) and g["pass"])
    eval_count = sum(1 for g in gates.values()
                              if isinstance(g.get("pass"), bool))
    gates["_summary"] = {
        "passes": pass_count,
        "evaluated": eval_count,
        "overall_pass": pass_count == eval_count and eval_count > 0,
    }
    return gates


def pretty_print_gates(gates: dict, label: str = "candidate") -> None:
    print(f"\n  GATES vs current (label = {label}):")
    g_keys = [k for k in gates if k.startswith("G")]
    for k in g_keys:
        g = gates[k]
        if g.get("pass") is True:
            badge = "✓ PASS"
        elif g.get("pass") is False:
            badge = "✗ FAIL"
        else:
            badge = "— skip"
        if k == "G1_logloss_bootstrap":
            detail = (f"Δ-LL CI=[{g['ci_lo']:+.4f}, {g['ci_hi']:+.4f}]  "
                          f"cand better in {g['pct_cand_better']*100:.0f}% of boots")
        elif k == "G2_brier_and_reliability":
            detail = (f"ΔBrier={g['brier_delta']:+.4f}  "
                          f"ΔRel={g['rel_delta']:+.4f}")
        elif k == "G3_auc_preserved":
            detail = (f"AUC {g['auc_base']:.4f} → {g['auc_cand']:.4f} "
                          f"(Δ {g['auc_delta']:+.4f})")
        elif k == "G4_resolution_preserved":
            detail = (f"ΔRes={g['res_delta']:+.4f}")
        elif k == "G5_tail_ece":
            d = g.get('drop_pct', float('nan'))
            detail = (f"tail-ECE {g['tail_base']:.4f} → "
                          f"{g['tail_cand']:.4f} (drop {d*100 if not np.isnan(d) else 0:.0f}%)")
        elif k == "G6_mce_no_worse":
            detail = f"MCE {g['mce_base']:.4f} → {g['mce_cand']:.4f}"
        elif k == "G7_per_fold_wins":
            detail = f"{g['wins']}/{g['total']} folds"
        elif k == "G8_temporal_stability":
            detail = f"{sum(h['cand_won'] for h in g['halves'])}/2 halves"
        else:
            detail = ""
        print(f"    {badge}  {k:<28}  {detail}")
    s = gates["_summary"]
    badge = "✓ ALL PASS" if s["overall_pass"] else "✗ FAIL"
    print(f"    {badge}  overall: {s['passes']}/{s['evaluated']} gates")
