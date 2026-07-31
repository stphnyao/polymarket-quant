"""Benter (1994) framework helpers — shared across all sports.

Replaces 5+ duplicate copies (one per sport's benter_seasonal_eval.py
and train_artifact.py). All sports share the same logit-pool blend
formula, the same α/γ Nelder-Mead fit, the same Δρ² calculation, and
the same bootstrap CI methodology. Per-sport differences are in WHICH
features feed the fundamental and HOW the cal panel is partitioned —
NOT in this math.

Per the Benter framework:
    p_blend = expit( α · logit(p_cal) + γ · logit(p_market) )

α is the model weight; γ is the market weight. Both fit on a held-out
calibration panel by minimizing negative log-likelihood.

Constants (shared across all sports):
    EPS = 1e-9 (clip floor)
    CAP = 0.90 (log-pool sanity cap on p_cal)
    DEFAULT_BOOTSTRAP = 300 (for α/γ CIs)
"""
from __future__ import annotations

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit, logit
from sklearn.metrics import log_loss

EPS = 1e-9
CAP = 0.90
DEFAULT_BOOTSTRAP = 300
DEFAULT_BOOTSTRAP_SEED = 42


def _clip(p: np.ndarray) -> np.ndarray:
    return np.clip(p, EPS, 1 - EPS)


def blend(p_cal: np.ndarray, p_market: np.ndarray,
            alpha: float, gamma: float) -> np.ndarray:
    """Apply the Benter log-pool blend with given α/γ to vectors of
    p_cal (calibrated fundamental) and p_market (market implied prob).

    Returns a clipped p_blend vector.
    """
    p_cal_c = _clip(np.asarray(p_cal, dtype=float))
    p_mkt_c = _clip(np.asarray(p_market, dtype=float))
    lf = alpha * logit(p_cal_c)
    lm = gamma * logit(p_mkt_c)
    return _clip(expit(lf + lm))


def neg_ll(params: tuple[float, float], lf: np.ndarray, lm: np.ndarray,
            y: np.ndarray) -> float:
    """Negative log-likelihood of the blended probability. `lf` and `lm`
    are the pre-computed logits of the fundamental and market arms
    (saved across the bootstrap loop for speed)."""
    a, g = params
    p = _clip(expit(a * lf + g * lm))
    return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))


def fit_alpha_gamma(p_fund: np.ndarray, p_market: np.ndarray, y: np.ndarray,
                     n_bootstrap: int = DEFAULT_BOOTSTRAP,
                     seed: int = DEFAULT_BOOTSTRAP_SEED,
                     ) -> tuple[float, float, float, float, float, float]:
    """Fit (α, γ) via Nelder-Mead, then bootstrap CIs by resampling
    rows. Returns (alpha, gamma, alpha_lo, alpha_hi, gamma_lo, gamma_hi)
    where *_lo / *_hi are the 2.5 / 97.5 percentiles from `n_bootstrap`
    bootstrap resamples.

    `p_fund` = isotonic-calibrated fundamental probability (Sample 2).
    `p_market` = Polymarket implied probability at decision time.
    `y` = realized outcome 0/1.

    The starting point (0.0, 1.0) puts all weight on the market by
    default — α/γ moves only as the model demonstrates lift.
    """
    p_fund = np.asarray(p_fund, dtype=float)
    p_market = np.asarray(p_market, dtype=float)
    y = np.asarray(y, dtype=float)
    lf = logit(_clip(p_fund))
    lm = logit(_clip(p_market))

    res = minimize(neg_ll, [0.0, 1.0], args=(lf, lm, y),
                    method="Nelder-Mead")
    a, g = float(res.x[0]), float(res.x[1])

    rng = np.random.default_rng(seed)
    a_boots: list[float] = []
    g_boots: list[float] = []
    n = len(y)
    for _ in range(n_bootstrap):
        idx = rng.integers(0, n, n)
        rb = minimize(neg_ll, [0.0, 1.0],
                       args=(lf[idx], lm[idx], y[idx]),
                       method="Nelder-Mead",
                       options={"maxiter": 150, "xatol": 1e-3})
        a_boots.append(rb.x[0])
        g_boots.append(rb.x[1])
    return (a, g,
            float(np.percentile(a_boots, 2.5)),
            float(np.percentile(a_boots, 97.5)),
            float(np.percentile(g_boots, 2.5)),
            float(np.percentile(g_boots, 97.5)))


def _rho2(p_pred: np.ndarray, y: np.ndarray, null_ll: float) -> float:
    """McFadden pseudo-R² against the null model (predict-the-mean)."""
    return 1.0 - float(log_loss(y, _clip(p_pred))) / null_ll


def compute_delta_rho2(p_market: np.ndarray, p_blend: np.ndarray,
                         y: np.ndarray) -> tuple[float, float, float]:
    """Δρ² = ρ²(blend) − ρ²(market). Positive = blend beats market.

    Returns (rho2_market, rho2_blend, delta).
    """
    y = np.asarray(y, dtype=float)
    p_bar = float(np.clip(y.mean(), EPS, 1 - EPS))
    null_ll = -(p_bar * np.log(p_bar) + (1 - p_bar) * np.log(1 - p_bar))
    r2_m = _rho2(np.asarray(p_market, dtype=float), y, null_ll)
    r2_b = _rho2(np.asarray(p_blend, dtype=float), y, null_ll)
    return r2_m, r2_b, r2_b - r2_m


def bootstrap_delta_rho2(p_market: np.ndarray, p_blend: np.ndarray,
                           y: np.ndarray, n_boot: int = DEFAULT_BOOTSTRAP,
                           seed: int = 137) -> tuple[float, float]:
    """Bootstrap 95% CI on Δρ². Returns (lo, hi)."""
    p_market = np.asarray(p_market, dtype=float)
    p_blend = np.asarray(p_blend, dtype=float)
    y = np.asarray(y, dtype=float)
    rng = np.random.default_rng(seed)
    deltas = []
    n = len(y)
    for _ in range(n_boot):
        idx = rng.integers(0, n, n)
        _, _, d = compute_delta_rho2(p_market[idx], p_blend[idx], y[idx])
        deltas.append(d)
    return (float(np.percentile(deltas, 2.5)),
            float(np.percentile(deltas, 97.5)))
