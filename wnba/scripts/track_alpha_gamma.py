"""Append-only history of α/γ fits.

One row per refit. We log:
  - panel window (which seasons + last date in the panel)
  - α, γ, α-CI, Δρ² and its CI
  - per-month Δρ² breakdown (the Q3 heterogeneity signal — stored as JSON
    so we can plot how it evolves across seasons)
  - variant, feature count, fit timestamp

Why this exists: we cannot recency-weight α/γ until we have several seasons
of Polymarket panels. By logging each refit we build the time series we
would later use to fit a Benter-style half-life. See wnba/RESEARCH_NOTES §7.6.

Read it back with:
    import pandas as pd
    pd.read_parquet("wnba/data/alpha_gamma_history.parquet")
"""
from __future__ import annotations

import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

HISTORY_PATH = Path(__file__).resolve().parents[1] / "data" / "alpha_gamma_history.parquet"


def append_fit(
    *,
    panel: pd.DataFrame,
    alpha: float,
    alpha_lo: float,
    alpha_hi: float,
    gamma: float,
    drho_panel: float,
    drho_lo: float,
    drho_hi: float,
    variant: str,
    n_features: int,
    panel_seasons: list[int],
    panel_through: str,
    per_month_drho: dict[int, float] | None = None,
    notes: str = "",
    history_path: Path = HISTORY_PATH,
) -> Path:
    """Append one row to the α/γ history parquet. Idempotent on schema —
    new columns are tolerated (existing rows get NaN for the new column)."""
    row = {
        "fit_ts": datetime.now(timezone.utc).isoformat(),
        "variant": variant,
        "panel_seasons": ",".join(str(s) for s in sorted(panel_seasons)),
        "panel_through": panel_through,
        "n_panel": int(len(panel)),
        "n_features": int(n_features),
        "alpha": float(alpha),
        "alpha_lo": float(alpha_lo),
        "alpha_hi": float(alpha_hi),
        "alpha_ci_excludes_zero": bool(alpha_lo > 0 or alpha_hi < 0),
        "gamma": float(gamma),
        "drho_panel": float(drho_panel),
        "drho_lo": float(drho_lo),
        "drho_hi": float(drho_hi),
        "per_month_drho_json": json.dumps(per_month_drho or {}),
        "notes": notes,
    }
    new_df = pd.DataFrame([row])

    history_path.parent.mkdir(parents=True, exist_ok=True)
    if history_path.exists():
        prev = pd.read_parquet(history_path)
        out = pd.concat([prev, new_df], ignore_index=True)
    else:
        out = new_df
    out.to_parquet(history_path, index=False)
    print(f"  α/γ history → {history_path} (rows={len(out)})",
              file=sys.stderr)
    return history_path


def compute_per_month_drho(
    panel: pd.DataFrame,
    alpha: float,
    gamma: float,
) -> dict[int, float]:
    """Return {month: Δρ²(blend − market) on that month's slice} using
    a single panel-level α/γ. The panel must contain columns p_fund,
    p_mk, y, month."""
    from scipy.special import expit, logit
    sys_path_added = False
    try:
        sys.path.insert(0, str(Path(__file__).resolve().parent))
        sys_path_added = True
        import benter_seasonal_eval as ev
    finally:
        if sys_path_added:
            sys.path.pop(0)
    p_fund = np.clip(panel["p_fund"].values, 1e-2, 1 - 1e-2)
    p_mk = np.clip(panel["p_mk"].values, 1e-3, 1 - 1e-3)
    p_b = np.clip(expit(alpha * logit(p_fund) + gamma * logit(p_mk)),
                          1e-3, 1 - 1e-3)
    out: dict[int, float] = {}
    if "month" not in panel.columns:
        return out
    for m in sorted(panel["month"].dropna().unique()):
        mask = panel["month"] == m
        if mask.sum() < 5:
            continue
        _, _, drho_m, _ = ev.compute_delta_rho2(p_mk[mask], p_b[mask],
                                                                  panel.loc[mask, "y"].values)
        out[int(m)] = float(drho_m)
    return out
