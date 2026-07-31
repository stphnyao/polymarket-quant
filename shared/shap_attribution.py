#!/usr/bin/env python3
"""One-off SHAP attribution for a single game's prediction.

Runs on VPS where the predict_today modules + cached parquets live.
For a chosen (sport, game_id), rebuilds the feature vector the same way
predict_today did, then computes CatBoost SHAP values to show which
features pushed the home-win probability up vs down.

Usage:
    python3 shared/shap_attribution.py wnba 401856903
    python3 shared/shap_attribution.py mlb  823951  --variant D
"""
from __future__ import annotations

import argparse
import importlib.util
import pickle
import sys
import warnings
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore", category=UserWarning, module="sklearn")
warnings.filterwarnings("ignore", category=DeprecationWarning)


def _import_module(label: str, path: Path):
    spec = importlib.util.spec_from_file_location(label, path)
    mod = importlib.util.module_from_spec(spec)
    # Make script-local imports work (predict_today imports siblings)
    sys.path.insert(0, str(path.parent))
    spec.loader.exec_module(mod)
    return mod


def _wnba_row(game_pk: str) -> tuple[dict, dict]:
    """Return (artifact, feature_row_for_home) for a WNBA game.

    Reuses benter_seasonal_eval._prep_dataframe() so derived features
    (kf_strength_team, rapm_lineup_diff, ...) match what predict_today
    actually scored at prediction time.
    """
    DATA = Path("/opt/paper-wnba/data/historical")
    ev = _import_module(
        "wnba_seasonal_eval",
        Path("/opt/paper-wnba/scripts/benter_seasonal_eval.py"))
    df = ev._prep_dataframe()
    df = df[df["is_home"] == 1].copy()
    sub = df[df["gamePk"].astype(str) == str(game_pk)]
    if sub.empty:
        raise SystemExit(f"no game with gamePk={game_pk}")
    art = pickle.load(open(DATA / "artifact.pkl", "rb"))
    return art, sub.iloc[0].to_dict()


def _mlb_row(game_pk: str, variant: str) -> tuple[dict, dict]:
    """Capture MLB feature row by running predict_today + monkey-patch.

    predict_today.build_feature_row needs ~12 live-fetched lookups
    (weather, bp_yesterday, team_ctx) which we can't realistically stub.
    Instead we let predict_today's main() build everything natively, and
    monkey-patch build_feature_row to stash its return value for our
    target gamePk + home=True call.
    """
    DATA = Path("/opt/paper-mlb/data/historical")
    art_path = DATA / f"artifact_{variant}.pkl"
    if not art_path.exists():
        raise SystemExit(f"missing {art_path}")
    art = pickle.load(open(art_path, "rb"))

    pt = _import_module("mlb_predict_today",
                          Path("/opt/paper-mlb/scripts/predict_today.py"))

    captured: dict[str, dict] = {}
    original = pt.build_feature_row
    def _patched(game, home, lookups, today):
        row = original(game, home, lookups, today)
        if str(game.get("gamePk")) == str(game_pk) and home:
            captured["row"] = row
        return row
    pt.build_feature_row = _patched

    # The target game may have started already — relax the status filter
    # so build_feature_row still gets called for it.
    pt.TRADEABLE_STATUSES = frozenset({
        *pt.TRADEABLE_STATUSES,
        "In Progress", "In Progress - Late", "Manager Challenge",
        "Final", "Game Over", "Completed Early",
    })

    saved_argv = sys.argv[:]
    sys.argv = ["predict_today", "--game-id", str(game_pk),
                "--variant", variant, "--no-discord",
                "--date", "2026-05-12"]
    try:
        pt.main()
    except SystemExit:
        pass
    finally:
        sys.argv = saved_argv

    if "row" not in captured:
        raise SystemExit(
            f"predict_today.main() ran but never built a row for "
            f"gamePk={game_pk} (was the game even on the schedule?)")
    return art, captured["row"]


def _shap_breakdown(art: dict, feature_row: dict, top: int = 10) -> None:
    fs: list[str] = art["feature_set"]
    model = art["model"]
    # Build single-row dataframe in artifact-defined order
    x = pd.DataFrame([{f: feature_row.get(f, 0) for f in fs}])
    # Fill NaN with 0 — matches predict_today's behaviour
    x = x.fillna(0)
    # CatBoost ShapValues returns per-row (n_features+1) — last col is expected value
    try:
        shap = model.get_feature_importance(
            data=__import_catboost_pool(x),
            type="ShapValues",
            verbose=False)
    except Exception:
        # Fall back to model._object.get_feature_importance form for older
        shap = model.get_feature_importance(
            data=x, type="ShapValues")
    shap = shap[0]
    base = float(shap[-1])
    contribs = shap[:-1]
    p_logit_home = float(base + contribs.sum())
    p_fund_home = 1 / (1 + np.exp(-p_logit_home))
    pairs = sorted(
        [(fs[i], float(feature_row.get(fs[i], 0)), float(contribs[i]))
            for i in range(len(fs))],
        key=lambda t: abs(t[2]), reverse=True)

    print(f"\n  base logit: {base:+.3f}   →   p_fund_home (raw model): "
          f"{p_fund_home:.3f}")
    print("  positive contribs = pushed home WIN-prob UP")
    print("  negative contribs = pushed home WIN-prob DOWN")
    print()

    pushed_up = sorted(
        [(f, v, c) for f, v, c in pairs if c > 0],
        key=lambda t: t[2], reverse=True)[:top]
    pushed_dn = sorted(
        [(f, v, c) for f, v, c in pairs if c < 0],
        key=lambda t: t[2])[:top]

    print(f"  TOP {top} FEATURES PUSHING HOME WIN-PROB UP")
    print(f"  {'feature':<45s}  {'value':>10s}  {'shap':>9s}")
    for f, v, c in pushed_up:
        v_fmt = f"{v:>10.3f}" if isinstance(v, (int, float)) else f"{str(v):>10s}"
        print(f"  {f:<45s}  {v_fmt}  {c:+9.4f}")

    print(f"\n  TOP {top} FEATURES PUSHING HOME WIN-PROB DOWN")
    print(f"  {'feature':<45s}  {'value':>10s}  {'shap':>9s}")
    for f, v, c in pushed_dn:
        v_fmt = f"{v:>10.3f}" if isinstance(v, (int, float)) else f"{str(v):>10s}"
        print(f"  {f:<45s}  {v_fmt}  {c:+9.4f}")


def __import_catboost_pool(x):
    from catboost import Pool
    return Pool(x)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("sport", choices=("mlb", "wnba"))
    ap.add_argument("game_pk")
    ap.add_argument("--variant", default="D")
    ap.add_argument("--top", type=int, default=10)
    args = ap.parse_args()

    if args.sport == "wnba":
        art, row = _wnba_row(args.game_pk)
    elif args.sport == "mlb":
        art, row = _mlb_row(args.game_pk, args.variant)
    else:
        raise SystemExit("bad sport")

    print(f"\n=== SHAP attribution: {args.sport.upper()} game {args.game_pk}" +
          (f" (variant {args.variant})" if args.sport == "mlb" else ""))
    bet_side = "home" if args.sport == "wnba" else "away"
    print(f"  this game was a BET on the {bet_side.upper()} side")
    print(f"  α={art.get('alpha'):.3f}  γ={art.get('gamma'):.3f}  "
          f"n_features={len(art.get('feature_set', []))}")
    _shap_breakdown(art, row, top=args.top)
    return 0


if __name__ == "__main__":
    sys.exit(main())
