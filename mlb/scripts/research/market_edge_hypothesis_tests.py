#!/usr/bin/env python3
"""Hypothesis-first MLB market-edge tests.

This is intentionally not a strategy optimizer. Each test is defined from a
market mechanism before seeing results:

H1. Home-favorite/public bias
    Retail markets may overpay for familiar home favorites. Test fixed home
    favorite bands by buying the away token at T-15.

H2. Late information lag
    If late lineups/pitcher/news arrive slowly, a T-60 -> T-15 price move
    should continue to closing and have positive outcome edge. Test buying in
    the direction of a fixed late move. Fade is reported as a control.

The suite reports train-2025 and holdout-2026 separately, plus CLV from entry
to close. A hypothesis is a forward-paper candidate only when the holdout has
positive PnL, positive break-even edge, and positive net CLV after a 1c taker
cost. No parameter is selected from the holdout.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data" / "historical"
OUT = DATA / "market_edge_hypothesis_tests.json"

sys.path.insert(0, str(ROOT / "scripts"))
import benter_seasonal_eval as ev  # noqa: E402

TAKER_COST = 0.01
MIN_FILL = 0.05
MAX_FILL = 0.95


@dataclass(frozen=True)
class Hypothesis:
    name: str
    mechanism: str
    rule: str
    kind: str
    entry: str
    params: dict
    control: bool = False


def _json_list(value) -> list:
    if isinstance(value, list):
        return value
    try:
        parsed = json.loads(value or "[]")
    except Exception:
        parsed = []
    return parsed if isinstance(parsed, list) else []


def _moneyline_market(ev: dict | None) -> dict | None:
    if not ev:
        return None
    for market in ev.get("markets") or []:
        q = market.get("question") or ""
        if "Spread" in q or "O/U" in q or "Will the" in q:
            continue
        if not (" vs." in q or " vs " in q):
            continue
        if not market.get("gameStartTime"):
            continue
        tokens = _json_list(market.get("clobTokenIds"))
        outcomes = _json_list(market.get("outcomes"))
        if len(tokens) >= 2 and len(outcomes) >= 2:
            return market
    return None


def _gst_unix(market: dict) -> int | None:
    try:
        return int(datetime.fromisoformat(
            str(market.get("gameStartTime")).replace("Z", "+00:00")
        ).astimezone(timezone.utc).timestamp())
    except Exception:
        return None


def _derive_slug(home_abbr: str, away_abbr: str, game_date: str) -> str | None:
    h = ev.MLB_TO_PM.get(str(home_abbr).upper())
    a = ev.MLB_TO_PM.get(str(away_abbr).upper())
    if not h or not a:
        return None
    return f"mlb-{a}-{h}-{game_date}"


def _token_map(market: dict, home_abbr: str, away_abbr: str) -> tuple[str, str] | None:
    tokens = [str(x) for x in _json_list(market.get("clobTokenIds"))]
    outcomes = [str(x).lower().strip() for x in _json_list(market.get("outcomes"))]
    home_name = ev.ABBR_TO_NAME.get(str(home_abbr).upper(), "")
    away_name = ev.ABBR_TO_NAME.get(str(away_abbr).upper(), "")
    home_token = None
    away_token = None
    for token, outcome in zip(tokens, outcomes):
        if home_name and (home_name in outcome or outcome in home_name):
            home_token = token
        if away_name and (away_name in outcome or outcome in away_name):
            away_token = token
    if home_token and away_token:
        return home_token, away_token
    return None


def _price_at(history: list[dict], target_ts: int) -> float:
    vals = [(int(p.get("t", 0)), float(p.get("p"))) for p in history
            if p.get("p") is not None and p.get("t") is not None]
    if not vals:
        return float("nan")
    vals.sort()
    prior = [p for t, p in vals if t <= target_ts]
    if prior:
        return float(prior[-1])
    return float(vals[0][1])


def _build_price_panel() -> pd.DataFrame:
    print("[market_edge] preparing base dataframe", file=sys.stderr)
    base = ev._prep_dataframe()
    base = base[(base["season"] >= 2025) & base["pm_p"].notna()].copy()
    base = base.sort_values(["game_date", "gamePk"]).reset_index(drop=True)

    gamma = json.loads((DATA / "gamma_events.json").read_text())
    prices = json.loads((DATA / "pm_prices.json").read_text())

    rows = []
    for row in base.itertuples(index=False):
        home = str(row.team_abbr)
        away = str(row.opp_abbr)
        game_date = str(pd.to_datetime(row.game_date).date())
        slug = _derive_slug(home, away, game_date)
        market = _moneyline_market(gamma.get(slug) if slug else None)
        if market is None:
            continue
        gst = _gst_unix(market)
        toks = _token_map(market, home, away)
        if gst is None or toks is None:
            continue
        home_token, away_token = toks
        h_hist = prices.get(f"{home_token}@{gst}", [])
        a_hist = prices.get(f"{away_token}@{gst}", [])
        if not h_hist or not a_hist:
            continue
        rec = {
            "gamePk": int(row.gamePk),
            "game_date": pd.to_datetime(row.game_date),
            "season": int(row.season),
            "home_abbr": home,
            "away_abbr": away,
            "home_won": int(row.y),
            "slug": slug,
            "game_start_ts": gst,
        }
        for mins, label in [(60, "m60"), (30, "m30"), (15, "m15"), (0, "close")]:
            ts = gst - mins * 60
            rec[f"home_{label}"] = _price_at(h_hist, ts)
            rec[f"away_{label}"] = _price_at(a_hist, ts)
        rec["home_move_60_15"] = rec["home_m15"] - rec["home_m60"]
        rec["home_move_30_15"] = rec["home_m15"] - rec["home_m30"]
        rec["home_move_15_close"] = rec["home_close"] - rec["home_m15"]
        rec["away_move_15_close"] = rec["away_close"] - rec["away_m15"]
        rows.append(rec)
    panel = pd.DataFrame(rows)
    for c in panel.columns:
        if c.startswith(("home_", "away_")) and c not in {"home_abbr", "away_abbr"}:
            panel[c] = pd.to_numeric(panel[c], errors="coerce")
    return panel.dropna(subset=["home_m15", "away_m15", "home_close", "away_close"])


def _bet_metrics(df: pd.DataFrame, side: pd.Series | np.ndarray,
                 entry: str) -> dict:
    if len(df) == 0:
        return _empty_metrics()
    side_s = pd.Series(side, index=df.index).astype(str)
    valid_side = side_s.isin(["home", "away"])
    entry_price = pd.Series(np.nan, index=df.index, dtype=float)
    close_price = pd.Series(np.nan, index=df.index, dtype=float)
    won = pd.Series(np.nan, index=df.index, dtype=float)
    home_mask = side_s == "home"
    away_mask = side_s == "away"
    entry_price.loc[home_mask] = df.loc[home_mask, f"home_{entry}"]
    entry_price.loc[away_mask] = df.loc[away_mask, f"away_{entry}"]
    close_price.loc[home_mask] = df.loc[home_mask, "home_close"]
    close_price.loc[away_mask] = df.loc[away_mask, "away_close"]
    won.loc[home_mask] = df.loc[home_mask, "home_won"]
    won.loc[away_mask] = 1 - df.loc[away_mask, "home_won"]
    fill = entry_price + TAKER_COST
    mask = (
        valid_side
        & fill.notna()
        & close_price.notna()
        & (fill >= MIN_FILL)
        & (fill <= MAX_FILL)
    )
    if int(mask.sum()) == 0:
        return _empty_metrics()
    fill = fill[mask].astype(float)
    close_price = close_price[mask].astype(float)
    won = won[mask].astype(int)
    pnl = np.where(won == 1, 1.0 / fill.to_numpy() - 1.0, -1.0)
    n = len(fill)
    hit = float(won.mean())
    avg_fill = float(fill.mean())
    edge_vs_be = hit - avg_fill
    se = math.sqrt(avg_fill * (1 - avg_fill) / n) if 0 < avg_fill < 1 else 0.0
    clv = close_price - (fill - TAKER_COST)
    clv_net = close_price - fill
    curve = np.r_[0.0, np.cumsum(pnl)]
    dd = float(np.min(curve - np.maximum.accumulate(curve)))
    return {
        "n": int(n),
        "wins": int(won.sum()),
        "hit": hit,
        "avg_fill": avg_fill,
        "edge_vs_be": edge_vs_be,
        "z_be": (edge_vs_be / se if se > 0 else None),
        "pnl": float(pnl.sum()),
        "roi": float(pnl.mean()),
        "avg_clv": float(clv.mean()),
        "avg_clv_net": float(clv_net.mean()),
        "clv_positive_rate": float((clv_net > 0).mean()),
        "max_drawdown_flat": dd,
    }


def _empty_metrics() -> dict:
    return {
        "n": 0, "wins": 0, "hit": None, "avg_fill": None,
        "edge_vs_be": None, "z_be": None, "pnl": 0.0, "roi": None,
        "avg_clv": None, "avg_clv_net": None, "clv_positive_rate": None,
        "max_drawdown_flat": None,
    }


def _side_for_hypothesis(panel: pd.DataFrame, hyp: Hypothesis) -> pd.Series:
    side = pd.Series("none", index=panel.index, dtype=object)
    if hyp.kind == "away_home_fav":
        lo = hyp.params["home_lo"]
        hi = hyp.params["home_hi"]
        mask = (panel[f"home_{hyp.entry}"] >= lo) & (panel[f"home_{hyp.entry}"] < hi)
        side.loc[mask] = "away"
    elif hyp.kind == "home_control_same_band":
        lo = hyp.params["home_lo"]
        hi = hyp.params["home_hi"]
        mask = (panel[f"home_{hyp.entry}"] >= lo) & (panel[f"home_{hyp.entry}"] < hi)
        side.loc[mask] = "home"
    elif hyp.kind == "late_move_follow":
        move = panel[hyp.params["move_col"]]
        thr = hyp.params["move_threshold"]
        side.loc[move >= thr] = "home"
        side.loc[move <= -thr] = "away"
    elif hyp.kind == "late_move_fade":
        move = panel[hyp.params["move_col"]]
        thr = hyp.params["move_threshold"]
        side.loc[move >= thr] = "away"
        side.loc[move <= -thr] = "home"
    else:
        raise ValueError(f"unknown hypothesis kind {hyp.kind!r}")
    return side


def _split_masks(panel: pd.DataFrame) -> dict[str, pd.Series]:
    return {
        "train_2025": panel["season"] == 2025,
        "holdout_2026": panel["season"] == 2026,
        "full": panel["season"].isin([2025, 2026]),
    }


def _passes_forward_paper(hyp: Hypothesis, metrics_2026: dict) -> tuple[bool, list[str]]:
    reasons = []
    if metrics_2026["n"] < 30:
        reasons.append("holdout n < 30")
    if (metrics_2026["roi"] or -1) <= 0:
        reasons.append("holdout ROI <= 0")
    if (metrics_2026["edge_vs_be"] or -1) <= 0:
        reasons.append("holdout hit rate below average fill")
    requires_clv = hyp.kind.startswith("late_move")
    if requires_clv and (metrics_2026["avg_clv_net"] or -1) <= 0:
        reasons.append("holdout net CLV <= 0 after taker cost")
    return len(reasons) == 0, reasons


def _monthly(panel: pd.DataFrame, side: pd.Series, entry: str) -> list[dict]:
    rows = []
    tmp = panel.copy()
    tmp["_side"] = side
    tmp["ym"] = tmp["game_date"].dt.to_period("M").astype(str)
    for ym, sub in tmp.groupby("ym"):
        m = _bet_metrics(sub, sub["_side"], entry)
        if m["n"] > 0:
            rows.append({"month": ym, **m})
    return rows


def hypotheses() -> list[Hypothesis]:
    return [
        Hypothesis(
            name="H1_away_vs_home_fav_55_70",
            mechanism="Retail/public bias may overprice home favorites.",
            rule="At T-15, if home token is 0.55-0.70, buy away.",
            kind="away_home_fav",
            entry="m15",
            params={"home_lo": 0.55, "home_hi": 0.70},
        ),
        Hypothesis(
            name="H1_away_vs_home_fav_60_70",
            mechanism="Stronger version of home-favorite overpricing.",
            rule="At T-15, if home token is 0.60-0.70, buy away.",
            kind="away_home_fav",
            entry="m15",
            params={"home_lo": 0.60, "home_hi": 0.70},
        ),
        Hypothesis(
            name="CTRL_buy_home_fav_55_70",
            mechanism="Negative control for H1.",
            rule="At T-15, if home token is 0.55-0.70, buy home.",
            kind="home_control_same_band",
            entry="m15",
            params={"home_lo": 0.55, "home_hi": 0.70},
            control=True,
        ),
        Hypothesis(
            name="H2_follow_60_to_15_move_3c",
            mechanism="Late information lag: price moves should continue.",
            rule="If home price moved >=3c from T-60 to T-15, buy that direction at T-15.",
            kind="late_move_follow",
            entry="m15",
            params={"move_col": "home_move_60_15", "move_threshold": 0.03},
        ),
        Hypothesis(
            name="H2_follow_60_to_15_move_5c",
            mechanism="Late information lag, stronger move threshold.",
            rule="If home price moved >=5c from T-60 to T-15, buy that direction at T-15.",
            kind="late_move_follow",
            entry="m15",
            params={"move_col": "home_move_60_15", "move_threshold": 0.05},
        ),
        Hypothesis(
            name="CTRL_fade_60_to_15_move_3c",
            mechanism="Control for H2: fade the same late move.",
            rule="If home price moved >=3c from T-60 to T-15, buy the opposite side at T-15.",
            kind="late_move_fade",
            entry="m15",
            params={"move_col": "home_move_60_15", "move_threshold": 0.03},
            control=True,
        ),
    ]


def run_tests(panel: pd.DataFrame) -> dict:
    splits = _split_masks(panel)
    results = []
    for hyp in hypotheses():
        side = _side_for_hypothesis(panel, hyp)
        split_metrics = {}
        for split_name, mask in splits.items():
            split_metrics[split_name] = _bet_metrics(panel[mask], side[mask],
                                                     hyp.entry)
        accepted, reasons = _passes_forward_paper(hyp, split_metrics["holdout_2026"])
        results.append({
            "hypothesis": asdict(hyp),
            "metrics": split_metrics,
            "monthly": _monthly(panel, side, hyp.entry),
            "forward_paper_candidate": bool(accepted and not hyp.control),
            "rejection_reasons": reasons if not accepted else [],
        })
    return {
        "method": {
            "test_type": "pre-registered market mechanism tests, not optimizer",
            "entry_prices": "T-15 Polymarket token price + 1c taker cost",
            "clv": "closing token price minus entry; net CLV subtracts 1c taker cost",
            "train": "2025 PM-covered games",
            "holdout": "2026 PM-covered games through available cache",
            "forward_paper_gate": (
                "holdout n>=30, ROI>0, hit-rate above avg fill. "
                "Net CLV>0 is additionally required for late-move/"
                "information-lag hypotheses; it is not required for close-"
                "price miscalibration hypotheses."
            ),
        },
        "panel": {
            "n_games": int(len(panel)),
            "date_min": str(panel["game_date"].min().date()),
            "date_max": str(panel["game_date"].max().date()),
            "n_2025": int((panel["season"] == 2025).sum()),
            "n_2026": int((panel["season"] == 2026).sum()),
        },
        "results": results,
    }


def _print_summary(result: dict) -> None:
    print("\n=== MLB Market-Edge Hypothesis Tests ===")
    print(result["panel"])
    for r in result["results"]:
        h = r["hypothesis"]
        tr = r["metrics"]["train_2025"]
        te = r["metrics"]["holdout_2026"]
        flag = "FORWARD-PAPER" if r["forward_paper_candidate"] else "reject"
        ctrl = " [control]" if h["control"] else ""
        print(f"\n{h['name']}{ctrl}: {flag}")
        print(f"  mechanism: {h['mechanism']}")
        print(f"  rule: {h['rule']}")
        print("  2025 train:   "
              f"n={tr['n']} roi={_fmt_pct(tr['roi'])} "
              f"edge_vs_be={_fmt_pct(tr['edge_vs_be'])} "
              f"net_clv={_fmt_pct(tr['avg_clv_net'])} z={_fmt_num(tr['z_be'])}")
        print("  2026 holdout: "
              f"n={te['n']} roi={_fmt_pct(te['roi'])} "
              f"edge_vs_be={_fmt_pct(te['edge_vs_be'])} "
              f"net_clv={_fmt_pct(te['avg_clv_net'])} z={_fmt_num(te['z_be'])}")
        if r["rejection_reasons"]:
            print("  reasons:", "; ".join(r["rejection_reasons"]))


def _fmt_pct(x) -> str:
    return "NA" if x is None else f"{100 * float(x):+.2f}%"


def _fmt_num(x) -> str:
    return "NA" if x is None else f"{float(x):+.2f}"


def _json_default(obj):
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        return float(obj)
    if isinstance(obj, pd.Timestamp):
        return obj.isoformat()
    return str(obj)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", default=str(OUT))
    args = ap.parse_args()
    panel = _build_price_panel()
    result = run_tests(panel)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2, default=_json_default))
    _print_summary(result)
    print(f"\nwrote {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
