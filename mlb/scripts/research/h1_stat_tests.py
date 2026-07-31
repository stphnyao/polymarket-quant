#!/usr/bin/env python3
"""Statistical tests for the MLB H1 home-favorite fade.

The strategy under test buys the away token at T-15 when the home token is in
fixed favorite-price bands. The tests are intended to evaluate a proposed
market mechanism, not to optimize bands.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from dataclasses import dataclass
from datetime import timezone
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data" / "historical"
OUT_JSON = DATA / "h1_stat_tests.json"
OUT_CSV = DATA / "h1_stat_tests_summary.csv"

sys.path.insert(0, str(ROOT / "scripts"))
import benter_seasonal_eval as ev  # noqa: E402

TAKER_COST = 0.01
MIN_FILL = 0.05
MAX_FILL = 0.95
BOOTSTRAPS = 20000
PERMUTATIONS = 50000
SEED = 20260602


@dataclass(frozen=True)
class PriceBand:
    name: str
    lo: float
    hi: float
    preregistered: bool = False


BANDS = [
    PriceBand("H1_low_50_55", 0.50, 0.55),
    PriceBand("H1_live_55_60", 0.55, 0.60, True),
    PriceBand("H1_extension_60_625", 0.60, 0.625),
    PriceBand("H1_middle_625_65", 0.625, 0.65),
    PriceBand("H1_high_65_70", 0.65, 0.70),
    PriceBand("H1_broad_55_70", 0.55, 0.70, True),
    PriceBand("H1_problem_60_70", 0.60, 0.70),
]

PAIRWISE_TESTS = [
    ("50_55_minus_55_60", "H1_low_50_55", "H1_live_55_60"),
    ("55_60_minus_60_70", "H1_live_55_60", "H1_problem_60_70"),
    ("60_625_minus_625_70", "H1_extension_60_625", "H1_625_70"),
    ("55_60_minus_60_625", "H1_live_55_60", "H1_extension_60_625"),
]


def _json_list(value) -> list:
    if isinstance(value, list):
        return value
    try:
        parsed = json.loads(value or "[]")
    except Exception:
        parsed = []
    return parsed if isinstance(parsed, list) else []


def _moneyline_market(event: dict | None) -> dict | None:
    if not event:
        return None
    for market in event.get("markets") or []:
        question = str(market.get("question") or "")
        if "Spread" in question or "O/U" in question or "Will the" in question:
            continue
        if not (" vs." in question or " vs " in question):
            continue
        tokens = _json_list(market.get("clobTokenIds"))
        outcomes = _json_list(market.get("outcomes"))
        if market.get("gameStartTime") and len(tokens) >= 2 and len(outcomes) >= 2:
            return market
    return None


def _game_start_ts(market: dict) -> int | None:
    raw = market.get("gameStartTime")
    if not raw:
        return None
    try:
        ts = pd.Timestamp(raw)
        if ts.tzinfo is None:
            ts = ts.tz_localize(timezone.utc)
        else:
            ts = ts.tz_convert(timezone.utc)
        return int(ts.timestamp())
    except Exception:
        return None


def _derive_slug(home_abbr: str, away_abbr: str, game_date: str) -> str | None:
    home = ev.MLB_TO_PM.get(str(home_abbr).upper())
    away = ev.MLB_TO_PM.get(str(away_abbr).upper())
    if not home or not away:
        return None
    return f"mlb-{away}-{home}-{game_date}"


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
    vals = [
        (int(point.get("t")), float(point.get("p")))
        for point in history
        if point.get("t") is not None and point.get("p") is not None
    ]
    if not vals:
        return float("nan")
    vals.sort()
    prior = [price for ts, price in vals if ts <= target_ts]
    if prior:
        return float(prior[-1])
    return float(vals[0][1])


def build_price_panel() -> pd.DataFrame:
    base = ev._prep_dataframe()
    base = base[(base["season"] >= 2025) & (base["is_home"] == 1)].copy()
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
        game_start_ts = _game_start_ts(market)
        tokens = _token_map(market, home, away)
        if game_start_ts is None or tokens is None:
            continue
        home_token, away_token = tokens
        home_hist = prices.get(f"{home_token}@{game_start_ts}", [])
        away_hist = prices.get(f"{away_token}@{game_start_ts}", [])
        if not home_hist or not away_hist:
            continue
        rec = {
            "gamePk": int(row.gamePk),
            "game_date": pd.to_datetime(row.game_date),
            "season": int(row.season),
            "home_abbr": home,
            "away_abbr": away,
            "home_won": int(row.won),
            "slug": slug,
            "game_start_ts": game_start_ts,
        }
        for minutes, label in [(60, "m60"), (30, "m30"), (15, "m15"), (0, "close")]:
            target_ts = game_start_ts - minutes * 60
            rec[f"home_{label}"] = _price_at(home_hist, target_ts)
            rec[f"away_{label}"] = _price_at(away_hist, target_ts)
        rows.append(rec)
    panel = pd.DataFrame(rows)
    for col in panel.columns:
        if col.startswith(("home_", "away_")) and col not in {"home_abbr", "away_abbr"}:
            panel[col] = pd.to_numeric(panel[col], errors="coerce")
    return panel.dropna(subset=["home_m15", "away_m15", "home_close", "away_close"])


def h1_rows(panel: pd.DataFrame, lo: float, hi: float) -> pd.DataFrame:
    mask = (panel["home_m15"] >= lo) & (panel["home_m15"] < hi)
    out = panel.loc[mask].copy()
    out["fill"] = out["away_m15"] + TAKER_COST
    out = out[(out["fill"] >= MIN_FILL) & (out["fill"] <= MAX_FILL)].copy()
    out["away_won"] = 1 - out["home_won"].astype(int)
    out["pnl"] = np.where(out["away_won"] == 1, 1.0 / out["fill"] - 1.0, -1.0)
    out["home_band_lo"] = lo
    out["home_band_hi"] = hi
    return out


def _normal_sf(z: float) -> float:
    if not math.isfinite(z):
        return float("nan")
    return float(stats.norm.sf(z))


def _bootstrap_roi_ci(pnl: np.ndarray, rng: np.random.Generator) -> dict:
    n = len(pnl)
    if n == 0:
        return {"roi_ci95_low": None, "roi_ci95_high": None, "bootstrap_prob_roi_gt_0": None}
    means = np.empty(BOOTSTRAPS, dtype=float)
    batch = 1000
    for start in range(0, BOOTSTRAPS, batch):
        stop = min(start + batch, BOOTSTRAPS)
        idx = rng.integers(0, n, size=(stop - start, n))
        means[start:stop] = pnl[idx].mean(axis=1)
    return {
        "roi_ci95_low": float(np.percentile(means, 2.5)),
        "roi_ci95_high": float(np.percentile(means, 97.5)),
        "bootstrap_prob_roi_gt_0": float((means > 0).mean()),
    }


def one_sample_stats(rows: pd.DataFrame, rng: np.random.Generator) -> dict:
    n = int(len(rows))
    if n == 0:
        return {
            "n": 0,
            "wins": 0,
            "hit": None,
            "avg_fill": None,
            "pnl": 0.0,
            "roi": None,
            "edge_vs_be": None,
            "profit_z_fair_null": None,
            "profit_p_one_sided": None,
            "profit_p_two_sided": None,
            "hit_z_fair_null": None,
            "hit_p_one_sided": None,
            "roi_ci95_low": None,
            "roi_ci95_high": None,
            "bootstrap_prob_roi_gt_0": None,
        }

    fill = rows["fill"].to_numpy(dtype=float)
    pnl = rows["pnl"].to_numpy(dtype=float)
    wins = rows["away_won"].to_numpy(dtype=int)
    total_pnl = float(pnl.sum())
    roi = float(pnl.mean())

    win_payoff = 1.0 / fill - 1.0
    profit_var = np.sum(fill * win_payoff**2 + (1.0 - fill) * 1.0)
    profit_z = total_pnl / math.sqrt(profit_var) if profit_var > 0 else float("nan")

    expected_wins = float(fill.sum())
    win_var = float(np.sum(fill * (1.0 - fill)))
    hit_z = (int(wins.sum()) - expected_wins) / math.sqrt(win_var) if win_var > 0 else float("nan")

    boot = _bootstrap_roi_ci(pnl, rng)
    return {
        "n": n,
        "wins": int(wins.sum()),
        "hit": float(wins.mean()),
        "avg_fill": float(fill.mean()),
        "pnl": total_pnl,
        "roi": roi,
        "edge_vs_be": float(wins.mean() - fill.mean()),
        "profit_z_fair_null": float(profit_z),
        "profit_p_one_sided": _normal_sf(profit_z),
        "profit_p_two_sided": min(1.0, 2.0 * _normal_sf(abs(profit_z))),
        "hit_z_fair_null": float(hit_z),
        "hit_p_one_sided": _normal_sf(hit_z),
        **boot,
    }


def _split_rows(rows: pd.DataFrame, split: str) -> pd.DataFrame:
    if split == "train_2025":
        return rows[rows["season"] == 2025]
    if split == "holdout_2026":
        return rows[rows["season"] == 2026]
    if split == "may_2026":
        dates = pd.to_datetime(rows["game_date"])
        return rows[(rows["season"] == 2026) & (dates.dt.month == 5)]
    if split == "full":
        return rows
    raise ValueError(f"unknown split {split!r}")


def _bh_adjust(p_values: list[float | None]) -> list[float | None]:
    pairs = [(i, p) for i, p in enumerate(p_values) if p is not None and math.isfinite(float(p))]
    if not pairs:
        return [None] * len(p_values)
    m = len(pairs)
    ordered = sorted(pairs, key=lambda x: x[1])
    adjusted = [None] * len(p_values)
    prev = 1.0
    for rank, (idx, p) in reversed(list(enumerate(ordered, start=1))):
        q = min(prev, float(p) * m / rank)
        adjusted[idx] = q
        prev = q
    return adjusted


def _permutation_diff(a: np.ndarray, b: np.ndarray, rng: np.random.Generator) -> dict:
    if len(a) < 2 or len(b) < 2:
        return {
            "mean_diff": None,
            "welch_p_one_sided": None,
            "welch_p_two_sided": None,
            "perm_p_one_sided": None,
            "perm_p_two_sided": None,
        }
    observed = float(a.mean() - b.mean())
    welch = stats.ttest_ind(a, b, equal_var=False, alternative="greater")
    welch_two = stats.ttest_ind(a, b, equal_var=False, alternative="two-sided")
    pooled = np.concatenate([a, b])
    n_a = len(a)
    diffs = np.empty(PERMUTATIONS, dtype=float)
    for i in range(PERMUTATIONS):
        perm = rng.permutation(pooled)
        diffs[i] = perm[:n_a].mean() - perm[n_a:].mean()
    return {
        "mean_diff": observed,
        "welch_p_one_sided": float(welch.pvalue),
        "welch_p_two_sided": float(welch_two.pvalue),
        "perm_p_one_sided": float((np.sum(diffs >= observed) + 1) / (PERMUTATIONS + 1)),
        "perm_p_two_sided": float((np.sum(np.abs(diffs) >= abs(observed)) + 1) / (PERMUTATIONS + 1)),
    }


def run(panel: pd.DataFrame, out_csv: Path = OUT_CSV) -> tuple[dict, pd.DataFrame]:
    rng = np.random.default_rng(SEED)
    split_names = ["train_2025", "holdout_2026", "may_2026", "full"]
    band_rows = {band.name: h1_rows(panel, band.lo, band.hi) for band in BANDS}
    band_rows["H1_625_70"] = h1_rows(panel, 0.625, 0.70)

    summary_rows = []
    band_tests = []
    for band in BANDS:
        split_tests = {}
        for split in split_names:
            stats_row = one_sample_stats(_split_rows(band_rows[band.name], split), rng)
            split_tests[split] = stats_row
            summary_rows.append({
                "band": band.name,
                "lo": band.lo,
                "hi": band.hi,
                "preregistered": band.preregistered,
                "split": split,
                **stats_row,
            })
        band_tests.append({
            "band": band.__dict__,
            "tests": split_tests,
        })

    summary = pd.DataFrame(summary_rows)
    holdout_mask = summary["split"].eq("holdout_2026")
    q_values = _bh_adjust(summary.loc[holdout_mask, "profit_p_one_sided"].tolist())
    summary.loc[holdout_mask, "holdout_bh_q_one_sided"] = q_values
    summary.loc[~holdout_mask, "holdout_bh_q_one_sided"] = np.nan

    pairwise = []
    for name, left_name, right_name in PAIRWISE_TESTS:
        for split in split_names:
            left = _split_rows(band_rows[left_name], split)["pnl"].to_numpy(dtype=float)
            right = _split_rows(band_rows[right_name], split)["pnl"].to_numpy(dtype=float)
            pairwise.append({
                "comparison": name,
                "left": left_name,
                "right": right_name,
                "split": split,
                "left_n": int(len(left)),
                "right_n": int(len(right)),
                **_permutation_diff(left, right, rng),
            })

    return {
        "method": {
            "strategy": "Buy away at T-15 when home token midpoint is inside the fixed band.",
            "entry": "away_m15 + 1c taker-cost buffer",
            "stake": "$1 flat notional",
            "fair_market_null": (
                "Each trade outcome is Bernoulli(fill). Under this null, "
                "expected PnL is zero after the same fill used by the strategy."
            ),
            "profit_test": "Normal approximation to the sum of unequal payoff Bernoulli bets.",
            "roi_ci": f"{BOOTSTRAPS} nonparametric bootstrap resamples of per-trade PnL.",
            "pairwise": f"{PERMUTATIONS} label permutations plus Welch t-test.",
            "multiple_tests": "Benjamini-Hochberg q-value is reported across holdout band tests.",
            "seed": SEED,
        },
        "panel": {
            "n_games": int(len(panel)),
            "date_min": str(panel["game_date"].min().date()),
            "date_max": str(panel["game_date"].max().date()),
            "n_2025": int((panel["season"] == 2025).sum()),
            "n_2026": int((panel["season"] == 2026).sum()),
        },
        "bands": band_tests,
        "pairwise": pairwise,
        "summary_csv": str(out_csv),
    }, summary


def _json_default(obj):
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        return float(obj)
    if isinstance(obj, pd.Timestamp):
        return obj.isoformat()
    return str(obj)


def _print_report(result: dict, summary: pd.DataFrame) -> None:
    print("=== H1 Statistical Tests ===")
    print(result["panel"])
    cols = [
        "band", "split", "n", "pnl", "roi", "profit_z_fair_null",
        "profit_p_one_sided", "roi_ci95_low", "roi_ci95_high",
        "holdout_bh_q_one_sided",
    ]
    view = summary[cols].copy()
    for col in ["pnl", "roi", "profit_z_fair_null", "profit_p_one_sided",
                "roi_ci95_low", "roi_ci95_high", "holdout_bh_q_one_sided"]:
        view[col] = view[col].map(lambda x: "" if pd.isna(x) else f"{float(x):.4f}")
    print(view.to_string(index=False))
    print("\nPairwise mean-PnL tests: positive mean_diff means left band beat right band.")
    pair_cols = [
        "comparison", "split", "left_n", "right_n", "mean_diff",
        "welch_p_one_sided", "perm_p_one_sided",
    ]
    pairs = pd.DataFrame(result["pairwise"])[pair_cols]
    for col in ["mean_diff", "welch_p_one_sided", "perm_p_one_sided"]:
        pairs[col] = pairs[col].map(lambda x: "" if pd.isna(x) else f"{float(x):.4f}")
    print(pairs.to_string(index=False))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-json", default=str(OUT_JSON))
    parser.add_argument("--out-csv", default=str(OUT_CSV))
    args = parser.parse_args()

    out_csv = Path(args.out_csv)

    panel = build_price_panel()
    result, summary = run(panel, out_csv)

    out_json = Path(args.out_json)
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(result, indent=2, default=_json_default))
    summary.to_csv(out_csv, index=False)
    _print_report(result, summary)
    print(f"\nwrote {out_json}")
    print(f"wrote {out_csv}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
