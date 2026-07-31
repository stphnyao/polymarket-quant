#!/usr/bin/env python3
"""Truth-vs-market analysis for MLB in-game Polymarket prices.

This consumes the joined panel produced by `in_game_dip_event_study.py`.
The truth proxy is MLBAM/Statcast win expectancy (`side_wp_neutral`), not a
market-prior-adjusted probability.
"""
from __future__ import annotations

import argparse
import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy import stats

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data" / "historical"
OUT_DIR = DATA / "in_game_dips"
TAKER_COST = 0.01


@dataclass
class Metrics:
    n: int
    wins: int
    win_rate: float | None
    avg_truth: float | None
    avg_price: float | None
    avg_entry: float | None
    avg_truth_discount: float | None
    avg_truth_ev: float | None
    realized_pnl_per_1usd: float
    realized_roi: float | None
    median_elapsed_min: float | None


def _clip_prob(x: pd.Series | np.ndarray) -> np.ndarray:
    return np.clip(np.asarray(x, dtype=float), 1e-4, 1 - 1e-4)


def _logit(x: pd.Series | np.ndarray) -> np.ndarray:
    p = _clip_prob(x)
    return np.log(p / (1 - p))


def _metrics(df: pd.DataFrame) -> Metrics:
    if len(df) == 0:
        return Metrics(0, 0, None, None, None, None, None, None, 0.0, None, None)
    return Metrics(
        n=int(len(df)),
        wins=int(df["side_won"].sum()),
        win_rate=float(df["side_won"].mean()),
        avg_truth=float(df["truth_prob"].mean()),
        avg_price=float(df["price"].mean()),
        avg_entry=float(df["entry"].mean()),
        avg_truth_discount=float(df["truth_discount"].mean()),
        avg_truth_ev=float(df["truth_ev"].mean()),
        realized_pnl_per_1usd=float(df["pnl_per_dollar"].sum()),
        realized_roi=float(df["pnl_per_dollar"].mean()),
        median_elapsed_min=float(df["elapsed_min"].median()),
    )


def _first_per_game_side(df: pd.DataFrame) -> pd.DataFrame:
    if len(df) == 0:
        return df.copy()
    return (
        df.sort_values(["gamePk", "side", "ts"])
        .groupby(["gamePk", "side"], as_index=False)
        .first()
    )


def load_panel(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    needed = [
        "gamePk", "game_date", "slug", "side", "ts", "elapsed_min", "inning",
        "half", "outs", "base_mask", "home_score", "away_score", "home_hits",
        "away_hits", "price", "entry", "ref_price", "drop_from_ref",
        "side_wp_neutral", "side_won", "pnl_per_dollar", "side_score_diff",
        "total_score", "total_hits",
    ]
    missing = [c for c in needed if c not in df.columns]
    if missing:
        raise ValueError(f"panel missing columns: {missing}")
    df = df[needed].copy()
    df["truth_prob"] = pd.to_numeric(df["side_wp_neutral"], errors="coerce")
    df["price"] = pd.to_numeric(df["price"], errors="coerce")
    df["entry"] = pd.to_numeric(df["entry"], errors="coerce")
    df["side_won"] = pd.to_numeric(df["side_won"], errors="coerce")
    df["pnl_per_dollar"] = pd.to_numeric(df["pnl_per_dollar"], errors="coerce")
    df = df.dropna(subset=["truth_prob", "price", "entry", "side_won", "pnl_per_dollar"])
    df = df[
        df["truth_prob"].between(0.001, 0.999)
        & df["entry"].between(0.05, 0.95)
        & df["price"].between(0.001, 0.999)
    ].copy()
    df["truth_discount"] = df["truth_prob"] - df["price"]
    df["market_error"] = df["price"] - df["truth_prob"]
    df["truth_ev"] = df["truth_prob"] / df["entry"] - 1.0
    df["month"] = pd.to_datetime(df["game_date"]).dt.to_period("M").astype(str)
    return df


def early_universe(df: pd.DataFrame) -> pd.DataFrame:
    return df[
        (df["inning"] <= 4)
        & df["elapsed_min"].between(0, 150)
        & df["price"].between(0.05, 0.95)
    ].copy()


def dip_events(df: pd.DataFrame, drop_thr: float) -> pd.DataFrame:
    mask = (
        (df["inning"] <= 4)
        & df["elapsed_min"].between(0, 150)
        & df["price"].between(0.15, 0.45)
        & (df["drop_from_ref"] >= drop_thr)
        & (df["side_score_diff"] >= -1)
    )
    return _first_per_game_side(df.loc[mask].copy())


def combined_rule_events(df: pd.DataFrame, drop_thr: float, discount_thr: float | None) -> pd.DataFrame:
    mask = (
        (df["inning"] <= 4)
        & df["elapsed_min"].between(0, 150)
        & df["price"].between(0.15, 0.45)
        & (df["drop_from_ref"] >= drop_thr)
        & (df["side_score_diff"] >= -1)
    )
    if discount_thr is not None:
        mask &= df["truth_discount"] >= discount_thr
    return _first_per_game_side(df.loc[mask].copy())


def calibration_table(df: pd.DataFrame, prob_col: str, label: str) -> pd.DataFrame:
    bins = np.linspace(0, 1, 11)
    tmp = df.copy()
    tmp["bucket"] = pd.cut(tmp[prob_col], bins=bins, include_lowest=True)
    rows = []
    for bucket, grp in tmp.groupby("bucket", observed=True):
        if len(grp) == 0:
            continue
        pred = grp[prob_col].astype(float)
        actual = grp["side_won"].astype(float)
        rows.append({
            "source": label,
            "bucket": str(bucket),
            "n": int(len(grp)),
            "avg_prob": float(pred.mean()),
            "actual_win_rate": float(actual.mean()),
            "calibration_error": float(actual.mean() - pred.mean()),
            "brier": float(np.mean((pred - actual) ** 2)),
        })
    return pd.DataFrame(rows)


def correlation_summary(df: pd.DataFrame) -> dict:
    price = df["price"].astype(float)
    truth = df["truth_prob"].astype(float)
    actual = df["side_won"].astype(float)
    return {
        "n_snapshots": int(len(df)),
        "n_game_sides": int(df[["gamePk", "side"]].drop_duplicates().shape[0]),
        "pearson_price_truth": float(price.corr(truth, method="pearson")),
        "spearman_price_truth": float(price.corr(truth, method="spearman")),
        "avg_market_error_price_minus_truth": float((price - truth).mean()),
        "mae_price_minus_truth": float((price - truth).abs().mean()),
        "brier_truth_vs_actual": float(np.mean((truth - actual) ** 2)),
        "brier_market_vs_actual": float(np.mean((price - actual) ** 2)),
    }


def rule_summary(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for drop_thr in [0.10, 0.15, 0.20]:
        for discount_thr in [-math.inf, 0.00, 0.025, 0.05, 0.075, 0.10, 0.15]:
            sub = combined_rule_events(
                df,
                drop_thr,
                None if discount_thr == -math.inf else discount_thr,
            )
            rec = {
                "drop_thr": drop_thr,
                "truth_discount_thr": None if discount_thr == -math.inf else discount_thr,
                **asdict(_metrics(sub)),
            }
            rows.append(rec)
    return pd.DataFrame(rows)


def discount_bucket_table(events: pd.DataFrame, label: str) -> pd.DataFrame:
    bins = [-np.inf, -0.10, -0.05, -0.025, 0.0, 0.025, 0.05, 0.075, 0.10, 0.15, np.inf]
    tmp = events.copy()
    tmp["discount_bucket"] = pd.cut(tmp["truth_discount"], bins=bins)
    rows = []
    for bucket, grp in tmp.groupby("discount_bucket", observed=True):
        m = _metrics(grp)
        rows.append({
            "event_set": label,
            "truth_discount_bucket": str(bucket),
            **asdict(m),
        })
    return pd.DataFrame(rows)


def month_table(events: pd.DataFrame, label: str) -> pd.DataFrame:
    rows = []
    for month, grp in events.groupby("month"):
        rows.append({"event_set": label, "month": month, **asdict(_metrics(grp))})
    return pd.DataFrame(rows)


def regressions(df: pd.DataFrame) -> dict:
    out: dict[str, dict] = {}
    early = early_universe(df)
    sample = early.sample(n=min(len(early), 50000), random_state=20260607) if len(early) > 50000 else early
    try:
        x = sm.add_constant(sample[["truth_prob"]].astype(float))
        ols = sm.OLS(sample["price"].astype(float), x).fit()
        out["snapshot_ols_price_on_truth"] = {
            "n": int(len(sample)),
            "const": float(ols.params.get("const", np.nan)),
            "truth_beta": float(ols.params.get("truth_prob", np.nan)),
            "r2": float(ols.rsquared),
            "truth_pvalue": float(ols.pvalues.get("truth_prob", np.nan)),
        }
    except Exception as exc:
        out["snapshot_ols_price_on_truth"] = {"error": str(exc)}

    for drop_thr in [0.10, 0.15, 0.20]:
        events = dip_events(df, drop_thr)
        if len(events) < 25:
            continue
        try:
            x = pd.DataFrame({
                "logit_truth": _logit(events["truth_prob"]),
                "truth_discount": events["truth_discount"].astype(float),
            })
            x = sm.add_constant(x)
            y = events["side_won"].astype(int)
            logit = sm.Logit(y, x).fit(disp=False)
            out[f"logit_actual_drop_{drop_thr:.2f}"] = {
                "n": int(len(events)),
                "const": float(logit.params.get("const", np.nan)),
                "logit_truth_beta": float(logit.params.get("logit_truth", np.nan)),
                "truth_discount_beta": float(logit.params.get("truth_discount", np.nan)),
                "truth_discount_pvalue": float(logit.pvalues.get("truth_discount", np.nan)),
                "pseudo_r2": float(logit.prsquared),
            }
        except Exception as exc:
            out[f"logit_actual_drop_{drop_thr:.2f}"] = {"error": str(exc), "n": int(len(events))}
    return out


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--panel",
        default=str(OUT_DIR / "in_game_dip_panel_2026-04-01_2026-06-06.csv"),
        help="Joined panel from in_game_dip_event_study.py",
    )
    parser.add_argument("--tag", default="2026-04-01_2026-06-06")
    args = parser.parse_args()

    panel_path = Path(args.panel)
    df = load_panel(panel_path)
    early = early_universe(df)
    first_early = _first_per_game_side(early)
    dip10 = dip_events(df, 0.10)
    dip15 = dip_events(df, 0.15)
    dip20 = dip_events(df, 0.20)

    corr = {
        "early_snapshots": correlation_summary(early),
        "first_early_game_side": correlation_summary(first_early),
        "dip10_events": correlation_summary(dip10),
        "dip15_events": correlation_summary(dip15),
        "dip20_events": correlation_summary(dip20),
    }
    calib = pd.concat([
        calibration_table(first_early, "truth_prob", "truth_first_early"),
        calibration_table(first_early, "price", "market_first_early"),
        calibration_table(dip10, "truth_prob", "truth_dip10"),
        calibration_table(dip10, "price", "market_dip10"),
    ], ignore_index=True)
    rules = rule_summary(df)
    buckets = pd.concat([
        discount_bucket_table(dip10, "drop10"),
        discount_bucket_table(dip15, "drop15"),
        discount_bucket_table(dip20, "drop20"),
    ], ignore_index=True)
    months = pd.concat([
        month_table(combined_rule_events(df, 0.10, 0.05), "drop10_discount5c"),
        month_table(combined_rule_events(df, 0.15, 0.05), "drop15_discount5c"),
        month_table(combined_rule_events(df, 0.20, 0.05), "drop20_discount5c"),
    ], ignore_index=True)
    regs = regressions(df)

    out_prefix = OUT_DIR / f"truth_market_{args.tag}"
    calib.to_csv(out_prefix.with_name(out_prefix.name + "_calibration.csv"), index=False)
    rules.to_csv(out_prefix.with_name(out_prefix.name + "_rules.csv"), index=False)
    buckets.to_csv(out_prefix.with_name(out_prefix.name + "_discount_buckets.csv"), index=False)
    months.to_csv(out_prefix.with_name(out_prefix.name + "_months.csv"), index=False)
    payload = {
        "panel": str(panel_path),
        "tag": args.tag,
        "correlation": corr,
        "regressions": regs,
        "outputs": {
            "calibration_csv": str(out_prefix.with_name(out_prefix.name + "_calibration.csv")),
            "rules_csv": str(out_prefix.with_name(out_prefix.name + "_rules.csv")),
            "discount_buckets_csv": str(out_prefix.with_name(out_prefix.name + "_discount_buckets.csv")),
            "months_csv": str(out_prefix.with_name(out_prefix.name + "_months.csv")),
        },
    }
    json_path = out_prefix.with_name(out_prefix.name + "_summary.json")
    json_path.write_text(json.dumps(payload, indent=2))

    print("CORRELATION")
    print(json.dumps(corr, indent=2))
    print("\nRULES")
    print(rules.to_string(index=False))
    print("\nMONTHS")
    print(months.to_string(index=False))
    print(f"\nWrote {json_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
