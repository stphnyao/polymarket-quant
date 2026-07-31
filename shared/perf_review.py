#!/usr/bin/env python3
"""Cross-sport rolling performance review.

Runs daily (or weekly via systemd timer) and posts a Discord embed
summarizing each sport's recent performance — rolling 30-bet metrics
that catch model decay before it shows in cumulative stats.

For each sport that has /opt/paper-*/data/paper_trades.csv:
  - n bets (last 30 settled)
  - hit rate (last 30 settled)
  - PnL/$ staked (last 30 settled)
  - cumulative PnL (all-time)
  - rolling 7-day bet count (activity health)
  - soft alert if any of:
      hit rate < 50% for 30+ bets
      PnL/$ < -10% for 30+ bets
      bet count = 0 for 7+ days (model went quiet)

Each sport stores paper trades slightly differently:
  - MLB:    outcome ∈ {W, L, PEND, SUPERSEDED}, pnl as string
  - NBA:    outcome ∈ {W, L, PEND, PUSH}, pnl as string
  - WNBA:   won ∈ {0, 1, NaN}, net_pnl as numeric
  - Tennis: outcome ∈ {W, L, NaN}, pnl as string
  - LoL:    won ∈ {0, 1, NaN}, pnl as numeric

This script normalizes the columns to a common (bet, won, pnl, stake)
schema for each sport.

Run:
    python3 shared/perf_review.py
    python3 shared/perf_review.py --no-discord    # CI / dry-run
    python3 shared/perf_review.py --window 60      # rolling 60-bet window
"""
from __future__ import annotations

import argparse
import os
import sys
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pandas as pd
import requests


PASS_GREEN = 0x2ECC71
WARN_YELLOW = 0xF39C12
FAIL_RED = 0xE74C3C

DEFAULT_WINDOW = 30           # rolling bet count for headline metrics
DEFAULT_ACTIVITY_DAYS = 7     # alert if no bets in this many days
MIN_HIT_RATE = 0.50           # alert below this
MIN_PNL_RATIO = -0.10         # alert below this (PnL/$ staked)


MLB_ROOT = Path(os.environ.get("MLB_ROOT", "/opt/paper-mlb"))
NBA_ROOT = Path(os.environ.get("NBA_ROOT", "/opt/paper-rapm"))
WNBA_ROOT = Path(os.environ.get("WNBA_ROOT", "/opt/paper-wnba"))
TENNIS_ROOT = Path(os.environ.get("TENNIS_ROOT", "/opt/paper-tennis"))
LOL_ROOT = Path(os.environ.get("LOL_ROOT", "/opt/paper-lol"))
SC2_ROOT = Path(os.environ.get("SC2_ROOT", "/opt/paper-sc2"))


@dataclass
class SportPerf:
    sport: str
    csv_exists: bool
    n_total: int                 # all rows
    n_bets: int                  # bet=1 / decision=BET
    n_settled: int               # outcome known
    n_recent_settled: int        # in rolling window
    hit_rate: float | None       # rolling
    pnl_per_dollar: float | None # rolling
    cumulative_pnl: float        # all-time
    cumulative_staked: float
    # Mean of per-bet return (pnl/stake), all-time. Reported alongside the
    # dollar-weighted figure because stake dispersion is large in paper
    # (tennis runs 19.8x max/min) and the Kelly signal driving it is
    # anti-predictive: in-band tennis lift over the implied rate FALLS as
    # claimed edge rises (+12.7pp low-edge vs +2.5pp high-edge). The two
    # differ materially and in both directions — tennis -8.4% vs +0.8%,
    # SC2 +7.9% vs +25.9%, LoL +6.3% vs -1.5%.
    cum_return_equal: float | None
    last_decision_at: str | None
    last_bet_at: str | None
    days_since_last_bet: float | None
    alerts: list[str]


def _norm_mlb(csv: Path, window: int, variant: str = "D2") -> SportPerf:
    """MLB schema: outcome ∈ {W, L, PEND, SUPERSEDED}, pnl as string.

    Default filters to variant D2 (production primary since 2026-05-26,
    when D12 was demoted after slice-level over-tilt vs D2 — see
    feedback-d12-ensemble-overtilts-vs-d2). History: D (5/17 rollback),
    D1 (5/16), D2 (5/17 promo), D12 (5/19 promo → 5/26 demote), D2
    re-promoted 5/26. Other variants live in the same CSV; pass
    `variant` to scope to a specific one for the dashboard dropdown."""
    return _norm_outcome_string(csv, "mlb", window,
                                  outcome_col="outcome",
                                  pnl_col="pnl",
                                  decision_col="decision",
                                  win_value="W",
                                  loss_value="L",
                                  variant_filter=variant)


def _norm_mlb_all_variants(csv: Path, window: int) -> dict[str, SportPerf]:
    """Compute SportPerf for each MLB variant present in the CSV. Used by
    the dashboard's per-variant dropdown.

    Restored 2026-05-19 after the function was accidentally lost in a
    refactor (caught when D12 promotion needed variants_breakdown to
    show D2 + D12 side-by-side)."""
    try:
        df = pd.read_csv(csv, low_memory=False)
    except Exception:
        return {}
    if "variant" not in df.columns:
        return {}
    variants = sorted({str(v) for v in df["variant"].dropna().tolist()
                            if str(v) and str(v) != "nan"})
    return {v: _norm_mlb(csv, window, variant=v) for v in variants}


def _norm_nba(csv: Path, window: int) -> SportPerf:
    """NBA schema: outcome ∈ {W, L, PEND, PUSH}, pnl as string."""
    return _norm_outcome_string(csv, "nba", window,
                                  outcome_col="outcome",
                                  pnl_col="pnl",
                                  decision_col="decision",
                                  win_value="W",
                                  loss_value="L")


def _norm_tennis(csv: Path, window: int) -> SportPerf:
    """Tennis (combined): outcome ∈ {W, L, NaN}, pnl as string."""
    return _norm_outcome_string(csv, "tennis", window,
                                  outcome_col="outcome",
                                  pnl_col="pnl",
                                  decision_col="decision",
                                  win_value="W",
                                  loss_value="L")


def _norm_tennis_tour(csv: Path, tour: str, window: int) -> SportPerf:
    """Tennis filtered to one tour (atp or wta)."""
    return _norm_outcome_string(csv, tour, window,
                                  outcome_col="outcome",
                                  pnl_col="pnl",
                                  decision_col="decision",
                                  win_value="W",
                                  loss_value="L",
                                  tour_filter=tour)


def _norm_outcome_string(csv: Path, label: str, window: int,
                            outcome_col: str, pnl_col: str,
                            decision_col: str, win_value: str,
                            loss_value: str,
                            tour_filter: str | None = None,
                            variant_filter: str | None = None) -> SportPerf:
    if not csv.exists():
        return SportPerf(label, False, 0, 0, 0, 0, None, None, 0.0, 0.0,
                          None, None, None, [f"paper_trades.csv missing"])
    df = pd.read_csv(csv)
    if tour_filter is not None and "tour" in df.columns:
        df = df[df["tour"].astype(str).str.lower() == tour_filter.lower()].copy()
    if variant_filter is not None and "variant" in df.columns:
        df = df[df["variant"].astype(str) == variant_filter].copy()
    n_total = len(df)
    is_bet = (df.get(decision_col, "") == "BET") & (
        df.get(outcome_col, "").fillna("") != "SUPERSEDED")
    n_bets = int(is_bet.sum())
    settled_mask = is_bet & df[outcome_col].isin([win_value, loss_value])
    settled = df[settled_mask].copy()
    settled[pnl_col] = pd.to_numeric(settled[pnl_col], errors="coerce")
    settled["stake"] = pd.to_numeric(settled.get("stake"), errors="coerce")
    return _build_sport_perf(label, n_total, n_bets, settled,
                                pnl_series=settled[pnl_col],
                                stake_series=settled["stake"],
                                won_series=(settled[outcome_col] == win_value),
                                df_all=df, decision_col=decision_col,
                                window=window)


def _norm_wnba(csv: Path, window: int) -> SportPerf:
    if not csv.exists():
        return SportPerf("wnba", False, 0, 0, 0, 0, None, None, 0.0, 0.0,
                          None, None, None, ["paper_trades.csv missing"])
    df = pd.read_csv(csv)
    n_total = len(df)
    is_bet = df.get("decision", "") == "BET"
    n_bets = int(is_bet.sum())
    if "won" not in df.columns:
        # No settled rows yet (column not initialized)
        df["won"] = pd.NA
    settled_mask = is_bet & df["won"].notna()
    settled = df[settled_mask].copy()
    settled["stake"] = pd.to_numeric(settled.get("stake"), errors="coerce")
    settled["net_pnl"] = pd.to_numeric(settled.get("net_pnl"), errors="coerce")
    return _build_sport_perf("wnba", n_total, n_bets, settled,
                                pnl_series=settled["net_pnl"],
                                stake_series=settled["stake"],
                                won_series=(settled["won"] == 1),
                                df_all=df, decision_col="decision",
                                window=window)


def _norm_lol(csv: Path, window: int) -> SportPerf:
    if not csv.exists():
        return SportPerf("lol", False, 0, 0, 0, 0, None, None, 0.0, 0.0,
                          None, None, None, ["paper_trades.csv missing"])
    df = pd.read_csv(csv)
    n_total = len(df)
    is_bet = df.get("bet", 0).astype(bool) if "bet" in df.columns else None
    if is_bet is None:
        is_bet = df.get("decision", "") == "BET"
    n_bets = int(is_bet.sum())
    if "won" not in df.columns:
        df["won"] = pd.NA
    settled_mask = is_bet & df["won"].notna()
    settled = df[settled_mask].copy()
    settled["stake"] = pd.to_numeric(settled.get("stake"), errors="coerce")
    settled["pnl"] = pd.to_numeric(settled.get("pnl"), errors="coerce")
    return _build_sport_perf("lol", n_total, n_bets, settled,
                                pnl_series=settled["pnl"],
                                stake_series=settled["stake"],
                                won_series=(settled["won"] == 1),
                                df_all=df, decision_col="bet",
                                window=window)


def _build_sport_perf(label: str, n_total: int, n_bets: int, settled: pd.DataFrame,
                        pnl_series, stake_series, won_series,
                        df_all: pd.DataFrame, decision_col: str,
                        window: int) -> SportPerf:
    n_settled = len(settled)
    # Rolling-window slice (most recent N settled by index — settled CSVs
    # are written chronologically)
    recent = settled.tail(window)
    n_recent = len(recent)
    if n_recent > 0:
        won_recent = won_series.tail(window)
        hit_rate = float(won_recent.mean())
        pnl_recent = pnl_series.tail(window)
        stake_recent = stake_series.tail(window)
        if stake_recent.sum() > 0:
            pnl_per_dollar = float(pnl_recent.sum() / stake_recent.sum())
        else:
            pnl_per_dollar = None
    else:
        hit_rate = None
        pnl_per_dollar = None
    cum_pnl = float(pnl_series.sum()) if len(pnl_series) > 0 else 0.0
    cum_staked = float(stake_series.sum()) if len(stake_series) > 0 else 0.0
    _stk = pd.to_numeric(stake_series, errors="coerce")
    _pnl = pd.to_numeric(pnl_series, errors="coerce")
    _ok = _stk > 0
    _ret = (_pnl[_ok] / _stk[_ok]).dropna()
    cum_return_equal = float(_ret.mean()) if len(_ret) > 0 else None
    # Activity check
    last_decision_at = None
    last_bet_at = None
    days_since = None
    if "decision_at_utc" in df_all.columns or "game_date" in df_all.columns:
        ts_col = "decision_at_utc" if "decision_at_utc" in df_all.columns else "game_date"
        ts_recent = pd.to_datetime(df_all[ts_col], errors="coerce").dropna()
        if len(ts_recent) > 0:
            last_decision_at = str(ts_recent.max().date())
        if n_bets > 0:
            if decision_col == "bet":
                bet_mask = df_all["bet"].fillna(0).astype(int) == 1
            else:
                bet_mask = df_all[decision_col] == "BET"
            bet_ts = pd.to_datetime(df_all.loc[bet_mask, ts_col],
                                      errors="coerce").dropna()
            if len(bet_ts) > 0:
                last_bet_dt = bet_ts.max()
                last_bet_at = str(last_bet_dt.date())
                # Compute days-since safely with tz-aware now
                now = pd.Timestamp.now(tz="UTC")
                if last_bet_dt.tz is None:
                    last_bet_dt_aware = last_bet_dt.tz_localize("UTC")
                else:
                    last_bet_dt_aware = last_bet_dt.tz_convert("UTC")
                days_since = float((now - last_bet_dt_aware).total_seconds() / 86400.0)

    alerts = []
    if hit_rate is not None and n_recent >= 10 and hit_rate < MIN_HIT_RATE:
        alerts.append(f"hit rate {hit_rate*100:.1f}% < {MIN_HIT_RATE*100:.0f}%")
    if pnl_per_dollar is not None and n_recent >= 10 and pnl_per_dollar < MIN_PNL_RATIO:
        alerts.append(f"PnL/$ {pnl_per_dollar*100:.1f}% < {MIN_PNL_RATIO*100:.0f}%")
    if days_since is not None and days_since > DEFAULT_ACTIVITY_DAYS:
        alerts.append(f"no bet in {days_since}d (model silent)")

    return SportPerf(
        sport=label, csv_exists=True, n_total=n_total, n_bets=n_bets,
        n_settled=n_settled, n_recent_settled=n_recent,
        hit_rate=hit_rate, pnl_per_dollar=pnl_per_dollar,
        cumulative_pnl=cum_pnl, cumulative_staked=cum_staked,
        cum_return_equal=cum_return_equal,
        last_decision_at=last_decision_at, last_bet_at=last_bet_at,
        days_since_last_bet=days_since, alerts=alerts,
    )


def collect_mlb_variants(window: int) -> dict[str, SportPerf]:
    """Per-variant SportPerf for MLB. Exposes A/B/C/D/D1/D2/D12
    separately so the dashboard can render a per-variant dropdown."""
    return _norm_mlb_all_variants(MLB_ROOT / "data" / "paper_trades.csv",
                                          window)


def collect_all(window: int) -> dict[str, SportPerf]:
    tennis_csv = TENNIS_ROOT / "data" / "paper_trades.csv"
    return {
        "mlb": _norm_mlb(MLB_ROOT / "data" / "paper_trades.csv", window),
        "nba": _norm_nba(NBA_ROOT / "data" / "paper_trades.csv", window),
        "wnba": _norm_wnba(WNBA_ROOT / "data" / "paper_trades.csv", window),
        "tennis": _norm_tennis(tennis_csv, window),
        "atp": _norm_tennis_tour(tennis_csv, "atp", window),
        "wta": _norm_tennis_tour(tennis_csv, "wta", window),
        "lol": _norm_lol(LOL_ROOT / "data" / "paper_trades.csv", window),
        # SC2 — scaffold-only as of 2026-05-17. CSV won't exist until
        # predict_today.py ships. Reuses the tennis-shaped "outcome=W/L"
        # normalizer so it'll work the moment paper_trades.csv lands.
        "sc2": _norm_outcome_string(
            SC2_ROOT / "data" / "paper_trades.csv", "sc2", window,
            outcome_col="outcome", pnl_col="pnl",
            decision_col="decision", win_value="W", loss_value="L"),
    }


def format_row(perf: SportPerf, window: int) -> str:
    if not perf.csv_exists:
        return f"`paper_trades.csv missing`"
    if perf.n_recent_settled == 0:
        return (f"bets={perf.n_bets}  settled={perf.n_settled}  "
                f"(no settled in last {window} — too early)")
    hit = perf.hit_rate or 0
    pnl_pct = (perf.pnl_per_dollar or 0) * 100
    cum_pnl_pct = (perf.cumulative_pnl / perf.cumulative_staked * 100
                    if perf.cumulative_staked > 0 else 0)
    parts = [
        f"L{window}: n={perf.n_recent_settled} hit={hit*100:.1f}% PnL/$={pnl_pct:+.1f}%",
        f"all: n={perf.n_settled} cum=${perf.cumulative_pnl:+.2f}/${perf.cumulative_staked:.0f} ({cum_pnl_pct:+.1f}%)",
    ]
    if perf.days_since_last_bet is not None:
        parts.append(f"last bet {perf.days_since_last_bet:.0f}d ago")
    if perf.alerts:
        parts.append("⚠️ " + " · ".join(perf.alerts))
    return "  ".join(parts)


def build_embed(perfs: dict[str, SportPerf], window: int) -> dict:
    any_alerts = any(p.alerts for p in perfs.values())
    color = WARN_YELLOW if any_alerts else PASS_GREEN
    emoji = "⚠️" if any_alerts else "📊"
    title = f"{emoji} Cross-sport perf review (rolling-{window} bets)"
    fields = []
    for sport, perf in perfs.items():
        fields.append({
            "name": sport,
            "value": format_row(perf, window),
            "inline": False,
        })
    return {
        "title": title,
        "color": color,
        "fields": fields,
        "footer": {"text": datetime.now(timezone.utc).strftime(
            "%Y-%m-%d %H:%M UTC")},
    }


def write_performance_md(perfs: dict[str, SportPerf], window: int,
                            out_path: Path) -> Path:
    """Write a GitHub-viewable performance dashboard.

    The file is overwritten on every run so the committed snapshot always
    reflects the most recent settle. The table is intentionally compact —
    one row per sport — so it diffs cleanly in git history.
    """
    ts = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    lines: list[str] = []
    lines.append("# Performance — cross-sport rolling snapshot")
    lines.append("")
    lines.append(f"_Auto-generated by `shared/perf_review.py` — last run "
                 f"{ts}. Rolling window: {window} settled bets._")
    lines.append("")
    lines.append("For methodology and per-sport detail see "
                 "[MODELS.md](../MODELS.md) and each sport's "
                 "`MODEL_FRAMEWORK.md`.")
    lines.append("")
    lines.append(f"| sport | L{window} n | L{window} hit | L{window} PnL/$ |"
                 " cum n | cum PnL | cum staked | cum PnL/$ |"
                 " cum PnL/bet | last bet | alerts |")
    lines.append("|---|---|---|---|---|---|---|---|---|---|---|")
    for sport, perf in perfs.items():
        if not perf.csv_exists:
            lines.append(f"| {sport} | — | — | — | — | — | — | — | — | — |"
                         f" `paper_trades.csv missing` |")
            continue
        n_recent = perf.n_recent_settled
        if n_recent == 0:
            recent_hit = "—"
            recent_pnl = "—"
        else:
            recent_hit = f"{(perf.hit_rate or 0)*100:.1f}%"
            recent_pnl = f"{(perf.pnl_per_dollar or 0)*100:+.1f}%"
        cum_ratio = (perf.cumulative_pnl / perf.cumulative_staked
                       if perf.cumulative_staked > 0 else 0.0)
        eq_str = ("—" if perf.cum_return_equal is None
                  else f"{perf.cum_return_equal*100:+.1f}%")
        last_bet = perf.last_bet_at or "—"
        alerts = "; ".join(perf.alerts) if perf.alerts else "—"
        lines.append(
            f"| {sport} | {n_recent} | {recent_hit} | {recent_pnl} |"
            f" {perf.n_settled} | ${perf.cumulative_pnl:+.2f} |"
            f" ${perf.cumulative_staked:.0f} | {cum_ratio*100:+.1f}% |"
            f" {eq_str} | {last_bet} | {alerts} |"
        )
    lines.append("")
    lines.append("Alert thresholds:")
    lines.append(f"- hit rate < {MIN_HIT_RATE*100:.0f}% over "
                 f"{window} bets (≥10 required)")
    lines.append(f"- PnL/$ < {MIN_PNL_RATIO*100:.0f}% over "
                 f"{window} bets (≥10 required)")
    lines.append(f"- no bet in {DEFAULT_ACTIVITY_DAYS}+ days "
                 "(model went silent)")
    lines.append("")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(lines))
    return out_path


def discord_post(embed: dict) -> None:
    webhook = (os.environ.get("PERF_DISCORD_WEBHOOK")
                or os.environ.get("HEALTH_DISCORD_WEBHOOK")
                or os.environ.get("MLB_DISCORD_WEBHOOK")
                or "")
    if not webhook:
        print("[discord] no webhook configured", file=sys.stderr)
        return
    prefix = os.environ.get("PERF_DISCORD_PREFIX", "[perf]")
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
                       WNBA_ROOT / ".env",
                       TENNIS_ROOT / ".env", LOL_ROOT / ".env"):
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
    ap.add_argument("--window", type=int, default=DEFAULT_WINDOW,
                    help=f"rolling bet window (default {DEFAULT_WINDOW})")
    ap.add_argument("--no-discord", action="store_true")
    ap.add_argument("--write-docs", type=Path,
                    default=None,
                    help="path to write docs/PERFORMANCE.md "
                         "(skip if not set)")
    args = ap.parse_args()

    perfs = collect_all(args.window)
    print(f"=== Cross-sport perf review (rolling-{args.window}) "
          f"@ {datetime.now(timezone.utc).isoformat()} ===")
    for sport, perf in perfs.items():
        print(f"  {sport:<7s}  {format_row(perf, args.window)}")

    n_alerts = sum(len(p.alerts) for p in perfs.values())
    print(f"\n=== {n_alerts} alert(s) across {len(perfs)} sports ===")

    if args.write_docs is not None:
        out = write_performance_md(perfs, args.window, args.write_docs)
        print(f"[docs] wrote performance snapshot → {out}")

    if not args.no_discord:
        discord_post(build_embed(perfs, args.window))

    return 0


if __name__ == "__main__":
    sys.exit(main())
