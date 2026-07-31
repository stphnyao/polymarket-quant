#!/usr/bin/env python3
"""Build a LoL series-winner realistic-fill dataset from PMXT hourly Parquet.

The existing ``series_dataset_with_ask.parquet`` is built from Predexon
snapshots. This script mirrors its output schema, but reconstructs top-of-book
quotes from PMXT's public hourly archive and writes a separate file:

    data/historical/series_dataset_with_pmxt_ask.parquet

Rows are anchored at the OpenEsports series timestamp minus five minutes, which
matches the current series ASK builder.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from collections import defaultdict
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from decimal import Decimal
from pathlib import Path

import duckdb
import pandas as pd
import requests

sys.path.insert(0, str(Path(__file__).resolve().parent))
from benter_seasonal_eval import (  # noqa: E402
    is_sister_team,
    join_pm_to_series,
    load_pm,
    normalize_team,
)

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data" / "historical"
PMXT_BASE = "https://r2v2.pmxt.dev"
DEFAULT_OUT = DATA / "series_dataset_with_pmxt_ask.parquet"
DEFAULT_CACHE = DATA / "pmxt_series_snapshots.json"
VALID_MIN = 0.01
VALID_MAX = 0.99


@dataclass(frozen=True)
class TokenJob:
    key: str
    asset_id: str
    asof_utc: datetime
    oe_ts: int
    series_id: str
    slug: str
    side: str


@dataclass
class Snapshot:
    asset_id: str
    bid: float | None = None
    ask: float | None = None
    bid_size: float | None = None
    ask_size: float | None = None
    fill_1usd: float | None = None
    mid: float | None = None
    spread: float | None = None
    last_trade_price: float | None = None
    source: str | None = None
    source_ts: str | None = None
    quote_ts: str | None = None
    trade_ts: str | None = None

    def finalize(self) -> None:
        if self.bid is not None and self.ask is not None:
            self.mid = (self.bid + self.ask) / 2.0
            self.spread = self.ask - self.bid
            self.source = "book_mid"
            self.source_ts = self.quote_ts
        elif self.last_trade_price is not None:
            self.mid = self.last_trade_price
            self.source = "last_trade_price"
            self.source_ts = self.trade_ts


def _parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--start-date", default="2026-04-15",
                    help="Only include OE-matched series on/after YYYY-MM-DD.")
    ap.add_argument("--end-date", default=None,
                    help="Only include OE-matched series before YYYY-MM-DD.")
    ap.add_argument("--lookback-hours", type=int, default=24,
                    help="How far back from OE tip to scan for a quote.")
    ap.add_argument("--max-series", type=int, default=None,
                    help="Cap matched series for a quick smoke test.")
    ap.add_argument("--out", default=str(DEFAULT_OUT),
                    help="Output Parquet path.")
    ap.add_argument("--cache-path", default=str(DEFAULT_CACHE),
                    help="Checkpoint JSON keyed by token@oe_ts.")
    ap.add_argument("--request-timeout", type=float, default=8.0,
                    help="HTTP HEAD timeout for PMXT hourly files.")
    ap.add_argument("--flush-every", type=int, default=10,
                    help="Flush checkpoint after this many event-hour groups.")
    ap.add_argument("--include-depth", action="store_true",
                    help="Also read bids/asks depth columns for sizes/fill.")
    return ap.parse_args()


def _to_dt(s: str) -> datetime:
    s = str(s).strip()
    if " " in s and "T" not in s:
        s = s.replace(" ", "T", 1)
    s = s.replace("Z", "+00:00")
    if s.endswith("+00"):
        s = s + ":00"
    dt = datetime.fromisoformat(s)
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


def _ts_utc(value) -> pd.Timestamp:
    ts = pd.Timestamp(value)
    if ts.tzinfo is None:
        return ts.tz_localize("UTC")
    return ts.tz_convert("UTC")


def _oe_unix(value) -> int:
    return int(_ts_utc(value).timestamp())


def _to_float(value) -> float | None:
    if value is None:
        return None
    if isinstance(value, Decimal):
        value = float(value)
    try:
        if pd.isna(value):
            return None
    except (TypeError, ValueError):
        pass
    try:
        out = float(value)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(out):
        return None
    return out


def _valid_price(value) -> float | None:
    out = _to_float(value)
    if out is None or not (VALID_MIN < out < VALID_MAX):
        return None
    return out


def _normalize_ts(value) -> str | None:
    if value is None:
        return None
    try:
        ts = _ts_utc(value)
    except Exception:
        return None
    return ts.isoformat()


def _parse_levels(raw) -> list[dict[str, float | None]]:
    if raw is None:
        return []
    try:
        if pd.isna(raw):
            return []
    except (TypeError, ValueError):
        pass
    levels = raw
    if isinstance(raw, str):
        try:
            levels = json.loads(raw)
        except json.JSONDecodeError:
            return []
    if not isinstance(levels, (list, tuple)):
        return []

    out: list[dict[str, float | None]] = []
    for level in levels:
        price = size = None
        if isinstance(level, dict):
            price = level.get("price")
            size = level.get("size")
        elif isinstance(level, (list, tuple)) and level:
            price = level[0]
            if len(level) > 1:
                size = level[1]
        p = _valid_price(price)
        if p is None:
            continue
        out.append({"price": p, "size": _to_float(size)})
    return out


def _top_level(raw, side: str) -> tuple[float | None, float | None]:
    levels = _parse_levels(raw)
    if not levels:
        return None, None
    if side == "bid":
        top = max(levels, key=lambda x: float(x["price"]))
    else:
        top = min(levels, key=lambda x: float(x["price"]))
    return float(top["price"]), top.get("size")


def _effective_fill(raw_asks, target_usd: float = 1.0) -> float | None:
    asks = sorted(_parse_levels(raw_asks), key=lambda x: float(x["price"]))
    if not asks:
        return None
    cost = 0.0
    contracts = 0.0
    for ask in asks:
        price = float(ask["price"])
        size = ask.get("size")
        if size is None or size <= 0:
            continue
        remaining = target_usd - cost
        if remaining <= 0:
            break
        take = min(size, remaining / price)
        cost += take * price
        contracts += take
        if cost >= target_usd * 0.999:
            break
    if contracts <= 0 or cost < target_usd * 0.5:
        return None
    return cost / contracts


def _load_json(path: Path) -> dict:
    if not path.exists():
        return {}
    try:
        return json.loads(path.read_text())
    except Exception:
        return {}


def _save_json(path: Path, obj: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj))
    tmp.replace(path)


def _snapshot_to_dict(snap: Snapshot, job: TokenJob,
                      lookback_hours: int) -> dict:
    snap.finalize()
    return {
        "asset_id": snap.asset_id,
        "asof_utc": job.asof_utc.isoformat(),
        "oe_ts": job.oe_ts,
        "bid": snap.bid,
        "ask": snap.ask,
        "bid_size": snap.bid_size,
        "ask_size": snap.ask_size,
        "fill_1usd": snap.fill_1usd,
        "mid": snap.mid,
        "spread": snap.spread,
        "last_trade_price": snap.last_trade_price,
        "source": snap.source,
        "source_ts": snap.source_ts,
        "quote_ts": snap.quote_ts,
        "trade_ts": snap.trade_ts,
        "lookback_hours": lookback_hours,
    }


class PmxtReader:
    def __init__(self, include_depth: bool = False,
                 request_timeout: float = 8.0) -> None:
        self.include_depth = include_depth
        self.request_timeout = request_timeout
        self.con = duckdb.connect()
        self.con.execute("SET TimeZone='UTC'")
        try:
            self.con.execute("INSTALL httpfs; LOAD httpfs;")
        except Exception:
            self.con.execute("LOAD httpfs;")
        self._url_exists: dict[str, bool] = {}

    def hour_url(self, hour: datetime) -> str:
        h = hour.astimezone(timezone.utc).replace(
            minute=0, second=0, microsecond=0)
        return f"{PMXT_BASE}/polymarket_orderbook_{h.strftime('%Y-%m-%dT%H')}.parquet"

    def url_exists(self, url: str) -> bool:
        if url not in self._url_exists:
            try:
                resp = requests.head(url, timeout=self.request_timeout)
                self._url_exists[url] = bool(resp.status_code == 200)
            except Exception:
                self._url_exists[url] = False
        return self._url_exists[url]

    def query_hour(self, url: str, assets: list[str],
                   max_asof_utc: datetime) -> pd.DataFrame:
        if not assets or not self.url_exists(url):
            return pd.DataFrame()
        asset_sql = ",".join("'" + a.replace("'", "''") + "'" for a in assets)
        asof = max_asof_utc.astimezone(timezone.utc).isoformat()
        cols = [
            "asset_id",
            "timestamp_received",
            "event_type",
            "price",
            "best_bid",
            "best_ask",
        ]
        if self.include_depth:
            cols.extend(["bids", "asks"])
        sql = f"""
            SELECT {", ".join(cols)}
            FROM read_parquet('{url}')
            WHERE asset_id IN ({asset_sql})
              AND timestamp_received <= TIMESTAMPTZ '{asof}'
              AND event_type IN ('book', 'price_change', 'last_trade_price')
            ORDER BY timestamp_received, asset_id
        """
        return self.con.execute(sql).fetch_df()

    def query_hour_agg(self, url: str, jobs: list[TokenJob]) -> pd.DataFrame:
        if not jobs or not self.url_exists(url):
            return pd.DataFrame()

        def q(value: str) -> str:
            return "'" + str(value).replace("'", "''") + "'"

        values = ",".join(
            f"({q(job.key)}, {q(job.asset_id)}, "
            f"TIMESTAMPTZ '{job.asof_utc.astimezone(timezone.utc).isoformat()}')"
            for job in jobs
        )
        sql = f"""
            WITH targets(job_key, asset_id, asof_ts) AS (
                VALUES {values}
            )
            SELECT
              t.job_key,
              t.asset_id,
              arg_max(p.best_bid, p.timestamp_received)
                FILTER (
                  WHERE p.event_type IN ('book', 'price_change')
                    AND p.best_bid > {VALID_MIN}
                    AND p.best_bid < {VALID_MAX}
                ) AS best_bid,
              arg_max(p.best_ask, p.timestamp_received)
                FILTER (
                  WHERE p.event_type IN ('book', 'price_change')
                    AND p.best_ask > {VALID_MIN}
                    AND p.best_ask < {VALID_MAX}
                ) AS best_ask,
              max(p.timestamp_received)
                FILTER (
                  WHERE p.event_type IN ('book', 'price_change')
                    AND (
                      (p.best_bid > {VALID_MIN} AND p.best_bid < {VALID_MAX})
                      OR (p.best_ask > {VALID_MIN} AND p.best_ask < {VALID_MAX})
                    )
                ) AS quote_ts,
              arg_max(p.price, p.timestamp_received)
                FILTER (
                  WHERE p.event_type = 'last_trade_price'
                    AND p.price > {VALID_MIN}
                    AND p.price < {VALID_MAX}
                ) AS last_trade_price,
              max(p.timestamp_received)
                FILTER (
                  WHERE p.event_type = 'last_trade_price'
                    AND p.price > {VALID_MIN}
                    AND p.price < {VALID_MAX}
                ) AS trade_ts
            FROM targets t
            JOIN read_parquet('{url}') p
              ON p.asset_id = t.asset_id
            WHERE p.timestamp_received <= t.asof_ts
              AND p.event_type IN ('book', 'price_change', 'last_trade_price')
            GROUP BY t.job_key, t.asset_id
        """
        return self.con.execute(sql).fetch_df()

    def snapshots(self, jobs: list[TokenJob],
                  lookback_hours: int) -> dict[str, Snapshot]:
        state = {job.key: Snapshot(asset_id=job.asset_id) for job in jobs}
        job_by_key = {job.key: job for job in jobs}
        keys_by_asset: dict[str, list[str]] = defaultdict(list)
        for job in jobs:
            keys_by_asset[job.asset_id].append(job.key)

        unresolved = set(state)
        base_hour = max(job.asof_utc for job in jobs).replace(
            minute=0, second=0, microsecond=0)
        for offset in range(lookback_hours + 1):
            if not unresolved:
                break
            hour = base_hour - timedelta(hours=offset)
            url = self.hour_url(hour)
            if not self.include_depth:
                df = self.query_hour_agg(
                    url, [job_by_key[key] for key in sorted(unresolved)])
                if df.empty:
                    continue
                for _, row in df.iterrows():
                    key = str(row["job_key"])
                    if key in unresolved:
                        self._apply_agg_row(state[key], row)
                for key in list(unresolved):
                    snap = state[key]
                    if snap.bid is not None and snap.ask is not None:
                        unresolved.remove(key)
                continue

            assets = sorted({state[key].asset_id for key in unresolved})
            max_asof = max(job_by_key[key].asof_utc for key in unresolved)
            df = self.query_hour(url, assets, max_asof)
            if df.empty:
                continue

            for _, row in df.iterrows():
                asset = str(row["asset_id"])
                row_ts = _ts_utc(row["timestamp_received"]).to_pydatetime()
                for key in keys_by_asset.get(asset, []):
                    if key not in unresolved:
                        continue
                    if row_ts > job_by_key[key].asof_utc:
                        continue
                    self._apply_row(state[key], row)

            for key in list(unresolved):
                snap = state[key]
                if snap.bid is not None and snap.ask is not None:
                    unresolved.remove(key)

        for snap in state.values():
            snap.finalize()
        return state

    def _apply_agg_row(self, snap: Snapshot, row: pd.Series) -> None:
        bid = _valid_price(row.get("best_bid"))
        ask = _valid_price(row.get("best_ask"))
        if bid is not None:
            snap.bid = bid
        if ask is not None:
            snap.ask = ask
        if bid is not None or ask is not None:
            snap.quote_ts = _normalize_ts(row.get("quote_ts"))

        last_trade = _valid_price(row.get("last_trade_price"))
        if last_trade is not None:
            snap.last_trade_price = last_trade
            snap.trade_ts = _normalize_ts(row.get("trade_ts"))

    def _apply_row(self, snap: Snapshot, row: pd.Series) -> None:
        event_type = str(row.get("event_type") or "")
        ts_iso = _normalize_ts(row.get("timestamp_received"))
        if event_type in {"book", "price_change"}:
            bid = _valid_price(row.get("best_bid"))
            ask = _valid_price(row.get("best_ask"))
            bid_size = ask_size = None
            if self.include_depth:
                bid_from_levels, bid_size = _top_level(row.get("bids"), "bid")
                ask_from_levels, ask_size = _top_level(row.get("asks"), "ask")
                if bid is None:
                    bid = bid_from_levels
                if ask is None:
                    ask = ask_from_levels
            if bid is not None:
                snap.bid = bid
                if bid_size is not None:
                    snap.bid_size = bid_size
            if ask is not None:
                snap.ask = ask
                if ask_size is not None:
                    snap.ask_size = ask_size
            if self.include_depth:
                fill = _effective_fill(row.get("asks"), 1.0)
                if fill is not None:
                    snap.fill_1usd = fill
            if bid is not None or ask is not None:
                snap.quote_ts = ts_iso
        elif event_type == "last_trade_price":
            price = _valid_price(row.get("price"))
            if price is not None:
                snap.last_trade_price = price
                snap.trade_ts = ts_iso


def _series_token_map(gamma: dict, series_elo: pd.DataFrame,
                      start_ts: pd.Timestamp | None,
                      end_ts: pd.Timestamp | None) -> dict[str, dict]:
    series = series_elo.copy()
    series["date"] = pd.to_datetime(series["date"])
    series["date_only"] = series["date"].dt.date

    pair_idx: dict[tuple, list[int]] = defaultdict(list)
    for idx, row in series.iterrows():
        a = normalize_team(row.get("team_a_name", ""))
        b = normalize_team(row.get("team_b_name", ""))
        if not a or not b:
            continue
        pair_idx[(row["date_only"], tuple(sorted((a, b))))].append(idx)

    out: dict[str, dict] = {}
    skipped = defaultdict(int)
    for slug, ev in gamma.items():
        market = ev.get("market") or {}
        outcomes = market.get("outcomes") or []
        if len(outcomes) != 2:
            skipped["bad_outcomes"] += 1
            continue
        if is_sister_team(outcomes[0]) or is_sister_team(outcomes[1]):
            skipped["sister_team"] += 1
            continue
        tokens = market.get("clobTokenIds") or []
        if len(tokens) != 2:
            skipped["bad_tokens"] += 1
            continue
        gst = market.get("gameStartTime")
        if not gst:
            skipped["no_game_start"] += 1
            continue
        try:
            gst_dt = _to_dt(gst)
        except Exception:
            skipped["bad_game_start"] += 1
            continue

        pair = tuple(sorted((normalize_team(outcomes[0]),
                             normalize_team(outcomes[1]))))
        matched = None
        for delta in (0, 1, -1):
            d = (pd.Timestamp(gst_dt) + pd.Timedelta(days=delta)).date()
            idxs = pair_idx.get((d, pair), [])
            if idxs:
                matched = series.loc[idxs[-1]]
                break
        if matched is None:
            skipped["no_oe_match"] += 1
            continue

        oe_date = pd.Timestamp(matched["date"])
        if start_ts is not None and oe_date < start_ts:
            continue
        if end_ts is not None and oe_date >= end_ts:
            continue

        a_norm = normalize_team(matched["team_a_name"])
        pm_outcome0_is_a = normalize_team(outcomes[0]) == a_norm
        token_a = str(tokens[0] if pm_outcome0_is_a else tokens[1])
        token_b = str(tokens[1] if pm_outcome0_is_a else tokens[0])
        series_id = str(matched["series_id"])
        volume = _to_float(market.get("volumeNum")) or 0.0

        # If Gamma contains duplicate matches, use the most liquid market.
        prev = out.get(series_id)
        if prev is not None and volume <= prev["volume"]:
            continue
        out[series_id] = {
            "series_id": series_id,
            "slug": slug,
            "date": oe_date,
            "league": matched.get("league", "?"),
            "oe_ts": _oe_unix(oe_date),
            "token_a": token_a,
            "token_b": token_b,
            "volume": volume,
        }

    print(f"  token-map skipped: {dict(skipped)}", file=sys.stderr)
    return out


def _load_pm_p_by_sid(series_elo: pd.DataFrame) -> dict[str, float]:
    try:
        pm = load_pm()
        joined = join_pm_to_series(pm, series_elo).drop_duplicates(
            subset=["series_id"])
    except Exception as exc:
        print(f"  WARN: could not load legacy PM p_a_pm: {exc}",
              file=sys.stderr)
        return {}
    return {str(r["series_id"]): float(r["p_a_pm"])
            for _, r in joined.iterrows()}


def _cache_entry_usable(entry: dict | None, lookback_hours: int) -> bool:
    if not isinstance(entry, dict):
        return False
    return int(entry.get("lookback_hours") or 0) >= lookback_hours


def _build_jobs(records: list[dict], cache: dict,
                lookback_hours: int) -> list[TokenJob]:
    jobs: list[TokenJob] = []
    for rec in records:
        oe_ts = int(rec["oe_ts"])
        asof = datetime.fromtimestamp(oe_ts - 300, tz=timezone.utc)
        for side, token in (("a", rec["token_a"]), ("b", rec["token_b"])):
            key = f"{token}@{oe_ts}"
            if _cache_entry_usable(cache.get(key), lookback_hours):
                continue
            jobs.append(TokenJob(
                key=key,
                asset_id=str(token),
                asof_utc=asof,
                oe_ts=oe_ts,
                series_id=str(rec["series_id"]),
                slug=str(rec["slug"]),
                side=side,
            ))
    return jobs


def _entry_value(entry: dict | None, name: str):
    if not isinstance(entry, dict):
        return None
    value = entry.get(name)
    return value


def _make_output(records: list[dict], cache: dict,
                 p_by_sid: dict[str, float]) -> pd.DataFrame:
    rows = []
    n_no_snap = 0
    for rec in records:
        key_a = f"{rec['token_a']}@{rec['oe_ts']}"
        key_b = f"{rec['token_b']}@{rec['oe_ts']}"
        snap_a = cache.get(key_a)
        snap_b = cache.get(key_b)
        if not snap_a and not snap_b:
            n_no_snap += 1
            continue

        mid_a = _entry_value(snap_a, "mid")
        mid_b = _entry_value(snap_b, "mid")
        p_a_pm = p_by_sid.get(str(rec["series_id"]))
        if p_a_pm is None and mid_a is not None and mid_b is not None:
            denom = float(mid_a) + float(mid_b)
            if denom > 0:
                p_a_pm = float(mid_a) / denom

        rows.append({
            "series_id": rec["series_id"],
            "slug": rec["slug"],
            "date": rec["date"],
            "league": rec["league"],
            "p_a_pm": p_a_pm,
            "best_ask_a": _entry_value(snap_a, "ask"),
            "ask_size_a": _entry_value(snap_a, "ask_size"),
            "best_bid_a": _entry_value(snap_a, "bid"),
            "bid_size_a": _entry_value(snap_a, "bid_size"),
            "mid_a": mid_a,
            "spread_a": _entry_value(snap_a, "spread"),
            "fill_a_1usd": _entry_value(snap_a, "fill_1usd"),
            "best_ask_b": _entry_value(snap_b, "ask"),
            "ask_size_b": _entry_value(snap_b, "ask_size"),
            "best_bid_b": _entry_value(snap_b, "bid"),
            "bid_size_b": _entry_value(snap_b, "bid_size"),
            "mid_b": mid_b,
            "spread_b": _entry_value(snap_b, "spread"),
            "fill_b_1usd": _entry_value(snap_b, "fill_1usd"),
            "pmxt_source_a": _entry_value(snap_a, "source"),
            "pmxt_source_b": _entry_value(snap_b, "source"),
            "pmxt_quote_ts_a": _entry_value(snap_a, "quote_ts"),
            "pmxt_quote_ts_b": _entry_value(snap_b, "quote_ts"),
            "pmxt_trade_ts_a": _entry_value(snap_a, "trade_ts"),
            "pmxt_trade_ts_b": _entry_value(snap_b, "trade_ts"),
        })

    out = pd.DataFrame(rows)
    print(f"  skipped no PMXT snapshot: {n_no_snap:,}", file=sys.stderr)
    return out


def main() -> int:
    args = _parse_args()
    t0 = time.time()
    start_ts = pd.Timestamp(args.start_date) if args.start_date else None
    end_ts = pd.Timestamp(args.end_date) if args.end_date else None
    out_path = Path(args.out)
    cache_path = Path(args.cache_path)

    print("loading inputs", file=sys.stderr)
    gamma = json.loads((DATA / "gamma_events.json").read_text())
    series_elo = pd.read_parquet(DATA / "series_elo.parquet")
    feature_path = DATA / "feature_matrix_v8b.parquet"
    if not feature_path.exists():
        feature_path = DATA / "feature_matrix.parquet"
    feature_matrix = pd.read_parquet(feature_path)
    feature_matrix["date"] = pd.to_datetime(feature_matrix["date"])

    series_to_tokens = _series_token_map(gamma, series_elo, start_ts, end_ts)
    records = sorted(series_to_tokens.values(), key=lambda r: (r["date"], r["slug"]))
    if args.max_series is not None:
        records = records[:args.max_series]
    fm_context = feature_matrix[["series_id", "date", "league"]].drop_duplicates(
        subset=["series_id"])
    fm_by_sid = {str(r["series_id"]): r for _, r in fm_context.iterrows()}
    for rec in records:
        ctx = fm_by_sid.get(str(rec["series_id"]))
        if ctx is not None:
            rec["date"] = pd.Timestamp(ctx["date"])
            rec["league"] = ctx["league"]
            rec["oe_ts"] = _oe_unix(ctx["date"])

    p_by_sid = _load_pm_p_by_sid(series_elo)
    cache = _load_json(cache_path)
    jobs = _build_jobs(records, cache, int(args.lookback_hours))

    print(f"  gamma events:          {len(gamma):,}", file=sys.stderr)
    print(f"  matched series:        {len(records):,}", file=sys.stderr)
    if records:
        dates = pd.Series([pd.Timestamp(r["date"]) for r in records])
        print(f"  matched date range:    {dates.min()} -> {dates.max()}",
              file=sys.stderr)
    print(f"  legacy PM p_a_pm rows: {len(p_by_sid):,}", file=sys.stderr)
    print(f"  cache entries:         {len(cache):,}", file=sys.stderr)
    print(f"  PMXT token jobs:       {len(jobs):,}", file=sys.stderr)

    if jobs:
        reader = PmxtReader(
            include_depth=bool(args.include_depth),
            request_timeout=float(args.request_timeout),
        )
        groups: dict[datetime, list[TokenJob]] = defaultdict(list)
        for job in jobs:
            base = job.asof_utc.replace(minute=0, second=0, microsecond=0)
            groups[base].append(job)
        group_items = sorted(groups.items(), key=lambda x: x[0])
        n_resolved = 0
        for i, (base_hour, group_jobs) in enumerate(group_items, 1):
            gt0 = time.time()
            snaps = reader.snapshots(group_jobs, int(args.lookback_hours))
            for job in group_jobs:
                cache[job.key] = _snapshot_to_dict(
                    snaps[job.key], job, int(args.lookback_hours))
                if cache[job.key].get("ask") is not None and cache[job.key].get("bid") is not None:
                    n_resolved += 1
            if i % max(1, int(args.flush_every)) == 0:
                _save_json(cache_path, cache)
            print(
                f"    {i:4d}/{len(group_items):4d} {base_hour.isoformat()} "
                f"jobs={len(group_jobs):3d} resolved_books={n_resolved:4d} "
                f"dt={time.time() - gt0:.1f}s",
                file=sys.stderr,
            )
        _save_json(cache_path, cache)

    out = _make_output(records, cache, p_by_sid)
    if len(out):
        have_book = out[["best_ask_a", "best_bid_a", "best_ask_b", "best_bid_b"]].notna().all(axis=1)
        print("\nResults:", file=sys.stderr)
        print(f"  rows with any PMXT data: {len(out):,}", file=sys.stderr)
        print(f"  rows with both books:    {int(have_book.sum()):,}",
              file=sys.stderr)
        if have_book.any():
            spreads = pd.concat([
                out.loc[have_book, "spread_a"].astype(float),
                out.loc[have_book, "spread_b"].astype(float),
            ]).dropna()
            print(f"  median spread:          {spreads.median():.4f}",
                  file=sys.stderr)
            print(f"  p75 spread:             {spreads.quantile(0.75):.4f}",
                  file=sys.stderr)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out.to_parquet(out_path)
    print(f"\nwrote {out_path} ({len(out):,} rows) in "
          f"{time.time() - t0:.1f}s", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
