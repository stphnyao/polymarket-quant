#!/usr/bin/env python3
"""PMXT overlap validation and weather W1 backfill.

This script is research-only. It reconstructs historical YES top-of-book prices
from PMXT v2 hourly Parquet files and compares them with the prices logged by
the live weather worker before using them for an April/early-May W1 backfill.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import time
from dataclasses import dataclass
from datetime import date, datetime, time as dt_time, timedelta, timezone
from decimal import Decimal
from pathlib import Path
from typing import Iterable

import duckdb
import numpy as np
import pandas as pd
import requests

from worker import (
    CITIES,
    DATA,
    FEATURES,
    CLOB,
    HTTP_HEADERS,
    REQUEST_TIMEOUT,
    TAIL_FLOOR,
    bucket_prob_empirical,
    bucket_prob_gaussian,
    daily_metar_features,
    fetch_metar_window,
    fetch_mos_window,
    lookup_price_band_signal,
    load_climatology,
    load_model_coefs,
    load_residuals,
    mos_features_for_target,
    parse_bucket_range,
    polymarket_event_for,
    predict_for_city,
    _om_daily_max,
)

PMXT_BASE = "https://r2v2.pmxt.dev"
MIN_EDGE = 0.05
MIN_YES_MID = 0.20
MAX_YES_MID = 0.50
PRICE_BUFFER = 0.01
SCAN_MINUTE = 5
_ACTUAL_CACHE: pd.DataFrame | None = None


@dataclass
class Snapshot:
    asset_id: str
    bid: float | None = None
    ask: float | None = None
    mid: float | None = None
    last_trade_price: float | None = None
    source: str | None = None
    source_ts: str | None = None
    quote_ts: str | None = None
    trade_ts: str | None = None


def parse_date(s: str) -> date:
    return datetime.strptime(s, "%Y-%m-%d").date()


def daterange(start: date, end: date) -> Iterable[date]:
    d = start
    while d <= end:
        yield d
        d += timedelta(days=1)


def to_float(v) -> float | None:
    if v is None:
        return None
    if isinstance(v, Decimal):
        v = float(v)
    try:
        out = float(v)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(out) or out <= 0:
        return None
    return out


def price_from_levels(raw, side: str) -> float | None:
    if raw is None:
        return None
    if isinstance(raw, float) and math.isnan(raw):
        return None
    levels = raw
    if isinstance(raw, str):
        try:
            levels = json.loads(raw)
        except json.JSONDecodeError:
            return None
    if not isinstance(levels, (list, tuple)):
        return None
    prices: list[float] = []
    for level in levels or []:
        price = None
        if isinstance(level, dict):
            price = level.get("price")
        elif isinstance(level, (list, tuple)) and level:
            price = level[0]
        p = to_float(price)
        if p is not None:
            prices.append(p)
    if not prices:
        return None
    return max(prices) if side == "bid" else min(prices)


def normalize_ts(ts) -> str | None:
    if ts is None or pd.isna(ts):
        return None
    return pd.Timestamp(ts).tz_convert("UTC").isoformat()


class PmxtReader:
    def __init__(self) -> None:
        self.con = duckdb.connect()
        self.con.execute("SET TimeZone='UTC'")
        try:
            self.con.execute("INSTALL httpfs; LOAD httpfs;")
        except Exception:
            try:
                self.con.execute("LOAD httpfs;")
            except Exception:
                pass
        self._url_exists: dict[str, bool] = {}

    def hour_url(self, hour: datetime) -> str:
        h = hour.astimezone(timezone.utc).replace(minute=0, second=0, microsecond=0)
        return f"{PMXT_BASE}/polymarket_orderbook_{h.strftime('%Y-%m-%dT%H')}.parquet"

    def url_exists(self, url: str) -> bool:
        if url not in self._url_exists:
            try:
                r = requests.head(url, timeout=REQUEST_TIMEOUT)
                self._url_exists[url] = bool(r.status_code == 200)
            except Exception:
                self._url_exists[url] = False
        return self._url_exists[url]

    def query_hour(self, url: str, assets: list[str], asof_utc: datetime) -> pd.DataFrame:
        if not assets or not self.url_exists(url):
            return pd.DataFrame()
        asset_sql = ",".join("'" + a.replace("'", "''") + "'" for a in assets)
        asof = asof_utc.astimezone(timezone.utc).isoformat()
        sql = f"""
            SELECT
              asset_id,
              timestamp_received,
              event_type,
              bids,
              asks,
              price,
              best_bid,
              best_ask
            FROM read_parquet('{url}')
            WHERE asset_id IN ({asset_sql})
              AND timestamp_received <= TIMESTAMPTZ '{asof}'
              AND event_type IN ('book', 'price_change', 'last_trade_price')
            ORDER BY asset_id, timestamp_received
        """
        return self.con.execute(sql).fetch_df()

    def snapshots(
        self,
        assets: Iterable[str],
        asof_utc: datetime,
        lookback_hours: int = 24,
    ) -> dict[str, Snapshot]:
        asset_list = sorted({str(a) for a in assets if a and str(a) != "nan"})
        state = {a: Snapshot(asset_id=a) for a in asset_list}
        unresolved = set(asset_list)
        base_hour = asof_utc.astimezone(timezone.utc).replace(minute=0, second=0, microsecond=0)

        for offset in range(lookback_hours + 1):
            if not unresolved:
                break
            hour = base_hour - timedelta(hours=offset)
            url = self.hour_url(hour)
            df = self.query_hour(url, sorted(unresolved), asof_utc)
            if df.empty:
                continue

            for _, r in df.iterrows():
                snap = state[str(r["asset_id"])]
                event_type = str(r["event_type"])
                ts_iso = normalize_ts(r["timestamp_received"])
                if event_type in {"book", "price_change"}:
                    bid = to_float(r.get("best_bid"))
                    ask = to_float(r.get("best_ask"))
                    if bid is None:
                        bid = price_from_levels(r.get("bids"), "bid")
                    if ask is None:
                        ask = price_from_levels(r.get("asks"), "ask")
                    snap.bid = bid
                    snap.ask = ask
                    snap.quote_ts = ts_iso
                elif event_type == "last_trade_price":
                    px = to_float(r.get("price"))
                    if px is not None:
                        snap.last_trade_price = px
                        snap.trade_ts = ts_iso

            for asset in list(unresolved):
                snap = state[asset]
                if snap.bid is not None and snap.ask is not None:
                    snap.mid = (snap.bid + snap.ask) / 2.0
                    snap.source = "book_mid"
                    snap.source_ts = snap.quote_ts
                    unresolved.remove(asset)
                elif snap.last_trade_price is not None:
                    snap.mid = snap.last_trade_price
                    snap.source = "last_trade_price"
                    snap.source_ts = snap.trade_ts
                    unresolved.remove(asset)

        return state


@dataclass
class CityContext:
    city: object
    hourly: pd.DataFrame
    mos_df: pd.DataFrame
    clim: pd.Series
    beta: np.ndarray
    sigma: float
    bandwidth: float
    residuals: np.ndarray
    residual_doys: np.ndarray
    actual_by_date: dict[str, float]


def http_retry(label: str, func, retries: int, retry_sleep: float):
    last_exc = None
    for attempt in range(retries + 1):
        try:
            return func()
        except requests.HTTPError as exc:
            last_exc = exc
            status = getattr(exc.response, "status_code", None)
            if status != 429 or attempt >= retries:
                raise
            sleep_for = retry_sleep * (attempt + 1)
            print(f"  {label}: 429; sleeping {sleep_for:.1f}s", flush=True)
            time.sleep(sleep_for)
    if last_exc:
        raise last_exc
    return None


def prepare_city_context(city, start: date, end: date, retries: int, retry_sleep: float) -> CityContext:
    hourly = http_retry(
        f"{city.slug} ASOS",
        lambda: fetch_metar_window(city.station, city.tz, start - timedelta(days=3), end + timedelta(days=1)),
        retries,
        retry_sleep,
    )
    mos_df = http_retry(
        f"{city.slug} MOS",
        lambda: fetch_mos_window(city.station, start - timedelta(days=2), end),
        retries,
        retry_sleep,
    )
    clim = load_climatology(city.station)
    beta, sigma, bandwidth = load_model_coefs(city.station)
    residuals, residual_doys = load_residuals(city.station)
    actual_by_date = {
        str(k): float(v)
        for k, v in hourly.groupby("local_date")["tmpf"].max().dropna().items()
    }
    return CityContext(
        city=city,
        hourly=hourly,
        mos_df=mos_df,
        clim=clim,
        beta=beta,
        sigma=sigma,
        bandwidth=bandwidth,
        residuals=residuals,
        residual_doys=residual_doys,
        actual_by_date=actual_by_date,
    )


def predict_from_context(ctx: CityContext, target_local_date: date) -> dict | None:
    city = ctx.city
    metar_feats = daily_metar_features(ctx.hourly, target_local_date)
    if metar_feats is None:
        return None

    yesterday = metar_feats["yesterday"]
    yest_doy = pd.Timestamp(yesterday).dayofyear
    today_doy = pd.Timestamp(target_local_date).dayofyear
    anomaly = metar_feats["observed_max_yesterday"] - float(ctx.clim.loc[yest_doy])

    mos_feats = mos_features_for_target(ctx.mos_df, city, target_local_date)
    if mos_feats is None:
        return None
    mos_max_anom = mos_feats["mos_max_tmpf"] - float(ctx.clim.loc[today_doy])
    mos_dpt_anom = mos_feats["mos_dpt_tmpf"] - float(ctx.clim.loc[today_doy])

    ecmwf_max = _om_daily_max("ecmwf_ifs025", city.lat, city.lon, city.tz, target_local_date)
    hrrr_max = _om_daily_max("gfs_hrrr", city.lat, city.lon, city.tz, target_local_date)
    if ecmwf_max is None or hrrr_max is None:
        return None

    ecmwf_anom = ecmwf_max - float(ctx.clim.loc[today_doy])
    hrrr_anom = hrrr_max - float(ctx.clim.loc[today_doy])
    feat_values = {
        "anomaly": anomaly,
        "mos_max_anom_tomorrow": mos_max_anom,
        "mos_dpt_tomorrow": mos_dpt_anom,
        "dwpf_mean": metar_feats["dwpf_mean"],
        "wind_speed_mean": metar_feats["wind_speed_mean"],
        "mslp_tendency": metar_feats["mslp_tendency"],
        "daily_tmin": metar_feats["daily_tmin"],
        "dtr": metar_feats["dtr"],
        "ecmwf_max_anom_tomorrow": ecmwf_anom,
        "hrrr_max_anom_tomorrow": hrrr_anom,
    }
    x = np.array([1.0] + [feat_values[f] for f in FEATURES], dtype=float)
    mu_anom = float(x @ ctx.beta)
    mu_tmpf = mu_anom + float(ctx.clim.loc[today_doy])
    return {
        "mu_tmpf": mu_tmpf,
        "sigma": ctx.sigma,
        "bandwidth": ctx.bandwidth,
        "residuals": ctx.residuals,
        "residual_doys": ctx.residual_doys,
        "target_doy": int(today_doy),
        "features": feat_values,
        "metar_feats": metar_feats,
        "mos_feats": mos_feats,
        "ecmwf_max_tmpf": ecmwf_max,
        "hrrr_max_tmpf": hrrr_max,
    }


def event_url(city: str, target_date: str | date) -> str:
    d = parse_date(str(target_date)) if not isinstance(target_date, date) else target_date
    return f"https://polymarket.com/event/highest-temperature-in-{city}-on-{d.strftime('%B').lower()}-{d.day}-{d.year}"


def local_scan_utc(city, target: date, minute: int = SCAN_MINUTE) -> datetime:
    from zoneinfo import ZoneInfo

    local = datetime.combine(target, dt_time(9, minute), tzinfo=ZoneInfo(city.tz))
    return local.astimezone(timezone.utc)


def load_logged_predictions(dates: list[date]) -> pd.DataFrame:
    frames = []
    for month in sorted({d.strftime("%Y-%m") for d in dates}):
        p = DATA / f"predictions_{month}.csv"
        if p.exists():
            frames.append(pd.read_csv(p))
    if not frames:
        return pd.DataFrame()
    df = pd.concat(frames, ignore_index=True)
    df["target_date"] = df["target_date"].astype(str)
    wanted = {d.isoformat() for d in dates}
    df = df[df["target_date"].isin(wanted)].copy()
    df["ts_utc"] = pd.to_datetime(df["ts_utc"], utc=True)
    return df


def select_w1_picks(df: pd.DataFrame, mid_col: str) -> pd.DataFrame:
    out = df.copy()
    out[mid_col] = pd.to_numeric(out[mid_col], errors="coerce")
    out["market_bid"] = pd.to_numeric(out.get("market_bid"), errors="coerce")
    out["market_ask"] = pd.to_numeric(out.get("market_ask"), errors="coerce")
    out["p_for_edge"] = pd.to_numeric(out["p_model"], errors="coerce").clip(TAIL_FLOOR, 1 - TAIL_FLOOR)
    out["yes_edge"] = out["p_for_edge"] - out[mid_col]
    out["_edge"] = out["yes_edge"]
    out = out[out[mid_col].between(MIN_YES_MID, MAX_YES_MID)]
    out = out[out["yes_edge"].abs() >= MIN_EDGE]
    if out.empty:
        return out
    out["_abs_edge"] = out["yes_edge"].abs()
    out["side"] = np.where(out["yes_edge"] > 0, "BUY_YES", "BUY_NO")
    out["direction"] = out["side"]
    yes_entry = out["market_ask"].fillna(out[mid_col])
    no_entry = 1 - out["market_bid"].fillna(out[mid_col])
    out["entry_buffered"] = np.where(out["side"] == "BUY_YES", yes_entry, no_entry)
    out["entry_buffered"] = (out["entry_buffered"] + PRICE_BUFFER).clip(0.01, 0.99).round(2)
    out["side_probability"] = np.where(out["side"] == "BUY_YES", out["p_for_edge"], 1 - out["p_for_edge"])
    out["trade_edge"] = out["side_probability"] - out["entry_buffered"]
    out = out[out["trade_edge"] >= MIN_EDGE]
    if out.empty:
        return out
    idx = out.groupby(["city", "target_date"])["trade_edge"].idxmax()
    return out.loc[idx].copy()


def validation_summary(df: pd.DataFrame) -> dict:
    compared = df.dropna(subset=["market_mid", "pmxt_mid"]).copy()
    compared["abs_mid_diff"] = (compared["market_mid"] - compared["pmxt_mid"]).abs()
    out = {
        "logged_rows": int(len(df)),
        "compared_rows": int(len(compared)),
        "coverage": float(len(compared) / len(df)) if len(df) else 0.0,
    }
    if not compared.empty:
        out.update({
            "median_abs_mid_diff": float(compared["abs_mid_diff"].median()),
            "p90_abs_mid_diff": float(compared["abs_mid_diff"].quantile(0.90)),
            "max_abs_mid_diff": float(compared["abs_mid_diff"].max()),
            "within_1c": float((compared["abs_mid_diff"] <= 0.01).mean()),
            "within_2c": float((compared["abs_mid_diff"] <= 0.02).mean()),
        })
    logged_picks = select_w1_picks(df.rename(columns={"market_mid": "logged_mid"}), "logged_mid")
    pmxt_picks = select_w1_picks(df, "pmxt_mid")
    if not logged_picks.empty or not pmxt_picks.empty:
        a = logged_picks.set_index(["city", "target_date"])
        b = pmxt_picks.set_index(["city", "target_date"])
        common = a.index.intersection(b.index)
        same = 0
        for key in common:
            same += int(a.loc[key, "bucket_label"] == b.loc[key, "bucket_label"] and a.loc[key, "side"] == b.loc[key, "side"])
        out.update({
            "logged_w1_picks": int(len(a)),
            "pmxt_w1_picks": int(len(b)),
            "common_city_day_picks": int(len(common)),
            "same_bucket_side_common": int(same),
            "same_bucket_side_rate_common": float(same / len(common)) if len(common) else None,
        })
    return out


def run_validate(args) -> dict:
    dates = [parse_date(x) for x in args.dates.split(",")]
    logged = load_logged_predictions(dates)
    if logged.empty:
        raise SystemExit("no logged prediction rows found for validation dates")
    logged = logged.dropna(subset=["token_yes"]).copy()
    if args.w1_only:
        logged = logged[
            logged["market_mid"].between(MIN_YES_MID, MAX_YES_MID)
            & (logged["edge"].abs() >= MIN_EDGE)
        ].copy()
    if args.max_rows:
        logged = logged.head(args.max_rows).copy()
    if logged.empty:
        raise SystemExit("no validation rows remain after filters")
    reader = PmxtReader()
    rows = []

    for ts, group in logged.groupby("ts_utc"):
        asof = pd.Timestamp(ts).to_pydatetime()
        assets = [str(x) for x in group["token_yes"]]
        print(f"validate {asof.isoformat()} assets={len(assets)}", flush=True)
        snaps = reader.snapshots(assets, asof, lookback_hours=args.lookback_hours)
        for _, r in group.iterrows():
            snap = snaps.get(str(r["token_yes"]), Snapshot(asset_id=str(r["token_yes"])))
            row = r.to_dict()
            row.update({
                "pmxt_bid": snap.bid,
                "pmxt_ask": snap.ask,
                "pmxt_mid": round(snap.mid, 4) if snap.mid is not None else None,
                "pmxt_last_trade_price": snap.last_trade_price,
                "pmxt_source": snap.source,
                "pmxt_source_ts": snap.source_ts,
                "pmxt_quote_ts": snap.quote_ts,
                "pmxt_trade_ts": snap.trade_ts,
            })
            rows.append(row)

    out_df = pd.DataFrame(rows)
    out_path = DATA / "wx_pmxt_overlap_validation.csv"
    out_df.to_csv(out_path, index=False)
    summary = validation_summary(out_df)
    by_date = {
        d: validation_summary(g)
        for d, g in out_df.groupby(out_df["target_date"].astype(str))
    }
    payload = {
        "dates": [d.isoformat() for d in dates],
        "lookback_hours": args.lookback_hours,
        "output_csv": str(out_path),
        "summary": summary,
        "by_date": by_date,
    }
    json_path = DATA / "wx_pmxt_overlap_validation_summary.json"
    json_path.write_text(json.dumps(payload, indent=2, sort_keys=True))
    print(json.dumps(payload, indent=2, sort_keys=True))
    return payload


def actual_high_for_city(city, target: date) -> float | None:
    global _ACTUAL_CACHE
    if _ACTUAL_CACHE is None:
        frames = []
        for p in DATA.glob("actual_highs_*.csv"):
            try:
                frames.append(pd.read_csv(p))
            except Exception:
                pass
        _ACTUAL_CACHE = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
    if not _ACTUAL_CACHE.empty:
        hit = _ACTUAL_CACHE[
            (_ACTUAL_CACHE["city"].astype(str) == city.slug)
            & (_ACTUAL_CACHE["target_date"].astype(str) == target.isoformat())
        ]
        if not hit.empty and pd.notna(hit.iloc[0].get("actual_high")):
            return float(hit.iloc[0]["actual_high"])
    try:
        hourly = fetch_metar_window(city.station, city.tz, target, target)
    except Exception:
        return None
    h = hourly[hourly["local_date"] == target]
    if h.empty or h["tmpf"].dropna().empty:
        return None
    return float(h["tmpf"].max())


def bucket_won(actual_high: float | None, lo: float, hi: float) -> bool | None:
    if actual_high is None:
        return None
    return bool(actual_high >= lo and actual_high < hi)


def predict_for_city_with_retry(city, target: date, retries: int, retry_sleep: float) -> dict | None:
    last_exc = None
    for attempt in range(retries + 1):
        try:
            return predict_for_city(city, target)
        except requests.HTTPError as exc:
            last_exc = exc
            status = getattr(exc.response, "status_code", None)
            if status != 429 or attempt >= retries:
                raise
            sleep_for = retry_sleep * (attempt + 1)
            print(f"  {city.slug}: 429 from weather source; sleeping {sleep_for:.1f}s", flush=True)
            time.sleep(sleep_for)
    if last_exc:
        raise last_exc
    return None


def build_backfill_rows_for_city(
    reader: PmxtReader,
    city,
    target: date,
    lookback_hours: int,
    predict_retries: int,
    retry_sleep: float,
) -> list[dict]:
    pred = predict_for_city_with_retry(city, target, predict_retries, retry_sleep)
    if pred is None:
        return []
    event = polymarket_event_for(city.slug, target)
    if not event:
        return []

    bucket_data = []
    for m in event.get("markets", []):
        label = m.get("groupItemTitle") or m.get("question")
        rng = parse_bucket_range(label)
        if rng is None:
            continue
        try:
            tokens = json.loads(m.get("clobTokenIds") or "[]")
        except (TypeError, json.JSONDecodeError):
            tokens = []
        if not tokens:
            continue
        p_model, n_used = bucket_prob_empirical(
            rng[0], rng[1], pred["mu_tmpf"],
            pred["residuals"], pred["residual_doys"],
            pred["target_doy"], pred["bandwidth"],
        )
        p_gauss = bucket_prob_gaussian(rng[0], rng[1], pred["mu_tmpf"], pred["sigma"])
        bucket_data.append({
            "label": label,
            "lo": rng[0],
            "hi": rng[1],
            "token_yes": str(tokens[0]),
            "token_no": str(tokens[1]) if len(tokens) > 1 else None,
            "p_model": p_model,
            "p_model_gauss": p_gauss,
            "n_used_residuals": n_used,
        })
    if not bucket_data:
        return []

    asof = local_scan_utc(city, target, minute=SCAN_MINUTE)
    snaps = reader.snapshots([b["token_yes"] for b in bucket_data], asof, lookback_hours=lookback_hours)
    actual_high = actual_high_for_city(city, target)
    top = max(bucket_data, key=lambda b: b["p_model"])
    rows = []
    for b in bucket_data:
        snap = snaps.get(b["token_yes"], Snapshot(asset_id=b["token_yes"]))
        mid = snap.mid
        p_for_edge = float(np.clip(b["p_model"], TAIL_FLOOR, 1 - TAIL_FLOOR))
        edge = p_for_edge - mid if mid is not None else None
        direction = "BUY_YES" if edge is not None and edge > 0 else "BUY_NO" if edge is not None and edge < 0 else None
        price_band, price_band_signal = lookup_price_band_signal(mid)
        won = bucket_won(actual_high, b["lo"], b["hi"])
        rows.append({
            "ts_utc": asof.isoformat(timespec="seconds"),
            "city": city.slug,
            "station": city.station,
            "target_date": target.isoformat(),
            "bucket_label": b["label"],
            "bucket_lo": b["lo"],
            "bucket_hi": b["hi"],
            "token_yes": b["token_yes"],
            "token_no": b["token_no"],
            "mu_tmpf": round(pred["mu_tmpf"], 3),
            "sigma": round(pred["sigma"], 3),
            "bandwidth": round(pred["bandwidth"], 3),
            "p_model": round(b["p_model"], 4),
            "p_model_gauss": round(b["p_model_gauss"], 4),
            "n_used_residuals": b["n_used_residuals"],
            "model_top_bucket": top["label"],
            "model_top_p": round(top["p_model"], 4),
            "is_top_bucket": b["label"] == top["label"],
            "market_bid": snap.bid,
            "market_ask": snap.ask,
            "market_mid": round(mid, 4) if mid is not None else None,
            "edge": round(edge, 4) if edge is not None else None,
            "direction": direction,
            "price_band": price_band,
            "price_band_signal": price_band_signal,
            "pmxt_source": snap.source,
            "pmxt_source_ts": snap.source_ts,
            "pmxt_quote_ts": snap.quote_ts,
            "pmxt_trade_ts": snap.trade_ts,
            "actual_high": actual_high,
            "bucket_won": won,
            "event_url": event_url(city.slug, target),
        })
    return rows


def build_backfill_base_rows_for_city(city, target: date, pred: dict, actual_high: float | None) -> list[dict]:
    event = polymarket_event_for(city.slug, target)
    if not event:
        return []

    bucket_data = []
    for m in event.get("markets", []):
        label = m.get("groupItemTitle") or m.get("question")
        rng = parse_bucket_range(label)
        if rng is None:
            continue
        try:
            tokens = json.loads(m.get("clobTokenIds") or "[]")
        except (TypeError, json.JSONDecodeError):
            tokens = []
        if not tokens:
            continue
        p_model, n_used = bucket_prob_empirical(
            rng[0], rng[1], pred["mu_tmpf"],
            pred["residuals"], pred["residual_doys"],
            pred["target_doy"], pred["bandwidth"],
        )
        p_gauss = bucket_prob_gaussian(rng[0], rng[1], pred["mu_tmpf"], pred["sigma"])
        bucket_data.append({
            "label": label,
            "lo": rng[0],
            "hi": rng[1],
            "token_yes": str(tokens[0]),
            "token_no": str(tokens[1]) if len(tokens) > 1 else None,
            "p_model": p_model,
            "p_model_gauss": p_gauss,
            "n_used_residuals": n_used,
        })
    if not bucket_data:
        return []

    asof = local_scan_utc(city, target, minute=SCAN_MINUTE)
    top = max(bucket_data, key=lambda b: b["p_model"])
    rows = []
    for b in bucket_data:
        won = bucket_won(actual_high, b["lo"], b["hi"])
        rows.append({
            "ts_utc": asof.isoformat(timespec="seconds"),
            "city": city.slug,
            "station": city.station,
            "target_date": target.isoformat(),
            "bucket_label": b["label"],
            "bucket_lo": b["lo"],
            "bucket_hi": b["hi"],
            "token_yes": b["token_yes"],
            "token_no": b["token_no"],
            "mu_tmpf": round(pred["mu_tmpf"], 3),
            "sigma": round(pred["sigma"], 3),
            "bandwidth": round(pred["bandwidth"], 3),
            "p_model": round(b["p_model"], 4),
            "p_model_gauss": round(b["p_model_gauss"], 4),
            "n_used_residuals": b["n_used_residuals"],
            "model_top_bucket": top["label"],
            "model_top_p": round(top["p_model"], 4),
            "is_top_bucket": b["label"] == top["label"],
            "actual_high": actual_high,
            "bucket_won": won,
            "event_url": event_url(city.slug, target),
        })
    return rows


def attach_pmxt_prices(reader: PmxtReader, rows: list[dict], lookback_hours: int) -> list[dict]:
    if not rows:
        return []
    out = []
    by_ts: dict[str, list[dict]] = {}
    for row in rows:
        by_ts.setdefault(row["ts_utc"], []).append(row)
    for ts, group in sorted(by_ts.items()):
        asof = datetime.fromisoformat(ts)
        assets = [r["token_yes"] for r in group]
        print(f"  pmxt {ts} assets={len(assets)}", flush=True)
        snaps = reader.snapshots(assets, asof, lookback_hours=lookback_hours)
        for row in group:
            snap = snaps.get(row["token_yes"], Snapshot(asset_id=row["token_yes"]))
            mid = snap.mid
            p_for_edge = float(np.clip(float(row["p_model"]), TAIL_FLOOR, 1 - TAIL_FLOOR))
            edge = p_for_edge - mid if mid is not None else None
            direction = "BUY_YES" if edge is not None and edge > 0 else "BUY_NO" if edge is not None and edge < 0 else None
            price_band, price_band_signal = lookup_price_band_signal(mid)
            row.update({
                "market_bid": snap.bid,
                "market_ask": snap.ask,
                "market_mid": round(mid, 4) if mid is not None else None,
                "edge": round(edge, 4) if edge is not None else None,
                "direction": direction,
                "price_band": price_band,
                "price_band_signal": price_band_signal,
                "pmxt_source": snap.source,
                "pmxt_source_ts": snap.source_ts,
                "pmxt_quote_ts": snap.quote_ts,
                "pmxt_trade_ts": snap.trade_ts,
            })
            out.append(row)
    return out


def entry_price(row: pd.Series, buffered: bool = False) -> float | None:
    mid = to_float(row.get("market_mid"))
    if mid is None:
        return None
    side = row.get("direction")
    if side == "BUY_YES":
        entry = to_float(row.get("market_ask")) or mid
    elif side == "BUY_NO":
        bid = to_float(row.get("market_bid"))
        entry = (1 - bid) if bid is not None else (1 - mid)
    else:
        return None
    if buffered:
        entry = min(max(entry + PRICE_BUFFER, 0.01), 0.99)
        entry = round(entry, 2)
    return float(entry)


def summarize_trades(trades: pd.DataFrame, buffered: bool = False) -> dict:
    if trades.empty:
        return {"n": 0, "total_staked": 0.0, "pnl": 0.0, "roi": 0.0}
    entries = []
    wins = []
    pnls = []
    for _, r in trades.iterrows():
        px = entry_price(r, buffered=buffered)
        if px is None or r.get("bucket_won") is None:
            continue
        side = r["direction"]
        bucket_won_value = bool(r["bucket_won"])
        trade_won = bucket_won_value if side == "BUY_YES" else not bucket_won_value
        payout = (1.0 / px) if trade_won else 0.0
        entries.append(px)
        wins.append(trade_won)
        pnls.append(payout - 1.0)
    n = len(pnls)
    total = float(n)
    pnl = float(np.sum(pnls)) if pnls else 0.0
    p = np.array(entries, dtype=float)
    w = np.array(wins, dtype=float)
    denom = float(np.sqrt(np.sum(p * (1 - p)))) if len(p) else 0.0
    z = float((np.sum(w) - np.sum(p)) / denom) if denom > 0 else None
    return {
        "n": int(n),
        "wins": int(np.sum(w)) if len(w) else 0,
        "hit_rate": float(np.mean(w)) if len(w) else None,
        "avg_entry": float(np.mean(entries)) if entries else None,
        "total_staked": total,
        "pnl": pnl,
        "roi": float(pnl / total) if total else 0.0,
        "z_fair_odds": z,
    }


def run_backfill(args) -> dict:
    start = parse_date(args.start)
    end = parse_date(args.end)
    reader = PmxtReader()
    contexts = {}
    print(f"preparing city contexts for {start}..{end}", flush=True)
    for city in CITIES:
        try:
            contexts[city.slug] = prepare_city_context(
                city,
                start,
                end,
                args.predict_retries,
                args.retry_sleep,
            )
            print(f"  {city.slug}: context ready", flush=True)
        except Exception as exc:
            print(f"  {city.slug}: context failed {type(exc).__name__}: {exc}", flush=True)
        time.sleep(args.city_sleep)

    rows = []
    for target in daterange(start, end):
        print(f"backfill {target}", flush=True)
        base_rows = []
        for city in CITIES:
            ctx = contexts.get(city.slug)
            if ctx is None:
                print(f"  {city.slug}: 0 rows (no context)", flush=True)
                continue
            try:
                pred = predict_from_context(ctx, target)
                actual_high = ctx.actual_by_date.get(target.isoformat())
                city_rows = build_backfill_base_rows_for_city(city, target, pred, actual_high) if pred else []
            except Exception as exc:
                print(f"  {city.slug}: failed {type(exc).__name__}: {exc}", flush=True)
                city_rows = []
            base_rows.extend(city_rows)
            print(f"  {city.slug}: {len(city_rows)} rows", flush=True)
        priced_rows = attach_pmxt_prices(reader, base_rows, args.lookback_hours)
        rows.extend(priced_rows)

    df = pd.DataFrame(rows)
    out_csv = DATA / f"wx_pmxt_backfill_{start}_{end}.csv"
    df.to_csv(out_csv, index=False)
    picks = select_w1_picks(df, "market_mid") if not df.empty else pd.DataFrame()
    picks_csv = DATA / f"wx_pmxt_w1_picks_{start}_{end}.csv"
    picks.to_csv(picks_csv, index=False)
    payload = {
        "range": [start.isoformat(), end.isoformat()],
        "scan_minute_local": SCAN_MINUTE,
        "lookback_hours": args.lookback_hours,
        "rows": int(len(df)),
        "cities_with_rows": int(df["city"].nunique()) if not df.empty else 0,
        "days_with_rows": int(df["target_date"].nunique()) if not df.empty else 0,
        "output_csv": str(out_csv),
        "w1_picks_csv": str(picks_csv),
        "selection_rule": (
            f"YES mid {MIN_YES_MID:.2f}-{MAX_YES_MID:.2f}; "
            f"side-specific executable trade_edge >= {MIN_EDGE:.2f} "
            f"after +{PRICE_BUFFER:.2f} buffer"
        ),
        "w1_main": summarize_trades(picks, buffered=False),
        "w1_buffered_plus_1c": summarize_trades(picks, buffered=True),
    }
    if not picks.empty:
        payload["by_side_main"] = {
            side: summarize_trades(g, buffered=False)
            for side, g in picks.groupby("direction")
        }
        payload["by_city_main"] = {
            city: summarize_trades(g, buffered=False)
            for city, g in picks.groupby("city")
        }
    out_json = DATA / f"wx_pmxt_backfill_{start}_{end}_summary.json"
    out_json.write_text(json.dumps(payload, indent=2, sort_keys=True))
    print(json.dumps(payload, indent=2, sort_keys=True))
    return payload


def main() -> int:
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="cmd", required=True)

    v = sub.add_parser("validate-overlap")
    v.add_argument("--dates", default="2026-05-05,2026-05-21,2026-05-24")
    v.add_argument("--lookback-hours", type=int, default=0)
    v.add_argument("--w1-only", action="store_true")
    v.add_argument("--max-rows", type=int, default=0)
    v.set_defaults(func=run_validate)

    b = sub.add_parser("backfill")
    b.add_argument("--start", default="2026-04-14")
    b.add_argument("--end", default="2026-05-04")
    b.add_argument("--lookback-hours", type=int, default=0)
    b.add_argument("--city-sleep", type=float, default=0.1)
    b.add_argument("--predict-retries", type=int, default=3)
    b.add_argument("--retry-sleep", type=float, default=15.0)
    b.set_defaults(func=run_backfill)

    args = parser.parse_args()
    args.func(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
