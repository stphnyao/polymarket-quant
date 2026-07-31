#!/usr/bin/env python3
"""wx-paper-trade — log-only paper trading worker for Polymarket weather markets.

Runs hourly via cron. For each US city currently in its 9 AM local hour, generates
the v1+MOS+ECMWF+HRRR model's prediction for today's daily max, pulls Polymarket's
current bucket prices, and logs (model_p, market_bid, market_ask, edge) to CSV.

NO transactions. NO write to other projects' data. Read-only against APIs and
write-only into ./data/.
"""
from __future__ import annotations

import csv
import io
import json
import logging
import os
import re
import sys
import time
import traceback
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import requests
from scipy.stats import norm
try:
    from zoneinfo import ZoneInfo
except ImportError:
    from backports.zoneinfo import ZoneInfo  # type: ignore

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
MODELS = ROOT / "models"
LOG_DIR = ROOT / "logs"
DATA.mkdir(parents=True, exist_ok=True)
LOG_DIR.mkdir(parents=True, exist_ok=True)

# --------------------------------------------------------------------------
# Config — Discord webhook + city registry
# --------------------------------------------------------------------------

DISCORD_WEBHOOK = os.environ.get("WX_DISCORD_WEBHOOK", "")
DISCORD_PREFIX = "[wx-paper-trade]"
EDGE_NOTIFY_THRESHOLD = 0.05  # ping Discord on |edge| >= 5pp
FORECAST_ERROR_ALERT_STATE = DATA / "forecast_error_alert_state.json"

LOCAL_SNAPSHOT_HOUR = 9  # 9 AM city-local — fires at the start of this hour


@dataclass(frozen=True)
class City:
    slug: str           # Polymarket URL slug (e.g. 'nyc')
    station: str        # ICAO (KLGA, etc.)
    tz: str             # IANA timezone
    lat: float
    lon: float


CITIES = [
    City("nyc",            "KLGA", "America/New_York",    40.7772,  -73.8726),
    City("chicago",        "KORD", "America/Chicago",     41.9742,  -87.9073),
    City("atlanta",        "KATL", "America/New_York",    33.6407,  -84.4277),
    City("dallas",         "KDAL", "America/Chicago",     32.8471,  -96.8518),
    City("miami",          "KMIA", "America/New_York",    25.7959,  -80.2870),
    City("seattle",        "KSEA", "America/Los_Angeles", 47.4502, -122.3088),
    City("los-angeles",    "KLAX", "America/Los_Angeles", 33.9425, -118.4081),
    City("denver",         "KBKF", "America/Denver",      39.7017, -104.7517),
    City("austin",         "KAUS", "America/Chicago",     30.1944,  -97.6700),
    City("san-francisco",  "KSFO", "America/Los_Angeles", 37.6189, -122.3750),
    City("houston",        "KHOU", "America/Chicago",     29.6453,  -95.2789),
]
CITIES_BY_SLUG = {c.slug: c for c in CITIES}

# Feature list must match what the trained model expects.
FEATURES = [
    "anomaly",
    "mos_max_anom_tomorrow",
    "mos_dpt_tomorrow",
    "dwpf_mean",
    "wind_speed_mean",
    "mslp_tendency",
    "daily_tmin",
    "dtr",
    "ecmwf_max_anom_tomorrow",
    "hrrr_max_anom_tomorrow",
]

REQUEST_TIMEOUT = 30.0
HTTP_HEADERS = {"User-Agent": "wx-paper-trade/0.1 (research)"}
ENABLE_FORECAST_EXTRAS = os.environ.get("WX_ENABLE_FORECAST_EXTRAS", "").lower() in {"1", "true", "yes", "on"}

# --------------------------------------------------------------------------
# Logging setup
# --------------------------------------------------------------------------

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(message)s",
    handlers=[
        logging.FileHandler(LOG_DIR / "worker.log"),
        logging.StreamHandler(sys.stdout),
    ],
)
log = logging.getLogger("wx-paper-trade")


# --------------------------------------------------------------------------
# Discord
# --------------------------------------------------------------------------

def discord_post(content: str, embeds: list[dict] | None = None) -> None:
    if not DISCORD_WEBHOOK:
        return
    body = {"content": f"{DISCORD_PREFIX} {content}"[:2000]}
    if embeds:
        body["embeds"] = embeds[:10]
    try:
        requests.post(DISCORD_WEBHOOK, json=body, timeout=10)
    except Exception as exc:
        log.warning("discord post failed: %s", exc)


def _load_forecast_alert_state() -> dict:
    if not FORECAST_ERROR_ALERT_STATE.exists():
        return {"sent": {}}
    try:
        state = json.loads(FORECAST_ERROR_ALERT_STATE.read_text())
        if not isinstance(state, dict):
            return {"sent": {}}
        if not isinstance(state.get("sent"), dict):
            state["sent"] = {}
        return state
    except Exception:
        return {"sent": {}}


def _save_forecast_alert_state(state: dict) -> None:
    FORECAST_ERROR_ALERT_STATE.parent.mkdir(parents=True, exist_ok=True)
    tmp = FORECAST_ERROR_ALERT_STATE.with_suffix(".tmp")
    tmp.write_text(json.dumps(state, indent=2, sort_keys=True))
    tmp.replace(FORECAST_ERROR_ALERT_STATE)


def _forecast_alert_was_sent(key: str) -> bool:
    state = _load_forecast_alert_state()
    sent = state.setdefault("sent", {})
    if key in sent:
        return True
    sent[key] = datetime.now(timezone.utc).isoformat(timespec="seconds")
    _save_forecast_alert_state(state)
    return False


def forecast_error_discord_post(
    c: City,
    target_local_date: date,
    *,
    ecmwf_max: float | None,
    hrrr_max: float | None,
    ecmwf_error: str | None,
    hrrr_error: str | None,
) -> None:
    missing = []
    if ecmwf_max is None:
        missing.append("ECMWF")
    if hrrr_max is None:
        missing.append("HRRR")
    if not missing:
        return
    key = "|".join(["open_meteo_required_missing", c.slug, target_local_date.isoformat(), ",".join(missing)])
    if _forecast_alert_was_sent(key):
        return
    fields = [
        {"name": "city", "value": f"`{c.slug}`", "inline": True},
        {"name": "target_date", "value": f"`{target_local_date.isoformat()}`", "inline": True},
        {"name": "missing", "value": f"`{', '.join(missing)}`", "inline": True},
        {"name": "effect", "value": "`no W1 prediction rows generated for this city/hour`", "inline": False},
    ]
    if ecmwf_error:
        fields.append({"name": "ECMWF error", "value": f"```{ecmwf_error[:900]}```", "inline": False})
    if hrrr_error:
        fields.append({"name": "HRRR error", "value": f"```{hrrr_error[:900]}```", "inline": False})
    embed = {
        "title": "WX W1 forecast input failure",
        "description": "Required Open-Meteo forecast data was unavailable during the live city scan.",
        "color": 0xE67E22,
        "fields": fields,
        "timestamp": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
    discord_post("WX W1 forecast input failure", [embed])


# --------------------------------------------------------------------------
# Time/scheduling helpers
# --------------------------------------------------------------------------

def cities_in_snapshot_hour(now_utc: datetime) -> list[City]:
    """Return cities whose local current-time falls in the 9 AM hour."""
    out = []
    for c in CITIES:
        local = now_utc.astimezone(ZoneInfo(c.tz))
        if local.hour == LOCAL_SNAPSHOT_HOUR:
            out.append(c)
    return out


def target_date_for(c: City, now_utc: datetime) -> date:
    """The date whose daily max we're forecasting (= today in city-local time)."""
    local = now_utc.astimezone(ZoneInfo(c.tz))
    return local.date()


# --------------------------------------------------------------------------
# IEM ASOS (METAR) — yesterday's features
# --------------------------------------------------------------------------

IEM_ASOS = "https://mesonet.agron.iastate.edu/cgi-bin/request/asos.py"


def fetch_metar_window(station: str, tz: str, start: date, end: date) -> pd.DataFrame:
    """Hourly METAR observations from IEM."""
    fields = ["tmpf", "dwpf", "drct", "sknt", "mslp", "skyc1", "p01i"]
    params = [
        ("station", station),
        ("year1", start.year), ("month1", start.month), ("day1", start.day),
        ("year2", end.year),   ("month2", end.month),   ("day2", end.day),
        ("tz", tz),
        ("format", "onlycomma"),
        ("latlon", "no"), ("missing", "M"), ("trace", "T"), ("direct", "no"),
        ("report_type", 3), ("report_type", 4),
    ]
    for f in fields:
        params.append(("data", f))
    r = requests.get(IEM_ASOS, params=params, headers=HTTP_HEADERS, timeout=REQUEST_TIMEOUT * 3)
    r.raise_for_status()
    df = pd.read_csv(io.StringIO(r.text))
    for col in ("tmpf", "dwpf", "drct", "sknt", "mslp", "p01i"):
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")
    df["valid"] = pd.to_datetime(df["valid"])
    df["local_date"] = df["valid"].dt.date
    return df


def daily_metar_features(hourly: pd.DataFrame, target_local_date: date) -> dict | None:
    """Compute yesterday's daily aggregates needed for our feature set.

    Specifically we want metrics for `target_local_date - 1` (= 'today' in features-pipeline
    terminology where row D predicts D+1).
    """
    yesterday = target_local_date - timedelta(days=1)
    day_before = target_local_date - timedelta(days=2)
    h = hourly.copy()
    if "tmpf" not in h.columns or h["tmpf"].dropna().empty:
        return None
    h["wind_mph"] = h["sknt"].astype(float) * 1.15078
    g_yest = h[h["local_date"] == yesterday]
    g_dby  = h[h["local_date"] == day_before]
    if g_yest.empty:
        return None
    daily_max = g_yest["tmpf"].max()
    daily_min = g_yest["tmpf"].min()
    if pd.isna(daily_max) or pd.isna(daily_min):
        return None
    mslp_y = float(g_yest["mslp"].mean()) if "mslp" in g_yest.columns else np.nan
    mslp_d = float(g_dby["mslp"].mean())  if "mslp" in g_dby.columns and not g_dby.empty else np.nan
    return {
        "yesterday": yesterday,
        "observed_max_yesterday": float(daily_max),
        "daily_tmin": float(daily_min),
        "dtr": float(daily_max - daily_min),
        "dwpf_mean": float(g_yest["dwpf"].mean()),
        "wind_speed_mean": float(g_yest["wind_mph"].mean()),
        "mslp_tendency": (mslp_y - mslp_d) if not np.isnan(mslp_y) and not np.isnan(mslp_d) else 0.0,
    }


# --------------------------------------------------------------------------
# IEM MOS — latest GFS-MOS run available before market 9 AM
# --------------------------------------------------------------------------

IEM_MOS = "https://mesonet.agron.iastate.edu/cgi-bin/request/mos.py"


def fetch_mos_window(station: str, start: date, end: date) -> pd.DataFrame:
    params = {
        "station": station, "model": "GFS", "format": "csv",
        "sts": f"{start.isoformat()}T00:00Z",
        "ets": f"{end.isoformat()}T23:59Z",
    }
    r = requests.get(IEM_MOS, params=params, headers=HTTP_HEADERS, timeout=REQUEST_TIMEOUT * 4)
    r.raise_for_status()
    df = pd.read_csv(io.StringIO(r.text))
    for col in ("tmp", "dpt", "n_x"):
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")
    df["runtime"] = pd.to_datetime(df["runtime"], utc=True)
    df["ftime"]   = pd.to_datetime(df["ftime"], utc=True)
    return df


def mos_features_for_target(mos: pd.DataFrame, c: City, target_local_date: date) -> dict | None:
    """Pick the latest MOS run available before market 9 AM local on target date."""
    if mos.empty:
        return None
    m = mos.copy()
    m["ftime_local"]      = m["ftime"].dt.tz_convert(c.tz).dt.tz_localize(None)
    m["ftime_local_date"] = m["ftime_local"].dt.date
    m["bulletin_avail_utc"] = m["runtime"] + pd.Timedelta(hours=3.5)
    target_9am_local = pd.Timestamp(target_local_date).tz_localize(c.tz) + pd.Timedelta(hours=LOCAL_SNAPSHOT_HOUR)
    target_9am_utc = target_9am_local.tz_convert("UTC")
    m1 = m[(m["ftime_local_date"] == target_local_date) &
           (m["bulletin_avail_utc"] <= target_9am_utc) &
           (m["n_x"].notna())]
    if m1.empty:
        return None
    latest = m1.sort_values("runtime").iloc[-1]
    return {
        "mos_max_tmpf": float(latest["n_x"]),
        "mos_dpt_tmpf": float(latest["dpt"]),
        "mos_runtime": str(latest["runtime"]),
    }


# --------------------------------------------------------------------------
# Open-Meteo — ECMWF and HRRR
# --------------------------------------------------------------------------

OM_HISTORICAL = "https://historical-forecast-api.open-meteo.com/v1/forecast"
OM_FORECAST   = "https://api.open-meteo.com/v1/forecast"
OM_FETCH_ERRORS: dict[tuple[str, float, float, str, str], str] = {}


def _om_error_key(model: str, lat: float, lon: float, tz: str, target_local_date: date) -> tuple[str, float, float, str, str]:
    return (model, round(float(lat), 4), round(float(lon), 4), tz, target_local_date.isoformat())


def _om_daily_max(model: str, lat: float, lon: float, tz: str, target_local_date: date) -> float | None:
    """Daily max from Open-Meteo for one model. Historical-forecast for past dates,
    live forecast for today/future. Returns °F or None."""
    today = datetime.now(ZoneInfo(tz)).date()
    is_past = target_local_date < today
    base = OM_HISTORICAL if is_past else OM_FORECAST
    params = {
        "latitude": lat, "longitude": lon, "timezone": tz,
        "start_date": target_local_date.isoformat(),
        "end_date":   target_local_date.isoformat(),
        "daily": "temperature_2m_max",
        "temperature_unit": "fahrenheit",
        "models": model,
    }
    err_key = _om_error_key(model, lat, lon, tz, target_local_date)
    OM_FETCH_ERRORS.pop(err_key, None)
    try:
        r = requests.get(base, params=params, headers=HTTP_HEADERS, timeout=REQUEST_TIMEOUT)
        r.raise_for_status()
        d = r.json().get("daily") or {}
        vals = d.get("temperature_2m_max") or []
        if not vals or vals[0] is None:
            OM_FETCH_ERRORS[err_key] = "missing daily.temperature_2m_max in Open-Meteo response"
            return None
        return float(vals[0])
    except Exception as exc:
        OM_FETCH_ERRORS[err_key] = f"{type(exc).__name__}: {exc}"
        log.warning("open-meteo %s fetch failed: %s", model, exc)
        return None


# --------------------------------------------------------------------------
# Open-Meteo — AIFS (Single + ENS) and GFS ENS — for accumulation; not yet
# in the Ridge model. Once we have ~30-60 days of co-logged data we can refit.
# --------------------------------------------------------------------------

OM_ENSEMBLE = "https://ensemble-api.open-meteo.com/v1/ensemble"


def _om_aifs_single_max(lat: float, lon: float, tz: str,
                         target_local_date: date) -> float | None:
    """Deterministic AIFS Single forecast for daily max (°F)."""
    return _om_daily_max("ecmwf_aifs025_single", lat, lon, tz, target_local_date)


def _om_ensemble_max(model: str, lat: float, lon: float, tz: str,
                      target_local_date: date) -> dict | None:
    """Fetch ensemble member max temps for a target date and return
    {n_members, mean, std, min, max} in °F. Uses live ensemble API for
    today/future; historical-forecast for past dates is not supported here
    (we only need this for today's scan)."""
    today = datetime.now(ZoneInfo(tz)).date()
    if target_local_date < today:
        return None  # ensemble historical retention is too short to bother
    params = {
        "latitude": lat, "longitude": lon, "timezone": tz,
        "start_date": target_local_date.isoformat(),
        "end_date":   target_local_date.isoformat(),
        "daily": "temperature_2m_max",
        "temperature_unit": "fahrenheit",
        "models": model,
    }
    try:
        r = requests.get(OM_ENSEMBLE, params=params,
                         headers=HTTP_HEADERS, timeout=REQUEST_TIMEOUT)
        r.raise_for_status()
        d = r.json().get("daily") or {}
    except Exception as exc:
        log.warning("open-meteo ensemble %s fetch failed: %s", model, exc)
        return None
    members = []
    for k, v in d.items():
        if not k.startswith("temperature_2m_max_member"):
            continue
        if v and v[0] is not None:
            try:
                members.append(float(v[0]))
            except (TypeError, ValueError):
                pass
    if len(members) < 5:
        return None
    arr = np.array(members)
    return {
        "n_members": int(len(members)),
        "mean":      float(arr.mean()),
        "std":       float(arr.std(ddof=1)) if len(arr) > 1 else 0.0,
        "min":       float(arr.min()),
        "max":       float(arr.max()),
    }


# --------------------------------------------------------------------------
# Climatology and per-city model artifacts
# --------------------------------------------------------------------------

def load_climatology(station: str) -> pd.Series:
    """Returns Series indexed by doy → climatology temp (°F)."""
    path = MODELS / f"{station}_climatology.parquet"
    if not path.exists():
        raise FileNotFoundError(f"missing climatology: {path}")
    df = pd.read_parquet(path)
    return df.set_index("doy")["climatology_tmpf"]


def load_model_coefs(station: str) -> tuple[np.ndarray, float, float]:
    """Returns (beta_with_intercept, sigma_train, kernel_bandwidth)."""
    path = MODELS / f"{station}_model.parquet"
    if not path.exists():
        raise FileNotFoundError(f"missing model: {path}")
    df = pd.read_parquet(path)
    df_meta = df[df["name"].astype(str).str.startswith("__")]
    df_beta = df[~df["name"].astype(str).str.startswith("__")]
    beta = df_beta["value"].to_numpy(dtype=float)
    sigma = float(df_meta.loc[df_meta["name"] == "__sigma_train", "value"].iloc[0])
    bw_rows = df_meta.loc[df_meta["name"] == "__bandwidth", "value"]
    bw = float(bw_rows.iloc[0]) if len(bw_rows) else max(0.3, 1.06 * sigma * (699 ** -0.2))
    return beta, sigma, bw


SIGMA_MAP_PATH = MODELS / "sigma_map.json"


def load_sigma_map() -> dict | None:
    """Ensemble-spread → sigma-scale map (fit by wx_fit_sigma_map.py).

    {"cutpoints": [q1, q2], "ratios": {"low": r, "mid": r, "high": r}, ...}
    sigma_day = sigma_train_station * ratios[regime]. Returns None when the
    map is absent or unreadable so the global-sigma path stays the fallback.
    """
    try:
        m = json.loads(SIGMA_MAP_PATH.read_text())
        if len(m.get("cutpoints", [])) == 2 and all(
                k in m.get("ratios", {}) for k in ("low", "mid", "high")):
            return m
    except (OSError, json.JSONDecodeError, TypeError):
        pass
    return None


def sigma_regime_for_spread(spread: float | None, sigma_map: dict | None
                            ) -> tuple[str | None, float | None]:
    """Returns (regime, ratio) or (None, None) when spread/map unavailable."""
    if spread is None or sigma_map is None or not np.isfinite(spread):
        return None, None
    q1, q2 = sigma_map["cutpoints"]
    regime = "low" if spread <= q1 else "mid" if spread <= q2 else "high"
    return regime, float(sigma_map["ratios"][regime])


def load_residuals(station: str) -> tuple[np.ndarray, np.ndarray]:
    """Returns (residuals, doys) — training residuals + their target-date DOY,
    used by the windowed empirical CDF."""
    path = MODELS / f"{station}_residuals.parquet"
    if not path.exists():
        raise FileNotFoundError(f"missing residuals: {path}")
    df = pd.read_parquet(path)
    return df["residual"].to_numpy(dtype=float), df["doy"].to_numpy(dtype=int)


# --------------------------------------------------------------------------
# Polymarket — discover today's markets + current order book
# --------------------------------------------------------------------------

GAMMA = "https://gamma-api.polymarket.com"
CLOB  = "https://clob.polymarket.com"


def polymarket_event_for(slug_city: str, target_local_date: date) -> dict | None:
    month_name = target_local_date.strftime("%B").lower()
    slug = f"highest-temperature-in-{slug_city}-on-{month_name}-{target_local_date.day}-{target_local_date.year}"
    try:
        r = requests.get(f"{GAMMA}/events", params={"slug": slug},
                         headers=HTTP_HEADERS, timeout=REQUEST_TIMEOUT)
        r.raise_for_status()
        data = r.json()
        return data[0] if data else None
    except Exception as exc:
        log.warning("gamma fetch failed for %s: %s", slug, exc)
        return None


_BUCKET_BELOW  = re.compile(r"(\d+)\s*°?\s*[FC]?\s+or\s+(?:below|lower|less)", re.I)
_BUCKET_ABOVE  = re.compile(r"(\d+)\s*°?\s*[FC]?\s*(?:\+|or\s+(?:above|higher|more))", re.I)
_BUCKET_RANGE  = re.compile(r"(\d+)\s*-\s*(\d+)")
_BUCKET_SINGLE = re.compile(r"^(\d+)\s*°?\s*[FC]?$")


def parse_bucket_range(label: str | None) -> tuple[float, float] | None:
    """Polymarket resolves on the integer-rounded daily high. Expand bucket
    boundaries by ±0.5°F so adjacent buckets tile the real line:
      "X-Y°F"          → [X-0.5, Y+0.5)
      "X°F or below"   → (-inf,  X+0.5)
      "X°F or higher"  → [X-0.5, inf)
      "X°F"  (single)  → [X-0.5, X+0.5)
    """
    if not label:
        return None
    s = label.strip()
    if (m := _BUCKET_BELOW.search(s)):
        return (float("-inf"), float(m[1]) + 0.5)
    if (m := _BUCKET_ABOVE.search(s)):
        return (float(m[1]) - 0.5, float("inf"))
    if (m := _BUCKET_RANGE.search(s)):
        return (float(m[1]) - 0.5, float(m[2]) + 0.5)
    if (m := _BUCKET_SINGLE.match(s)):
        return (float(m[1]) - 0.5, float(m[1]) + 0.5)
    return None


def clob_book(token_id: str) -> dict | None:
    """Fetch top of book (best bid + best ask) for a YES token."""
    try:
        r = requests.get(f"{CLOB}/book", params={"token_id": token_id},
                         headers=HTTP_HEADERS, timeout=REQUEST_TIMEOUT)
        r.raise_for_status()
        data = r.json()
        bids = data.get("bids") or []
        asks = data.get("asks") or []
        best_bid = float(bids[-1]["price"]) if bids else None  # bids sorted ascending
        best_ask = float(asks[-1]["price"]) if asks else None  # asks sorted descending
        # Some CLOB responses sort the other way; handle by taking max bid / min ask
        if bids:
            best_bid = max(float(b["price"]) for b in bids)
        if asks:
            best_ask = min(float(a["price"]) for a in asks)
        return {"best_bid": best_bid, "best_ask": best_ask}
    except Exception as exc:
        log.warning("clob book fetch failed for %s: %s", token_id[:12], exc)
        return None


def clob_last_price(token_id: str) -> float | None:
    """Recent last-trade price as fallback when book is empty."""
    try:
        r = requests.get(f"{CLOB}/prices-history",
                         params={"market": token_id, "interval": "1d", "fidelity": 60},
                         headers=HTTP_HEADERS, timeout=REQUEST_TIMEOUT)
        r.raise_for_status()
        history = r.json().get("history") or []
        return float(history[-1]["p"]) if history else None
    except Exception:
        return None


# --------------------------------------------------------------------------
# Predict + log
# --------------------------------------------------------------------------

def bucket_prob_gaussian(lo: float, hi: float, mu: float, sigma: float) -> float:
    """Pure Gaussian — kept for diagnostics / comparison only."""
    return float(np.clip(norm.cdf((hi - mu) / sigma) - norm.cdf((lo - mu) / sigma), 1e-9, 1 - 1e-9))


# Tail floor — minimum probability for any bucket. Empirically tail buckets win
# at ~0.5-1% rate (3-5× more than Gaussian); floor prevents catastrophic edges
# in unobserved-tail buckets where the smoothed ECDF can return ~0%.
TAIL_FLOOR = 0.020

# --------------------------------------------------------------------------
# Market price-band signals (from backtest 2026-04-30):
#   $0.05-0.10  → LONG_YES (priced 7.5%, realized 12.4%, EV +62%/$1)
#   $0.10-0.15  → BUY_NO   (priced 12.3%, realized  5.8%, EV +54%/$1)
#   $0.15-0.20  → BUY_NO   (priced 17.5%, realized 12.7%, EV +29%/$1)
# These are model-free, market-price-only signals; we log them to enable side-by-side paper-trade.
# --------------------------------------------------------------------------

PRICE_BAND_SIGNALS = [
    (0.000, 0.050, "(0.00,0.05]", None),
    (0.050, 0.100, "(0.05,0.10]", "LONG_YES"),
    (0.100, 0.150, "(0.10,0.15]", "BUY_NO"),
    (0.150, 0.200, "(0.15,0.20]", "BUY_NO"),
    (0.200, 0.300, "(0.20,0.30]", None),
    (0.300, 0.500, "(0.30,0.50]", None),
    (0.500, 0.800, "(0.50,0.80]", None),
    (0.800, 1.001, "(0.80,1.00]", None),
]


def lookup_price_band_signal(p: float | None) -> tuple[str | None, str | None]:
    """Return (band_label, signal) for a market YES price. Signal is None for
    efficient bands."""
    if p is None or not np.isfinite(p):
        return None, None
    for lo, hi, label, signal in PRICE_BAND_SIGNALS:
        if lo < p <= hi or (lo == 0.0 and p == 0.0):
            return label, signal
    return None, None


# Rolling DOY window (in days) for the empirical CDF. ±28 days = 4-week window.
# Backtest (Apr 2026): 4w ROI=14.4% vs static 13.5%. Captures seasonality without
# under-sampling. With ~700 train residuals across 23 months, ±28d gives ~120
# in-window residuals per prediction — enough for stable ECDF body.
ECDF_WINDOW_DAYS = 28
MIN_WINDOWED_RESIDUALS = 60  # fall back to all residuals if window has fewer than this


def _round_or_none(v, digits):
    return None if v is None else round(float(v), digits)


def _doy_distance(doy_a: np.ndarray, doy_b: int) -> np.ndarray:
    """Min calendar distance accounting for year wrap (e.g. Dec 31 ↔ Jan 1 = 1 day)."""
    d = np.abs(doy_a - doy_b)
    return np.minimum(d, 365 - d)


def bucket_prob_empirical(lo: float, hi: float, mu: float,
                          residuals: np.ndarray, residual_doys: np.ndarray,
                          target_doy: int, bandwidth: float,
                          window_days: int = ECDF_WINDOW_DAYS,
                          tail_floor: float = 0.0) -> tuple[float, int]:
    """Windowed smoothed empirical CDF over training residuals.

    Filters residuals to those whose target_date DOY is within ±window_days of
    `target_doy` (with year-wrap), then computes the kernel-smoothed CDF.
    Falls back to the full residual set if too few are in the window.

    Default `tail_floor=0.0` returns the raw probability so that the bucket
    distribution sums to 1.0 (a proper PMF). Apply TAIL_FLOOR at trade-decision
    time when computing edge — see the edge calc in scan_one_city().

    Returns (probability, n_used_residuals).
    """
    if window_days >= 180:
        sub = residuals
    else:
        in_window = _doy_distance(residual_doys, target_doy) <= window_days
        sub = residuals[in_window]
        if len(sub) < MIN_WINDOWED_RESIDUALS:
            sub = residuals
    delta_lo = lo - mu
    delta_hi = hi - mu
    cdf_hi = float(np.mean(norm.cdf((delta_hi - sub) / bandwidth)))
    cdf_lo = float(np.mean(norm.cdf((delta_lo - sub) / bandwidth)))
    p = cdf_hi - cdf_lo
    if tail_floor > 0:
        p = float(np.clip(p, tail_floor, 1 - tail_floor))
    return float(p), int(len(sub))


def predict_for_city(c: City, target_local_date: date) -> dict | None:
    """Build features, apply OLS, return prediction details + per-feature values."""
    clim = load_climatology(c.station)
    beta, sigma, bandwidth = load_model_coefs(c.station)
    residuals, residual_doys = load_residuals(c.station)

    # Yesterday's METAR aggregates
    metar_start = target_local_date - timedelta(days=3)
    metar_end   = target_local_date
    hourly = fetch_metar_window(c.station, c.tz, metar_start, metar_end)
    metar_feats = daily_metar_features(hourly, target_local_date)
    if metar_feats is None:
        log.warning("[%s] METAR features unavailable", c.slug)
        return None

    # Anomaly = yesterday's max - climatology(yesterday's doy)
    yesterday = metar_feats["yesterday"]
    yest_doy  = pd.Timestamp(yesterday).dayofyear
    today_doy = pd.Timestamp(target_local_date).dayofyear
    anomaly = metar_feats["observed_max_yesterday"] - float(clim.loc[yest_doy])

    # MOS forecast for today's max (issued before 9 AM local)
    mos_df = fetch_mos_window(c.station, target_local_date - timedelta(days=2), target_local_date)
    mos_feats = mos_features_for_target(mos_df, c, target_local_date)
    if mos_feats is None:
        log.warning("[%s] MOS features unavailable", c.slug)
        return None
    mos_max_anom = mos_feats["mos_max_tmpf"] - float(clim.loc[today_doy])
    mos_dpt_anom = mos_feats["mos_dpt_tmpf"] - float(clim.loc[today_doy])

    # ECMWF and HRRR forecasts for today's max
    ecmwf_max = _om_daily_max("ecmwf_ifs025", c.lat, c.lon, c.tz, target_local_date)
    hrrr_max  = _om_daily_max("gfs_hrrr",    c.lat, c.lon, c.tz, target_local_date)
    if ecmwf_max is None or hrrr_max is None:
        ecmwf_error = OM_FETCH_ERRORS.get(_om_error_key("ecmwf_ifs025", c.lat, c.lon, c.tz, target_local_date))
        hrrr_error = OM_FETCH_ERRORS.get(_om_error_key("gfs_hrrr", c.lat, c.lon, c.tz, target_local_date))
        log.warning("[%s] ECMWF or HRRR fetch missing (ecmwf=%s hrrr=%s)", c.slug, ecmwf_max, hrrr_max)
        forecast_error_discord_post(
            c,
            target_local_date,
            ecmwf_max=ecmwf_max,
            hrrr_max=hrrr_max,
            ecmwf_error=ecmwf_error,
            hrrr_error=hrrr_error,
        )
        return None
    ecmwf_anom = ecmwf_max - float(clim.loc[today_doy])
    hrrr_anom  = hrrr_max  - float(clim.loc[today_doy])

    # Optional AI/ensemble fetches are accumulation-only and not fed into the
    # Ridge model. Keep them disabled by default so live/preflight scans do not
    # burn provider rate limits on unused data.
    target_clim = float(clim.loc[today_doy])
    aifs_single_max = None
    aifs_ens = None
    gfs_ens = None
    if ENABLE_FORECAST_EXTRAS:
        aifs_single_max = _om_aifs_single_max(c.lat, c.lon, c.tz, target_local_date)
        aifs_ens = _om_ensemble_max("ecmwf_aifs025", c.lat, c.lon, c.tz, target_local_date)
        gfs_ens = _om_ensemble_max("gfs025", c.lat, c.lon, c.tz, target_local_date)
    extras = {
        "aifs_single_max_tmpf":  aifs_single_max,
        "aifs_single_max_anom":  (aifs_single_max - target_clim) if aifs_single_max is not None else None,
        "aifs_ens_n_members":    (aifs_ens or {}).get("n_members"),
        "aifs_ens_mean_tmpf":    (aifs_ens or {}).get("mean"),
        "aifs_ens_mean_anom":    ((aifs_ens["mean"] - target_clim) if aifs_ens else None),
        "aifs_ens_std":          (aifs_ens or {}).get("std"),
        "gfs_ens_n_members":     (gfs_ens or {}).get("n_members"),
        "gfs_ens_mean_tmpf":     (gfs_ens or {}).get("mean"),
        "gfs_ens_mean_anom":     ((gfs_ens["mean"] - target_clim) if gfs_ens else None),
        "gfs_ens_std":           (gfs_ens or {}).get("std"),
    }

    # Build feature vector in the exact FEATURES order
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
    mu_anom = float(x @ beta)
    mu_tmpf = mu_anom + float(clim.loc[today_doy])

    # Spread-conditional sigma: AIFS+GFS ensemble std predicts daily |error|
    # (rho=+0.25, p<1e-4 on May-Jun 2026). Falls back to global sigma when
    # extras are disabled, a fetch fails, or the map is missing.
    stds = [v for v in (extras["aifs_ens_std"], extras["gfs_ens_std"])
            if v is not None and np.isfinite(v)]
    ens_spread = float(np.mean(stds)) if stds else None
    sigma_map = load_sigma_map()
    sigma_regime, sigma_ratio = sigma_regime_for_spread(ens_spread, sigma_map)
    sigma_day = sigma * sigma_ratio if sigma_ratio is not None else None
    # Stand-down flag: only the EXTREME spread tail (>q90, -21%/trade and 33%
    # blowup rate) is toxic; merely-elevated spread is handled by the wider
    # sigma. No gate when the cutpoint or spread is unavailable.
    gate_cut = (sigma_map or {}).get("gate_cutpoint")
    spread_gated = bool(
        gate_cut is not None and ens_spread is not None and ens_spread > gate_cut)
    # City-skill gate: trailing per-city MAE from the sigma map (skill persists
    # month-to-month, rho=+0.55); cities the model chronically mispredicts are
    # stood down. No gate when the map lacks the city.
    city_mae = (sigma_map or {}).get("city_mae", {}).get(c.slug)
    mae_thr = (sigma_map or {}).get("mae_gate_threshold")
    mae_gated = bool(city_mae is not None and mae_thr is not None
                     and city_mae > mae_thr)

    return {
        "extras": extras,
        "mu_tmpf": mu_tmpf,
        "sigma": sigma,
        "ens_spread": ens_spread,
        "sigma_regime": sigma_regime,
        "sigma_ratio": sigma_ratio,
        "sigma_day": sigma_day,
        "spread_gated": spread_gated,
        "city_mae": city_mae,
        "mae_gated": mae_gated,
        "bandwidth": bandwidth,
        "residuals": residuals,
        "residual_doys": residual_doys,
        "target_doy": int(today_doy),
        "features": feat_values,
        "metar_feats": metar_feats,
        "mos_feats": mos_feats,
        "ecmwf_max_tmpf": ecmwf_max,
        "hrrr_max_tmpf":  hrrr_max,
    }


def log_rows(rows: list[dict]) -> None:
    if not rows:
        return
    month = datetime.now(timezone.utc).strftime("%Y-%m")
    path = DATA / f"predictions_{month}.csv"
    fieldnames = list(rows[0].keys())
    write_header = not path.exists()
    # Self-migrate when this month's file predates a schema change: rewrite
    # with the union header so appended rows stay column-aligned.
    if not write_header:
        with path.open("r", newline="") as f:
            existing = next(csv.reader(f), [])
        if existing and existing != fieldnames:
            union = existing + [c for c in fieldnames if c not in existing]
            with path.open("r", newline="") as f:
                old_rows = list(csv.DictReader(f))
            tmp = path.with_suffix(".csv.migrating")
            with tmp.open("w", newline="") as f:
                w = csv.DictWriter(f, fieldnames=union)
                w.writeheader()
                for r in old_rows:
                    w.writerow(r)
            tmp.replace(path)
            fieldnames = union
            log.info("migrated %s to %d-column schema", path.name, len(union))
    with path.open("a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        if write_header:
            w.writeheader()
        for r in rows:
            w.writerow(r)


def run_city(c: City, now_utc: datetime) -> tuple[int, list[dict]]:
    """Predict for a city, fetch its Polymarket markets, log all rows.

    Returns (n_logged, high_edge_rows_for_discord).
    """
    target_local = target_date_for(c, now_utc)
    pred = predict_for_city(c, target_local)
    if pred is None:
        return 0, []

    event = polymarket_event_for(c.slug, target_local)
    if not event:
        log.info("[%s] no Polymarket event for %s", c.slug, target_local)
        return 0, []

    # Pass 1 — compute model probabilities for all buckets, find argmax (top bucket).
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
        p_model_base, n_used = bucket_prob_empirical(
            rng[0], rng[1], pred["mu_tmpf"],
            pred["residuals"], pred["residual_doys"],
            pred["target_doy"], pred["bandwidth"],
        )
        # Primary head: residuals scaled by the spread-conditional sigma ratio.
        # When no spread/map is available the base head is the primary.
        ratio = pred.get("sigma_ratio")
        if ratio is not None:
            p_model, _ = bucket_prob_empirical(
                rng[0], rng[1], pred["mu_tmpf"],
                pred["residuals"] * ratio, pred["residual_doys"],
                pred["target_doy"], pred["bandwidth"] * ratio,
            )
        else:
            p_model = p_model_base
        sigma_eff = pred["sigma_day"] if pred.get("sigma_day") else pred["sigma"]
        p_model_gauss = bucket_prob_gaussian(rng[0], rng[1], pred["mu_tmpf"], sigma_eff)
        bucket_data.append({
            "label": label, "lo": rng[0], "hi": rng[1],
            "token_yes": tokens[0],
            "token_no":  tokens[1] if len(tokens) > 1 else None,
            "p_model": p_model, "p_model_base": p_model_base,
            "p_model_gauss": p_model_gauss,
            "n_used_residuals": n_used,
        })

    if not bucket_data:
        return 0, []

    top = max(bucket_data, key=lambda b: b["p_model"])
    top_label = top["label"]
    top_p = top["p_model"]

    # Pass 2 — fetch live CLOB, compute edge, and write rows including top-bucket diagnostics.
    rows = []
    high_edge = []
    for b in bucket_data:
        book = clob_book(b["token_yes"]) or {}
        bid = book.get("best_bid")
        ask = book.get("best_ask")
        mid = (bid + ask) / 2 if (bid is not None and ask is not None) else None
        if mid is None:
            mid = clob_last_price(b["token_yes"])
        # Apply tail floor only for trade-decision math: caps phony "100% edge"
        # signals when the raw model assigns ~0 probability against a market
        # priced just above zero. The logged p_model itself stays raw (true PMF).
        p_for_edge = float(np.clip(b["p_model"], TAIL_FLOOR, 1 - TAIL_FLOOR))
        edge = (p_for_edge - mid) if mid is not None else None
        # Direction: 'BUY_YES' when model > market; 'BUY_NO' when model < market.
        # 'on_top' = whether this trade is on the model's predicted-winner bucket.
        direction = ("BUY_YES" if (edge is not None and edge > 0)
                     else "BUY_NO" if (edge is not None and edge < 0)
                     else None)
        is_top = b["label"] == top_label
        row = {
            "ts_utc":           now_utc.isoformat(timespec="seconds"),
            "city":             c.slug,
            "station":          c.station,
            "target_date":      target_local.isoformat(),
            "bucket_label":     b["label"],
            "bucket_lo":        b["lo"],
            "bucket_hi":        b["hi"],
            "token_yes":        b["token_yes"],
            "token_no":         b["token_no"],
            "mu_tmpf":          round(pred["mu_tmpf"], 3),
            "sigma":            round(pred["sigma"], 3),
            "bandwidth":        round(pred["bandwidth"], 3),
            "p_model":          round(b["p_model"], 4),
            "p_model_gauss":    round(b["p_model_gauss"], 4),
            "n_used_residuals": b["n_used_residuals"],
            "model_top_bucket": top_label,
            "model_top_p":      round(top_p, 4),
            "is_top_bucket":    bool(is_top),
            "market_bid":       bid,
            "market_ask":       ask,
            "market_mid":       round(mid, 4) if mid is not None else None,
            "edge":             round(edge, 4) if edge is not None else None,
            "direction":        direction,
            "price_band":       lookup_price_band_signal(mid)[0],
            "price_band_signal":     lookup_price_band_signal(mid)[1],
            "mos_runtime":      pred["mos_feats"]["mos_runtime"],
            "anomaly":          round(pred["features"]["anomaly"], 3),
            "mos_max_anom":     round(pred["features"]["mos_max_anom_tomorrow"], 3),
            "ecmwf_max_anom":   round(pred["features"]["ecmwf_max_anom_tomorrow"], 3),
            "hrrr_max_anom":    round(pred["features"]["hrrr_max_anom_tomorrow"], 3),
            # AI/ensemble extras — accumulation columns for future model refit
            "aifs_single_anom":   _round_or_none(pred.get("extras", {}).get("aifs_single_max_anom"), 3),
            "aifs_ens_mean_anom": _round_or_none(pred.get("extras", {}).get("aifs_ens_mean_anom"), 3),
            "aifs_ens_std":       _round_or_none(pred.get("extras", {}).get("aifs_ens_std"), 3),
            "aifs_ens_n":         pred.get("extras", {}).get("aifs_ens_n_members"),
            "gfs_ens_mean_anom":  _round_or_none(pred.get("extras", {}).get("gfs_ens_mean_anom"), 3),
            "gfs_ens_std":        _round_or_none(pred.get("extras", {}).get("gfs_ens_std"), 3),
            "gfs_ens_n":          pred.get("extras", {}).get("gfs_ens_n_members"),
            # Spread-conditional sigma head (p_model above is the conditional
            # head when sigma_regime is set; p_model_base is the global head).
            "p_model_base":     round(b["p_model_base"], 4),
            "ens_spread":       _round_or_none(pred.get("ens_spread"), 3),
            "sigma_regime":     pred.get("sigma_regime"),
            "sigma_day":        _round_or_none(pred.get("sigma_day"), 3),
            "spread_gated":     bool(pred.get("spread_gated")),
            "city_mae":         _round_or_none(pred.get("city_mae"), 3),
            "mae_gated":        bool(pred.get("mae_gated")),
        }
        rows.append(row)
        if edge is not None and abs(edge) >= EDGE_NOTIFY_THRESHOLD:
            high_edge.append(row)
        time.sleep(0.15)  # rate-limit CLOB

    log_rows(rows)
    return len(rows), high_edge


def main() -> int:
    now_utc = datetime.now(timezone.utc)
    cities = cities_in_snapshot_hour(now_utc)
    if not cities:
        log.info("no city in 9 AM hour right now (%s)", now_utc.isoformat(timespec="minutes"))
        return 0

    log.info("running for cities: %s", [c.slug for c in cities])
    summary_lines = []
    all_high_edge = []
    for c in cities:
        try:
            n, high = run_city(c, now_utc)
            log.info("[%s] logged %d rows, %d high-edge", c.slug, n, len(high))
            if n > 0:
                local_dt = now_utc.astimezone(ZoneInfo(c.tz)).strftime("%Y-%m-%d %H:%M")
                summary_lines.append(f"`{c.slug:<14}` {n:>2} buckets logged at {local_dt} {c.tz.split('/')[-1]}, {len(high)} high-edge")
            all_high_edge.extend(high)
        except Exception as exc:
            log.error("[%s] FAILED: %s\n%s", c.slug, exc, traceback.format_exc())
            summary_lines.append(f"`{c.slug:<14}` ❌ {exc}")

    # Discord summary
    content = "\n".join(summary_lines) if summary_lines else "no rows logged"
    embeds = []
    if all_high_edge:
        # Top 10 by |edge|
        top = sorted(all_high_edge, key=lambda r: abs(r["edge"]), reverse=True)[:10]
        fields = []
        for r in top:
            sign = "🟢 BUY YES" if r["edge"] > 0 else "🔴 BUY NO"
            fields.append({
                "name": f"{r['city']} {r['bucket_label']}",
                "value": (f"{sign}  edge={r['edge']:+.3f}\n"
                          f"model={r['p_model']:.3f}  mid={r['market_mid']}\n"
                          f"mu={r['mu_tmpf']:.1f}°F  σ={r['sigma']:.2f}"),
                "inline": False,
            })
        embeds.append({
            "title": f"High-edge buckets ({len(all_high_edge)} total, showing top {len(top)})",
            "color": 0x2ecc71,
            "fields": fields,
        })
    discord_post(content, embeds)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
