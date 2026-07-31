#!/usr/bin/env python3
"""Deribit IV regime collector.

Every 5 minutes (aligned to candle boundaries), snapshots:
  - Current BTC spot (Deribit index)
  - ATM call and put mark_iv for the nearest-expiry option
  - Wing call/put IV for optional skew reading (±$1000 from ATM)
  - Scaled 1-std moves at 5-min and 1-hour horizons

Writes to /opt/polymarket-weather/ladder_arb/iv_regime.csv.

Usage:
  python3 iv_collector.py            # production: infinite loop, aligned to 5-min candles
  python3 iv_collector.py --once     # one-shot for testing
  python3 iv_collector.py --verbose  # print full debug info
"""
import csv
import json
import os
import signal
import sys
import time
from datetime import datetime, timezone
from urllib.request import Request, urlopen
from urllib.error import URLError, HTTPError

DERIBIT_BASE = "https://www.deribit.com/api/v2/public"
OUTPUT_DIR = "/opt/polymarket-weather/ladder_arb"
OUTPUT_FILE = os.path.join(OUTPUT_DIR, "iv_regime.csv")
POLL_SEC = 300         # every 5 minutes
CANDLE_SEC = 300
REQUEST_TIMEOUT = 10

# Vol-time scaling constants
SCALE_ANNUAL_TO_5M = (365 * 288) ** 0.5   # √105120 ≈ 324.22
SCALE_ANNUAL_TO_1H = (365 * 24) ** 0.5    # √8760   ≈ 93.6

CSV_COLUMNS = [
    "ts_ms", "btc_spot", "dte_hours",
    # ── Near-term (daily) expiry ──
    "atm_strike", "atm_call_iv", "atm_put_iv", "atm_mid_iv",
    # ± $500 (near-ATM, relevant for 5-min moves)
    "near_call_strike", "near_call_iv",
    "near_put_strike", "near_put_iv",
    # ± $1000 (wider wing, relevant for 1-hour moves)
    "wing_call_strike", "wing_call_iv",
    "wing_put_strike", "wing_put_iv",
    # ── Weekly expiry ATM (for term-structure) ──
    "atm_1w_strike", "atm_1w_mid_iv", "atm_1w_dte_hours",
    # ── Derived metrics ──
    "local_skew_bps",        # IV(ATM+500) − IV(ATM-500), positive = call side bid / UP bias
    "wing_skew_bps",         # IV(ATM+1000) − IV(ATM-1000)
    "smile_curvature",       # mean(IV(ATM±500)) − atm_mid_iv; positive = U-shaped smile
    "atm_density_proxy",     # butterfly: [C(ATM-500)+C(ATM+500) − 2C(ATM)] / 500²
    "term_ratio",            # atm_mid_iv / atm_1w_mid_iv; >1 = short-dated elevated
    "sigma_5m_bps",          # expected 1σ 5-min move in bps (from atm_mid_iv)
    "sigma_1h_bps",          # expected 1σ 1-hour move in bps
    "expected_5m_move_usd",  # σ_5m_bps × spot / 10000
]

_MONTHS = {"JAN": 1, "FEB": 2, "MAR": 3, "APR": 4, "MAY": 5, "JUN": 6,
           "JUL": 7, "AUG": 8, "SEP": 9, "OCT": 10, "NOV": 11, "DEC": 12}


def http_json(url, params=None, timeout=REQUEST_TIMEOUT):
    if params:
        from urllib.parse import urlencode
        url = f"{url}?{urlencode(params)}"
    req = Request(url, headers={"User-Agent": "iv-regime-collector/0.1"})
    with urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read())


def fetch_btc_index():
    r = http_json(f"{DERIBIT_BASE}/get_index_price", {"index_name": "btc_usd"})
    return float(r["result"]["index_price"])


def fetch_options_summary(currency="BTC"):
    r = http_json(f"{DERIBIT_BASE}/get_book_summary_by_currency",
                  {"currency": currency, "kind": "option"})
    return r.get("result", [])


def parse_instrument(name):
    parts = (name or "").split("-")
    if len(parts) != 4:
        return None
    asset, exp_str, strike_str, opt_type = parts
    if opt_type not in ("C", "P"):
        return None
    if not (6 <= len(exp_str) <= 7):
        return None
    try:
        year = 2000 + int(exp_str[-2:])
        month = _MONTHS[exp_str[-5:-2]]
        day = int(exp_str[:-5])
        expiry_dt = datetime(year, month, day, 8, 0, tzinfo=timezone.utc)
        return asset, int(expiry_dt.timestamp() * 1000), float(strike_str), opt_type
    except (ValueError, KeyError):
        return None


def future_expiries(options, now_ms):
    """Return sorted list of all future expiry timestamps (ms)."""
    expiries = set()
    for r in options:
        p = parse_instrument(r.get("instrument_name", ""))
        if p is None:
            continue
        _, exp_ms, _, _ = p
        if exp_ms > now_ms:
            expiries.add(exp_ms)
    return sorted(expiries)


def find_nearest_future_expiry(options, now_ms):
    exps = future_expiries(options, now_ms)
    return exps[0] if exps else None


def find_weekly_expiry(options, now_ms):
    """Pick the expiry 4-10 days out (typical weekly range). Fallback: first > 5d."""
    exps = future_expiries(options, now_ms)
    min_days, max_days = 4, 10
    candidates = [e for e in exps if min_days * 86400_000 <= (e - now_ms) <= max_days * 86400_000]
    if candidates:
        return candidates[0]
    # Fallback: first expiry >5 days out
    for e in exps:
        if (e - now_ms) >= 5 * 86400_000:
            return e
    return None


def filter_by_expiry(options, expiry_ms):
    out = []
    for r in options:
        p = parse_instrument(r.get("instrument_name", ""))
        if p is None:
            continue
        _, exp_ms, strike, opt_type = p
        if exp_ms == expiry_ms:
            out.append({"strike": strike, "type": opt_type, **r})
    return out


def pick_closest_strike(options_at_expiry, target_strike, opt_type):
    candidates = [o for o in options_at_expiry if o["type"] == opt_type]
    if not candidates:
        return None
    return min(candidates, key=lambda o: abs(o["strike"] - target_strike))


def safe_iv(option_record):
    """Return mark_iv as float in percent units, or None."""
    if option_record is None:
        return None
    iv = option_record.get("mark_iv")
    try:
        iv = float(iv)
        if iv <= 0 or iv > 500:   # sanity: annualized IV in percent
            return None
        return iv
    except (TypeError, ValueError):
        return None


def avg_iv_pair(call_iv, put_iv):
    vals = [v for v in (call_iv, put_iv) if v is not None]
    if not vals:
        return None
    return sum(vals) / len(vals)


def build_row(spot, atm, near_call, near_put, wing_call, wing_put,
              atm_1w, expiry_ms, expiry_1w_ms, now_ms):
    atm_call_iv = safe_iv(atm.get("call"))
    atm_put_iv = safe_iv(atm.get("put"))
    atm_mid_iv = avg_iv_pair(atm_call_iv, atm_put_iv)
    if atm_mid_iv is None:
        return None

    near_call_iv = safe_iv(near_call)
    near_put_iv = safe_iv(near_put)
    wing_call_iv = safe_iv(wing_call)
    wing_put_iv = safe_iv(wing_put)

    # 1-week ATM mid
    if atm_1w:
        atm_1w_call_iv = safe_iv(atm_1w.get("call"))
        atm_1w_put_iv = safe_iv(atm_1w.get("put"))
        atm_1w_mid_iv = avg_iv_pair(atm_1w_call_iv, atm_1w_put_iv)
        atm_1w_strike = atm_1w.get("strike")
        atm_1w_dte_h = (expiry_1w_ms - now_ms) / 3_600_000 if expiry_1w_ms else None
    else:
        atm_1w_mid_iv = atm_1w_strike = atm_1w_dte_h = None

    # Derived metrics
    local_skew = (near_call_iv - near_put_iv) if (near_call_iv is not None and near_put_iv is not None) else None
    wing_skew = (wing_call_iv - wing_put_iv) if (wing_call_iv is not None and wing_put_iv is not None) else None

    # Smile curvature: mean(near_call_iv, near_put_iv) − atm_mid_iv
    if near_call_iv is not None and near_put_iv is not None:
        smile_curv = ((near_call_iv + near_put_iv) / 2.0) - atm_mid_iv
    else:
        smile_curv = None

    # Butterfly density proxy at ATM, normalized: use call mark prices (in BTC) × spot for USD
    # P(S_T ≈ ATM) ≈ [C(K-ΔK) + C(K+ΔK) − 2·C(K)] / ΔK²
    # We only have mid prices via option records. Use mark_price (BTC units) × spot for USD.
    atm_density = None
    try:
        c_atm = atm["call"].get("mark_price") if atm.get("call") else None
        c_low = near_put.get("mark_price") if near_put else None       # put at K-500 for the low-K leg
        c_high = near_call.get("mark_price") if near_call else None    # call at K+500 for the high-K leg
        # Better: use call prices at K-500 and K+500 directly. Search for the call at ATM-500.
        # For simplicity, we skip the strict butterfly and estimate via IV smile curvature only.
        # (True butterfly would need the CALL at K-500, which we'd need to fetch separately.)
    except AttributeError:
        pass
    # Skip proper butterfly for now — smile_curvature is a reasonable proxy.

    # Term-structure ratio
    term_ratio = None
    if atm_1w_mid_iv is not None and atm_1w_mid_iv > 0:
        term_ratio = atm_mid_iv / atm_1w_mid_iv

    # Scale annualized IV (%) → 5m / 1h stdev (bps)
    sigma_5m_bps = atm_mid_iv * 100.0 / SCALE_ANNUAL_TO_5M
    sigma_1h_bps = atm_mid_iv * 100.0 / SCALE_ANNUAL_TO_1H
    expected_5m_usd = sigma_5m_bps * spot / 10000.0

    dte_h = (expiry_ms - now_ms) / 3_600_000

    return {
        "ts_ms": now_ms,
        "btc_spot": round(spot, 2),
        "dte_hours": round(dte_h, 2),
        "atm_strike": atm.get("strike"),
        "atm_call_iv": atm_call_iv,
        "atm_put_iv": atm_put_iv,
        "atm_mid_iv": round(atm_mid_iv, 3),
        "near_call_strike": near_call.get("strike") if near_call else None,
        "near_call_iv": near_call_iv,
        "near_put_strike": near_put.get("strike") if near_put else None,
        "near_put_iv": near_put_iv,
        "wing_call_strike": wing_call.get("strike") if wing_call else None,
        "wing_call_iv": wing_call_iv,
        "wing_put_strike": wing_put.get("strike") if wing_put else None,
        "wing_put_iv": wing_put_iv,
        "atm_1w_strike": atm_1w_strike,
        "atm_1w_mid_iv": round(atm_1w_mid_iv, 3) if atm_1w_mid_iv is not None else None,
        "atm_1w_dte_hours": round(atm_1w_dte_h, 2) if atm_1w_dte_h is not None else None,
        "local_skew_bps": round(local_skew * 100, 2) if local_skew is not None else None,
        "wing_skew_bps": round(wing_skew * 100, 2) if wing_skew is not None else None,
        "smile_curvature": round(smile_curv, 3) if smile_curv is not None else None,
        "atm_density_proxy": atm_density,
        "term_ratio": round(term_ratio, 4) if term_ratio is not None else None,
        "sigma_5m_bps": round(sigma_5m_bps, 2),
        "sigma_1h_bps": round(sigma_1h_bps, 2),
        "expected_5m_move_usd": round(expected_5m_usd, 2),
    }


def snapshot_once(verbose=False):
    spot = fetch_btc_index()
    options = fetch_options_summary("BTC")
    now_ms = int(time.time() * 1000)
    exp_ms = find_nearest_future_expiry(options, now_ms)
    if exp_ms is None:
        raise RuntimeError("no future-dated BTC option expiries found")
    group = filter_by_expiry(options, exp_ms)
    if not group:
        raise RuntimeError("no options in nearest expiry")

    atm_strike = min(set(o["strike"] for o in group), key=lambda s: abs(s - spot))
    atm = {"strike": atm_strike}
    atm["call"] = pick_closest_strike(group, atm_strike, "C")
    atm["put"] = pick_closest_strike(group, atm_strike, "P")

    # Near-ATM (±$500) — most relevant for 5-min moves
    near_call = pick_closest_strike(group, atm_strike + 500, "C")
    near_put = pick_closest_strike(group, atm_strike - 500, "P")
    # Tail wings (±$1000) — 1-hour context
    wing_call = pick_closest_strike(group, atm_strike + 1000, "C")
    wing_put = pick_closest_strike(group, atm_strike - 1000, "P")

    # Weekly expiry ATM (for term structure)
    exp_1w_ms = find_weekly_expiry(options, now_ms)
    atm_1w = None
    if exp_1w_ms:
        group_1w = filter_by_expiry(options, exp_1w_ms)
        if group_1w:
            atm_1w_strike = min(set(o["strike"] for o in group_1w), key=lambda s: abs(s - spot))
            atm_1w = {
                "strike": atm_1w_strike,
                "call": pick_closest_strike(group_1w, atm_1w_strike, "C"),
                "put": pick_closest_strike(group_1w, atm_1w_strike, "P"),
            }

    row = build_row(spot, atm, near_call, near_put, wing_call, wing_put,
                    atm_1w, exp_ms, exp_1w_ms, now_ms)

    if verbose:
        print(f"[{datetime.now(timezone.utc).isoformat()}]")
        print(f"  spot: ${spot:,.2f}")
        print(f"  near-term expiry: {datetime.fromtimestamp(exp_ms/1000, tz=timezone.utc).isoformat()}  (DTE={(exp_ms - now_ms)/3600000:.1f}h)")
        if exp_1w_ms:
            print(f"  weekly expiry:    {datetime.fromtimestamp(exp_1w_ms/1000, tz=timezone.utc).isoformat()}  (DTE={(exp_1w_ms - now_ms)/3600000:.1f}h)")
        print(f"  strikes captured (near-term):")
        if near_put: print(f"    ATM-500  (${near_put['strike']:,.0f}) put:  iv={safe_iv(near_put)}")
        if atm['put']:  print(f"    ATM      (${atm_strike:,.0f}) put:  iv={safe_iv(atm['put'])}")
        if atm['call']: print(f"    ATM      (${atm_strike:,.0f}) call: iv={safe_iv(atm['call'])}")
        if near_call: print(f"    ATM+500  (${near_call['strike']:,.0f}) call: iv={safe_iv(near_call)}")
        if wing_put:  print(f"    ATM-1000 (${wing_put['strike']:,.0f}) put:  iv={safe_iv(wing_put)}")
        if wing_call: print(f"    ATM+1000 (${wing_call['strike']:,.0f}) call: iv={safe_iv(wing_call)}")
        if atm_1w:
            print(f"  weekly ATM (${atm_1w['strike']:,.0f}):")
            if atm_1w['call']: print(f"    call: iv={safe_iv(atm_1w['call'])}")
            if atm_1w['put']:  print(f"    put:  iv={safe_iv(atm_1w['put'])}")
        if row:
            print(f"  derived:")
            print(f"    σ_5m         = {row['sigma_5m_bps']} bps  (${row['expected_5m_move_usd']:.0f} at 1σ)")
            print(f"    σ_1h         = {row['sigma_1h_bps']} bps")
            print(f"    local_skew   = {row['local_skew_bps']} bps  (ATM+500 call − ATM-500 put)")
            print(f"    wing_skew    = {row['wing_skew_bps']} bps  (ATM+1000 call − ATM-1000 put)")
            print(f"    smile_curv   = {row['smile_curvature']}    (positive = U-shaped)")
            print(f"    term_ratio   = {row['term_ratio']}         (>1 = short-dated elevated)")
    return row


def ensure_output_file():
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    if not os.path.exists(OUTPUT_FILE) or os.path.getsize(OUTPUT_FILE) == 0:
        with open(OUTPUT_FILE, "w", newline="") as f:
            csv.DictWriter(f, fieldnames=CSV_COLUMNS).writeheader()


def write_row(row):
    with open(OUTPUT_FILE, "a", newline="") as f:
        csv.DictWriter(f, fieldnames=CSV_COLUMNS).writerow(row)


def wait_until_next_candle_boundary():
    now = time.time()
    # Align to 5-minute UTC boundaries (candle_open = floor(ts / 300) * 300)
    next_boundary = (int(now // CANDLE_SEC) + 1) * CANDLE_SEC
    sleep_for = max(0.0, next_boundary - now)
    time.sleep(sleep_for)


_shutdown = False
def _handle_signal(signum, frame):
    global _shutdown
    _shutdown = True
    print(f"[{datetime.now(timezone.utc).isoformat()}] shutdown signal {signum}", flush=True)


def main():
    signal.signal(signal.SIGTERM, _handle_signal)
    signal.signal(signal.SIGINT, _handle_signal)

    args = sys.argv[1:]
    verbose = "--verbose" in args
    once = "--once" in args

    if once:
        row = snapshot_once(verbose=True)
        if not verbose:
            print(json.dumps(row, indent=2))
        return

    ensure_output_file()
    print(f"[{datetime.now(timezone.utc).isoformat()}] iv_collector starting, "
          f"output={OUTPUT_FILE} poll={POLL_SEC}s aligned to candle boundaries",
          flush=True)

    # First snapshot immediately (don't wait for the first boundary).
    try:
        row = snapshot_once(verbose=verbose)
        if row:
            write_row(row)
            print(f"[{datetime.now(timezone.utc).isoformat()}] wrote {row['atm_strike']:.0f} atm @ "
                  f"iv={row['atm_mid_iv']}% σ_5m={row['sigma_5m_bps']}bps (${row['expected_5m_move_usd']:.0f})",
                  flush=True)
    except Exception as exc:
        print(f"[{datetime.now(timezone.utc).isoformat()}] initial snapshot failed: {exc}", flush=True)

    while not _shutdown:
        wait_until_next_candle_boundary()
        if _shutdown:
            break
        try:
            row = snapshot_once(verbose=verbose)
            if row:
                write_row(row)
                print(f"[{datetime.now(timezone.utc).isoformat()}] wrote atm_iv={row['atm_mid_iv']}% "
                      f"σ_5m={row['sigma_5m_bps']}bps skew={row['skew_put_minus_call']}",
                      flush=True)
        except (URLError, HTTPError, TimeoutError, ValueError, json.JSONDecodeError, RuntimeError) as exc:
            print(f"[{datetime.now(timezone.utc).isoformat()}] snapshot error: {exc}", flush=True)
        except Exception as exc:
            print(f"[{datetime.now(timezone.utc).isoformat()}] unexpected error: {exc}", flush=True)

    print(f"[{datetime.now(timezone.utc).isoformat()}] stopped", flush=True)


if __name__ == "__main__":
    main()
