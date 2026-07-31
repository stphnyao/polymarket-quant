#!/usr/bin/env python3
"""Basis engine: joins Polymarket ladder book snapshots with Deribit option chain
snapshots, computes the arbitrage edge, and appends to ladder_basis.csv.

For each PM "{asset}-above-{K}-on-{date}" market with a two-sided book, it finds
the closest-expiry Deribit options for that asset, then uses the call-price
digital-option approximation P(S_T > K) ≈ -∂Call/∂K to get a model-free
risk-neutral probability.

Scope for MVP:
  - ASSETS = BTC, ETH (Deribit-listed only)
  - Only 'above' markets (terminal binary), skipping barrier 'dip-to' markets
  - Digital approximation via 3 adjacent strikes; skip strikes we can't bracket
  - Logs basis_hours between PM expiry and Deribit expiry (overnight basis risk)
"""
import csv
import os
import signal
import time
from bisect import bisect_left
from collections import defaultdict
from datetime import datetime, timezone
from typing import Optional

DATA_DIR = "/opt/polymarket-weather/ladder_arb"
PM_FILE = os.path.join(DATA_DIR, "pm_ladder_book.csv")
DERIBIT_FILE = os.path.join(DATA_DIR, "deribit_chain.csv")
OUTPUT_FILE = os.path.join(DATA_DIR, "ladder_basis.csv")

POLL_SEC = 60
LOOKBACK_MS = 180_000            # read last 3 minutes of each feed
MAX_EXPIRY_GAP_HOURS = 48        # skip matches > 48h apart (too risky to arb)

CSV_COLUMNS = [
    "ts_ms", "asset", "slug", "strike", "pm_expiry_utc", "pm_dte_days",
    "pm_bid", "pm_ask", "pm_mid", "pm_ask_depth_usd_1c",
    "d_expiry_utc", "d_basis_hours", "d_underlying",
    "d_k_low", "d_k_high", "d_call_mid_low", "d_call_mid_high",
    "d_prob_at_K", "edge_bps",
]

_shutdown = False


def now_iso():
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def tail_recent(path, lookback_ms, now_ms):
    """Yield dict rows whose ts_ms is within [now_ms - lookback_ms, now_ms].
    Uses simple seek-from-end; good enough at our row sizes."""
    if not os.path.exists(path):
        return []
    # Seek from EOF backwards in chunks, find a reasonable start offset.
    size = os.path.getsize(path)
    chunk = min(size, 2_000_000)  # 2 MB is ~2 min of data at our rates
    start = max(0, size - chunk)
    with open(path, "rb") as f:
        if start > 0:
            f.seek(start)
            f.readline()  # discard partial line
        tail = f.read().decode("utf-8", errors="ignore")
    # Need header to parse. Read it once.
    with open(path, "r") as f:
        header_line = f.readline().strip()
    header = header_line.split(",")
    rows = []
    cutoff = now_ms - lookback_ms
    for line in tail.splitlines():
        if not line or line == header_line:
            continue
        parts = line.split(",")
        if len(parts) != len(header):
            continue
        try:
            ts = int(parts[0])
        except ValueError:
            continue
        if ts < cutoff:
            continue
        rows.append(dict(zip(header, parts)))
    return rows


def _to_float(v):
    try:
        return float(v) if v not in (None, "", "None") else None
    except ValueError:
        return None


def latest_per_key(rows, key_fields):
    """Return the most recent row per tuple of key_fields (by ts_ms)."""
    best = {}
    for r in rows:
        try:
            ts = int(r["ts_ms"])
        except (ValueError, KeyError):
            continue
        k = tuple(r.get(f) for f in key_fields)
        existing = best.get(k)
        if existing is None or int(existing["ts_ms"]) < ts:
            best[k] = r
    return best


def group_deribit_by_expiry(deribit_rows):
    """Return {(asset, expiry_ms): {strike: {'C': row, 'P': row}}} using the most recent
    timestamp per (asset, instrument)."""
    latest = latest_per_key(deribit_rows, ("asset", "instrument"))
    groups = defaultdict(lambda: defaultdict(dict))
    for r in latest.values():
        try:
            asset = r["asset"]
            expiry = int(r["expiry_utc"])
            strike = float(r["strike"])
            opt_type = r["opt_type"]
        except (KeyError, ValueError):
            continue
        if opt_type not in ("C", "P"):
            continue
        groups[(asset, expiry)][strike][opt_type] = r
    return groups


def pick_deribit_expiry(asset, pm_expiry_ms, deribit_groups):
    """Return (d_expiry_ms, strikes_map) for the Deribit expiry closest to pm_expiry_ms
    for the given asset, or None if no expiry within MAX_EXPIRY_GAP_HOURS."""
    candidates = [exp for (a, exp) in deribit_groups.keys() if a == asset]
    if not candidates:
        return None
    best = min(candidates, key=lambda e: abs(e - pm_expiry_ms))
    gap_hours = abs(best - pm_expiry_ms) / 3_600_000
    if gap_hours > MAX_EXPIRY_GAP_HOURS:
        return None
    return best, deribit_groups[(asset, best)]


def digital_call_prob(strikes_map, k_target):
    """Use three adjacent strikes around k_target to estimate P(S_T > K)
    via central-difference of the call price. Returns (prob, k_low, k_high,
    call_low, call_high) or None."""
    strikes_sorted = sorted(strikes_map.keys())
    if len(strikes_sorted) < 2:
        return None
    # Need bracketing strikes strictly around k_target, ideally symmetric.
    idx = bisect_left(strikes_sorted, k_target)
    # Need something below and something above
    if idx == 0 or idx >= len(strikes_sorted):
        return None
    k_low = strikes_sorted[idx - 1]
    k_high = strikes_sorted[idx] if strikes_sorted[idx] > k_target else None
    # If k_target is exactly on a strike, take the next-higher strike as well.
    if strikes_sorted[idx] == k_target and idx + 1 < len(strikes_sorted):
        k_high = strikes_sorted[idx + 1]
    if k_high is None:
        return None
    # Pull call mid prices (Deribit call is in units of underlying, convert via
    # underlying_price to USD). Stay in BTC-units; prob is unitless so it cancels.
    def call_mid(k):
        rec = strikes_map.get(k, {}).get("C")
        if not rec:
            return None
        # Prefer Deribit's mark (IV-smoothed) over raw mid. On OTM/ITM strikes the
        # bid-ask can be 30%+ wide, making the raw mid too noisy to differentiate.
        mark = _to_float(rec.get("mark"))
        if mark is not None and mark >= 0:
            return mark
        mid = _to_float(rec.get("mid"))
        if mid is not None:
            return mid
        bid = _to_float(rec.get("bid"))
        ask = _to_float(rec.get("ask"))
        if bid is not None and ask is not None and ask > 0:
            return (bid + ask) / 2
        return None
    c_low = call_mid(k_low)
    c_high = call_mid(k_high)
    if c_low is None or c_high is None or k_high == k_low:
        return None
    prob = (c_low - c_high) / (k_high - k_low)
    # Clamp — reading off-IV or illiquid strikes can produce probs <0 or >1
    prob = max(0.0, min(1.0, prob))
    # Deribit call premium is in BTC per option; for probability we need USD space.
    # BUT: because both c_low and c_high are in the same units (BTC per option)
    # and the (k_high - k_low) is USD, we actually need to convert c to USD first.
    # Fix: multiply premium by underlying_price (approx — we need underlying at each).
    # Handled in caller by grabbing underlying_price; this function returns prob in
    # 'premium divided by strike distance' space and we scale externally.
    return prob, k_low, k_high, c_low, c_high


def compute_basis(pm_row, strikes_map, d_expiry_ms, underlying_usd):
    """Compute (d_prob_usd, edge_bps, k_low, k_high, c_low, c_high) or None."""
    try:
        k_target = float(pm_row["strike_usd"])
    except (KeyError, ValueError):
        return None
    pm_mid = _to_float(pm_row.get("mid"))
    if pm_mid is None:
        return None
    raw = digital_call_prob(strikes_map, k_target)
    if raw is None:
        return None
    prob_premium, k_low, k_high, c_low, c_high = raw
    if underlying_usd is None or underlying_usd <= 0:
        return None
    # Convert: Deribit calls are priced in base-currency units (BTC) per contract.
    # Call premium in USD ≈ call_btc × underlying_usd.
    # d_prob ≈ (C_usd(K_low) - C_usd(K_high)) / (K_high - K_low)
    c_low_usd = c_low * underlying_usd
    c_high_usd = c_high * underlying_usd
    d_prob = (c_low_usd - c_high_usd) / (k_high - k_low)
    d_prob = max(0.0, min(1.0, d_prob))
    edge_bps = (pm_mid - d_prob) * 10000
    return d_prob, edge_bps, k_low, k_high, c_low_usd, c_high_usd


def pick_latest_underlying(strikes_map):
    """Return the most recent underlying_price seen across strikes in this expiry."""
    latest_ts = -1
    latest_price = None
    for k_map in strikes_map.values():
        for rec in k_map.values():
            try:
                ts = int(rec.get("ts_ms", 0))
            except (ValueError, TypeError):
                continue
            price = _to_float(rec.get("underlying_price"))
            if price is None:
                continue
            if ts > latest_ts:
                latest_ts = ts
                latest_price = price
    return latest_price


def ensure_output_file():
    os.makedirs(DATA_DIR, exist_ok=True)
    if not os.path.exists(OUTPUT_FILE) or os.path.getsize(OUTPUT_FILE) == 0:
        with open(OUTPUT_FILE, "w", newline="") as f:
            csv.DictWriter(f, fieldnames=CSV_COLUMNS).writeheader()


def snapshot_basis():
    """One pass: read latest PM and Deribit rows, compute all basis rows, append."""
    now_ms = int(time.time() * 1000)
    pm_rows = tail_recent(PM_FILE, LOOKBACK_MS, now_ms)
    deribit_rows = tail_recent(DERIBIT_FILE, LOOKBACK_MS, now_ms)
    if not pm_rows or not deribit_rows:
        return 0, f"pm={len(pm_rows)} deribit={len(deribit_rows)}"
    deribit_groups = group_deribit_by_expiry(deribit_rows)
    # Keep the latest PM row per market.
    pm_latest = latest_per_key(pm_rows, ("slug",)).values()

    out_rows = []
    skipped_reasons = defaultdict(int)
    for pm in pm_latest:
        asset = pm.get("asset")
        if asset not in ("BTC", "ETH"):
            skipped_reasons["non_deribit_asset"] += 1
            continue
        if pm.get("side_is_above") != "1":
            skipped_reasons["not_above"] += 1
            continue
        try:
            pm_expiry = int(pm["expiry_utc"])
        except (KeyError, ValueError):
            skipped_reasons["no_pm_expiry"] += 1
            continue
        # Must be two-sided with valid mid
        if _to_float(pm.get("mid")) is None:
            skipped_reasons["pm_one_sided"] += 1
            continue
        picked = pick_deribit_expiry(asset, pm_expiry, deribit_groups)
        if picked is None:
            skipped_reasons["no_deribit_expiry"] += 1
            continue
        d_expiry, strikes_map = picked
        underlying = pick_latest_underlying(strikes_map)
        result = compute_basis(pm, strikes_map, d_expiry, underlying)
        if result is None:
            skipped_reasons["no_digital_bracket"] += 1
            continue
        d_prob, edge_bps, k_low, k_high, c_low_usd, c_high_usd = result
        pm_dte_days = (pm_expiry - now_ms) / 86400000
        basis_hours = (pm_expiry - d_expiry) / 3_600_000
        out_rows.append({
            "ts_ms": now_ms,
            "asset": asset,
            "slug": pm.get("slug"),
            "strike": float(pm["strike_usd"]),
            "pm_expiry_utc": pm_expiry,
            "pm_dte_days": round(pm_dte_days, 4),
            "pm_bid": _to_float(pm.get("best_bid")),
            "pm_ask": _to_float(pm.get("best_ask")),
            "pm_mid": _to_float(pm.get("mid")),
            "pm_ask_depth_usd_1c": _to_float(pm.get("ask_depth_usd_1c")),
            "d_expiry_utc": d_expiry,
            "d_basis_hours": round(basis_hours, 2),
            "d_underlying": underlying,
            "d_k_low": k_low, "d_k_high": k_high,
            "d_call_mid_low": round(c_low_usd, 2),
            "d_call_mid_high": round(c_high_usd, 2),
            "d_prob_at_K": round(d_prob, 5),
            "edge_bps": round(edge_bps, 1),
        })
    if out_rows:
        with open(OUTPUT_FILE, "a", newline="") as f:
            w = csv.DictWriter(f, fieldnames=CSV_COLUMNS)
            for r in out_rows:
                w.writerow(r)
    skip_str = ", ".join(f"{k}={v}" for k, v in skipped_reasons.items()) or "none"
    return len(out_rows), skip_str


def handle_signal(signum, frame):
    global _shutdown
    _shutdown = True
    print(f"[{now_iso()}] received signal {signum}, shutting down", flush=True)


def main():
    signal.signal(signal.SIGTERM, handle_signal)
    signal.signal(signal.SIGINT, handle_signal)
    ensure_output_file()
    print(f"[{now_iso()}] basis_engine starting. poll={POLL_SEC}s lookback={LOOKBACK_MS}ms", flush=True)
    while not _shutdown:
        loop_started = time.time()
        try:
            n, skips = snapshot_basis()
            print(f"[{now_iso()}] wrote {n} basis rows  [skipped: {skips}]", flush=True)
        except Exception as exc:  # noqa: BLE001
            print(f"[{now_iso()}] loop error: {exc}", flush=True)
        elapsed = time.time() - loop_started
        end_at = time.time() + max(0.0, POLL_SEC - elapsed)
        while not _shutdown and time.time() < end_at:
            time.sleep(min(1.0, end_at - time.time()))
    print(f"[{now_iso()}] stopped", flush=True)


if __name__ == "__main__":
    main()
