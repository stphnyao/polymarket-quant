import os
#!/usr/bin/env python3
"""
Morning analysis: past-open depth signals + OFI near open.
Run after ~24h of data collection with new past-open columns.

Usage: python3 past_open_morning.py
"""
import csv, numpy as np, requests
from collections import defaultdict
from scipy.stats import binomtest
from datetime import datetime

DISCORD_WEBHOOK = os.environ.get("DISCORD_WEBHOOK", "")
def discord_notify(msg, color=0x3498db):
    try:
        requests.post(DISCORD_WEBHOOK, json={"embeds": [{"description": msg, "color": color}]}, timeout=5)
    except:
        pass

print("=" * 80)
print("PAST-OPEN DEPTH ANALYSIS — %s UTC" % datetime.utcnow().strftime("%Y-%m-%d %H:%M"))
print("=" * 80)

# ================================================================
# Load data
# ================================================================

# Binance directions
dirs = {}
with open("/opt/polymarket-weather/binance_5m_directions.csv") as f:
    for row in csv.DictReader(f):
        dirs[int(row["candle_start"])] = row["direction"]

# Try update from Binance
try:
    resp = requests.get("https://fapi.binance.com/fapi/v1/klines", params={
        "symbol": "BTCUSDT", "interval": "5m",
        "startTime": (max(dirs.keys()) - 3600) * 1000, "limit": 500}, timeout=5)
    for k in resp.json():
        dirs[k[0] // 1000] = "UP" if float(k[4]) >= float(k[1]) else "DOWN"
    with open("/opt/polymarket-weather/binance_5m_directions.csv", "w") as f:
        w = csv.writer(f)
        w.writerow(["candle_start", "open", "close", "direction"])
        for ts in sorted(dirs.keys()):
            w.writerow([ts, 0, 0, dirs[ts]])
except:
    pass

# OFI from ticks
ofi_map = {}
for f_path in ["/opt/polymarket-weather/micro_ticks_old2.csv", "/opt/polymarket-weather/micro_ticks.csv"]:
    try:
        with open(f_path) as f:
            for t in csv.DictReader(f):
                secs = int(t["secs_in_candle"])
                if 55 <= secs <= 80:
                    ts = int(t["ts"])
                    cs = ((ts - secs) // 300) * 300
                    ofi_map[cs] = float(t.get("ofi_norm_1m", 0))
    except: pass

# Depth change (for comparison with our live signal)
candle_depth_snaps = defaultdict(list)
for f_path in ["/opt/polymarket-weather/micro_depth_pre_pastopen.csv",
               "/opt/polymarket-weather/micro_depth.csv"]:
    try:
        with open(f_path) as f:
            for r in csv.DictReader(f):
                secs = int(r.get("secs_in_candle", 0))
                ts = int(r["ts"])
                cs = ((ts - secs) // 300) * 300
                bid_to = float(r.get("bid_depth_to_open", 0))
                ask_to = float(r.get("ask_depth_to_open", 0))
                candle_depth_snaps[cs].append({"secs": secs, "net": bid_to - ask_to})
    except: pass

dc_map = {}
for cs, snaps in candle_depth_snaps.items():
    early = late = None
    for s in snaps:
        if abs(s["secs"] - 10) < 8 and early is None: early = s
        if abs(s["secs"] - 70) < 8: late = s
    if early and late:
        dc_map[cs] = late["net"] - early["net"]

# New past-open depth data (from fresh CSV with new columns)
candle_past_open = {}
try:
    with open("/opt/polymarket-weather/micro_depth.csv") as f:
        reader = csv.DictReader(f)
        if "bid_past_5bps" not in reader.fieldnames:
            print("\nWARNING: micro_depth.csv does not have past-open columns yet!")
            print("This file was started before the collector update.")
        else:
            for r in reader:
                secs = int(r.get("secs_in_candle", 0))
                if not (55 <= secs <= 70):
                    continue
                ts = int(r["ts"])
                cs = ((ts - secs) // 300) * 300
                if cs in candle_past_open:
                    continue  # first snapshot in window

                candle_past_open[cs] = {
                    "mid": float(r.get("mid", 0)),
                    "candle_open": float(r.get("candle_open", 0)),
                    "disp_bps": float(r.get("disp_bps", 0)),
                    "bid_to_open": float(r.get("bid_depth_to_open", 0)),
                    "ask_to_open": float(r.get("ask_depth_to_open", 0)),
                    "bid_past_5": float(r.get("bid_past_5bps", 0)),
                    "ask_past_5": float(r.get("ask_past_5bps", 0)),
                    "bid_past_10": float(r.get("bid_past_10bps", 0)),
                    "ask_past_10": float(r.get("ask_past_10bps", 0)),
                    "bid_past_20": float(r.get("bid_past_20bps", 0)),
                    "ask_past_20": float(r.get("ask_past_20bps", 0)),
                    "ofi_past_1m": float(r.get("ofi_past_1m", 0)),
                    "ofi_near_1m": float(r.get("ofi_near_1m", 0)),
                    "bid_near": float(r.get("bid_near_open", 0)),
                    "ask_near": float(r.get("ask_near_open", 0)),
                    "slope_ratio": float(r.get("slope_ratio", 0)),
                    "strike_imb": float(r.get("strike_imb", 0)),
                }
except Exception as e:
    print("Error loading past-open data: %s" % e)

# Also load from old file for OFI near open (which existed before)
candle_near_open = {}
for f_path in ["/opt/polymarket-weather/micro_depth_pre_pastopen.csv",
               "/opt/polymarket-weather/micro_depth.csv"]:
    try:
        with open(f_path) as f:
            for r in csv.DictReader(f):
                secs = int(r.get("secs_in_candle", 0))
                if not (55 <= secs <= 70):
                    continue
                ts = int(r["ts"])
                cs = ((ts - secs) // 300) * 300
                if cs in candle_near_open:
                    continue
                candle_near_open[cs] = {
                    "ofi_near_1m": float(r.get("ofi_near_1m", 0)),
                    "bid_near": float(r.get("bid_near_open", 0)),
                    "ask_near": float(r.get("ask_near_open", 0)),
                }
    except: pass

overlap_past = sorted(set(candle_past_open.keys()) & set(dirs.keys()))
overlap_near = sorted(set(candle_near_open.keys()) & set(dirs.keys()))
ofi_past = sorted(set(overlap_past) & set(ofi_map.keys()))
ofi_near = sorted(set(overlap_near) & set(ofi_map.keys()))

print("\nData loaded:")
print("  Directions: %d" % len(dirs))
print("  OFI signals: %d" % len(ofi_map))
print("  Past-open depth candles: %d (overlap: %d, with OFI: %d)" % (
    len(candle_past_open), len(overlap_past), len(ofi_past)))
print("  Near-open candles (old+new): %d (overlap: %d, with OFI: %d)" % (
    len(candle_near_open), len(overlap_near), len(ofi_near)))

# ================================================================
# Helper
# ================================================================

def test(name, pred_fn, candles):
    w = n = 0
    for cs in candles:
        try:
            p = pred_fn(cs)
        except: continue
        if p is None: continue
        if p == dirs[cs]: w += 1
        n += 1
    if n < 8: return None
    wr = w / n
    pv = binomtest(w, n, 0.5, alternative="greater").pvalue
    return {"name": name, "wr": wr, "n": n, "p": pv, "w": w}

def print_results(results, title):
    valid = [r for r in results if r is not None]
    if not valid:
        print("\n  No valid results (need more data)")
        return
    valid.sort(key=lambda x: x["wr"], reverse=True)
    print("\n  %-55s %6s %5s %8s" % ("Signal", "WR", "n", "p-val"))
    print("  %s %s %s %s" % ("-"*55, "-"*6, "-"*5, "-"*8))
    for r in valid:
        sig = "***" if r["p"] < 0.001 else " **" if r["p"] < 0.01 else "  *" if r["p"] < 0.05 else "   "
        print("  %-55s %5.1f%% %5d %8.4f%s" % (r["name"], r["wr"]*100, r["n"], r["p"], sig))

# ================================================================
print("\n" + "=" * 80)
print("1. OFI NEAR OPEN (using all available data, old + new)")
print("=" * 80)

results = []

results.append(test("OFI near open 1m (standalone)",
    lambda cs: "UP" if candle_near_open[cs]["ofi_near_1m"] > 0 else "DOWN"
    if candle_near_open[cs]["ofi_near_1m"] != 0 else None,
    overlap_near))

results.append(test("OFI near open strong (|v|>5)",
    lambda cs: ("UP" if candle_near_open[cs]["ofi_near_1m"] > 0 else "DOWN")
    if abs(candle_near_open[cs]["ofi_near_1m"]) > 5 else None,
    overlap_near))

results.append(test("OFI near open strong (|v|>10)",
    lambda cs: ("UP" if candle_near_open[cs]["ofi_near_1m"] > 0 else "DOWN")
    if abs(candle_near_open[cs]["ofi_near_1m"]) > 10 else None,
    overlap_near))

results.append(test("Near-open bid dominance (ratio > 0.55)",
    lambda cs: "UP" if candle_near_open[cs]["bid_near"] > candle_near_open[cs]["ask_near"] * 1.22 else
    ("DOWN" if candle_near_open[cs]["ask_near"] > candle_near_open[cs]["bid_near"] * 1.22 else None)
    if (candle_near_open[cs]["bid_near"] + candle_near_open[cs]["ask_near"]) > 0 else None,
    overlap_near))

print_results(results, "OFI near open")

# OFI near open combinations with OFI
results2 = []
ofi_dir = lambda cs: "UP" if ofi_map[cs] > 0 else "DOWN"
ofi_up = lambda cs: ofi_map[cs] > 0

results2.append(test("OFI>=25 baseline",
    lambda cs: ofi_dir(cs) if abs(ofi_map[cs]) >= 25 else None,
    ofi_near))

results2.append(test("OFI>=25 + OFI near open agree",
    lambda cs: ofi_dir(cs) if abs(ofi_map[cs]) >= 25 and
    candle_near_open[cs]["ofi_near_1m"] != 0 and
    ofi_up(cs) == (candle_near_open[cs]["ofi_near_1m"] > 0) else None,
    ofi_near))

results2.append(test("OFI>=25 + depth change T+10->70 agree",
    lambda cs: ofi_dir(cs) if abs(ofi_map[cs]) >= 25 and
    cs in dc_map and dc_map[cs] != 0 and
    ofi_up(cs) == (dc_map[cs] > 0) else None,
    ofi_near))

results2.append(test("OFI>=25 + depth chg + OFI near (triple)",
    lambda cs: ofi_dir(cs) if abs(ofi_map[cs]) >= 25 and
    cs in dc_map and dc_map[cs] != 0 and ofi_up(cs) == (dc_map[cs] > 0) and
    candle_near_open[cs]["ofi_near_1m"] != 0 and
    ofi_up(cs) == (candle_near_open[cs]["ofi_near_1m"] > 0) else None,
    ofi_near))

results2.append(test("OFI>=25 + near bid ratio agree",
    lambda cs: ofi_dir(cs) if abs(ofi_map[cs]) >= 25 and
    (candle_near_open[cs]["bid_near"] + candle_near_open[cs]["ask_near"]) > 0 and
    ofi_up(cs) == (candle_near_open[cs]["bid_near"] > candle_near_open[cs]["ask_near"]) else None,
    ofi_near))

print("\n  OFI Combinations:")
print_results(results2, "OFI combos")

# ================================================================
if len(ofi_past) >= 15:
    print("\n" + "=" * 80)
    print("2. PAST-OPEN DEPTH SIGNALS (new data)")
    print("=" * 80)

    results3 = []

    # Standalone: thin past-open in the direction we'd lose
    # If above open: thin bid_past = breach risk (DOWN likely)
    # If below open: thin ask_past = breach risk (UP likely)
    for band, label in [("5", "5bps"), ("10", "10bps"), ("20", "20bps")]:
        def make_breach_pred(b):
            def pred(cs):
                f = candle_past_open[cs]
                above = f["mid"] >= f["candle_open"]
                bp = f["bid_past_%s" % b]
                ap = f["ask_past_%s" % b]
                if bp + ap == 0: return None
                # Asymmetry: more depth past open on one side
                if bp > ap * 1.5: return "DOWN"  # thick bids below = support already breached?
                if ap > bp * 1.5: return "UP"    # thick asks above = resistance already breached?
                return None
            return pred
        results3.append(test("Past-open asymmetry %s (thick side loses)" % label,
            make_breach_pred(band), overlap_past))

    # OFI past open
    results3.append(test("OFI past open 1m (standalone)",
        lambda cs: ("UP" if candle_past_open[cs]["ofi_past_1m"] > 0 else "DOWN")
        if candle_past_open[cs]["ofi_past_1m"] != 0 else None,
        overlap_past))

    # Breach zone thickness: how much depth is in the 5bps band vs 20bps band
    # Concentrated = wall just past open. Thin = vacuum.
    def breach_concentration(cs):
        f = candle_past_open[cs]
        above = f["mid"] >= f["candle_open"]
        if above:
            # Check bid side (defense against DOWN breach)
            if f["bid_past_20"] == 0: return None
            conc = f["bid_past_5"] / f["bid_past_20"]
            return "UP" if conc > 0.3 else "DOWN" if conc < 0.05 else None
        else:
            # Check ask side (defense against UP breach)
            if f["ask_past_20"] == 0: return None
            conc = f["ask_past_5"] / f["ask_past_20"]
            return "DOWN" if conc > 0.3 else "UP" if conc < 0.05 else None
    results3.append(test("Breach zone concentrated (wall at open)", breach_concentration, overlap_past))

    # Ratio: depth at open (defense) vs depth past open (breach zone)
    def defense_vs_breach(cs):
        f = candle_past_open[cs]
        above = f["mid"] >= f["candle_open"]
        if above:
            defense = f["bid_to_open"]
            breach = f["bid_past_10"]
            if defense + breach == 0: return None
            ratio = defense / (defense + breach)
            return "UP" if ratio > 0.7 else "DOWN" if ratio < 0.3 else None
        else:
            defense = f["ask_to_open"]
            breach = f["ask_past_10"]
            if defense + breach == 0: return None
            ratio = defense / (defense + breach)
            return "DOWN" if ratio > 0.7 else "UP" if ratio < 0.3 else None
    results3.append(test("Defense/breach ratio (>70% defense = hold)", defense_vs_breach, overlap_past))

    print_results(results3, "Past-open")

    # ================================================================
    print("\n" + "=" * 80)
    print("3. PAST-OPEN COMBINATIONS WITH OFI>=25")
    print("=" * 80)

    results4 = []

    results4.append(test("OFI>=25 baseline (past-open subset)",
        lambda cs: ofi_dir(cs) if abs(ofi_map[cs]) >= 25 else None,
        ofi_past))

    # OFI + OFI past open agree
    results4.append(test("OFI>=25 + OFI past open agree",
        lambda cs: ofi_dir(cs) if abs(ofi_map[cs]) >= 25 and
        candle_past_open[cs]["ofi_past_1m"] != 0 and
        ofi_up(cs) == (candle_past_open[cs]["ofi_past_1m"] > 0) else None,
        ofi_past))

    # OFI + thin breach zone on losing side
    # If OFI says UP: we want thin ask_past (easy to break through resistance above)
    # If OFI says DOWN: we want thin bid_past (easy to break through support below)
    for band, label in [("5", "5bps"), ("10", "10bps"), ("20", "20bps")]:
        def make_thin_pred(b):
            def pred(cs):
                if abs(ofi_map[cs]) < 25: return None
                f = candle_past_open[cs]
                up = ofi_up(cs)
                if up:
                    # Want thin asks above open (easy upward breach)
                    ap = f["ask_past_%s" % b]
                    bp = f["bid_past_%s" % b]
                    if ap + bp == 0: return None
                    if bp > ap: return "UP"  # more bids than asks past open = bullish
                else:
                    ap = f["ask_past_%s" % b]
                    bp = f["bid_past_%s" % b]
                    if ap + bp == 0: return None
                    if ap > bp: return "DOWN"  # more asks than bids past open = bearish
                return None
            return pred
        results4.append(test("OFI>=25 + favorable past-open %s" % label,
            make_thin_pred(band), ofi_past))

    # OFI + depth change + OFI past open (triple)
    results4.append(test("OFI>=25 + depth chg + OFI past agree (triple)",
        lambda cs: ofi_dir(cs) if abs(ofi_map[cs]) >= 25 and
        cs in dc_map and dc_map[cs] != 0 and ofi_up(cs) == (dc_map[cs] > 0) and
        candle_past_open[cs]["ofi_past_1m"] != 0 and
        ofi_up(cs) == (candle_past_open[cs]["ofi_past_1m"] > 0) else None,
        ofi_past))

    # OFI + depth change + breach concentration
    results4.append(test("OFI>=25 + depth chg + breach wall (triple)",
        lambda cs: ofi_dir(cs) if abs(ofi_map[cs]) >= 25 and
        cs in dc_map and dc_map[cs] != 0 and ofi_up(cs) == (dc_map[cs] > 0) and
        cs in candle_past_open and (
            (ofi_up(cs) and candle_past_open[cs]["bid_past_5"] > 0 and
             candle_past_open[cs]["bid_past_5"] / max(candle_past_open[cs]["bid_past_20"], 0.01) > 0.2) or
            (not ofi_up(cs) and candle_past_open[cs]["ask_past_5"] > 0 and
             candle_past_open[cs]["ask_past_5"] / max(candle_past_open[cs]["ask_past_20"], 0.01) > 0.2)
        ) else None,
        ofi_past))

    print_results(results4, "Past-open + OFI combos")

    # ================================================================
    print("\n" + "=" * 80)
    print("4. QUINTILE ANALYSIS: PAST-OPEN DEPTH")
    print("=" * 80)

    def quintile(name, val_fn, candles):
        data = []
        for cs in candles:
            try:
                v = val_fn(cs)
            except: continue
            if v is None: continue
            data.append((v, dirs[cs]))
        if len(data) < 20:
            print("\n  %s: only %d samples, need more data" % (name, len(data)))
            return
        data.sort(key=lambda x: x[0])
        n = len(data)
        q_size = n // 5
        print("\n  %s (%d candles):" % (name, n))
        for qi in range(5):
            start = qi * q_size
            end = (qi + 1) * q_size if qi < 4 else n
            bucket = data[start:end]
            ups = sum(1 for _, d in bucket if d == "UP")
            total = len(bucket)
            bar = "#" * int(ups/total * 20)
            print("    Q%d (%+10.1f to %+10.1f): %d/%d UP = %5.1f%% %s" % (
                qi+1, bucket[0][0], bucket[-1][0], ups, total, ups/total*100, bar))

    # bid_past - ask_past at various bands
    for band, label in [("5", "5bps (~$35)"), ("10", "10bps (~$71)"), ("20", "20bps (~$142)")]:
        quintile("Past-open imbalance at %s: bid_past - ask_past" % label,
            lambda cs, b=band: candle_past_open[cs]["bid_past_%s" % b] - candle_past_open[cs]["ask_past_%s" % b]
            if cs in candle_past_open else None,
            overlap_past)

    quintile("OFI past open 1m",
        lambda cs: candle_past_open[cs]["ofi_past_1m"] if cs in candle_past_open else None,
        overlap_past)

else:
    print("\n" + "=" * 80)
    print("2-4. PAST-OPEN DEPTH: NEED MORE DATA")
    print("=" * 80)
    print("\n  Only %d candles with past-open data (need >= 15 for OFI combo analysis)" % len(ofi_past))
    print("  Collecting since: %s" % datetime.utcnow().strftime("%Y-%m-%d"))
    print("  Run again tomorrow for results.")

# ================================================================
print("\n" + "=" * 80)
print("SUMMARY")
print("=" * 80)

summary_lines = []
summary_lines.append("Past-open depth candles: %d" % len(candle_past_open))
summary_lines.append("Near-open candles (all): %d" % len(candle_near_open))

# Find best result
all_results = []
for r_list in [results, results2]:
    all_results.extend([r for r in r_list if r is not None])
if len(ofi_past) >= 15:
    for r_list in [results3, results4]:
        all_results.extend([r for r in r_list if r is not None])

if all_results:
    best = max(all_results, key=lambda x: x["wr"])
    summary_lines.append("Best signal: %s (%.1f%% on %d, p=%.4f)" % (
        best["name"], best["wr"]*100, best["n"], best["p"]))

    sig_results = [r for r in all_results if r["p"] < 0.05]
    if sig_results:
        summary_lines.append("Significant signals (p<0.05): %d" % len(sig_results))
        for r in sorted(sig_results, key=lambda x: x["wr"], reverse=True)[:3]:
            summary_lines.append("  %.1f%% %s (n=%d)" % (r["wr"]*100, r["name"], r["n"]))

print("\n  " + "\n  ".join(summary_lines))

# Discord summary
discord_msg = "**Past-Open Depth Analysis**\n"
discord_msg += "\n".join(summary_lines)
discord_notify(discord_msg, color=0x9b59b6)
