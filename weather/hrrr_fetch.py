#!/usr/bin/env python3.11
"""
Fetch HRRR extended runs from NOMADS for all US cities.
Run hourly via cron. Fetches the latest available extended run (00/06/12/18z)
and extracts afternoon peak temps for each target date.

One GRIB file covers ALL cities. We fetch 3 forecast hours (18/20/22 UTC)
per target date and take the max as daily high estimate.

Output: /opt/polymarket-weather/hrrr_runs.csv
"""

import pygrib
import numpy as np
import os
import sys
import tempfile
import urllib.request
from datetime import datetime, timedelta, timezone

NOMADS_BASE = "https://nomads.ncep.noaa.gov/cgi-bin/filter_hrrr_2d.pl"
OUTPUT_CSV = "/opt/polymarket-weather/hrrr_runs.csv"

CITIES = [
    ("miami",   25.7959, -80.2870, "KMIA"),
    ("dallas",  32.8471, -96.8518, "KDAL"),
    ("atlanta", 33.6407, -84.4277, "KATL"),
    ("nyc",     40.7772, -73.8726, "KLGA"),
    ("chicago", 41.9742, -87.9073, "KORD"),
    ("seattle", 47.4502, -122.3088, "KSEA"),
]

BBOX = {"toplat": 49, "bottomlat": 24, "leftlon": -125, "rightlon": -72}
EXTENDED_HOURS = [0, 6, 12, 18]


def fetch_grib(run_date_str, run_hour, fhour):
    """Fetch a GRIB file from NOMADS. Returns (values, latlons) or None."""
    url = (
        f"{NOMADS_BASE}?dir=%2Fhrrr.{run_date_str}%2Fconus"
        f"&file=hrrr.t{run_hour:02d}z.wrfsfcf{fhour:02d}.grib2"
        f"&var_TMP=on&lev_2_m_above_ground=on"
        f"&toplat={BBOX['toplat']}&bottomlat={BBOX['bottomlat']}"
        f"&leftlon={BBOX['leftlon']}&rightlon={BBOX['rightlon']}"
    )
    tmp_path = None
    try:
        with tempfile.NamedTemporaryFile(suffix=".grib2", delete=False) as tmp:
            tmp_path = tmp.name
        urllib.request.urlretrieve(url, tmp_path)
        if os.path.getsize(tmp_path) < 1000:
            return None
        grbs = pygrib.open(tmp_path)
        grb = grbs[1]
        result = (grb.values.copy(), grb.latlons())
        grbs.close()
        return result
    except Exception:
        return None
    finally:
        if tmp_path and os.path.exists(tmp_path):
            os.unlink(tmp_path)


def extract_all_cities(values, latlons):
    """Extract temperature for all cities from one GRIB field."""
    lats, lons = latlons
    results = {}
    for slug, lat, lon, station in CITIES:
        dist = np.sqrt((lats - lat)**2 + (lons - lon)**2)
        idx = np.unravel_index(dist.argmin(), dist.shape)
        temp_k = float(values[idx])
        temp_f = (temp_k - 273.15) * 9/5 + 32
        results[slug] = temp_f
    return results


def main():
    now = datetime.now(timezone.utc)
    today = now.date()

    # Ensure CSV header
    if not os.path.exists(OUTPUT_CSV):
        with open(OUTPUT_CSV, "w") as f:
            f.write("logged_at,run_date,run_hour,city,station,target_date,daily_max_f\n")

    # Check which extended runs to fetch
    # We want all extended runs that are available (~3h after init)
    # Fetch for today and yesterday's runs that we might have missed
    run_dates = [today, today - timedelta(days=1)]

    for run_date in run_dates:
        run_date_str = run_date.strftime("%Y%m%d")

        for run_hour in EXTENDED_HOURS:
            # Skip if this run isn't available yet (~3h delay)
            run_init = datetime(run_date.year, run_date.month, run_date.day,
                                run_hour, tzinfo=timezone.utc)
            if now - run_init < timedelta(hours=3):
                continue

            # Target dates this run can reach (up to 48h)
            for day_offset in range(3):  # today, tomorrow, day after
                target = run_date + timedelta(days=day_offset)

                # Check if we already have this run+target in the CSV
                already_logged = False
                if os.path.exists(OUTPUT_CSV):
                    with open(OUTPUT_CSV) as f:
                        for line in f:
                            if f"{run_date},{run_hour:02d}," in line and str(target) in line:
                                already_logged = True
                                break
                if already_logged:
                    continue

                # Fetch afternoon peak temps (18/20/22 UTC)
                # Skip target if we can't reach at least 20z (afternoon peak)
                run_init_dt = datetime(run_date.year, run_date.month, run_date.day, run_hour)
                fhour_to_20z = int((datetime(target.year, target.month, target.day, 20) - run_init_dt).total_seconds() / 3600)
                if fhour_to_20z > 48:
                    continue  # can't reach afternoon peak — skip this target

                city_temps = {slug: [] for slug, *_ in CITIES}

                for peak_utc in [18, 20, 22]:
                    target_peak = datetime(target.year, target.month, target.day, peak_utc)
                    fhour = int((target_peak - run_init_dt).total_seconds() / 3600)

                    if fhour < 0 or fhour > 48:
                        continue

                    result = fetch_grib(run_date_str, run_hour, fhour)
                    if result is None:
                        continue

                    temps = extract_all_cities(*result)
                    for slug, temp_f in temps.items():
                        city_temps[slug].append(temp_f)

                # Write daily max per city
                for slug, lat, lon, station in CITIES:
                    temps = city_temps[slug]
                    if not temps:
                        continue
                    daily_max = max(temps)

                    with open(OUTPUT_CSV, "a") as f:
                        f.write(f"{now.isoformat()},{run_date},{run_hour:02d},"
                                f"{slug},{station},{target},{daily_max:.1f}\n")

                    print(f"{slug} {target} run={run_date} {run_hour:02d}z: {daily_max:.1f}F")


if __name__ == "__main__":
    main()
