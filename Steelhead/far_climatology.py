"""
FAR launch-day wind climatology from ERA5, for the Steelhead wind Monte Carlo.

What it gives: every hour in the launch window (LAUNCH_HOURS_LOCAL) on every day within
+/- DAY_WINDOW days of LAUNCH_DATE, for every year in YEARS, at the FAR site. Each hour has the
10 m and 100 m wind (speed + direction), the 10 m gust, 2 m temperature and surface pressure.
The Monte Carlo draws whole hours from this table, so speed, direction and shear stay
consistent with each other (a bootstrap, no fitted distribution in between).

Source: ERA5 reanalysis (ECMWF), served by the Open-Meteo historical weather API
(https://open-meteo.com/en/docs/historical-weather-api), no API key needed. Licence CC BY 4.0:
credit "Open-Meteo.com, ERA5 (Copernicus Climate Change Service)" when you show these numbers.

The first call downloads one request per year (~20 requests, ~30 s) and caches the table in
data/far_era5_wind.csv plus data/far_era5_wind.meta.json. Later calls read the cache. Delete
the cache, or call load(refresh=True), after changing the window settings below.

LIMITS
  * ERA5 is a ~31 km grid. FAR sits in the lee of the Sierra Nevada / Tehachapis, and FAR itself
    says the site often has "its own weather". Local winds at the pad can differ from the grid
    cell. Check against FAR's own site weather station if you can get its history.
  * Hourly values are roughly hour-and-area averages, so they behave like "sustained" wind.
    Short gusts are modelled separately in mc_wind_aoa.py (Dryden + 1-cosine gust).
  * Only 10 m and 100 m levels. The profile above 100 m is an assumption (see mc_wind_aoa.py).
"""
from __future__ import annotations

import csv
import datetime as dt
import json
import time
import urllib.parse
import urllib.request
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent

# =============================================================================== CONFIG
SITE_NAME = "FAR (Friends of Amateur Rocketry), Mojave Desert, CA"
LATITUDE = 35.34723084964506
LONGITUDE = -117.81006429132387
TIMEZONE = "America/Los_Angeles"         # launch hours below are local (PDT in June)

LAUNCH_DATE = (6, 1)                     # (month, day): June 1
DAY_WINDOW = 7                           # use June 1 +/- 7 days from each year (more samples, same season)
YEARS = range(2005, 2026)                # 21 Junes, 2005-2025
# PLACEHOLDER: hours a launch could plausibly happen, local time. Desert wind builds through the
# afternoon, so this choice moves the percentiles. Replace with the FAR-OUT launch window.
LAUNCH_HOURS_LOCAL = range(7, 13)        # 07:00 ... 12:00 local

ELEVATION_M = None                       # pad elevation, m ASL. None = use the 90 m DEM value Open-Meteo returns

CACHE_CSV = HERE / "data" / "far_era5_wind.csv"
CACHE_META = HERE / "data" / "far_era5_wind.meta.json"
API = "https://archive-api.open-meteo.com/v1/archive"
VARS = ["wind_speed_10m", "wind_direction_10m", "wind_speed_100m", "wind_direction_100m",
        "wind_gusts_10m", "temperature_2m", "surface_pressure"]
# ==========================================================================================

COLUMNS = ["time_local", "wind_10m_ms", "dir_10m_deg", "wind_100m_ms", "dir_100m_deg",
           "gust_10m_ms", "temp_2m_c", "surface_pressure_hpa"]


def _settings():
    return dict(latitude=LATITUDE, longitude=LONGITUDE, launch_date=list(LAUNCH_DATE),
                day_window=DAY_WINDOW, years=[min(YEARS), max(YEARS)],
                launch_hours_local=list(LAUNCH_HOURS_LOCAL), timezone=TIMEZONE)


def _fetch_year(year):
    centre = dt.date(year, *LAUNCH_DATE)
    start, end = centre - dt.timedelta(days=DAY_WINDOW), centre + dt.timedelta(days=DAY_WINDOW)
    q = dict(latitude=LATITUDE, longitude=LONGITUDE, start_date=start.isoformat(), end_date=end.isoformat(),
             hourly=",".join(VARS), wind_speed_unit="ms", timezone=TIMEZONE, models="era5")
    url = API + "?" + urllib.parse.urlencode(q)
    for attempt in range(3):
        try:
            with urllib.request.urlopen(url, timeout=60) as r:
                return json.load(r)
        except Exception:
            if attempt == 2:
                raise
            time.sleep(2 * (attempt + 1))


def download():
    """Fetch every year from Open-Meteo, keep launch-window hours, write the cache."""
    rows, meta = [], None
    for year in YEARS:
        d = _fetch_year(year)
        if meta is None:
            meta = dict(source="ERA5 via Open-Meteo historical weather API (CC BY 4.0)", api=API,
                        downloaded=dt.datetime.now().isoformat(timespec="seconds"),
                        grid_latitude=d.get("latitude"), grid_longitude=d.get("longitude"),
                        dem_elevation_m=d.get("elevation"), settings=_settings())
        h = d["hourly"]
        for i, t in enumerate(h["time"]):
            if int(t[11:13]) not in LAUNCH_HOURS_LOCAL:
                continue
            vals = [h[v][i] for v in VARS]
            if any(v is None for v in vals):
                continue                      # skip hours with missing data
            rows.append([t] + vals)
        print(f"  ERA5 {year}: {len(rows)} hours so far")
    CACHE_CSV.parent.mkdir(parents=True, exist_ok=True)
    with open(CACHE_CSV, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(COLUMNS)
        w.writerows(rows)
    meta["n_hours"] = len(rows)
    CACHE_META.write_text(json.dumps(meta, indent=2))


def load(refresh=False):
    """Climatology table as a dict of numpy arrays (+ 'meta'). Downloads on first use."""
    stale = False
    if CACHE_META.exists():
        stale = json.loads(CACHE_META.read_text()).get("settings") != _settings()
    if refresh or stale or not CACHE_CSV.exists():
        print(("Window settings changed: re-downloading" if stale else "Downloading") +
              f" ERA5 wind for {SITE_NAME} ...")
        try:
            download()
        except Exception as e:
            raise RuntimeError(
                "Could not download the ERA5 climatology from archive-api.open-meteo.com "
                f"({type(e).__name__}: {e}). It needs internet access the first time; after that "
                f"it reads the cache in {CACHE_CSV.parent}. There is deliberately no silent fallback "
                "to made-up wind.") from e
    with open(CACHE_CSV) as fh:
        rows = list(csv.DictReader(fh))
    out = {k: np.array([float(r[k]) for r in rows]) for k in COLUMNS[1:]}
    out["time_local"] = np.array([r["time_local"] for r in rows])
    out["meta"] = json.loads(CACHE_META.read_text())
    return out


def elevation(clim):
    """Pad elevation [m ASL]: ELEVATION_M if set, else the DEM value from the download."""
    return float(ELEVATION_M if ELEVATION_M is not None else clim["meta"]["dem_elevation_m"])


def shear_exponent(clim, lo=0.0, hi=0.6, w_min=1.0):
    """Power-law exponent between 10 m and 100 m for each hour: alpha = ln(W100/W10) / ln(10).
    Clipped to [lo, hi]. Hours with W10 or W100 below w_min m/s (direction and ratio meaningless)
    get the textbook 1/7."""
    w10, w100 = clim["wind_10m_ms"], clim["wind_100m_ms"]
    ok = (w10 >= w_min) & (w100 >= w_min)
    a = np.full(w10.shape, 1 / 7)
    a[ok] = np.log(w100[ok] / w10[ok]) / np.log(10.0)
    return np.clip(a, lo, hi)
