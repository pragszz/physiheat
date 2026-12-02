"""ERA5 table -> weather inputs, with sun angles that match what SOLWEIG uses.

TIME CONVENTION. scripts/03 stamps each row at the MIDDLE of its hour (IST). solweig.Weather expects the END of
the interval and itself moves the sun back by half a timestep, so rows must be passed as time_ist + 30 min.
Passing time_ist directly puts the sun 30 minutes too early (bug found on 24 Nov 2026).
"""
from functools import lru_cache

import numpy as np
import pandas as pd

from .. import config

HALF = pd.Timedelta(minutes=config.SOLWEIG_SHIFT_MIN)   # 30 min for Delhi, 0 for Freiburg (see config.py)
WEATHER_COLS = ["ta", "rh", "global_rad", "ws", "wd", "rain", "pressure", "sun_alt", "sun_az"]


def location():
    import solweig
    return solweig.Location(latitude=config.LAT, longitude=config.LON, utc_offset=config.UTC_OFFSET)


def to_solweig(rows):
    """List of solweig.Weather for rows with mid-hour `time_ist` stamps."""
    import solweig
    return [solweig.Weather(datetime=(r.time_ist + HALF).to_pydatetime(), ta=r.ta, rh=r.rh,
                            global_rad=r.global_rad, ws=r.ws, pressure=r.pressure) for r in rows.itertuples()]


def day_rows(table, day, hours=(7, 18)):
    m = (table.time_ist.dt.strftime("%Y-%m-%d") == day) & table.time_ist.dt.hour.between(*hours)
    out = table[m].sort_values("time_ist")
    if len(out) != hours[1] - hours[0] + 1:
        raise ValueError(f"{day}: expected {hours[1] - hours[0] + 1} hours, found {len(out)}")
    return out


def sun_angles(times):
    """Sun altitude and azimuth (degrees) at mid-hour stamps, from SOLWEIG's own sun model."""
    import solweig
    loc, alt, az = location(), [], []
    for ts in times:
        w = solweig.Weather(datetime=(ts + HALF).to_pydatetime(), ta=30, rh=30, global_rad=0, ws=1,
                            precomputed_altmax=80.0)
        w.compute_derived(loc)
        alt.append(w.sun_altitude)
        az.append(w.sun_azimuth)
    return alt, az


@lru_cache(maxsize=1)
def load_weather(path=config.WEATHER_CSV):
    """ERA5 table plus sun angles at each mid-hour stamp.

    A table that already has sun_alt/sun_az columns (the exported *_sun.csv) is used as is, so training on a
    machine without solweig (the HPC) does not need the physics package.
    """
    t = pd.read_csv(path)
    if "time_local" in t.columns:          # Freiburg table: stamps in the forcing's own time (UTC)
        t = t.rename(columns={"time_local": "time_ist"})
    t["time_ist"] = pd.to_datetime(t["time_ist"])
    if not {"sun_alt", "sun_az"} <= set(t.columns):
        t["sun_alt"], t["sun_az"] = sun_angles(t.time_ist)
    return t


def weather_vector(table, day, hour):
    r = table[table.time_ist == pd.Timestamp(f"{day} {hour:02d}:00")]
    if len(r) != 1:
        raise KeyError(f"no unique weather row for {day} {hour:02d}:00")
    return r[WEATHER_COLS].to_numpy(np.float32)[0]
