"""Checks the ERA5 -> SOLWEIG weather conversion on a tiny fake file shaped like a new-CDS download."""
import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr

spec = importlib.util.spec_from_file_location("era5", Path(__file__).parents[1] / "scripts" / "03_era5_weather.py")
era5 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(era5)


def make_fake(path):
    t = pd.date_range("2024-05-28 00:00", periods=24, freq="h")        # UTC, new-CDS 'valid_time'
    lat, lon = np.array([28.75, 28.5]), np.array([77.0, 77.25])
    def grid(v):
        return (("valid_time", "latitude", "longitude"), np.broadcast_to(np.asarray(v, float)[:, None, None], (24, 2, 2)).copy())
    ssrd = np.zeros(24); ssrd[8] = 900 * 3600                           # 900 W/m2 during the hour ending 08:00 UTC
    xr.Dataset({"t2m": grid(np.full(24, 313.15)), "d2m": grid(np.full(24, 283.15)),
                "u10": grid(np.full(24, 3.0)), "v10": grid(np.full(24, 4.0)),
                "ssrd": grid(ssrd), "sp": grid(np.full(24, 97500.0)),
                "tp": grid(np.full(24, 0.002))},                                 # 2 mm in each hour
               coords={"valid_time": t, "latitude": lat, "longitude": lon}).to_netcdf(path)


def test_to_table(tmp_path):
    f = tmp_path / "fake.nc"
    make_fake(f)
    df = era5.to_table(f)
    assert len(df) == 24
    assert (df.time_ist.dt.minute == 0).all()                           # whole IST hours
    row = df[df.global_rad > 0].iloc[0]
    assert row.time_ist == pd.Timestamp("2024-05-28 13:00")             # 08:00 UTC -> 13:00 IST (mid-hour stamp)
    assert abs(row.global_rad - 900) < 1e-6                              # J/m2 per hour -> W/m2
    assert abs(df.ta.iloc[0] - 40.0) < 1e-6                              # K -> degC
    assert abs(df.ws.iloc[0] - 5.0) < 1e-6                               # hypot(3, 4)
    assert abs(df.wd.iloc[0] - 216.87) < 0.01                            # wind toward NE comes FROM the SW
    assert abs(df.rain.iloc[0] - 2.0) < 1e-6                             # m -> mm
    assert abs(df.pressure.iloc[0] - 975.0) < 1e-6                       # Pa -> hPa
    assert 15 < df.rh.iloc[0] < 30                                        # 40 C air, 10 C dewpoint ~ 16-17 %
