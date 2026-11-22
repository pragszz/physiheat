"""Download hourly ERA5 for Delhi and convert to SOLWEIG weather (IST).
One-time setup: pip install cdsapi xarray netCDF4 pandas
  then put your CDS token in ~/.cdsapirc:
    url: https://cds.climate.copernicus.eu/api
    key: <YOUR-PERSONAL-ACCESS-TOKEN>
  and accept the ERA5 licence once on the dataset web page.
"""
import zipfile
import numpy as np, pandas as pd, xarray as xr

YEAR, MONTHS = 2024, (4, 5, 6)                   # hot season: April-June
CSV = f"data/processed/era5_delhi_{YEAR}_amj.csv"

def download(year=YEAR, month=5, out=None):
    import cdsapi
    out = out or f"data/raw/era5_delhi_{year}_{month:02d}.nc"
    cdsapi.Client().retrieve("reanalysis-era5-single-levels", {
        "product_type": ["reanalysis"],
        "variable": ["2m_temperature", "2m_dewpoint_temperature", "10m_u_component_of_wind",
                     "10m_v_component_of_wind", "surface_solar_radiation_downwards", "surface_pressure",
                     "total_precipitation"],      # 'rain' input of the Schrodi baseline
        "year": [str(year)], "month": [f"{month:02d}"],
        "day": [f"{d:02d}" for d in range(1, 32)],
        "time": [f"{h:02d}:00" for h in range(24)],
        "area": [28.75, 77.0, 28.50, 77.375],    # N, W, S, E around central Delhi
        "data_format": "netcdf", "download_format": "unarchived",
    }, out)
    return out

def open_era5(path):
    """New CDS may return a zip of per-stepType NetCDFs (instant vs accumulated) when
    variables of both kinds are requested, even with 'unarchived'. Merge them if so."""
    if zipfile.is_zipfile(path):
        import tempfile
        with tempfile.TemporaryDirectory() as tmp, zipfile.ZipFile(path) as z:
            names = [n for n in z.namelist() if n.endswith(".nc")]
            z.extractall(tmp, members=names)                 # netCDF4 needs real file paths
            parts = []
            for n in names:
                with xr.open_dataset(f"{tmp}/{n}") as d:
                    parts.append(d.load())
            return xr.merge(parts, compat="override")
    return xr.open_dataset(path)

def to_table(path, lat=28.61, lon=77.21):
    ds = open_era5(path)
    tname = "valid_time" if "valid_time" in ds.coords else "time"
    p = ds.sel(latitude=lat, longitude=lon, method="nearest")
    t = p["t2m"].values - 273.15
    td = p["d2m"].values - 273.15
    rh = 100 * np.exp(17.625 * td / (243.04 + td)) / np.exp(17.625 * t / (243.04 + t))
    df = pd.DataFrame({
        # ERA5 is UTC. IST = UTC+5:30, and ssrd is the total for the hour ENDING at valid_time,
        # so stamp each row at the middle of that hour: UTC + 5:30 - 0:30 = UTC + 5:00 (whole IST hours)
        "time_ist": pd.to_datetime(p[tname].values) + pd.Timedelta(hours=5),
        "ta": t, "rh": np.clip(rh, 0, 100),
        "ws": np.hypot(p["u10"].values, p["v10"].values),
        # meteorological convention: direction the wind blows FROM, degrees clockwise from north
        "wd": np.degrees(np.arctan2(-p["u10"].values, -p["v10"].values)) % 360,
        "global_rad": np.clip(p["ssrd"].values / 3600.0, 0, None),  # J/m2 per hour -> mean W/m2 over that hour
        "rain": np.clip(p["tp"].values * 1000.0, 0, None),           # m over the hour ending valid_time -> mm/h
        "pressure": p["sp"].values / 100.0,                          # Pa -> hPa
    })
    return df

if __name__ == "__main__":
    df = pd.concat([to_table(download(YEAR, m)) for m in MONTHS], ignore_index=True)
    # the UTC->IST shift leaves partial days at the edges (e.g. 1 July 00-04 IST): keep whole days only
    df = df[df.groupby(df.time_ist.dt.date).time_ist.transform("size") == 24]
    df.to_csv(CSV, index=False)
    daily = df.set_index("time_ist").resample("D").agg({"ta": "max", "global_rad": "sum", "rain": "sum"})
    daily.columns = ["ta_max_C", "rad_Wh_m2", "rain_mm"]
    print("hottest days:\n", daily.sort_values("ta_max_C", ascending=False).head(10))
    print("dullest days (hazy/cloudy, useful for weather variety):\n", daily.sort_values("rad_Wh_m2").head(10))
    print("pick ~20-30 days spread across ta_max and rad_Wh_m2; keep the hottest 3 as held-out test days")
