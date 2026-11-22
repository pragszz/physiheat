"""Inspect one HiTIC-India monthly file and cut out Delhi.
Usage: python 01_hitic_inspect.py data/raw/hitic_india/HI_monthly_mean_2003_2020.nc
"""
import sys, xarray as xr

path = sys.argv[1]
ds = xr.open_dataset(path)          # lazy: reads only the header, not 2 GB
print(ds)                           # dims, coords, variables, attributes
for v in ds.data_vars:
    print(v, ds[v].dims, ds[v].attrs)  # look for 'units' and 'long_name'

# find coordinate names whatever the file calls them
lat = next(c for c in ds.coords if c.lower().startswith("lat") or c == "y")
lon = next(c for c in ds.coords if c.lower().startswith("lon") or c == "x")
print("lat range", float(ds[lat].min()), float(ds[lat].max()),
      "| lon range", float(ds[lon].min()), float(ds[lon].max()))

# Delhi NCT bounding box (WGS84)
S, N, W, E = 28.40, 28.90, 76.83, 77.35
lat_slice = slice(N, S) if ds[lat][0] > ds[lat][-1] else slice(S, N)  # handle descending lat
delhi = ds.sel({lat: lat_slice, lon: slice(W, E)})
print(delhi)
delhi.to_netcdf(path.replace(".nc", "_delhi.nc"))   # a few MB, safe to share
