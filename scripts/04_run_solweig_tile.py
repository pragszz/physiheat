"""Run SOLWEIG for one tile and one day, using the ERA5 table. For the batch use scripts/05_run_solweig.py, which
uses the AGENTS.md folder layout and checks that trees cast shade.
Usage: python 04_run_solweig_tile.py <tile_name> <YYYY-MM-DD>
"""
import sys, pandas as pd, solweig

name, day = sys.argv[1], sys.argv[2]
surface = solweig.SurfaceData.prepare(
    dsm=f"data/raw/tiles/{name}_dsm.tif",
    cdsm=f"data/raw/tiles/{name}_cdsm.tif",
    working_dir=f"data/processed/solweig_cache/{name}",
    dsm_relative=False,          # flat-ground assumption: DSM = building height, ground = 0 m
    cdsm_relative=True,          # canopy rasters are height above ground; False silently disables tree shade
)
df = pd.read_csv("data/processed/era5_delhi_2024_amj.csv", parse_dates=["time_ist"])
df = df[(df.time_ist.dt.strftime("%Y-%m-%d") == day) & df.time_ist.dt.hour.between(7, 18)]
# time_ist is the MIDDLE of the hour, but solweig.Weather wants its END and moves the sun back half a step itself.
# Without the + 30 min the sun is half an hour too early. Output files are therefore named HH30.
HALF = pd.Timedelta(minutes=30)
weather = [solweig.Weather(datetime=(r.time_ist + HALF).to_pydatetime(), ta=r.ta, rh=r.rh,
                           global_rad=r.global_rad, ws=r.ws, pressure=r.pressure)
           for r in df.itertuples()]
location = solweig.Location(latitude=28.61, longitude=77.21, utc_offset=5.5)
solweig.calculate(surface, weather=weather, location=location,
                  output_dir=f"outputs/solweig/{name}/{day}",
                  outputs=["tmrt", "shadow", "utci"])
