"""Export aligned building-height and canopy-height rasters for one tile.
One-time setup: pip install earthengine-api requests
  Sign-in, either:
  - service account (preferred; `earthengine authenticate` was blocked by Google for us):
    put its JSON key at ~/.config/physiheat/ee-key.json, or point EE_KEY_FILE at it.
    Keep the key OUTSIDE the repo and never commit or share it.
  - or personal login: earthengine authenticate
Usage: python 02_gee_export_tile.py <tile_name> <lat> <lon>
"""
import json, os, sys
from pathlib import Path
import ee, requests

PROJECT = "physiheat"                 # the Cloud project registered for Earth Engine


def init_ee():
    key = Path(os.environ.get("EE_KEY_FILE", Path.home() / ".config" / "physiheat" / "ee-key.json"))
    if key.is_file():
        email = json.loads(key.read_text())["client_email"]
        ee.Initialize(ee.ServiceAccountCredentials(email, str(key)), project=PROJECT)
    else:
        ee.Initialize(project=PROJECT)


name, lat, lon = sys.argv[1], float(sys.argv[2]), float(sys.argv[3])
init_ee()

CRS, SCALE, HALF = "EPSG:32643", 2, 500          # UTM 43N, 2 m pixels, 1 km x 1 km tile
NPX = 2 * HALF // SCALE                          # 500 x 500 px, identical for every tile
# Snap the tile to a 2 m UTM grid so every export has the same shape and aligned pixels
# (exporting by `region` gave 499 x 498 px).
from rasterio.warp import transform as reproject_pts
(cx,), (cy,) = reproject_pts("EPSG:4326", CRS, [lon], [lat])
x0, y0 = round((cx - HALF) / SCALE) * SCALE, round((cy + HALF) / SCALE) * SCALE   # upper-left corner
GRID = {"crs": CRS, "crs_transform": [SCALE, 0, x0, 0, -SCALE, y0], "dimensions": f"{NPX}x{NPX}",
        "format": "GEO_TIFF"}
region = ee.Geometry.Rectangle([x0, y0 - 2 * HALF, x0 + 2 * HALF, y0], ee.Projection(CRS), False)

# Buildings: Open Buildings 2.5D Temporal, 2023 layer
ob = (ee.ImageCollection("GOOGLE/Research/open-buildings-temporal/v1")
      .filterBounds(region)
      .filter(ee.Filter.calendarRange(2023, 2023, "year"))
      .mosaic())
import yaml                                        # uncalibrated confidence: threshold decided in docs/prep
PRESENCE_TH = yaml.safe_load(open("configs/preprocess.yaml"))["building_presence_threshold"]
is_bldg = ob.select("building_presence").gt(PRESENCE_TH)
bldg_h = ob.select("building_height").updateMask(is_bldg).unmask(0).rename("bldg_h")

# Trees: Meta/WRI 1 m canopy height (v1)
chm = (ee.ImageCollection("projects/meta-forest-monitoring-okw37/assets/CanopyHeight")
       .filterBounds(region).mosaic().select([0]).rename("canopy_h"))
chm = chm.where(is_bldg, 0).unmask(0)               # no trees on rooftops

for img, tag in [(bldg_h, "dsm"), (chm, "cdsm")]:
    url = img.toFloat().getDownloadURL(GRID)
    r = requests.get(url, timeout=300); r.raise_for_status()
    out = f"data/raw/tiles/{name}_{tag}.tif"
    open(out, "wb").write(r.content)
    import rasterio
    with rasterio.open(out, "r+") as dst:      # EE writes nodata=-inf although there are no gaps
        dst.nodata = None
        assert dst.shape == (NPX, NPX) and dst.crs.to_string() == CRS, (dst.shape, dst.crs)
    print("saved", out)
