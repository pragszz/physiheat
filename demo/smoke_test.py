"""PhysiHeat installation demo. Needs no accounts and no downloads.

Builds a synthetic 500 m x 500 m Delhi-style tile (2 m pixels) as georeferenced
GeoTIFFs, runs SOLWEIG for a hot afternoon with and without extra street trees,
checks that trees really cast shade, and saves a preview figure.

Run from the repo root:  python demo/smoke_test.py
"""
import datetime as dt
import logging
import time
from pathlib import Path

import numpy as np
import rasterio
from rasterio.transform import from_origin
import solweig

logging.disable(logging.INFO)
ROOT = Path("outputs/demo")
TILES = ROOT / "tiles"
TILES.mkdir(parents=True, exist_ok=True)

N, PX = 250, 2.0                                   # 250 px x 2 m = 500 m
TRANSFORM = from_origin(714000, 3168000, PX, PX)    # somewhere in central Delhi, UTM 43N
CRS = "EPSG:32643"


def write_tif(path, arr):
    with rasterio.open(path, "w", driver="GTiff", height=arr.shape[0], width=arr.shape[1],
                       count=1, dtype="float32", crs=CRS, transform=TRANSFORM, nodata=None) as dst:
        dst.write(arr.astype("float32"), 1)


def read_tif(path):
    with rasterio.open(path) as src:
        return src.read(1)


# ---- 1. synthetic surface: dense low-rise blocks, a N-S arterial road, a small park
rng = np.random.default_rng(3)
dsm = np.zeros((N, N), np.float32)
for r in range(0, N, 22):
    for c in range(0, N, 22):
        if 85 < c < 140 or (r > 170 and c > 160):
            continue                                  # leave room for road and park
        dsm[r + 2:r + 20, c + 2:c + 20] = rng.choice([6, 9, 12, 15], p=[.3, .35, .25, .1])
yy, xx = np.mgrid[0:N, 0:N]
cdsm = np.zeros_like(dsm)
for _ in range(60):                                   # park trees
    r, c = rng.integers(175, N - 3), rng.integers(165, N - 3)
    cdsm[(yy - r) ** 2 + (xx - c) ** 2 < rng.integers(4, 10)] = rng.uniform(6, 12)
cdsm_trees = cdsm.copy()                              # scenario: add avenue trees on both road edges
for r in range(5, N, 8):
    for c in (112, 132):
        cdsm_trees[(yy - r) ** 2 + (xx - c) ** 2 < 9] = 9.0
cdsm[dsm > 0] = 0
cdsm_trees[dsm > 0] = 0
road = np.zeros((N, N), bool)
road[:, 108:137] = True

write_tif(TILES / "demo_dsm.tif", dsm)
write_tif(TILES / "demo_cdsm.tif", cdsm)
write_tif(TILES / "demo_cdsm_trees.tif", cdsm_trees)

# ---- 2. one hot afternoon (illustrative numbers, not observations)
location = solweig.Location(latitude=28.61, longitude=77.21, utc_offset=5.5)
weather = [solweig.Weather(datetime=dt.datetime(2024, 5, 28, h), ta=ta, rh=rh, global_rad=g, ws=2.5)
           for h, ta, rh, g in [(12, 44, 16, 930), (13, 45, 15, 900), (14, 45, 15, 860), (15, 44, 15, 760)]]

# ---- 3. run baseline and scenario through the documented GeoTIFF path
results = {}
for name, cd in [("baseline", "demo_cdsm.tif"), ("trees", "demo_cdsm_trees.tif")]:
    t0 = time.time()
    surface = solweig.SurfaceData.prepare(
        dsm=str(TILES / "demo_dsm.tif"), cdsm=str(TILES / cd),
        working_dir=str(ROOT / "cache" / name),
        dsm_relative=False, cdsm_relative=True, force_recompute=True)  # canopy = height above ground
    out = ROOT / "solweig" / name
    solweig.calculate(surface, weather=weather, location=location,
                      output_dir=str(out), outputs=["tmrt", "shadow", "utci"])
    results[name] = {v: read_tif(out / v / f"{v}_20240528_1400.tif") for v in ("tmrt", "shadow", "utci")}
    with rasterio.open(out / "tmrt" / "tmrt_20240528_1400.tif") as src:
        assert src.crs.to_string() == CRS, "output lost its georeference"
    print(f"{name:9s} SOLWEIG run: {time.time() - t0:.1f} s")

# ---- 4. checks
b, t = results["baseline"], results["trees"]
new_canopy = (cdsm_trees > 0) & (cdsm == 0)
shade_under_new_trees = float(t["shadow"][new_canopy].mean())
assert shade_under_new_trees < 0.5, (
    f"Trees cast no shade (mean shadow {shade_under_new_trees:.2f}; 1 = sunlit). "
    "Surface was probably built without preprocessing; use SurfaceData.prepare().")
open_ground = dsm == 0
print(f"Tmrt 2 pm, open sun vs shade: {b['tmrt'][open_ground & (b['shadow'] > .9)].mean():.1f} vs "
      f"{b['tmrt'][open_ground & (b['shadow'] < .1)].mean():.1f} °C")
d_tmrt = (t["tmrt"] - b["tmrt"])[road].mean()
d_utci = (t["utci"] - b["utci"])[road].mean()
print(f"Avenue-tree scenario, road mean change at 2 pm: Tmrt {d_tmrt:+.1f} °C, UTCI {d_utci:+.1f} °C")

# ---- 5. preview figure
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
ext = [0, N * PX, 0, N * PX]
panels = [
    (np.where(dsm > 0, dsm, np.nan), "Input: building heights (DSM)", "viridis", "m"),
    (np.where(cdsm_trees > 0, cdsm_trees, np.nan), "Input: canopy heights, scenario (CDSM)", "Greens", "m"),
    (np.where(dsm > 0, np.nan, b["tmrt"]), "Tmrt 2 pm, baseline", "inferno", "°C"),
    (np.where(dsm > 0, np.nan, t["tmrt"]), "Tmrt 2 pm, + avenue trees", "inferno", "°C"),
    (np.where(dsm > 0, np.nan, t["tmrt"] - b["tmrt"]), "Change in Tmrt (scenario - baseline)", "RdBu_r", "°C"),
]
fig, axes = plt.subplots(1, 5, figsize=(22, 4.8), constrained_layout=True)
vmin, vmax = np.nanmin(panels[2][0]), np.nanmax(panels[2][0])
for i, (ax, (img, title, cmap, unit)) in enumerate(zip(axes, panels)):
    kw = {"vmin": vmin, "vmax": vmax} if i in (2, 3) else {}
    if i == 4:
        lim = np.nanmax(np.abs(img)); kw = {"vmin": -lim, "vmax": lim}
    im = ax.imshow(img, cmap=cmap, extent=ext, **kw)
    ax.set_title(title, fontsize=11); ax.set_xlabel("m")
    fig.colorbar(im, ax=ax, shrink=.8, label=unit)
fig.suptitle("PhysiHeat smoke test: synthetic Delhi-style tile, 28 May, 2 pm IST (illustrative weather)")
fig.savefig(ROOT / "smoke_test_preview.png", dpi=110)
print(f"Preview saved to {ROOT / 'smoke_test_preview.png'}")
print("SMOKE TEST PASSED")
