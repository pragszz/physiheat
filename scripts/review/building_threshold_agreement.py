"""Compare building_presence thresholds with Open Buildings v3 footprints, per tile (Earth Engine, no download).

v3 footprints (confidence >= 0.75) are a separate Google model, NOT ground truth, so use these numbers
next to the by-eye check on satellite imagery, not instead of it.
  precision = share of pixels we call 'building' that are inside a v3 footprint
  recall    = share of v3 footprint pixels we call 'building'
  IoU       = overlap / union

Needs the Earth Engine key (see scripts/02). Usage:
  python scripts/review/building_threshold_agreement.py
Writes outputs/review/building_threshold_agreement.csv
"""
import json
import os
import warnings
from pathlib import Path

import ee
import pandas as pd
import yaml
from rasterio.warp import transform as reproject_pts

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parents[2]
CRS, THRESHOLDS = "EPSG:32643", (0.3, 0.4, 0.5, 0.6, 0.7)

key = Path(os.environ.get("EE_KEY_FILE", Path.home() / ".config" / "physiheat" / "ee-key.json"))
if key.is_file():
    ee.Initialize(ee.ServiceAccountCredentials(json.loads(key.read_text())["client_email"], str(key)), project="physiheat")
else:
    ee.Initialize(project="physiheat")

ob = (ee.ImageCollection("GOOGLE/Research/open-buildings-temporal/v1")
      .filter(ee.Filter.calendarRange(2023, 2023, "year")).mosaic())
presence = ob.select("building_presence")
rows = []
for t in yaml.safe_load(open(ROOT / "configs" / "tiles.yaml", encoding="utf-8"))["tiles"]:
    (x,), (y,) = reproject_pts("EPSG:4326", CRS, [t["lon"]], [t["lat"]])
    g = ee.Geometry.Rectangle([x - 500, y - 500, x + 500, y + 500], ee.Projection(CRS), False)
    v3 = ee.FeatureCollection("GOOGLE/Research/open-buildings/v3/polygons").filterBounds(g) \
        .filter(ee.Filter.gte("confidence", 0.75))
    ref = ee.Image(0).paint(v3, 1).rename("ref")
    bands = [ref]
    for th in THRESHOLDS:
        p = presence.gt(th).unmask(0)
        s = str(th).replace(".", "")
        bands += [p.And(ref).rename(f"tp{s}"), p.rename(f"pred{s}"), p.Or(ref).rename(f"uni{s}")]
    m = ee.Image.cat(bands).reduceRegion(ee.Reducer.mean(), g, 2, CRS).getInfo()
    for th in THRESHOLDS:
        s = str(th).replace(".", "")
        tp, pred, uni, ref_ = m[f"tp{s}"], m[f"pred{s}"], m[f"uni{s}"], m["ref"]
        rows.append({"tile": t["name"], "type": t["type"], "threshold": th,
                     "pct_building": round(100 * pred, 1), "pct_v3": round(100 * ref_, 1),
                     "precision": round(tp / pred, 3) if pred else None,
                     "recall": round(tp / ref_, 3) if ref_ else None,
                     "iou": round(tp / uni, 3) if uni else None})
    print("done", t["name"])

df = pd.DataFrame(rows)
out = ROOT / "outputs" / "review"
out.mkdir(parents=True, exist_ok=True)
df.to_csv(out / "building_threshold_agreement.csv", index=False)
print("\nMean over tiles, by threshold:")
print(df.groupby("threshold")[["pct_building", "precision", "recall", "iou"]].mean().round(3).to_string())
print("\nMean IoU by neighbourhood type and threshold:")
print(df.pivot_table(index="type", columns="threshold", values="iou").round(3).to_string())
print(f"\nwrote {out / 'building_threshold_agreement.csv'}")
