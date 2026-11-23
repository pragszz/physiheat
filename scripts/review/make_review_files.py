"""Make the map files the team uses to review tiles (needs only configs/tiles.yaml, no data).

Writes (tracked in git so every teammate gets them):
  docs/prep/files/tiles.kml           tile squares + centre pins, for Google Earth / Google My Maps
  docs/prep/files/ee_tile_review.js   script for the Earth Engine Code Editor (satellite + our layers)

Footprints use the same 2 m UTM snapping as scripts/02, so the squares match the exported rasters.
Re-run after any change to configs/tiles.yaml:
  python scripts/review/make_review_files.py
"""
import datetime as dt
import json
from pathlib import Path

import yaml
from rasterio.warp import transform as reproject_pts

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "docs" / "prep" / "files"
CRS, SCALE, HALF = "EPSG:32643", 2, 500


def footprint(lat, lon):
    """Upper-left corner (x0, y0) in UTM, snapped exactly like scripts/02."""
    (cx,), (cy,) = reproject_pts("EPSG:4326", CRS, [lon], [lat])
    return round((cx - HALF) / SCALE) * SCALE, round((cy + HALF) / SCALE) * SCALE


def corners_lonlat(x0, y0):
    xs = [x0, x0 + 2 * HALF, x0 + 2 * HALF, x0, x0]
    ys = [y0, y0, y0 - 2 * HALF, y0 - 2 * HALF, y0]
    lons, lats = reproject_pts(CRS, "EPSG:4326", xs, ys)
    return list(zip(lons, lats))


def kml(tiles):
    colors = {"dense_lowrise": "ff0000ff", "planned_green": "ff00ff00", "commercial": "ff00ffff", "highrise": "ffff00ff"}
    parts = ['<?xml version="1.0" encoding="UTF-8"?>', '<kml xmlns="http://www.opengis.net/kml/2.2"><Document>',
             "<name>PhysiHeat tiles</name>"]
    for ty, c in colors.items():
        parts.append(f'<Style id="{ty}"><LineStyle><color>{c}</color><width>3</width></LineStyle>'
                     f'<PolyStyle><fill>0</fill></PolyStyle></Style>')
    for t in tiles:
        ring = " ".join(f"{lo:.7f},{la:.7f},0" for lo, la in corners_lonlat(*footprint(t["lat"], t["lon"])))
        desc = f'{t["type"]} | centre {t["lat"]}, {t["lon"]} | verified: {t.get("verified")}'
        parts.append(f'<Placemark><name>{t["name"]}</name><description>{desc}</description>'
                     f'<styleUrl>#{t["type"]}</styleUrl><MultiGeometry>'
                     f'<Point><coordinates>{t["lon"]},{t["lat"]},0</coordinates></Point>'
                     f'<Polygon><outerBoundaryIs><LinearRing><coordinates>{ring}</coordinates>'
                     f'</LinearRing></outerBoundaryIs></Polygon></MultiGeometry></Placemark>')
    parts.append("</Document></kml>")
    return "\n".join(parts)


JS_BODY = r"""
var CRS = 'EPSG:32643';
Map.setOptions('SATELLITE');

var tiles = ee.FeatureCollection(TILES.map(function (t) {
  return ee.Feature(ee.Geometry.Rectangle([t.x0, t.y0 - 1000, t.x0 + 1000, t.y0], CRS, false),
                    {name: t.name, type: t.type});
}));
var aoi = tiles.geometry(1).bounds(1);   // 1 m error margin: tiles are UTM rectangles, reprojected here

// --- data layers (same sources as scripts/02) ---
var ob = ee.ImageCollection('GOOGLE/Research/open-buildings-temporal/v1')
  .filterBounds(aoi).filter(ee.Filter.calendarRange(2023, 2023, 'year')).mosaic();
var presence = ob.select('building_presence');
var height = ob.select('building_height');
var chm = ee.ImageCollection('projects/meta-forest-monitoring-okw37/assets/CanopyHeight')
  .filterBounds(aoi).mosaic().select('cover_code');       // canopy height in metres
var v3 = ee.FeatureCollection('GOOGLE/Research/open-buildings/v3/polygons').filterBounds(aoi);

// Buildings: three candidate thresholds for building_presence
Map.addLayer(presence.gt(0.3).selfMask(), {palette: ['00ffff']}, 'BUILDINGS presence > 0.3 (cyan)', false, 0.5);
Map.addLayer(presence.gt(0.4).selfMask(), {palette: ['ff00ff']}, 'BUILDINGS presence > 0.4 (magenta)', false, 0.5);
Map.addLayer(presence.gt(0.5).selfMask(), {palette: ['ffff00']}, 'BUILDINGS presence > 0.5 (yellow, current)', true, 0.5);
Map.addLayer(presence.gt(0.7).selfMask(), {palette: ['ff0000']}, 'BUILDINGS presence > 0.7 (red)', false, 0.5);
Map.addLayer(ee.Image().byte().paint(v3.filter(ee.Filter.gte('confidence', 0.75)), 1, 1), {palette: ['ffffff']},
             'reference: Open Buildings v3 footprints, conf >= 0.75 (white)', false);
Map.addLayer(height.updateMask(presence.gt(0.5)), {min: 0, max: 40, palette: ['440154', '21918c', 'fde725']},
             'building height 0-40 m (presence > 0.5)', false);

// Canopy: raw heights, the 1-2 m 'haze', and candidate cut-offs
Map.addLayer(chm.selfMask(), {min: 1, max: 20, palette: ['f7fcf5', '74c476', '00441b']}, 'CANOPY raw height 1-20 m', false);
Map.addLayer(chm.gt(0).and(chm.lt(3)).selfMask(), {palette: ['ff00ff']}, 'CANOPY haze: 1-2 m only (magenta)', false, 0.7);
Map.addLayer(chm.gte(2).selfMask(), {palette: ['00ff00']}, 'CANOPY kept if cut-off = 2 m', false, 0.6);
Map.addLayer(chm.gte(3).selfMask(), {palette: ['00ff00']}, 'CANOPY kept if cut-off = 3 m', false, 0.6);
Map.addLayer(chm.gte(5).selfMask(), {palette: ['00ff00']}, 'CANOPY kept if cut-off = 5 m', false, 0.6);

Map.addLayer(ee.Image().byte().paint(tiles, 1, 3), {palette: ['ff8800']}, 'TILE edges (orange)', true);

// --- side panel: jump to a tile, click to read values ---
var info = ui.Label('Pick a tile, then click the map to read values.');
var clickInfo = ui.Label('');
var select = ui.Select({
  items: TILES.map(function (t) { return t.name; }),
  placeholder: 'Jump to tile...',
  onChange: function (n) {
    var t = TILES.filter(function (x) { return x.name === n; })[0];
    Map.setCenter(t.lon, t.lat, 16);
    info.setValue(t.name + ' (' + t.type + '), centre ' + t.lat + ', ' + t.lon);
  }
});
function fmt(v, d) { return (v === null || v === undefined) ? '-' : Number(v).toFixed(d); }
Map.onClick(function (c) {
  clickInfo.setValue('reading...');
  presence.rename('presence').addBands(height.rename('height')).addBands(chm.rename('canopy'))
    .reduceRegion(ee.Reducer.first(), ee.Geometry.Point([c.lon, c.lat]), 1)
    .evaluate(function (r) {
      clickInfo.setValue(fmt(c.lat, 5) + ', ' + fmt(c.lon, 5) + ' | presence ' + fmt(r.presence, 2) +
                         ' | bldg height ' + fmt(r.height, 1) + ' m | canopy ' + fmt(r.canopy, 0) + ' m');
    });
});
ui.root.insert(0, ui.Panel([
  ui.Label('PhysiHeat tile review', {fontWeight: 'bold', fontSize: '16px'}),
  select, info, clickInfo,
  ui.Label('Turn layers on/off in the Layers menu (top right of the map). Orange square = exported tile.')
], ui.Panel.Layout.flow('vertical'), {width: '300px'}));
Map.setCenter(77.15, 28.64, 11);
"""


def js(tiles):
    rows = []
    for t in tiles:
        x0, y0 = footprint(t["lat"], t["lon"])
        rows.append(json.dumps({"name": t["name"], "type": t["type"], "lat": t["lat"], "lon": t["lon"],
                                "x0": x0, "y0": y0}))
    head = ("// PhysiHeat tile review for the Earth Engine Code Editor (https://code.earthengine.google.com).\n"
            "// Paste this whole file into a new script, choose Cloud project 'physiheat', press Run.\n"
            f"// Generated by scripts/review/make_review_files.py from configs/tiles.yaml on {dt.date.today()}.\n"
            "// Do not edit the tile list by hand: change configs/tiles.yaml and re-run the generator.\n\n")
    return head + "var TILES = [\n  " + ",\n  ".join(rows) + "\n];\n" + JS_BODY


if __name__ == "__main__":
    tiles = yaml.safe_load(open(ROOT / "configs" / "tiles.yaml", encoding="utf-8"))["tiles"]
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "tiles.kml").write_text(kml(tiles), encoding="utf-8")
    (OUT / "ee_tile_review.js").write_text(js(tiles), encoding="utf-8")
    print(f"wrote {OUT / 'tiles.kml'} and {OUT / 'ee_tile_review.js'} for {len(tiles)} tiles")
