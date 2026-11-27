"""Run SOLWEIG for one tile x scenario x day and save everything the dataset builder needs.

Layout (AGENTS.md section 7), HH00 = middle of the hour, IST:
  <root>/<tile>/<scenario>/static.npz        building/canopy height, walls, 10 SVF maps
  <root>/<tile>/<scenario>/<YYYY-MM-DD>/{tmrt,shadow,utci}/<var>_<YYYYMMDD>_<HH00>.tif
"""
import hashlib
import json
import logging
import os
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import rasterio

from .. import config
from . import weather as wx

VARS = ("tmrt", "shadow", "utci")
SVF = ["svf" + a + b for a in ("", "_veg") for b in ("", "_east", "_north", "_south", "_west")]
STATIC = ["bldg_h", "canopy_h", "wall_h", "wall_aspect"] + SVF


def read(path):
    with rasterio.open(path) as s:
        return s.read(1)


def out_path(root, tile, scenario, day, var, hour):
    return Path(root) / tile / scenario / day / var / f"{var}_{day.replace('-', '')}_{hour:02d}00.tif"


def input_hash(*paths):
    h = hashlib.sha1()
    for p in paths:
        h.update(Path(p).read_bytes())
    return h.hexdigest()


def check_shade(shadow_sample, canopy, threshold=0.75):
    """AGENTS.md section 8: trees must cast shade. Only tall canopy is tested (1-2 m canopy casts almost none).

    Sample a MORNING hour (09:00), not solar noon: in May/June Delhi's noon sun is ~83 deg (near zenith), so a
    low-rise tile's shadows are sub-pixel at 2 m and SOLWEIG legitimately returns shadow ~1 everywhere at 12:00
    (measured: jahangirpuri 17 June, open-ground mean 1.000). At 09:00 the sun is ~50 deg and tree shade is
    unambiguous (correct surface 0.11, broken cdsm_relative=False 0.92), so the trap is still caught.

    Threshold 0.75, not 0.5: SOLWEIG's default phenology is leaf-off before day 97 (~6 April) with canopy
    transmissivity 0.5, so a correct early-April run has mean shadow ~0.5 under trees.
    """
    tall = canopy >= 5
    if tall.sum() >= 50 and float(shadow_sample[tall].mean()) >= threshold:
        raise AssertionError(f"trees cast no shade (mean shadow {shadow_sample[tall].mean():.2f} under >= 5 m canopy)")


def prepare(tile, scenario="baseline", cdsm=None, root=config.SOLWEIG_ROOT, cache=config.CACHE_ROOT):
    """Build the surface and write static.npz. Refuses to mix outputs made from different input rasters."""
    import solweig
    logging.disable(logging.INFO)
    dsm = config.TILE_DIR / f"{tile}_dsm.tif"
    cdsm = Path(cdsm or config.TILE_DIR / f"{tile}_cdsm.tif")
    folder, work = Path(root) / tile / scenario, Path(cache) / tile / scenario
    digest, meta = input_hash(dsm, cdsm), folder / "inputs.json"
    if meta.exists() and json.loads(meta.read_text())["sha1"] != digest:
        raise RuntimeError(f"input rasters of {tile}/{scenario} changed since {folder} was made; "
                           "delete that folder and re-run")
    surface = solweig.SurfaceData.prepare(dsm=str(dsm), cdsm=str(cdsm), working_dir=str(work), dsm_relative=False,
                                          cdsm_relative=True, force_recompute=not meta.exists())
    svf_dir = next((work / "svf").glob("px*/memmap"))
    lay = {"bldg_h": read(dsm), "canopy_h": read(cdsm),
           "wall_h": np.load(work / "cleaned" / "wall_height.npy"),
           "wall_aspect": np.load(work / "cleaned" / "wall_aspect.npy"),
           **{k: np.load(svf_dir / f"{k}.npy") for k in SVF}}
    if any(v.shape != lay["bldg_h"].shape or not np.isfinite(v).all() for v in lay.values()):
        raise ValueError(f"{tile}/{scenario}: static layers differ in shape or contain NaN")
    if (lay["canopy_h"][lay["bldg_h"] > 0] > 0).any():
        raise ValueError(f"{tile}/{scenario}: canopy on building pixels")
    folder.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(folder / "static.npz", **{k: v.astype("float32") for k, v in lay.items()})
    meta.write_text(json.dumps({"sha1": digest, "dsm": dsm.name, "cdsm": cdsm.name}))
    return surface, lay


def run_day(tile, day, surface, lay, table, scenario="baseline", root=config.SOLWEIG_ROOT, hours=(7, 18),
            overwrite=False):
    """Run one day; returns False if every output already exists."""
    import solweig
    hh = range(hours[0], hours[1] + 1)
    if not overwrite and all(out_path(root, tile, scenario, day, v, h).exists() for v in VARS for h in hh):
        return False
    rows = wx.day_rows(table, day, hours)
    with tempfile.TemporaryDirectory() as tmp:
        solweig.calculate(surface, weather=wx.to_solweig(rows), location=wx.location(), output_dir=tmp,
                          outputs=list(VARS))
        # SOLWEIG names files by the END of the interval; we save them under the mid-hour stamp
        src = {(v, ts.hour): Path(tmp) / v / f"{v}_{(ts + wx.HALF).strftime('%Y%m%d_%H%M')}.tif"
               for v in VARS for ts in rows.time_ist}
        missing = [p.name for p in src.values() if not p.exists()]
        if missing:
            raise FileNotFoundError(f"SOLWEIG did not write {missing[:3]}")
        guard_h = 9 if hours[0] <= 9 <= hours[1] else hours[0]   # morning sun, not near-zenith noon (see check_shade)
        check_shade(read(src["shadow", guard_h]), lay["canopy_h"])
        with ThreadPoolExecutor(8) as pool:                       # writing one by one took 40 % of the run
            list(pool.map(lambda kv: _save(kv[1], out_path(root, tile, scenario, day, kv[0][0], kv[0][1])), src.items()))
    return True


def _save(src, dst):
    """Compressed copy, written to a temporary name first so an interrupted run leaves no half file."""
    dst.parent.mkdir(parents=True, exist_ok=True)
    with rasterio.open(src) as s:
        crs, transform, a = s.crs, s.transform, s.read(1)
    part = dst.with_suffix(".part.tif")
    with rasterio.open(part, "w", driver="GTiff", height=a.shape[0], width=a.shape[1], count=1,
                       dtype="float32", crs=crs, transform=transform, compress="deflate", predictor=3) as d:
        d.write(a.astype("float32"), 1)
    os.replace(part, dst)
