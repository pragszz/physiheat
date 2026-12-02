"""Stage 1 benchmark inputs: the Freiburg rasters of Briegel et al. (2024, GMD), HTC-NN data on Zenodo 7974307.

The archive holds, per 500 m x 500 m area (500 x 500 px, 1 m, EPSG:25832), the U-Net inputs of Briegel et al. and
Schrodi et al.: r.DSM.GB (ground + buildings, ABSOLUTE elevation m), r.DSM.V (vegetation height ABOVE GROUND, m;
-3.4e38 where there is none), r.LCC (UMEP land cover: 1 paved, 2 building, 5 grass, 6 bare soil, 7 water),
r.WH / r.WA (wall height / aspect) and 15 sky-view-factor maps in svfs/. It does NOT hold:
  * the SOLWEIG Tmrt labels   -> we regenerate them (scripts/11_freiburg_labels.py)
  * the DEM (city of Freiburg releases it on request only; 1 of 173 areas has it) -> estimated here
  * the street-sensor data    -> not needed for an emulator benchmark

prepare_area() writes, under config.TILE_DIR/<area>/:
  dsm.tif  dem.tif  cdsm.tif  lcc.tif   SOLWEIG inputs (dsm absolute, cdsm relative, lcc UMEP codes)
  static_inputs.npz                     every model input layer (keys = solweig_runner.STATIC_ALL)
so neither the SOLWEIG runs nor the HPC need the 7 GB archive afterwards.
"""
import json
from pathlib import Path

import numpy as np
import rasterio
from scipy import ndimage

from .. import config

BUILDING = 2
# archive SVF file stem -> our STATIC name (solweig_runner.SVF)
SVF_MAP = {"svf": "svf", "svfE": "svf_east", "svfN": "svf_north", "svfS": "svf_south", "svfW": "svf_west",
           "svfveg": "svf_veg", "svfEveg": "svf_veg_east", "svfNveg": "svf_veg_north",
           "svfSveg": "svf_veg_south", "svfWveg": "svf_veg_west"}


def area_dir(area, archive=None):
    archive = Path(archive or config.HTCNN_ARCHIVE)
    return archive / "spatial_input_data" / "U_Net" / "spatial_data_by_areas" / area


def _read(path):
    with rasterio.open(path) as s:
        return s.read(1).astype(np.float64), s.profile


def estimate_dem(dsm_gb, lcc, sigma=2.0):
    """Ground elevation under buildings from the surrounding ground.

    r.DSM.GB is ground + buildings (no trees), so off-building pixels ARE the ground. Building pixels take the
    elevation of the nearest ground pixel, then a light Gaussian blur (building pixels only) removes the seams
    between neighbouring footprints. Validated against the one area that ships a real DEM (validate_dem()).
    """
    ground = lcc != BUILDING
    if not ground.any():
        raise ValueError("area has no ground pixels")
    _, (ri, ci) = ndimage.distance_transform_edt(~ground, return_indices=True)
    filled = dsm_gb[ri, ci]
    smooth = ndimage.gaussian_filter(filled, sigma)
    return np.where(ground, dsm_gb, smooth)


def validate_dem(archive=None, area="409500_5314000"):
    """Error of estimate_dem() on the only area with a real DEM, on building pixels (m)."""
    d = area_dir(area, archive)
    gb, _ = _read(d / "r.DSM.GB.tif")
    lcc, _ = _read(d / "r.LCC.tif")
    dem, _ = _read(d / "r.DEM.tif")
    est = estimate_dem(gb, lcc)
    b = lcc == BUILDING
    err = est[b] - dem[b]
    h_true, h_est = (gb - dem)[b], (gb - est)[b]
    return {"area": area, "building_px": int(b.sum()), "dem_mae_m": float(np.abs(err).mean()),
            "dem_bias_m": float(err.mean()), "dem_p95_abs_m": float(np.percentile(np.abs(err), 95)),
            "bldg_h_true_mean_m": float(h_true.mean()), "bldg_h_est_mean_m": float(h_est.mean())}


def _write(path, arr, profile, dtype="float32"):
    p = dict(profile, driver="GTiff", count=1, dtype=dtype, nodata=None, compress="deflate")
    p.pop("blockxsize", None); p.pop("blockysize", None); p.pop("tiled", None)
    with rasterio.open(path, "w", **p) as dst:
        dst.write(arr.astype(dtype), 1)


def prepare_area(area, archive=None, out=None):
    """Write SOLWEIG inputs + static_inputs.npz for one area. Returns a short summary dict."""
    src, out = area_dir(area, archive), Path(out or config.TILE_DIR) / area
    if not src.is_dir():
        raise FileNotFoundError(f"{src} not found: is HTCNN_ARCHIVE pointing at the unzipped HTC-NN_data folder?")
    gb, prof = _read(src / "r.DSM.GB.tif")
    veg, _ = _read(src / "r.DSM.V.tif")
    lcc, _ = _read(src / "r.LCC.tif")
    wh, _ = _read(src / "r.WH.tif")
    wa, _ = _read(src / "r.WA.tif")
    if not (gb.shape == veg.shape == lcc.shape == (500, 500)):
        raise ValueError(f"{area}: unexpected shapes {gb.shape} {veg.shape} {lcc.shape}")
    if not np.isfinite(gb).all() or gb.min() < 100:
        raise ValueError(f"{area}: r.DSM.GB is not an absolute elevation (min {gb.min():.1f} m)")
    lcc = np.rint(lcc).astype(np.uint8)
    real_dem = (src / "r.DEM.tif").exists()
    dem = _read(src / "r.DEM.tif")[0] if real_dem else estimate_dem(gb, lcc)
    bldg = lcc == BUILDING
    # vegetation: height above ground, no-data (-3.4e38) and negatives -> 0, never on buildings (AGENTS.md section 7)
    canopy = np.where(np.isfinite(veg) & (veg > 0) & ~bldg, veg, 0.0)
    if canopy.max() > 60:
        raise ValueError(f"{area}: r.DSM.V max {canopy.max():.1f} m: expected height above ground, not elevation")
    # building height for the model's open-ground mask; >= 0.5 m on every building pixel so the mask agrees with LCC
    bldg_h = np.where(bldg, np.maximum(gb - dem, 0.5), 0.0)
    out.mkdir(parents=True, exist_ok=True)
    _write(out / "dsm.tif", gb, prof)
    _write(out / "dem.tif", np.minimum(dem, gb), prof)
    _write(out / "cdsm.tif", canopy, prof)
    _write(out / "lcc.tif", lcc, prof, dtype="uint8")
    lay = {"bldg_h": bldg_h, "canopy_h": canopy, "wall_h": np.nan_to_num(np.clip(wh, 0, None)),
           "wall_aspect": np.nan_to_num(np.clip(wa, 0, 360)),
           "dem": dem, "dsm": gb, "land_cover": lcc.astype(np.float64)}
    for stem, key in SVF_MAP.items():
        a, _ = _read(src / "svfs" / f"{stem}.tif")
        lay[key] = np.nan_to_num(np.clip(a, 0, 1))
    np.savez_compressed(out / "static_inputs.npz", **{k: v.astype(np.float32) for k, v in lay.items()})
    meta = {"area": area, "dem": "real" if real_dem else "estimated (data.freiburg.estimate_dem)",
            "crs": str(prof["crs"]), "building_share": float(bldg.mean()), "canopy_share": float((canopy > 0).mean()),
            "lcc_codes": sorted(int(c) for c in np.unique(lcc)), "relief_m": float(dem.max() - dem.min())}
    (out / "inputs.json").write_text(json.dumps(meta, indent=1))
    return meta


def forcing_table(archive=None, days=None):
    """HTC-NN hourly forcing -> our weather table (one row per hour, stamps in UTC = END of the averaging hour).

    Columns: time_local, ta (C), rh (%), global_rad (W/m2), ws (m/s), wd (deg), rain (mm), pressure (hPa),
    sun_alt, sun_az (deg, the baseline's own ElevationAngle/AzimuthAngle columns).
    """
    import pandas as pd
    folder = Path(archive or config.HTCNN_ARCHIVE) / "forcing_data" / "Forcing_UNet"
    files = sorted(folder.glob("*_AdditionalPredictors.csv"))
    if days is not None:
        days = set(days)
        files = [f for f in files if f.name.split("_")[0] in days]
    if not files:
        raise FileNotFoundError(f"no forcing files in {folder}")
    df = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
    t = pd.DataFrame({
        "time_local": pd.to_datetime(df["dt"]),
        "ta": df["Ta"], "rh": df["RH"].clip(0, 100), "global_rad": df["Kdown"].clip(lower=0),
        "ws": df["Wind"].clip(lower=0.1), "wd": df["Wd"] % 360, "rain": df["rain"].clip(lower=0),
        "pressure": df["press"] * 10.0,                     # kPa in the archive -> hPa for SOLWEIG
        "sun_alt": df["ElevationAngle"], "sun_az": df["AzimuthAngle"]})
    bad = t[["ta", "rh", "global_rad", "ws", "pressure"]].lt(-900).any(axis=1) | t.isna().any(axis=1)
    if bad.any():
        raise ValueError(f"missing forcing values (-999/NaN) at {t.time_local[bad].head().tolist()}")
    return t.sort_values("time_local").reset_index(drop=True)
