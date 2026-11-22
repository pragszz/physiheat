"""Evidence for choosing the canopy cut-off (the 1-2 m 'haze' in the Meta canopy layer).

Part 1 (always, ~seconds): for every tile, how much canopy falls in each height band, and how much
of the low canopy is a crown EDGE (next to canopy >= 3 m; likely blur of a real tree) versus
ISOLATED (no tall canopy nearby; likely shrubs, hedges or model noise).

Part 2 (--solweig TILE DATE, ~1 min): run SOLWEIG on one tile for one day twice, with all canopy
and with canopy below CUTOFF removed, and report how much Tmrt changes on open ground.

Usage:
  python scripts/review/canopy_haze.py
  python scripts/review/canopy_haze.py --solweig connaught_place 2024-05-28 --cutoff 3
Writes outputs/review/canopy_bands.csv (+ outputs/review/canopy_cutoff_<tile>.png with --solweig).
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import rasterio
import yaml

ROOT = Path(__file__).resolve().parents[2]
TILES = ROOT / "data" / "raw" / "tiles"
OUT = ROOT / "outputs" / "review"


def near(mask, r):
    """True where any pixel within r pixels (square window) is True."""
    out = mask.copy()
    p = np.pad(mask, r)
    n = mask.shape[0]
    for dy in range(-r, r + 1):
        for dx in range(-r, r + 1):
            out |= p[r + dy:r + dy + n, r + dx:r + dx + mask.shape[1]]
    return out


def band_table():
    rows = []
    for t in yaml.safe_load(open(ROOT / "configs" / "tiles.yaml", encoding="utf-8"))["tiles"]:
        c = rasterio.open(TILES / f"{t['name']}_cdsm.tif").read(1)
        n = c.size
        low = (c > 0) & (c < 3)
        edge = low & near(c >= 3, 2)                    # within 4 m of a >= 3 m crown
        rows.append({"tile": t["name"], "type": t["type"],
                     **{f"pct_{lo}_{hi}m": round(100 * ((c >= lo) & (c < hi)).sum() / n, 1)
                        for lo, hi in [(1, 2), (2, 3), (3, 5), (5, 10), (10, 99)]},
                     "pct_low_edge": round(100 * edge.sum() / n, 1),
                     "pct_low_isolated": round(100 * (low & ~edge).sum() / n, 1)})
    return pd.DataFrame(rows)


def solweig_test(tile, day, cutoff):
    import logging
    import solweig
    logging.disable(logging.INFO)
    src = rasterio.open(TILES / f"{tile}_cdsm.tif")
    cd = src.read(1)
    work = OUT / "canopy_cutoff" / tile
    work.mkdir(parents=True, exist_ok=True)
    cut = np.where(cd >= cutoff, cd, 0).astype("float32")
    prof = src.profile
    with rasterio.open(work / "cdsm_cut.tif", "w", **prof) as d:
        d.write(cut, 1)
    df = pd.read_csv(ROOT / "data" / "processed" / "era5_delhi_2024_amj.csv", parse_dates=["time_ist"])
    df = df[(df.time_ist.dt.strftime("%Y-%m-%d") == day) & df.time_ist.dt.hour.between(7, 18)]
    weather = [solweig.Weather(datetime=r.time_ist.to_pydatetime(), ta=r.ta, rh=r.rh, global_rad=r.global_rad,
                               ws=r.ws, pressure=r.pressure) for r in df.itertuples()]
    loc = solweig.Location(latitude=28.61, longitude=77.21, utc_offset=5.5)
    res = {}
    for name, cpath in [("all_canopy", TILES / f"{tile}_cdsm.tif"), (f"cut_{cutoff}m", work / "cdsm_cut.tif")]:
        surf = solweig.SurfaceData.prepare(dsm=str(TILES / f"{tile}_dsm.tif"), cdsm=str(cpath),
                                           working_dir=str(work / "cache" / name), dsm_relative=False,
                                           cdsm_relative=True, force_recompute=True)
        solweig.calculate(surf, weather=weather, location=loc, output_dir=str(work / name),
                          outputs=["tmrt", "shadow"])
        stamp = day.replace("-", "") + "_1300"
        res[name] = {v: rasterio.open(work / name / v / f"{v}_{stamp}.tif").read(1) for v in ("tmrt", "shadow")}
    dsm = rasterio.open(TILES / f"{tile}_dsm.tif").read(1)
    a, b = res["all_canopy"], res[f"cut_{cutoff}m"]
    tall = cd >= max(cutoff, 3)
    assert a["shadow"][tall].mean() < 0.5, "trees cast no shade: check cdsm_relative / SurfaceData.prepare (AGENTS §8)"
    removed = (cd > 0) & (cd < cutoff)
    open_ground = dsm == 0
    diff = b["tmrt"] - a["tmrt"]
    print(f"\nSOLWEIG {tile} {day} 13:00 IST, cut-off {cutoff} m:")
    print(f"  pixels whose canopy is removed: {100 * removed.mean():.1f}% of tile")
    print(f"  Tmrt change ON removed pixels:      mean {diff[removed].mean():+.1f} °C, p95 {np.percentile(diff[removed], 95):+.1f} °C")
    print(f"  Tmrt change over all open ground:   mean {diff[open_ground].mean():+.2f} °C")
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 2, figsize=(12, 5.5), constrained_layout=True)
    im = ax[0].imshow(np.where(removed, cd, np.nan), cmap="magma"); ax[0].set_title(f"canopy removed by {cutoff} m cut-off (m)")
    fig.colorbar(im, ax=ax[0], shrink=.8)
    lim = max(1, np.nanpercentile(np.abs(diff[open_ground]), 99.5))
    im = ax[1].imshow(np.where(open_ground, diff, np.nan), cmap="RdBu_r", vmin=-lim, vmax=lim)
    ax[1].set_title("Tmrt change, cut-off minus all canopy (°C), 13:00"); fig.colorbar(im, ax=ax[1], shrink=.8)
    fig.savefig(OUT / f"canopy_cutoff_{tile}.png", dpi=90)
    print(f"  figure: {OUT / f'canopy_cutoff_{tile}.png'}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--solweig", nargs=2, metavar=("TILE", "DATE"))
    ap.add_argument("--cutoff", type=float, default=3)
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    t = band_table()
    t.to_csv(OUT / "canopy_bands.csv", index=False)
    pd.set_option("display.width", 200)
    print("Share of each tile (%) by canopy height band; low = 1-2 m, split into crown edge vs isolated:")
    print(t.to_string(index=False))
    print(f"\nwrote {OUT / 'canopy_bands.csv'}")
    if a.solweig:
        solweig_test(a.solweig[0], a.solweig[1], a.cutoff)
