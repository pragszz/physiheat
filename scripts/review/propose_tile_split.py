"""Propose a train/val/test split of the tiles, as a STARTING POINT for a human to approve.

  test = 5 tiles: 1 per type + a second dense_lowrise (largest type, and the policy focus)
  val  = 4 tiles: 1 per type        train = the rest
Tiles in HOLD are kept in train: their location may still change, or we looked at their SOLWEIG output or
imagery while choosing preprocessing settings. Among all remaining choices, pick the one whose test and val
tiles differ least from the whole set (built-up share, tree share, building height, tall share), standardised.
Tile features only: no SOLWEIG output is used.  Run from the repo root:  python scripts/review/propose_tile_split.py
"""
import itertools
import math
from pathlib import Path

import numpy as np
import pandas as pd
import rasterio
import yaml

ROOT = Path(__file__).resolve().parents[2]
TYPES = ["dense_lowrise", "planned_green", "commercial", "highrise"]
N_TEST = {"dense_lowrise": 2, "planned_green": 1, "commercial": 1, "highrise": 1}
HOLD = {"gurgaon_cybercity", "netaji_subhash_place", "hauz_rani", "shahpur_jat",   # location may change
        "dwarka_sec12", "najafgarh", "connaught_place"}                             # SOLWEIG cut-off tests
COLS = ["bldg", "tree", "medh", "tall"]


def features():
    rows = []
    for t in yaml.safe_load(open(ROOT / "configs" / "tiles.yaml", encoding="utf-8"))["tiles"]:
        a, c = (rasterio.open(ROOT / "data" / "raw" / "tiles" / f"{t['name']}_{k}.tif").read(1) for k in ("dsm", "cdsm"))
        b = a[a > 0]
        rows.append({"name": t["name"], "type": t["type"], "lat": t["lat"], "lon": t["lon"],
                     "bldg": 100 * (a > 0).mean(), "tree": 100 * (c >= 3).mean(),
                     "medh": float(np.median(b)), "tall": 100 * float((b >= 20).mean())})
    return pd.DataFrame(rows).set_index("name")


def km(f, a, b):
    return math.hypot((f.lat[a] - f.lat[b]) * 111.0, (f.lon[a] - f.lon[b]) * 111.0 * math.cos(math.radians(28.6)))


def search(f):
    z = (f[COLS] - f[COLS].mean()) / f[COLS].std()
    free = {ty: [n for n in f.index[f.type == ty] if n not in HOLD] for ty in TYPES}
    tests = [sum(map(list, p), []) for p in itertools.product(*[list(itertools.combinations(free[ty], N_TEST[ty])) for ty in TYPES])]
    best = []
    for te in tests:
        d_te = z.loc[te].mean().abs().sum()
        for va in itertools.product(*[[n for n in free[ty] if n not in te] for ty in TYPES]):
            best.append((d_te + 0.5 * z.loc[list(va)].mean().abs().sum(), te, list(va)))
    return sorted(best, key=lambda r: r[0])


if __name__ == "__main__":
    f = features()
    ranked = search(f)
    cost, te, va = ranked[0]
    f["split"] = ["test" if n in te else "val" if n in va else "train" for n in f.index]
    pd.set_option("display.width", 160)
    print(len(ranked), "possible splits; best cost %.2f, 2nd %.2f, median %.2f" % (cost, ranked[1][0], np.median([r[0] for r in ranked])))
    print(f.sort_values(["split", "type"])[["split", "type"] + COLS].round(1).to_string())
    print("\nmean by split:\n", f.groupby("split")[COLS].mean().round(1).to_string())
    print("\nrange in train:\n", f[f.split == "train"][COLS].agg(["min", "max"]).round(1).to_string())
    print("\ndistance from each val/test tile to the nearest train tile (km):")
    tr = list(f.index[f.split == "train"])
    for n in va + te:
        m = min(tr, key=lambda x: km(f, n, x))
        print(f"  {f.split[n]:5s} {n:20s} {km(f, n, m):4.1f}  ({m})")
