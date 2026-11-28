"""Train and evaluate the per-pixel LightGBM baseline on the shared split.

Usage (smoke on the sample outputs):
  python scripts/08_train_lightgbm.py --root outputs/solweig_sample --outdir outputs/models/lightgbm_smoke \
      --pixels-per-map 200 --num-boost-round 50

Full run once the batch is complete:
  python scripts/08_train_lightgbm.py --root outputs/solweig --outdir outputs/models/lightgbm
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from physiheat import config
from physiheat.data import dataset as D
from physiheat.evaluation import metrics as M
from physiheat.models import lightgbm_baseline as G
from physiheat.physics import weather as wx
from physiheat.physics.solweig_runner import out_path

ap = argparse.ArgumentParser()
ap.add_argument("--root", default=str(config.SOLWEIG_ROOT))
ap.add_argument("--weather", default=str(config.WEATHER_CSV),
                help="ERA5 table; a *_sun.csv with sun_alt/sun_az lets this run without solweig")
ap.add_argument("--outdir", default="outputs/models/lightgbm")
ap.add_argument("--cells", nargs="+", default=["val", "test", "test_space", "test_time"], choices=list(config.CELLS))
ap.add_argument("--pixels-per-map", type=int, default=500)
ap.add_argument("--num-boost-round", type=int, default=400)
ap.add_argument("--save-predictions", action="store_true")
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--train-scenarios", nargs="+", default=["baseline"],
                help="scenario folders to train on; 'all' adds every tree variant on disk. Evaluation is baseline only.")
a = ap.parse_args()
outdir = Path(a.outdir)

splits, table = config.load_splits(), wx.load_weather(Path(a.weather))
EVAL_SCENARIOS = ["baseline"]          # tree variants are scored separately (Phase 5 delta evaluation)
train_sc = None if "all" in a.train_scenarios else a.train_scenarios
train, missing = D.build_index("train", splits, a.root, scenarios=train_sc)
if not train:
    sys.exit("no complete training tile-days on disk")
tiles, days = len({s.tile for s in train}), len({s.day for s in train})
print(f"[data] training on {tiles} tiles x {days} days = {len(train)} hourly samples"
      + (f" ({len(missing)} tile-days still missing)" if missing else ""), flush=True)

boosters = {}
for target in G.TARGETS:
    t0 = time.time()
    boosters[target] = G.fit(train, table, a.root, target, a.pixels_per_map, a.num_boost_round, a.seed)
    G.save(boosters[target], outdir / f"{target}.txt")
    print(f"[fit] {target}: {boosters[target].n_train_rows} rows from {boosters[target].n_train_maps} maps, "
          f"{time.time() - t0:.0f} s", flush=True)

report = {"model": "lightgbm", "features": G.FEATURES,
          "params": {**G.DEFAULT_PARAMS, "num_boost_round": a.num_boost_round, "pixels_per_map": a.pixels_per_map},
          "train": {"tiles": sorted({s.tile for s in train}), "days": sorted({s.day for s in train}),
                    "rows": {t: boosters[t].n_train_rows for t in G.TARGETS}}, "eval": {}}

held_out = sum((D.build_index(c, splits, a.root)[0] for c in config.CELLS if c != "train"), [])
D.assert_no_leak(train, held_out, splits)
fmt = lambda x: "n/a" if x is None else f"{x:.2f}"


def save_pred(path, arr, ref):
    import rasterio
    with rasterio.open(ref) as s:
        crs, transform = s.crs, s.transform
    path.parent.mkdir(parents=True, exist_ok=True)
    with rasterio.open(path, "w", driver="GTiff", height=arr.shape[0], width=arr.shape[1], count=1,
                       dtype="float32", crs=crs, transform=transform, compress="deflate") as d:
        d.write(arr.astype(np.float32), 1)


for cell in a.cells:
    samples, miss = D.build_index(cell, splits, a.root, scenarios=EVAL_SCENARIOS)
    if not samples:
        print(f"[eval] {cell}: no complete tile-days, skipped", flush=True)
        continue
    acc = {t: {"all": M.Accumulator(), "hours": {}, "sunlit": M.Accumulator(), "shade": M.Accumulator()}
           for t in G.TARGETS}
    cap_excl = M.Accumulator()
    ds = D.PatchDataset(samples, table, a.root)
    for i in range(len(ds)):
        item, s = ds[i], samples[i]
        sh = item["shadow"][0]
        sun, shade = M.sunlit_shade_masks(sh)
        for t in G.TARGETS:
            pred = G.predict_map(boosters[t], item)
            m = item["mask"][0]
            acc[t]["all"].update(pred, item[t][0], m)
            acc[t]["hours"].setdefault(s.hour, M.Accumulator()).update(pred, item[t][0], m)
            acc[t]["sunlit"].update(pred, item[t][0], m & sun)
            acc[t]["shade"].update(pred, item[t][0], m & shade)
            if t == "tmrt":
                cap_excl.update(pred, item["tmrt"][0], m & M.tmrt_cap_mask(item["tmrt"][0]))
            if a.save_predictions:
                ref = out_path(a.root, s.tile, s.scenario, s.day, "tmrt", s.hour)
                save_pred(outdir / "predictions" / cell / s.tile / s.day / f"{s.hour:02d}_{t}.tif", pred, ref)
    report["eval"][cell] = {
        "n_samples": len(samples),
        "targets": {t: {"all": acc[t]["all"].result(),
                        "by_hour": {str(h): v.result() for h, v in sorted(acc[t]["hours"].items())},
                        "sunlit": acc[t]["sunlit"].result(), "shade": acc[t]["shade"].result()}
                    for t in G.TARGETS},
        "tmrt_excluding_capped": cap_excl.result(),
    }
    r = report["eval"][cell]["targets"]
    print(f"[eval] {cell:10s} n={len(samples):5d}  "
          + "  ".join(f"{t} MAE {fmt(r[t]['all']['mae'])}" for t in G.TARGETS), flush=True)

outdir.mkdir(parents=True, exist_ok=True)
(outdir / "metrics.json").write_text(json.dumps(report, indent=1))
print(f"[save] {outdir / 'metrics.json'} ({len(report['eval'])} cells)", flush=True)
