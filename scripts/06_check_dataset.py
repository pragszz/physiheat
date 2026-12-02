"""Smoke check of the dataset builder on real SOLWEIG outputs: coverage, leakage, shapes, value ranges, speed.
Usage: python scripts/06_check_dataset.py [--root outputs/solweig_sample] [--patch 128]
Exits with an error if a check fails. Missing tile-days are reported, not treated as an error.
"""
import argparse
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from physiheat import config
from physiheat.data import dataset as D
from physiheat.physics import weather as wx
from physiheat.physics.solweig_runner import STATIC_ALL as STATIC

ap = argparse.ArgumentParser()
ap.add_argument("--root", default=str(config.SOLWEIG_ROOT))
ap.add_argument("--weather", default=str(config.WEATHER_CSV))
ap.add_argument("--patch", type=int, default=128)
a = ap.parse_args()
splits, table = config.load_splits(), wx.load_weather(Path(a.weather))

index = {}
for cell in config.CELLS:
    index[cell], missing = D.build_index(cell, splits, a.root)
    t, d = D.allowed(cell, splits)
    tile_days = len({(s.tile, s.day) for s in index[cell] if s.scenario == "baseline"})
    print(f"{cell:11s} {tile_days:4d} of {len(t) * len(d):4d} baseline tile-days on disk, {len(index[cell]):5d} hourly samples")
if not index["train"]:
    sys.exit("no training samples on disk")
D.assert_no_leak(index["train"], sum((index[c] for c in config.CELLS if c != "train"), []), splits)
print("no-leak check passed")

norm = D.Normaliser.fit(index["train"], table, splits, a.root)
print(f"normalisation fitted on {len(norm.s['fit_tiles'])} tiles, {len(norm.s['fit_days'])} days")
raw = {k: np.array([[np.inf, -np.inf]] * n) for k, n in (("static", len(STATIC)), ("weather", len(wx.WEATHER_COLS)))}
lab = {"tmrt": [], "utci": []}
for cell in config.CELLS:
    for s in index[cell]:
        x = D.PatchDataset([s], table, a.root)[0]
        assert x["mask"].any() and all(np.isfinite(x[k]).all() for k in ("static", "shadow", "weather", "tmrt", "utci")), s
        assert 0 <= x["shadow"].min() and x["shadow"].max() <= 1, s
        m = x["mask"]
        lo = 0 if config.DOMAIN == "delhi" else -30      # Freiburg: cool windy mornings give UTCI below 0 C
        assert lo < x["tmrt"][m].min() and x["tmrt"][m].max() < 100 and lo < x["utci"][m].min() and x["utci"][m].max() < 70, (
            s, x["tmrt"][m].min(), x["tmrt"][m].max(), x["utci"][m].min(), x["utci"][m].max())
        for k, v in (("static", x["static"].reshape(len(STATIC), -1)), ("weather", x["weather"][:, None])):
            raw[k][:, 0], raw[k][:, 1] = np.minimum(raw[k][:, 0], v.min(1)), np.maximum(raw[k][:, 1], v.max(1))
        for k in lab:
            lab[k].append((x[k][m].min(), x[k][m].mean(), x[k][m].max()))
print("\nraw ranges over all samples:")
for k, names in (("static", STATIC), ("weather", wx.WEATHER_COLS)):
    for n, (lo, hi) in zip(names, raw[k]):
        print(f"  {n:15s} {lo:9.2f} .. {hi:9.2f}")
for k, v in lab.items():
    v = np.array(v)
    print(f"  {k + ' (open)':15s} {v[:, 0].min():9.2f} .. {v[:, 2].max():9.2f}   mean of hourly means {v[:, 1].mean():.2f}")

ds = D.PatchDataset(index["train"], table, a.root, patch=a.patch, per_sample=2, seed=0, norm=norm)
n, t0 = min(len(ds), 100), time.time()
items = [ds[i] for i in np.random.default_rng(0).choice(len(ds), n, replace=False)]
print(f"\n{len(ds)} training patches of {a.patch} px per epoch; {(time.time() - t0) / n * 1000:.0f} ms each, one process")
print("shapes:", {k: v.shape for k, v in items[0].items() if isinstance(v, np.ndarray)})
print("open ground per patch: min %.0f%%, mean %.0f%%" % (100 * min(i["mask"].mean() for i in items), 100 * np.mean([i["mask"].mean() for i in items])))
print("DATASET CHECK PASSED")
