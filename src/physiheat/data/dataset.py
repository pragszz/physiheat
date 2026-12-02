"""Aligned inputs + SOLWEIG labels, cut into patches, without crossing the train/val/test split.

One sample = one tile x scenario x day x hour. Training draws random square patches from it; evaluation uses the
whole tile. Items are dicts of numpy arrays, so torch.utils.data.DataLoader can batch them as they are.

  static  (C, H, W)   solweig_runner.STATIC_ALL: building/canopy height, wall height/aspect, 10 SVF maps (14);
                      Freiburg adds dem, dsm (absolute m) and UMEP land cover (17)
  shadow  (1, H, W)   1 = sunlit, 0 = shaded, that hour
  weather (9,)        weather.WEATHER_COLS, raw units
  tmrt, utci (1, H, W)  labels in deg C; 0 where mask is False
  mask    (1, H, W)   True on open ground with a finite label (no pedestrians on roofs)

Never flip or rotate patches: shadows and sun azimuth would no longer agree.
"""
import json
from collections import OrderedDict
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import rasterio
from rasterio.windows import Window

from .. import config
from ..physics import weather as wx
from ..physics.solweig_runner import STATIC, STATIC_ALL, SVF, VARS, out_path

# Schrodi et al. U-Net: 16 spatial channels (AGENTS.md section 4). Indices 0-3 follow their code (vegetation = 2,
# land cover = 3); the order of the remaining channels is ours and does not matter when training from scratch.
SCHRODI = ["dem", "bldg_h", "canopy_h", "land_cover", "wall_h", "wall_aspect"] + SVF


@dataclass(frozen=True)
class Sample:
    tile: str
    scenario: str
    day: str
    hour: int


def allowed(cell, splits):
    tiles, days = config.CELLS[cell]
    return set(splits["tiles"][tiles]), set(splits["days"][days])


def build_index(cell, splits, root=config.SOLWEIG_ROOT, scenarios=None):
    """Complete samples on disk for one cell ('train', 'val', 'test', 'test_space', 'test_time').

    Returns (samples, missing): `missing` lists baseline tile-days of the cell with no complete output yet.
    """
    tiles, days = allowed(cell, splits)
    h0, h1 = splits["days"]["hours_ist"]
    hours, samples, missing, root = range(h0, h1 + 1), [], [], Path(root)
    for tile in sorted(tiles):
        names = {p.name for p in (root / tile).iterdir() if p.is_dir()} if (root / tile).is_dir() else set()
        if scenarios is not None:
            names &= set(scenarios)
        for sc in sorted(names | ({"baseline"} if scenarios is None or "baseline" in scenarios else set())):
            for day in sorted(days):
                ok = (root / tile / sc / "static.npz").exists() and all(
                    out_path(root, tile, sc, day, v, h).exists() for v in VARS for h in hours)
                if ok:
                    samples += [Sample(tile, sc, day, h) for h in hours]
                elif sc == "baseline":
                    missing.append((tile, day))
    return samples, missing


def assert_no_leak(train, held_out, splits):
    """Fail if a training sample uses a val/test tile or day, or an excluded day."""
    bad_tiles = set(splits["tiles"]["val"]) | set(splits["tiles"]["test"])
    bad_days = (set(splits["days"]["val"]) | set(splits["days"]["test"])
                | {str(d) for d in splits["days"].get("buffer_excluded", [])})
    for s in train:
        if s.tile in bad_tiles or s.day in bad_days:
            raise AssertionError(f"training sample uses held-out data: {s}")
    if {(s.tile, s.day) for s in train} & {(s.tile, s.day) for s in held_out}:
        raise AssertionError("a tile-day is in both training and evaluation")


class PatchDataset:
    """samples -> dicts. patch=None returns whole tiles (evaluation); otherwise random patches (training)."""

    def __init__(self, samples, table, root=config.SOLWEIG_ROOT, patch=None, per_sample=1, seed=0,
                 min_open=0.2, norm=None, cache_tiles=32):
        self.samples, self.table, self.root, self.patch = list(samples), table, Path(root), patch
        self.per_sample, self.seed, self.epoch = (per_sample if patch else 1), seed, 0
        self.min_open, self.norm = min_open, norm
        self._static, self._cache_tiles = OrderedDict(), cache_tiles

    def set_epoch(self, epoch):
        """Call before each epoch to draw new patches (same seed + epoch = same patches)."""
        self.epoch = epoch

    def __len__(self):
        return len(self.samples) * self.per_sample

    def static(self, tile, scenario):
        key = (tile, scenario)
        if key not in self._static:
            with np.load(self.root / tile / scenario / "static.npz") as z:
                self._static[key] = np.stack([z[k] for k in STATIC_ALL]).astype(np.float32)
            if len(self._static) > self._cache_tiles:
                self._static.popitem(last=False)
        self._static.move_to_end(key)
        return self._static[key]

    def _corner(self, open_, idx):
        n, p = open_.shape[0], self.patch
        if p > min(open_.shape):
            raise ValueError(f"patch {p} larger than tile {open_.shape}")
        rng = np.random.default_rng([self.seed, self.epoch, idx])
        best, best_share = (0, 0), -1.0
        for _ in range(20):                              # keep patches with enough open ground
            r, c = int(rng.integers(0, n - p + 1)), int(rng.integers(0, open_.shape[1] - p + 1))
            share = float(open_[r:r + p, c:c + p].mean())
            if share > best_share:
                best, best_share = (r, c), share
            if share >= self.min_open:
                break
        return best

    def __getitem__(self, idx):
        if not 0 <= idx < len(self):
            raise IndexError(idx)
        s = self.samples[idx // self.per_sample]
        st = self.static(s.tile, s.scenario)
        open_ = st[0] == 0
        r, c, hgt, wid = 0, 0, *open_.shape
        if self.patch:
            (r, c), hgt, wid = self._corner(open_, idx), self.patch, self.patch
        lab = {}
        for v in VARS:
            with rasterio.open(out_path(self.root, s.tile, s.scenario, s.day, v, s.hour)) as f:
                if f.shape != open_.shape:
                    raise ValueError(f"{s}: label shape {f.shape} != inputs {open_.shape}")
                lab[v] = f.read(1, window=Window(c, r, wid, hgt)).astype(np.float32)[None]
        st = st[:, r:r + hgt, c:c + wid].copy()
        mask = (st[:1] == 0) & np.isfinite(lab["tmrt"]) & np.isfinite(lab["utci"]) & np.isfinite(lab["shadow"])
        weather = wx.weather_vector(self.table, s.day, s.hour)
        out = {"static": st, "shadow": np.nan_to_num(lab["shadow"]), "weather": weather,
               "tmrt": np.where(mask, lab["tmrt"], 0).astype(np.float32),
               "utci": np.where(mask, lab["utci"], 0).astype(np.float32), "mask": mask,
               "tile": s.tile, "scenario": s.scenario, "day": s.day, "hour": s.hour, "row": r, "col": c}
        return self.norm.apply(out) if self.norm else out


class Normaliser:
    """Mean/std of inputs and targets, fitted on the training cell only (AGENTS.md section 5)."""

    def __init__(self, stats):
        self.s = stats

    @classmethod
    def fit(cls, train, table, splits, root=config.SOLWEIG_ROOT, max_label_maps=400, seed=0):
        tiles, days = allowed("train", splits)
        for s in train:
            if s.tile not in tiles or s.day not in days:
                raise AssertionError(f"normalisation must use training data only, got {s}")
        if not train:
            raise ValueError("no training samples to fit on")
        ds = PatchDataset(train, table, root)
        acc = {k: [0.0, 0.0, 0] for k in STATIC_ALL + ["tmrt", "utci"]}

        def add(k, x):
            x = x.astype(np.float64)
            acc[k][0] += x.sum()
            acc[k][1] += (x ** 2).sum()
            acc[k][2] += x.size

        for tile, sc in sorted({(s.tile, s.scenario) for s in train}):
            for k, layer in zip(STATIC_ALL, ds.static(tile, sc)):
                add(k, layer)
        rng = np.random.default_rng(seed)
        pick = rng.choice(len(train), min(max_label_maps, len(train)), replace=False)
        for i in pick:
            item = ds[int(i)]
            for k in ("tmrt", "utci"):
                add(k, item[k][item["mask"]])
        ms = lambda a: (a[0] / a[2], max(np.sqrt(max(a[1] / a[2] - (a[0] / a[2]) ** 2, 0)), 1e-6))
        w = np.stack([wx.weather_vector(table, d, h) for d, h in sorted({(s.day, s.hour) for s in train})])
        return cls({"static": [list(map(float, ms(acc[k]))) for k in STATIC_ALL],
                    "weather": [[float(m), float(max(sd, 1e-6))] for m, sd in zip(w.mean(0), w.std(0))],
                    "tmrt": list(map(float, ms(acc["tmrt"]))), "utci": list(map(float, ms(acc["utci"]))),
                    "fit_tiles": sorted({s.tile for s in train}), "fit_days": sorted({s.day for s in train})})

    def apply(self, item):
        """Normalise inputs only; labels stay in deg C."""
        st, w = np.array(self.s["static"], np.float32), np.array(self.s["weather"], np.float32)
        item["static"] = (item["static"] - st[:, 0, None, None]) / st[:, 1, None, None]
        item["weather"] = (item["weather"] - w[:, 0]) / w[:, 1]
        return item

    def save(self, path):
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        Path(path).write_text(json.dumps(self.s, indent=1))

    @classmethod
    def load(cls, path, splits):
        n = cls(json.loads(Path(path).read_text()))
        tiles, days = allowed("train", splits)
        if not set(n.s["fit_tiles"]) <= tiles or not set(n.s["fit_days"]) <= days:
            raise AssertionError(f"{path} was fitted on data outside the current training split")
        return n


def schrodi_stack(static_raw):
    """16 raw channels for the Schrodi baseline. Land cover is DERIVED (2 = building, 1 = paved) and is a network
    input only: never pass it to SOLWEIG, whose codes differ (AGENTS.md section 4)."""
    d = dict(zip(STATIC, static_raw))
    d["dem"] = np.zeros_like(d["bldg_h"])
    d["land_cover"] = np.where(d["bldg_h"] > 0, 2, 1).astype(np.float32)
    return np.stack([d[k] for k in SCHRODI])
