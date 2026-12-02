"""Per-pixel LightGBM baseline (AGENTS.md section 4).

One row per open-ground pixel: 14 static layers (building/canopy height, walls, 10 SVF maps), the hour's shadow,
and 9 weather values. Two boosters, one for Tmrt and one for UTCI, trained with LightGBM's native API so that
scikit-learn is not needed.
"""
from pathlib import Path

import numpy as np

from ..data.dataset import PatchDataset
from ..physics.solweig_runner import STATIC_ALL as STATIC   # Freiburg adds dem, dsm, land_cover
from ..physics.weather import WEATHER_COLS

FEATURES = list(STATIC) + ["shadow"] + list(WEATHER_COLS)
TARGETS = ("tmrt", "utci")
DEFAULT_PARAMS = {"objective": "l1", "num_leaves": 63, "learning_rate": 0.05, "verbose": -1, "seed": 0}


def design_rows(item, rng=None, n_pixels=None):
    """Design matrix rows for one map: every open pixel, or a random subset of `n_pixels`."""
    st, shadow, w = item["static"], item["shadow"].reshape(-1), item["weather"]
    idx = np.flatnonzero(item["mask"][0])
    if n_pixels is not None and n_pixels < idx.size:
        idx = rng.choice(idx, n_pixels, replace=False)
    x = np.empty((idx.size, len(FEATURES)), np.float32)
    x[:, :len(STATIC)] = st.reshape(len(STATIC), -1)[:, idx].T
    x[:, len(STATIC)] = shadow[idx]
    x[:, len(STATIC) + 1:] = w
    return x, {k: item[k].reshape(-1)[idx] for k in TARGETS}


def fit(samples, table, root, target, n_pixels=500, num_boost_round=400, seed=0, params=None):
    import lightgbm as lgb
    if target not in TARGETS:
        raise ValueError(f"target must be one of {TARGETS}")
    rng = np.random.default_rng(seed)
    ds = PatchDataset(samples, table, root)
    xs, ys = [], []
    for i in range(len(ds)):
        x, y = design_rows(ds[i], rng, n_pixels)
        xs.append(x)
        ys.append(y[target])
    x, y = np.concatenate(xs), np.concatenate(ys)
    booster = lgb.train({**DEFAULT_PARAMS, "seed": seed, **(params or {})},
                        lgb.Dataset(x, label=y, feature_name=FEATURES), num_boost_round=num_boost_round)
    booster.n_train_rows, booster.n_train_maps = int(x.shape[0]), len(xs)
    return booster


def predict_map(booster, item, chunk=1_000_000):
    """Full-tile prediction (deg C), NaN on building/shaded-from-label pixels, in chunks to keep memory flat."""
    x, _ = design_rows(item)
    open_ = item["mask"][0]
    out = np.full(open_.shape, np.nan, np.float32)
    p = np.empty(x.shape[0], np.float32)
    for i in range(0, x.shape[0], chunk):
        p[i:i + chunk] = booster.predict(x[i:i + chunk])
    out[open_] = p
    return out


def save(booster, path):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    booster.save_model(str(path))


def load(path):
    import lightgbm as lgb
    return lgb.Booster(model_file=str(path))
