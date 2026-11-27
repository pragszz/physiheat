"""Leakage, alignment, masking and time-convention checks on a tiny synthetic dataset (no real data needed)."""
import copy
import importlib.util
import math

import numpy as np
import pandas as pd
import pytest
import rasterio
from rasterio.transform import from_origin

from physiheat import config
from physiheat.data import dataset as D
from physiheat.physics import weather as wx
from physiheat.physics.solweig_runner import STATIC, VARS, check_shade, out_path

N = 32
SPLITS = {"tiles": {"train": ["a", "b"], "val": ["c"], "test": ["d"]},
          "days": {"train": ["2024-04-02", "2024-04-07"], "val": ["2024-04-10"], "test": ["2024-05-28"],
                   "buffer_excluded": ["2024-05-27"], "hours_ist": [12, 13]}}
DAYS = ["2024-04-02", "2024-04-07", "2024-04-10", "2024-05-27", "2024-05-28"]


def write(path, arr):
    path.parent.mkdir(parents=True, exist_ok=True)
    with rasterio.open(path, "w", driver="GTiff", height=N, width=N, count=1, dtype="float32", crs="EPSG:32643",
                       transform=from_origin(714000, 3168000, 2, 2)) as f:
        f.write(arr.astype("float32"), 1)


@pytest.fixture
def root(tmp_path):
    """Every tile x every day exists on disk, so only the split logic can keep held-out data out."""
    rr, cc = np.mgrid[0:N, 0:N]
    for tile in "abcd":
        for sc in ("baseline", "trees_01"):
            lay = {k: np.zeros((N, N), np.float32) for k in STATIC}
            lay["bldg_h"][:8, :8] = 10
            lay["svf"] = (rr * 100 + cc).astype(np.float32)              # encodes position
            if tile == "d":
                lay["wall_h"][:] = 1e6                                    # poison: must not affect train statistics
            (tmp_path / tile / sc).mkdir(parents=True)
            np.savez_compressed(tmp_path / tile / sc / "static.npz", **lay)
            for day in DAYS:
                for h in (12, 13):
                    base = {"tmrt": (rr * 100 + cc).astype(np.float32), "utci": np.full((N, N), 30.0), "shadow": np.ones((N, N))}
                    if day == "2024-05-28":
                        base["utci"] = np.full((N, N), 1e6)               # poison
                    for v in VARS:
                        write(out_path(tmp_path, tile, sc, day, v, h), base[v])
    return tmp_path


@pytest.fixture
def table():
    t = pd.DataFrame({"time_ist": [pd.Timestamp(f"{d} {h}:00") for d in DAYS for h in (12, 13)]})
    for i, c in enumerate(wx.WEATHER_COLS):
        t[c] = np.arange(len(t)) + 10.0 * i
    return t


def test_cells_use_only_their_tiles_and_days(root):
    expected = {"train": ("train", "train"), "val": ("val", "val"), "test": ("test", "test"),
                "test_space": ("test", "train"), "test_time": ("train", "test")}    # written out on purpose
    assert set(config.CELLS) == set(expected)
    for cell, (tg, dg) in expected.items():
        samples, missing = D.build_index(cell, SPLITS, root)
        assert samples and not missing
        assert {s.tile for s in samples} == set(SPLITS["tiles"][tg])
        assert {s.day for s in samples} == set(SPLITS["days"][dg])
        assert "2024-05-27" not in {s.day for s in samples}
    base, _ = D.build_index("train", SPLITS, root, scenarios=["baseline"])
    assert {s.scenario for s in base} == {"baseline"}


def test_leak_guard_fires(root):
    train, _ = D.build_index("train", SPLITS, root)
    test, _ = D.build_index("test", SPLITS, root)
    D.assert_no_leak(train, test, SPLITS)
    for bad in (D.Sample("d", "baseline", "2024-04-02", 12), D.Sample("a", "trees_01", "2024-05-28", 12),
                D.Sample("a", "baseline", "2024-05-27", 12)):
        with pytest.raises(AssertionError):
            D.assert_no_leak(train + [bad], test, SPLITS)


@pytest.mark.parametrize("group,key,value", [("tiles", "train", "d"), ("days", "val", "2024-05-28"),
                                             ("days", "train", "2024-05-27"), ("tiles", "train", "a")])
def test_bad_splits_are_rejected(group, key, value):
    s = copy.deepcopy(SPLITS)
    s[group][key].append(value)
    with pytest.raises(ValueError):
        config.validate_splits(s)


def test_real_split_is_valid_and_covers_every_tile():
    s = config.load_splits()
    assert sorted(sum((s["tiles"][k] for k in ("train", "val", "test")), [])) == sorted(config.load_tiles())


def test_incomplete_days_are_reported_not_used(root):
    out_path(root, "a", "baseline", "2024-04-02", "utci", 13).unlink()
    samples, missing = D.build_index("train", SPLITS, root)
    assert ("a", "2024-04-02") in missing
    assert not any(s.tile == "a" and s.day == "2024-04-02" and s.scenario == "baseline" for s in samples)


def test_patches_are_aligned_masked_and_reproducible(root, table):
    train, _ = D.build_index("train", SPLITS, root)
    ds = D.PatchDataset(train, table, root, patch=16, per_sample=3, seed=1)
    assert len(ds) == 3 * len(train)
    svf = STATIC.index("svf")
    for i in range(len(ds)):
        x = ds[i]
        m = x["mask"][0]
        assert x["static"].shape == (len(STATIC), 16, 16) and x["tmrt"].shape == (1, 16, 16)
        assert (x["tmrt"][0][m] == x["static"][svf][m]).all()             # label and input come from the same place
        assert x["static"][svf][0, 0] == x["row"] * 100 + x["col"]
        assert not m[x["static"][0] > 0].any()                            # no building pixels
        assert (x["tmrt"][0][~m] == 0).all()
    again = D.PatchDataset(train, table, root, patch=16, per_sample=3, seed=1)
    pos = lambda d: [(d[i]["row"], d[i]["col"]) for i in range(len(d))]
    first = pos(ds)
    assert first == pos(again)
    ds.set_epoch(1)
    assert first != pos(ds)
    assert D.PatchDataset(train, table, root)[0]["static"].shape[1:] == (N, N)


def test_non_finite_labels_are_masked(root, table):
    bad = np.full((N, N), 30.0)
    bad[20, 20] = np.nan
    write(out_path(root, "a", "baseline", "2024-04-02", "utci", 12), bad)
    x = D.PatchDataset([D.Sample("a", "baseline", "2024-04-02", 12)], table, root)[0]
    assert not x["mask"][0, 20, 20] and x["mask"][0, 21, 21] and np.isfinite(x["utci"]).all()


def test_normalisation_uses_training_data_only(root, table, tmp_path):
    train, _ = D.build_index("train", SPLITS, root)
    test, _ = D.build_index("test", SPLITS, root)
    n = D.Normaliser.fit(train, table, SPLITS, root)
    assert n.s["static"][STATIC.index("wall_h")][0] == 0                   # test tile is poisoned with 1e6
    assert abs(n.s["utci"][0] - 30) < 1e-6                                 # test day is poisoned with 1e6
    with pytest.raises(AssertionError):
        D.Normaliser.fit(train + test, table, SPLITS, root)
    n.save(tmp_path / "norm.json")
    assert D.Normaliser.load(tmp_path / "norm.json", SPLITS).s == n.s
    other = copy.deepcopy(SPLITS)
    other["tiles"]["train"], other["tiles"]["test"] = ["a"], ["d", "b"]
    with pytest.raises(AssertionError):
        D.Normaliser.load(tmp_path / "norm.json", other)
    x = D.PatchDataset(train, table, root, norm=n)[0]
    raw = D.PatchDataset(train, table, root)[0]
    assert (x["tmrt"] == raw["tmrt"]).all() and not np.allclose(x["weather"], raw["weather"])


def test_schrodi_stack(root, table):
    raw = D.PatchDataset([D.Sample("a", "baseline", "2024-04-02", 12)], table, root)[0]["static"]
    s = D.schrodi_stack(raw)
    assert s.shape == (16, N, N) and (s[0] == 0).all()
    assert (s[2] == raw[STATIC.index("canopy_h")]).all()
    assert (s[3][raw[0] > 0] == 2).all() and (s[3][raw[0] == 0] == 1).all()


def noaa(t):
    """Independent solar position (NOAA formulas), IST, Delhi. Returns altitude, azimuth in degrees."""
    u = t - pd.Timedelta(hours=config.UTC_OFFSET)
    h = u.hour + u.minute / 60
    jd = (367 * u.year - int(7 * (u.year + int((u.month + 9) / 12)) / 4) + int(275 * u.month / 9) + u.day
          + 1721013.5 + h / 24)
    c = (jd - 2451545) / 36525
    m = math.radians(357.52911 + 35999.05029 * c)
    lam = math.radians(280.46646 + 36000.76983 * c + 1.914602 * math.sin(m) + 0.019993 * math.sin(2 * m) - 0.00569)
    eps = math.radians(23.439291)
    dec, ra = math.asin(math.sin(eps) * math.sin(lam)), math.atan2(math.cos(eps) * math.sin(lam), math.cos(lam))
    ha = math.radians(280.46061837 + 360.98564736629 * (jd - 2451545) + config.LON) - ra
    la = math.radians(config.LAT)
    alt = math.asin(math.sin(la) * math.sin(dec) + math.cos(la) * math.cos(dec) * math.cos(ha))
    az = math.degrees(math.atan2(math.sin(ha), math.cos(ha) * math.sin(la) - math.tan(dec) * math.cos(la))) + 180
    return math.degrees(alt), az % 360


@pytest.mark.skipif(importlib.util.find_spec("solweig") is None,
                    reason="uses SOLWEIG's own sun model; the training cluster runs solweig-free")
def test_solweig_sun_matches_the_mid_hour_stamp():
    """Guards the 30-minute sun error: solweig.Weather stamps are interval ENDS, our rows are interval MIDDLES."""
    times = [pd.Timestamp(f"2024-05-28 {h:02d}:00") for h in (7, 9, 13, 15, 18)]
    rows = pd.DataFrame({"time_ist": times, "ta": 40.0, "rh": 20.0, "global_rad": 500.0, "ws": 2.0, "pressure": 980.0})
    for w, t in zip(wx.to_solweig(rows), times):
        w.compute_derived(wx.location())
        alt, az = noaa(t)
        assert abs(w.sun_altitude - alt) < 0.5 and abs(w.sun_azimuth - az) < 1.5
    alt, az = wx.sun_angles(times)
    assert all(abs(a - noaa(t)[0]) < 0.5 and abs(z - noaa(t)[1]) < 1.5 for a, z, t in zip(alt, az, times))


def test_shade_check_fires():
    canopy = np.full((20, 20), 8.0)
    check_shade(np.zeros((20, 20)), canopy)
    with pytest.raises(AssertionError):
        check_shade(np.ones((20, 20)), canopy)


def test_shade_check_allows_leaf_off_transmissivity():
    """Before ~6 April SOLWEIG treats canopy as leafless (transmissivity 0.5), so ~0.5 shadow under trees is correct."""
    check_shade(np.full((20, 20), 0.6), np.full((20, 20), 8.0))
