"""Checks the masked metrics on hand-computed values, so every model reports the same numbers."""
import numpy as np

from physiheat.evaluation import metrics as M


def test_exact_prediction():
    t = np.array([[10.0, 20.0], [30.0, 40.0]], np.float32)
    m = M.metrics(t, t)
    assert m["n"] == 4 and m["mae"] == 0 and m["rmse"] == 0 and m["r2"] == 1 and m["bias"] == 0


def test_known_values_and_mask():
    true, pred = np.array([1.0, 2.0, 3.0]), np.array([1.0, 2.0, 4.0])
    m = M.metrics(pred, true)
    assert abs(m["mae"] - 1 / 3) < 1e-12 and abs(m["rmse"] - (1 / 3) ** 0.5) < 1e-12
    assert abs(m["r2"] - 0.5) < 1e-12 and m["bias"] > 0
    far = M.metrics(np.array([100.0, 2.0, 4.0]), true, np.array([False, True, True]))
    assert far["n"] == 2 and abs(far["mae"] - 0.5) < 1e-12     # masked-out outlier has no effect


def test_accumulator_matches_one_shot():
    rng = np.random.default_rng(0)
    a, b = rng.normal(50, 10, (3, 40, 40)).astype(np.float32), rng.normal(50, 10, (3, 40, 40)).astype(np.float32)
    mask = rng.random((3, 40, 40)) > 0.5
    one = M.metrics(b, a, mask)
    acc = M.Accumulator()
    for i in range(3):
        acc.update(b[i], a[i], mask[i])
    for k in ("mae", "rmse", "bias", "r2"):
        assert abs(one[k] - acc.result()[k]) < 1e-9


def test_empty_mask_returns_none():
    m = M.metrics(np.zeros((4, 4)), np.zeros((4, 4)), np.zeros((4, 4), bool))
    assert m["n"] == 0 and m["mae"] is None and m["r2"] is None


def test_constant_truth_has_no_r2():
    assert M.metrics(np.full(4, 2.0), np.full(4, 1.0))["r2"] is None


def test_cap_mask_excludes_exactly_80():
    mask = M.tmrt_cap_mask(np.array([79.99, 80.0, 80.5]))
    assert mask.tolist() == [True, False, False]


def test_sunlit_shade_masks():
    sun, shade = M.sunlit_shade_masks(np.array([1.0, 0.95, 0.5, 0.05, 0.0]))
    assert sun.tolist() == [True, True, False, False, False]
    assert shade.tolist() == [False, False, False, True, True]
