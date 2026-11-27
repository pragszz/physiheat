"""Sunlit/shaded two-state prior for the physics-guided U-Net (AGENTS.md section 4).

The prior is a linear two-state estimate calibrated on the training cell only:
  Tmrt_prior = Ta + shadow * k_sun * (global_rad / 1000) + (1 - shadow) * k_shade
The network learns the residual to this estimate. The torch formula lives in PhysiHeatUNet.forward.
"""
import numpy as np

from ..data.dataset import PatchDataset


def coefficients(samples, table, root, target="tmrt", max_maps=200, seed=0):
    """Fit k_sun and k_shade on at most `max_maps` training maps; labels are deg C."""
    if not samples:
        raise ValueError("no training samples to fit the prior on")
    ds = PatchDataset(samples, table, root)
    pick = np.random.default_rng(seed).choice(len(ds), min(max_maps, len(ds)), replace=False)
    num_sun = den_sun = num_shade = den_shade = 0.0
    for i in pick:
        x = ds[int(i)]
        m, sh = x["mask"][0], x["shadow"][0]
        ta, rad = float(x["weather"][0]), float(x["weather"][2]) / 1000.0
        sun, shade = m & (sh > 0.9), m & (sh < 0.1)
        if sun.any():
            num_sun += float((x[target][0][sun] - ta).sum())
            den_sun += rad * int(sun.sum())
        if shade.any():
            num_shade += float((x[target][0][shade] - ta).sum())
            den_shade += float(shade.sum())
    return {"k_sun": float(num_sun / den_sun) if den_sun > 0 else 15.0,
            "k_shade": float(num_shade / den_shade) if den_shade > 0 else 0.0,
            "target": target, "maps_fitted": int(len(pick))}
