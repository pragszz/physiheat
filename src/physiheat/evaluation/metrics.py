"""Masked error metrics shared by every model (AGENTS.md section 5).

Predictions and labels are deg C. Building pixels are excluded by the mask the dataset builder returns, so a
metric is only ever computed on open ground with a finite label.
"""
import math

import numpy as np

TMERT_CAP = 80.0  # SOLWEIG's Tmrt appears capped at exactly 80 C (AGENTS.md section 8)


class Accumulator:
    """Sums error moments over maps so a cell can be scored without keeping every prediction in memory."""

    def __init__(self):
        self.n = 0
        self.sae = self.sse = self.sp = self.sy = self.syy = 0.0

    def update(self, pred, true, mask):
        p = np.asarray(pred, dtype=np.float64)[mask]
        t = np.asarray(true, dtype=np.float64)[mask]
        if p.size == 0:
            return self
        self.n += p.size
        self.sae += float(np.abs(p - t).sum())
        self.sse += float(((p - t) ** 2).sum())
        self.sp += float(p.sum())
        self.sy += float(t.sum())
        self.syy += float((t ** 2).sum())
        return self

    def result(self):
        if not self.n:
            return {"n": 0, "mae": None, "rmse": None, "bias": None, "r2": None}
        mean_t = self.sy / self.n
        sst = self.syy - self.sy ** 2 / self.n
        return {"n": self.n, "mae": self.sae / self.n, "rmse": math.sqrt(self.sse / self.n),
                "bias": (self.sp - self.sy) / self.n, "r2": 1.0 - self.sse / sst if sst > 1e-12 else None}


def metrics(pred, true, mask=None):
    """MAE, RMSE, bias and R2 in deg C on the pixels selected by `mask` (all pixels if None)."""
    if mask is None:
        mask = np.ones(np.shape(true), bool)
    return Accumulator().update(pred, true, mask).result()


def tmrt_cap_mask(tmrt, cap=TMERT_CAP):
    """True on pixels the cap did not touch, for the with/without-capped-pixels comparison (AGENTS.md section 8)."""
    return np.asarray(tmrt) < cap


def sunlit_shade_masks(shadow, sunlit=0.9, shade=0.1):
    """Masks for the sunlit vs shaded breakdown. Shadow maps are 1 = sunlit, 0 = shaded."""
    s = np.asarray(shadow)
    return s >= sunlit, s <= shade
