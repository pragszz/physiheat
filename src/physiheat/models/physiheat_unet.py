"""Physics-guided U-Net (AGENTS.md section 4): shadow as an input channel, weather through FiLM, optional
residual on a two-state physics prior. Ablate each with --no-shadow / --no-film / --no-residual.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


def _block(cin, cout):
    return nn.Sequential(
        nn.Conv2d(cin, cout, 3, padding=1, bias=False), nn.BatchNorm2d(cout), nn.ReLU(inplace=True),
        nn.Conv2d(cout, cout, 3, padding=1, bias=False), nn.BatchNorm2d(cout), nn.ReLU(inplace=True))


class FiLM(nn.Module):
    def __init__(self, cond, ch):
        super().__init__()
        self.fc = nn.Linear(cond, 2 * ch)
        nn.init.zeros_(self.fc.weight)
        nn.init.zeros_(self.fc.bias)        # start as identity: x * (1 + 0) + 0

    def forward(self, x, w):
        g, b = self.fc(w).chunk(2, 1)
        return x * (1 + g[:, :, None, None]) + b[:, :, None, None]


class PhysiHeatUNet(nn.Module):
    def __init__(self, spatial=15, temporal=9, base=32, film=True, residual=False, k_sun=15.0, k_shade=0.0,
                 weather_mean=None, weather_std=None):
        super().__init__()
        c, self.film, self.residual = base, film, residual
        self.k_sun, self.k_shade = float(k_sun), float(k_shade)
        self.register_buffer("weather_mean", torch.as_tensor(
            weather_mean if weather_mean is not None else [0.0] * temporal, dtype=torch.float32))
        self.register_buffer("weather_std", torch.as_tensor(
            weather_std if weather_std is not None else [1.0] * temporal, dtype=torch.float32))
        self.inc = _block(spatial, c)
        self.d1, self.d2, self.d3 = _block(c, 2 * c), _block(2 * c, 4 * c), _block(4 * c, 8 * c)
        self.pool = nn.MaxPool2d(2)
        self.up3, self.u3 = nn.ConvTranspose2d(8 * c, 4 * c, 2, 2), _block(8 * c, 4 * c)
        self.up2, self.u2 = nn.ConvTranspose2d(4 * c, 2 * c, 2, 2), _block(4 * c, 2 * c)
        self.up1, self.u1 = nn.ConvTranspose2d(2 * c, c, 2, 2), _block(2 * c, c)
        self.out = nn.Conv2d(c, 1, 1)
        if residual:
            nn.init.zeros_(self.out.weight)
            nn.init.zeros_(self.out.bias)   # residual starts at 0: initial prediction = physics prior
        if film:
            self.films = nn.ModuleList([FiLM(temporal, ch) for ch in (c, 2 * c, 4 * c, 8 * c, 4 * c, 2 * c, c)])

    def _f(self, i, x, w):
        return self.films[i](x, (w - self.weather_mean) / self.weather_std) if self.film else x

    def prior(self, weather, shadow):
        ta, rad = weather[:, 0], weather[:, 2] / 1000.0
        return ta[:, None, None, None] + shadow * (self.k_sun * rad)[:, None, None, None] + (1 - shadow) * self.k_shade

    def forward(self, spatial, weather, shadow):
        """spatial: (B,C,H,W) static [+ shadow], weather: (B,9), shadow: (B,1,H,W) for the prior."""
        h, w = spatial.shape[-2:]
        spatial = F.pad(spatial, (0, (-w) % 8, 0, (-h) % 8))
        x = self._f(0, self.inc(spatial), weather)
        x1 = self._f(1, self.d1(self.pool(x)), weather)
        x2 = self._f(2, self.d2(self.pool(x1)), weather)
        x3 = self._f(3, self.d3(self.pool(x2)), weather)
        y = self._f(4, self.u3(torch.cat([self.up3(x3), x2], 1)), weather)
        y = self._f(5, self.u2(torch.cat([self.up2(y), x1], 1)), weather)
        y = self._f(6, self.u1(torch.cat([self.up1(y), x], 1)), weather)
        y = self.out(y)[..., :h, :w]
        return y + self.prior(weather, shadow) if self.residual else y


def masked_l1(pred, true, mask):
    return (torch.abs(pred - true) * mask).sum() / mask.sum().clamp_min(1)
