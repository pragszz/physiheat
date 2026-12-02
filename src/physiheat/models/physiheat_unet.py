"""Our U-Net family for the Stage 1 configuration ladder (docs/stage1_freiburg_guide.md, configs/model_ladder.yaml).

Every option can be switched on or off independently, so each rung of the ladder adds exactly one idea:
  C1  attention=True, coordconv=True          Attention U-Net: CBAM on every block + attention gates on skips,
                                              plus x/y coordinate channels (CoordConv)
      weather_bottleneck=True                 weather added once at the bottleneck, like the baseline
  C2  film=True                               weather through FiLM at every encoder/decoder scale (GSM-UTCI idea)
  C3  transformer=2                           multi-head self-attention layers at the 1/8-resolution bottleneck
  C4  shadow channel + residual=True          physics-guided: SOLWEIG-free shadow geometry as input, and the
      + composite_loss()                      network predicts the residual from a sunlit/shaded prior; Huber +
                                              shadow-edge gradient loss + heat-tail weighting
The original options (film, residual, shadow ablations) behave exactly as before.
"""
import math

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


class CBAM(nn.Module):
    """Convolutional Block Attention Module (Woo et al. 2018): channel then spatial re-weighting."""

    def __init__(self, ch, reduction=8, kernel=7):
        super().__init__()
        hid = max(ch // reduction, 4)
        self.mlp = nn.Sequential(nn.Conv2d(ch, hid, 1), nn.ReLU(inplace=True), nn.Conv2d(hid, ch, 1))
        self.spatial = nn.Conv2d(2, 1, kernel, padding=kernel // 2)

    def forward(self, x):
        ca = torch.sigmoid(self.mlp(F.adaptive_avg_pool2d(x, 1)) + self.mlp(F.adaptive_max_pool2d(x, 1)))
        x = x * ca
        sa = torch.sigmoid(self.spatial(torch.cat([x.mean(1, keepdim=True), x.amax(1, keepdim=True)], 1)))
        return x * sa


class AttentionGate(nn.Module):
    """Additive attention gate on a skip connection (Oktay et al. 2018, Attention U-Net)."""

    def __init__(self, ch_skip, ch_gate, ch_mid):
        super().__init__()
        self.wx = nn.Conv2d(ch_skip, ch_mid, 1, bias=False)
        self.wg = nn.Conv2d(ch_gate, ch_mid, 1)
        self.psi = nn.Conv2d(ch_mid, 1, 1)

    def forward(self, skip, gate):
        return skip * torch.sigmoid(self.psi(F.relu(self.wx(skip) + self.wg(gate))))


def _pos_2d(h, w, dim, device):
    """Fixed 2-D sine/cosine position code (works for any tile size, so whole-tile evaluation is possible)."""
    d = dim // 4
    freq = torch.exp(torch.arange(d, device=device, dtype=torch.float32) * (-math.log(10000.0) / max(d, 1)))
    ys = torch.arange(h, device=device, dtype=torch.float32)[:, None] * freq
    xs = torch.arange(w, device=device, dtype=torch.float32)[:, None] * freq
    pe = torch.cat([torch.sin(ys)[:, None].expand(h, w, d), torch.cos(ys)[:, None].expand(h, w, d),
                    torch.sin(xs)[None].expand(h, w, d), torch.cos(xs)[None].expand(h, w, d)], -1)
    return F.pad(pe, (0, dim - 4 * d)).reshape(h * w, dim)


class TransformerBottleneck(nn.Module):
    """Self-attention over every 8 x 8 m cell of the tile, so a shadow can be related to a building far away."""

    def __init__(self, ch, layers=2, heads=4):
        super().__init__()
        layer = nn.TransformerEncoderLayer(ch, heads, dim_feedforward=2 * ch, dropout=0.0, batch_first=True,
                                           norm_first=True)
        try:
            self.enc = nn.TransformerEncoder(layer, layers, enable_nested_tensor=False)
        except TypeError:                   # torch < 1.12 has no enable_nested_tensor (and no nested tensors)
            self.enc = nn.TransformerEncoder(layer, layers)

    def forward(self, x):
        b, c, h, w = x.shape
        t = x.flatten(2).transpose(1, 2) + _pos_2d(h, w, c, x.device)
        return x + self.enc(t).transpose(1, 2).reshape(b, c, h, w)


class PhysiHeatUNet(nn.Module):
    def __init__(self, spatial=15, temporal=9, base=32, film=True, residual=False, k_sun=15.0, k_shade=0.0,
                 weather_mean=None, weather_std=None, attention=False, coordconv=False, transformer=0,
                 weather_bottleneck=False, heads=4):
        super().__init__()
        c, self.film, self.residual = base, film, residual
        self.attention, self.coordconv, self.weather_bottleneck = attention, coordconv, weather_bottleneck
        self.k_sun, self.k_shade = float(k_sun), float(k_shade)
        self.register_buffer("weather_mean", torch.as_tensor(
            weather_mean if weather_mean is not None else [0.0] * temporal, dtype=torch.float32))
        self.register_buffer("weather_std", torch.as_tensor(
            weather_std if weather_std is not None else [1.0] * temporal, dtype=torch.float32))
        cin = spatial + (2 if coordconv else 0)
        self.inc = _block(cin, c)
        self.d1, self.d2, self.d3 = _block(c, 2 * c), _block(2 * c, 4 * c), _block(4 * c, 8 * c)
        self.pool = nn.MaxPool2d(2)
        self.up3, self.u3 = nn.ConvTranspose2d(8 * c, 4 * c, 2, 2), _block(8 * c, 4 * c)
        self.up2, self.u2 = nn.ConvTranspose2d(4 * c, 2 * c, 2, 2), _block(4 * c, 2 * c)
        self.up1, self.u1 = nn.ConvTranspose2d(2 * c, c, 2, 2), _block(2 * c, c)
        self.out = nn.Conv2d(c, 1, 1)
        if residual:
            nn.init.zeros_(self.out.weight)
            nn.init.zeros_(self.out.bias)   # residual starts at 0: initial prediction = physics prior
        widths = (c, 2 * c, 4 * c, 8 * c, 4 * c, 2 * c, c)
        if film:
            self.films = nn.ModuleList([FiLM(temporal, ch) for ch in widths])
        if weather_bottleneck:              # baseline-style weather injection (C1); FiLM replaces it from C2 on
            self.wfc = nn.Linear(temporal, 8 * c)
        if attention:
            self.cbams = nn.ModuleList([CBAM(ch) for ch in widths])
            self.gates = nn.ModuleList([AttentionGate(4 * c, 4 * c, 2 * c), AttentionGate(2 * c, 2 * c, c),
                                        AttentionGate(c, c, max(c // 2, 4))])
        self.bottleneck = TransformerBottleneck(8 * c, transformer, heads) if transformer else None

    def _std_w(self, w):
        return (w - self.weather_mean) / self.weather_std

    def _f(self, i, x, w):
        x = self.films[i](x, self._std_w(w)) if self.film else x
        return self.cbams[i](x) if self.attention else x

    def _skip(self, i, skip, up):
        return self.gates[i](skip, up) if self.attention else skip

    def prior(self, weather, shadow):
        ta, rad = weather[:, 0], weather[:, 2] / 1000.0
        return ta[:, None, None, None] + shadow * (self.k_sun * rad)[:, None, None, None] + (1 - shadow) * self.k_shade

    def forward(self, spatial, weather, shadow):
        """spatial: (B,C,H,W) static [+ land cover] [+ shadow], weather: (B,9) raw units, shadow: (B,1,H,W)."""
        h, w = spatial.shape[-2:]
        spatial = F.pad(spatial, (0, (-w) % 8, 0, (-h) % 8))
        if self.coordconv:
            b, _, hh, ww = spatial.shape
            yy = torch.linspace(-1, 1, hh, device=spatial.device)[None, None, :, None].expand(b, 1, hh, ww)
            xx = torch.linspace(-1, 1, ww, device=spatial.device)[None, None, None, :].expand(b, 1, hh, ww)
            spatial = torch.cat([spatial, yy, xx], 1)
        x = self._f(0, self.inc(spatial), weather)
        x1 = self._f(1, self.d1(self.pool(x)), weather)
        x2 = self._f(2, self.d2(self.pool(x1)), weather)
        x3 = self.d3(self.pool(x2))
        if self.weather_bottleneck:
            x3 = x3 + F.relu(self.wfc(self._std_w(weather)))[:, :, None, None]
        if self.bottleneck is not None:
            x3 = self.bottleneck(x3)
        x3 = self._f(3, x3, weather)
        u = self.up3(x3)
        y = self._f(4, self.u3(torch.cat([u, self._skip(0, x2, u)], 1)), weather)
        u = self.up2(y)
        y = self._f(5, self.u2(torch.cat([u, self._skip(1, x1, u)], 1)), weather)
        u = self.up1(y)
        y = self._f(6, self.u1(torch.cat([u, self._skip(2, x, u)], 1)), weather)
        y = self.out(y)[..., :h, :w]
        return y + self.prior(weather, shadow) if self.residual else y


def masked_l1(pred, true, mask):
    return (torch.abs(pred - true) * mask).sum() / mask.sum().clamp_min(1)


def composite_loss(pred, true, mask, shadow, delta=1.0, w_grad=0.5, w_edge=4.0, hot=None, w_hot=0.5):
    """C4 loss: Huber + shadow-edge-weighted gradient matching + extra weight on the heat tail (all masked, deg C).

    The gradient term compares horizontal/vertical differences of prediction and label where both pixels are
    valid; differences that straddle a shadow edge count (1 + w_edge) times, so sun/shade boundaries stay sharp.
    """
    m = mask
    hub = (F.smooth_l1_loss(pred, true, reduction="none", beta=delta) * m).sum() / m.sum().clamp_min(1)
    loss = hub
    if w_grad:
        g = 0.0
        for dim in (-1, -2):
            dp, dt = torch.diff(pred, dim=dim), torch.diff(true, dim=dim)
            vm = torch.minimum(m.narrow(dim, 0, m.shape[dim] - 1), m.narrow(dim, 1, m.shape[dim] - 1))
            edge = (torch.diff(shadow, dim=dim).abs() > 0.5).float()
            wgt = vm * (1 + w_edge * edge)
            g = g + (torch.abs(dp - dt) * wgt).sum() / wgt.sum().clamp_min(1)
        loss = loss + w_grad * g
    if hot is not None and w_hot:
        hm = m * (true >= hot).float()
        if hm.sum() > 0:
            loss = loss + w_hot * (torch.abs(pred - true) * hm).sum() / hm.sum()
    return loss
