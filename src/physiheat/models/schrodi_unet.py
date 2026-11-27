"""U-Net of Schrodi et al. 2023 (arXiv/NeurIPS), retrained on our Delhi data.

Input: their 16 spatial channels (from dataset.schrodi_stack) plus 9 temporal values broadcast to channels.
Widths are compact (base 32, four levels) so a run fits a 24 GB GPU slice in well under an hour.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


def _block(cin, cout):
    return nn.Sequential(
        nn.Conv2d(cin, cout, 3, padding=1, bias=False), nn.BatchNorm2d(cout), nn.ReLU(inplace=True),
        nn.Conv2d(cout, cout, 3, padding=1, bias=False), nn.BatchNorm2d(cout), nn.ReLU(inplace=True))


class SchrodiUNet(nn.Module):
    def __init__(self, spatial=16, temporal=9, base=32):
        super().__init__()
        c = base
        self.inc = _block(spatial + temporal, c)
        self.d1, self.d2, self.d3 = _block(c, 2 * c), _block(2 * c, 4 * c), _block(4 * c, 8 * c)
        self.pool = nn.MaxPool2d(2)
        self.up3, self.u3 = nn.ConvTranspose2d(8 * c, 4 * c, 2, 2), _block(8 * c, 4 * c)
        self.up2, self.u2 = nn.ConvTranspose2d(4 * c, 2 * c, 2, 2), _block(4 * c, 2 * c)
        self.up1, self.u1 = nn.ConvTranspose2d(2 * c, c, 2, 2), _block(2 * c, c)
        self.out = nn.Conv2d(c, 1, 1)

    def forward(self, spatial, temporal):
        h, w = spatial.shape[-2:]
        spatial = F.pad(spatial, (0, (-w) % 8, 0, (-h) % 8))
        t = temporal[:, :, None, None].expand(-1, -1, *spatial.shape[-2:])
        x = self.inc(torch.cat([spatial, t], 1))
        x1 = self.d1(self.pool(x))
        x2 = self.d2(self.pool(x1))
        x3 = self.d3(self.pool(x2))
        y = self.u3(torch.cat([self.up3(x3), x2], 1))
        y = self.u2(torch.cat([self.up2(y), x1], 1))
        y = self.u1(torch.cat([self.up1(y), x], 1))
        return self.out(y)[..., :h, :w]


def masked_l1(pred, true, mask):
    return (torch.abs(pred - true) * mask).sum() / mask.sum().clamp_min(1)
