"""Config 0: the Tmrt encoder-decoder of Schrodi et al. (NeurIPS 2023), ported line for line.

Source: github.com/lmb-freiburg/tree-planting, network.py ConvEncoderDecoder (MIT licence, (c) the authors).
It is the same network family as Briegel et al. (2023, 2024) HTC-NN U_Net/network.py (Zenodo 7974472).
What is identical: four weight-normed conv+BN+ReLU encoder stages (stride 2 after the first), the 9 weather
values through Linear + ReLU ADDED once at the bottleneck, three transposed-conv decoder stages with 1x1
projections over the skip concatenations, a final 3x3 conv, and the output de-standardised with the Tmrt
mean/std (`statistics`). Only the argparse `args` object became keyword arguments.

Input channel order (Schrodi TmrtDataset, --without_aveg, 16 channels):
  r.DEM, r.DSM.GB, r.DSM.V, r.LCC, r.WA, r.WH, svf, svfE, svfEveg, svfN, svfNveg, svfS, svfSveg, svfW, svfWveg, svfveg
Temporal order (utilities.TEMPORAL_KEYS): Ta, Wind, Wd, Kdown, rain, RH, press (kPa), ElevationAngle, AzimuthAngle,
passed RAW (not standardised), as in their code.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

# our weather.WEATHER_COLS -> their TEMPORAL_KEYS order
#   ours:   ta rh global_rad ws wd rain pressure sun_alt sun_az
#   theirs: Ta Wind Wd Kdown rain RH press ElevationAngle AzimuthAngle
TEMPORAL_FROM_OURS = [0, 3, 4, 2, 5, 1, 6, 7, 8]
PRESS_INDEX = 6                      # in their order; their training data stores pressure in kPa

# our static channel names -> their 16 spatial channels (r.WA before r.WH: they are glob-sorted)
SPATIAL_NAMES = ["dem", "dsm", "canopy_h", "land_cover", "wall_aspect", "wall_h",
                 "svf", "svf_east", "svf_veg_east", "svf_north", "svf_veg_north", "svf_south", "svf_veg_south",
                 "svf_west", "svf_veg_west", "svf_veg"]
# channels they standardise (utilities.STATISTICS); land cover and SVFs stay raw
STANDARDISED = {"dem", "dsm", "canopy_h", "wall_aspect", "wall_h"}


def _weight_norm(m):
    try:
        return nn.utils.parametrizations.weight_norm(m)
    except AttributeError:               # torch < 2.1
        return nn.utils.weight_norm(m)


def create_convolution(cin, cout, kernel_size, stride, layer, batch_norm=None, output_padding=None):
    kw = dict(padding=(kernel_size - 1) // 2, stride=stride)
    if output_padding:
        kw["output_padding"] = output_padding
    conv = _weight_norm(layer(cin, cout, kernel_size, **kw))
    if batch_norm is None:
        return conv
    return nn.Sequential(conv, batch_norm(cout), nn.ReLU(inplace=True))


class ConvEncoderDecoder(nn.Module):
    def __init__(self, input_channels=16, global_channels=9, dimension=64, output_channels=1, skip=(1, 2, 3)):
        super().__init__()
        d, k, self.skip = dimension, 3, set(skip)
        conv, tconv, bn = nn.Conv2d, nn.ConvTranspose2d, nn.BatchNorm2d
        self.encoder1 = create_convolution(input_channels, d, k, 1, conv, bn)
        self.encoder2 = create_convolution(d, 2 * d, k, 2, conv, bn)
        self.encoder3 = create_convolution(2 * d, 4 * d, k, 2, conv, bn)
        self.encoder4 = create_convolution(4 * d, 8 * d, k, 2, conv, bn)
        self.decoder1 = create_convolution(8 * d, 4 * d, k, 2, tconv, bn, output_padding=1)
        self.projection1 = create_convolution(8 * d, 4 * d, 1, 1, conv, bn)
        self.decoder2 = create_convolution(4 * d, 2 * d, k, 2, tconv, bn, output_padding=1)
        self.projection2 = create_convolution(4 * d, 2 * d, 1, 1, conv, bn)
        self.decoder3 = create_convolution(2 * d, d, k, 2, tconv, bn, output_padding=1)
        self.projection3 = create_convolution(2 * d, d, 1, 1, conv, bn)
        self.restoration = create_convolution(d, output_channels, k, 1, conv, None)
        self.fc = nn.Linear(global_channels, 8 * d) if global_channels > 0 else None

    def forward(self, x, z=None, statistics=None):
        # their training crops are 256 px; whole 500 px tiles need padding to a multiple of 8
        h, w = x.shape[-2:]
        x = F.pad(x, (0, (-w) % 8, 0, (-h) % 8), mode="replicate")
        x_e1 = self.encoder1(x)
        x_e2 = self.encoder2(x_e1)
        x_e3 = self.encoder3(x_e2)
        x_e4 = self.encoder4(x_e3)
        if z is not None and self.fc is not None:
            x_e4 = x_e4 + F.relu(self.fc(z)).unsqueeze(-1).unsqueeze(-1)
        x_d1 = self.decoder1(x_e4)
        if 1 in self.skip:
            x_d1 = self.projection1(torch.cat([x_d1, x_e3], dim=1))
        x_d2 = self.decoder2(x_d1)
        if 2 in self.skip:
            x_d2 = self.projection2(torch.cat([x_d2, x_e2], dim=1))
        x_d3 = self.decoder3(x_d2)
        if 3 in self.skip:
            x_d3 = self.projection3(torch.cat([x_d3, x_e1], dim=1))
        out = self.restoration(x_d3)[..., :h, :w]
        if statistics is not None:
            mean, std = statistics
            out = out * std + mean
        return out


def temporal_from_ours(w_raw):
    """(B, 9) raw weather in our WEATHER_COLS order -> their order and units (pressure hPa -> kPa)."""
    z = w_raw[:, TEMPORAL_FROM_OURS].clone()
    z[:, PRESS_INDEX] = z[:, PRESS_INDEX] / 10.0
    return z
