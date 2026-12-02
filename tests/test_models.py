"""Torch checks for the two U-Nets: shapes, padding, the two-state prior, ablations and one-batch overfit.

Skipped when torch is not installed (the laptop installs it only on the HPC; see docs/hpc_runbook.md).
"""
import pytest

torch = pytest.importorskip("torch")

from physiheat.models.physiheat_unet import PhysiHeatUNet
from physiheat.models.schrodi_unet import SchrodiUNet

WEATHER = [40.0, 20.0, 1000.0, 2.0, 180.0, 0.0, 980.0, 60.0, 180.0]


def weather(batch):
    return torch.stack([torch.tensor(WEATHER)] * batch)


def test_prior_is_two_state_and_correct():
    m = PhysiHeatUNet(spatial=15, k_sun=15.0, k_shade=2.0, residual=True, base=8)
    shaded, sunlit = torch.zeros(1, 1, 4, 4), torch.ones(1, 1, 4, 4)
    assert torch.allclose(m.prior(weather(1), shaded), torch.full((1, 1, 4, 4), 42.0))    # Ta + k_shade
    assert torch.allclose(m.prior(weather(1), sunlit), torch.full((1, 1, 4, 4), 55.0))    # Ta + 15 * 1.0 kW


@pytest.mark.parametrize("kw", [{"film": False}, {"residual": False}, {"film": False, "residual": False}])
def test_ablations_forward(kw):
    m = PhysiHeatUNet(spatial=14, temporal=9, base=8, **kw).eval()
    with torch.no_grad():
        out = m(torch.randn(2, 14, 16, 16), torch.randn(2, 9), torch.rand(2, 1, 16, 16))
    assert out.shape == (2, 1, 16, 16) and torch.isfinite(out).all()


@pytest.mark.parametrize("size", [16, 20])
def test_padding_restores_original_size(size):
    m = PhysiHeatUNet(spatial=16, base=8).eval()
    with torch.no_grad():
        out = m(torch.randn(1, 16, size, size), torch.randn(1, 9), torch.ones(1, 1, size, size))
    assert out.shape == (1, 1, size, size)


def test_weather_is_standardised_for_film():
    """FiLM must see (w - mean)/std: identical weights with different normalisation must give different output."""
    torch.manual_seed(0)
    a = PhysiHeatUNet(spatial=15, base=8).eval()
    for f in a.films:                       # FiLM is zero-initialised (identity), which hides the weather input
        torch.nn.init.normal_(f.fc.weight, std=0.1)
    b = PhysiHeatUNet(spatial=15, base=8).eval()
    b.load_state_dict(a.state_dict())
    b.weather_mean.fill_(1.0)
    b.weather_std.fill_(2.0)
    x, sh, w = torch.randn(1, 15, 16, 16), torch.ones(1, 1, 16, 16), torch.randn(1, 9)
    with torch.no_grad():
        assert not torch.allclose(a(x, w, sh), b(x, w, sh))


@pytest.mark.parametrize("kind", ["physiheat", "schrodi"])
def test_unet_overfits_one_batch(kind):
    torch.manual_seed(0)
    if kind == "physiheat":
        # spatial=15 already includes the shadow channel: 14 static + 1 shadow
        model = PhysiHeatUNet(spatial=15, temporal=9, base=8, residual=False)
        fwd = lambda x, sh: model(torch.cat([x, sh], 1), weather(len(x)), sh)
    else:
        model = SchrodiUNet(spatial=16, temporal=9, base=8)
        fwd = lambda x, sh: model(x, weather(len(x)))
    x = torch.randn(4, 14 if kind == "physiheat" else 16, 32, 32)
    sh = (torch.rand(4, 1, 32, 32) > 0.5).float()
    y = 40 + 5 * x[:, :1]                       # a function of an input channel both models see
    mask = torch.ones_like(sh)

    opt = torch.optim.Adam(model.parameters(), lr=1e-2)
    losses = []
    for _ in range(200):
        loss = ((fwd(x, sh) - y).abs() * mask).sum() / mask.sum()
        opt.zero_grad()
        loss.backward()
        opt.step()
        losses.append(loss.detach().item())
    assert losses[0] > 20 and losses[-1] < 0.5 * losses[0], losses[::40]


# ---- Stage 1 ladder (configs/model_ladder.yaml) -------------------------------------------------------------------
from physiheat.models import schrodi_network as SN
from physiheat.models.physiheat_unet import composite_loss

LADDER = {
    "C1": dict(attention=True, coordconv=True, weather_bottleneck=True, film=False),
    "C2": dict(attention=True, coordconv=True, film=True),
    "C3": dict(attention=True, coordconv=True, film=True, transformer=2),
    "C4": dict(attention=True, coordconv=True, film=True, transformer=2, residual=True),
}


@pytest.mark.parametrize("cfg", sorted(LADDER))
@pytest.mark.parametrize("size", [32, 36])
def test_ladder_forward_any_size(cfg, size):
    m = PhysiHeatUNet(spatial=19, temporal=9, base=8, **LADDER[cfg]).eval()
    with torch.no_grad():
        out = m(torch.randn(2, 19, size, size), weather(2), torch.rand(2, 1, size, size))
    assert out.shape == (2, 1, size, size) and torch.isfinite(out).all()


@pytest.mark.parametrize("cfg", ["C1", "C3"])
def test_ladder_overfits_one_batch(cfg):
    torch.manual_seed(0)
    model = PhysiHeatUNet(spatial=15, temporal=9, base=8, **LADDER[cfg])
    x, sh = torch.randn(4, 15, 32, 32), (torch.rand(4, 1, 32, 32) > 0.5).float()
    y, mask = 40 + 5 * x[:, :1], torch.ones(4, 1, 32, 32)
    opt = torch.optim.Adam(model.parameters(), lr=1e-2)
    losses = []
    for _ in range(200):
        loss = composite_loss(model(x, weather(4), sh), y, mask, sh, hot=45.0)
        opt.zero_grad(); loss.backward(); opt.step()
        losses.append(loss.item())
    assert losses[-1] < 0.5 * losses[0], losses[::40]


def test_composite_loss_zero_when_perfect_and_edge_weighted():
    y = torch.randn(1, 1, 8, 8) * 5 + 40
    m, sh = torch.ones_like(y), torch.zeros_like(y)
    assert composite_loss(y, y, m, sh) == 0
    sh[..., 4:] = 1.0                                   # a shadow edge between columns 3 and 4
    p = y.clone(); p[..., 4:] += 3.0                    # error that creates a false jump at the edge
    assert composite_loss(p, y, m, sh) > composite_loss(p, y, m, torch.zeros_like(sh))


def test_schrodi_network_matches_their_shapes_and_overfits():
    torch.manual_seed(0)
    m = SN.ConvEncoderDecoder(input_channels=16, global_channels=9, dimension=8)
    for size in (256, 500):                            # their training crop and our whole tile
        with torch.no_grad():
            out = m.eval()(torch.randn(1, 16, size, size), torch.randn(1, 9), statistics=(22.3, 19.17))
        assert out.shape == (1, 1, size, size)
    m.train()
    x, z = torch.randn(4, 16, 32, 32), torch.randn(4, 9)
    y = 40 + 5 * x[:, :1]
    opt = torch.optim.Adam(m.parameters(), lr=1e-2)
    first = None
    for _ in range(200):
        loss = (m(x, z, statistics=(40.0, 5.0)) - y).abs().mean()
        opt.zero_grad(); loss.backward(); opt.step()
        first = first or loss.item()
    assert loss.item() < 0.5 * first


def test_schrodi_temporal_order_and_units():
    ours = torch.tensor([[35.0, 30.0, 800.0, 2.0, 270.0, 0.1, 975.0, 60.0, 180.0]])  # ta rh rad ws wd rain p alt az
    theirs = SN.temporal_from_ours(ours)[0].tolist()
    assert theirs == pytest.approx([35.0, 2.0, 270.0, 800.0, 0.1, 30.0, 97.5, 60.0, 180.0])
