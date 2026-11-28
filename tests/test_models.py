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
