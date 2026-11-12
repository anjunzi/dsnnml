import pytest
import torch

from dsnnml.models.transition_layer import SmoothTransitionConfig, SmoothTransitionLayer


@pytest.mark.parametrize("start,end", [(0., float('nan')), (-float('inf'), 1.), (False, 1.), (-1e308, 1e308)])
def test_invalid_window(start, end):
    with pytest.raises(ValueError):
        SmoothTransitionLayer(SmoothTransitionConfig(start, end))


@pytest.mark.parametrize("smoothness", ["c1", "c2"])
def test_precise_monotone_convex_weights_and_derivatives(smoothness):
    layer = SmoothTransitionLayer(SmoothTransitionConfig(0., 1., smoothness))
    t = torch.linspace(0, 1, 1001, dtype=torch.float64, requires_grad=True)
    w = layer.weight(t)
    assert w.dtype == torch.float64
    assert (w >= 0).all() and (w <= 1).all() and (w[1:] <= w[:-1]).all()
    first = torch.autograd.grad(w.sum(), t, create_graph=True)[0]
    torch.testing.assert_close(first[[0, -1]], torch.zeros(2, dtype=torch.float64), atol=1e-12, rtol=0)
    if smoothness == "c2":
        second = torch.autograd.grad(first.sum(), t)[0]
        torch.testing.assert_close(second[[0, -1]], torch.zeros(2, dtype=torch.float64), atol=1e-12, rtol=0)
    high = torch.full((1001, 2), 10., dtype=torch.float64, requires_grad=True)
    low = torch.zeros_like(high)
    output = layer.blend(t.detach(), high, low)
    output.sum().backward()
    torch.testing.assert_close(high.grad, w.detach()[:, None].expand_as(high))


def test_large_absolute_time_retains_window_precision():
    layer = SmoothTransitionLayer(SmoothTransitionConfig(1e10, 1e10 + 1))
    assert layer.weight(torch.tensor(1e10 + .5, dtype=torch.float64)).item() == .5


@pytest.mark.parametrize("time,high,low", [
    (torch.tensor(float('nan')), torch.ones(2, 1), torch.zeros(2, 1)),
    (torch.ones(2), torch.ones(1, 2), torch.zeros(1, 2)),
    (torch.tensor(.5), torch.ones(2, 1), torch.zeros(1, 2)),
    (torch.tensor(.5), torch.ones(2, 1), torch.full((2, 1), float('inf'))),
])
def test_invalid_blend(time, high, low):
    layer = SmoothTransitionLayer(SmoothTransitionConfig(0., 1.))
    with pytest.raises(ValueError):
        layer.blend(time, high, low)
