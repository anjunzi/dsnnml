import pytest
import torch

from dsnnml.training.heat_equation import heat_residual
from dsnnml.training.rar import RARSampler


def test_signed_derivatives_and_parameter_gradient_under_no_grad():
    weight = torch.nn.Parameter(torch.tensor(2., dtype=torch.float64))
    points = torch.tensor([[.2, .1], [.8, .5]], dtype=torch.float64)
    original = points.clone()
    with torch.no_grad():
        residual = heat_residual(lambda p: weight * p[:, :1] ** 3 + 3 * p[:, 1:2], points, .1)
    expected = 3 - .6 * weight * points[:, :1]
    torch.testing.assert_close(residual, expected)
    residual.square().mean().backward()
    torch.testing.assert_close(weight.grad, (2 * expected.detach() * (-.6 * points[:, :1])).mean())
    assert torch.equal(points, original) and not points.requires_grad


@pytest.mark.parametrize("constant", [True, False])
def test_zero_second_derivative(constant):
    weight = torch.nn.Parameter(torch.tensor(2.))
    model = (lambda p: weight.expand(len(p), 1)) if constant else (lambda p: weight * p[:, 1:2])
    residual = heat_residual(model, torch.ones(3, 2), .1)
    torch.testing.assert_close(residual, torch.full((3, 1), 0. if constant else 2.))
    residual.square().sum().backward()
    if not constant:
        assert weight.grad.item() == 12.


@pytest.mark.parametrize("alpha", [True, 0, -1, float('nan'), float('inf')])
def test_invalid_coefficient_does_not_call_model(alpha):
    with pytest.raises(ValueError, match="alpha"):
        heat_residual(lambda _: pytest.fail("model called"), torch.ones(2, 2), alpha)


@pytest.mark.parametrize("output", [torch.ones(2), torch.ones(2, 2), torch.full((2, 1), float('nan'))])
def test_invalid_output(output):
    with pytest.raises(ValueError, match="模型"):
        heat_residual(lambda _: output, torch.ones(2, 2), .1)


def test_real_residual_selects_highest_candidates():
    options = dict(n_initial=2, top_k=2, pool_size=8, n_max=4, seed=11)
    sampler = RARSampler(([0., 0.], [1., 1.]), **options)
    reference = RARSampler(([0., 0.], [1., 1.]), **options)
    points = sampler.initial_points()
    reference.initial_points()
    pool = reference.candidate_pool()
    def model(p):
        return p[:, :1] ** 3
    result = sampler.refine(points, lambda p: heat_residual(model, p, .1))
    torch.testing.assert_close(result[2:], pool[torch.topk(pool[:, 0], 2).indices])
    assert not result.requires_grad
