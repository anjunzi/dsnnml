import pytest
import torch

from dsnnml.training.rar import RARSampler


def sampler(**kwargs):
    options = dict(n_initial=2, top_k=2, n_max=6, pool_size=8, warmup_steps=0, refine_every=1, seed=9)
    options.update(kwargs)
    return RARSampler(([0.], [1.]), **options)


def test_coordinate_autograd_works_inside_outer_no_grad():
    model = sampler()
    points = model.initial_points()
    def residual(x):
        x.requires_grad_(True)
        y = x ** 3
        first = torch.autograd.grad(y.sum(), x, create_graph=True)[0]
        return torch.autograd.grad(first.sum(), x, create_graph=True)[0]
    with torch.no_grad():
        refined = model.refine(points, residual)
    assert refined.shape == (4, 1) and not refined.requires_grad


@pytest.mark.parametrize("bad", [lambda x: torch.full((8,), float("nan")), lambda x: torch.ones(1),
                                lambda x: torch.ones(8, 2), lambda x: torch.ones(8, dtype=torch.int64)])
def test_invalid_residual_restores_rng(bad):
    model, reference = sampler(), sampler()
    points, original = model.initial_points(), reference.initial_points()
    with pytest.raises(ValueError, match="残差"):
        model.refine(points, bad)
    assert torch.equal(model.refine(points, lambda x: x[:, 0]), reference.refine(original, lambda x: x[:, 0]))


@pytest.mark.parametrize("options", [{"refine_every": 0}, {"warmup_steps": -1}, {"top_k": True},
                                    {"pool_size": 1.5}, {"seed": -1}])
def test_invalid_schedule_and_counts(options):
    with pytest.raises(ValueError):
        sampler(**options)


@pytest.mark.parametrize("bounds", [([], []), ([0.], [0.]), ([0.], [float("nan")]), ([-3e38], [3e38])])
def test_invalid_domain(bounds):
    with pytest.raises(ValueError):
        RARSampler(bounds)


def test_callback_mutation_does_not_move_selected_points():
    model = sampler()
    points = model.initial_points()
    def mutate(x):
        x.fill_(99)
        return torch.ones(len(x))
    assert bool((model.refine(points, mutate) <= 1).all())
