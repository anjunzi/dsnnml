"""Tiny differentiation checks; no optimizer or training loop."""

import pytest
import torch
from torch import nn

from dsnnml.training.online import EWC


def loss(model, x, y):
    return (model(x) - y).square().mean()


def fixture():
    model = nn.Sequential(nn.Linear(1, 1, bias=False), nn.Dropout())
    model[0].weight.data.fill_(1)
    model.train()
    model[1].eval()
    model[0].weight.grad = torch.tensor([[7.]])
    return model, EWC(model), [(torch.tensor([[2.]]), torch.tensor([[0.]]))]


def test_exact_batch_gradient_and_caller_state():
    model, ewc, batches = fixture()
    grad = model[0].weight.grad
    with torch.no_grad():
        state = ewc.consolidate(batches, loss)
    assert state.fisher["0.weight"].item() == 64
    assert model.training and model[0].training and not model[1].training
    assert model[0].weight.grad is grad
    assert grad.item() == 7
    with torch.no_grad():
        model[0].weight.add_(0.5)
    penalty = ewc.penalty()
    assert penalty.item() == 8
    assert torch.autograd.grad(penalty, model[0].weight)[0].item() == 32


@pytest.mark.parametrize("value", [True, -1, float("nan"), float("inf"), "1"])
def test_invalid_strength(value):
    with pytest.raises(ValueError):
        EWC(nn.Linear(1, 1), value)


@pytest.mark.parametrize("value", [True, 0, -1, 1.5])
def test_invalid_budget(value):
    _, ewc, batches = fixture()
    with pytest.raises(ValueError):
        ewc.consolidate(batches, loss, max_batches=value)


@pytest.mark.parametrize("kind", ["empty", "nan", "vector", "detached", "exception", "overflow"])
def test_failure_preserves_previous_state_and_caller(kind):
    model, ewc, batches = fixture()
    old = ewc.consolidate(batches, loss)
    grad = model[0].weight.grad

    def bad(model, x, y):
        if kind == "exception":
            raise ValueError("injected")
        value = loss(model, x, y)
        if kind == "nan":
            return value * float("nan")
        if kind == "vector":
            return value.unsqueeze(0)
        if kind == "detached":
            return value.detach()
        return value * 1e30

    with pytest.raises(ValueError):
        ewc.consolidate([] if kind == "empty" else batches, bad)
    assert ewc.state is old
    assert model.training and model[0].training and not model[1].training
    assert model[0].weight.grad is grad
    assert grad.item() == 7


def test_budget_does_not_consume_extra_batch():
    _, ewc, batches = fixture()

    def source():
        yield batches[0]
        raise AssertionError("read past budget")

    ewc.consolidate(source(), loss, max_batches=1)


def test_no_trainable_parameters_rejected():
    model, ewc, batches = fixture()
    model.requires_grad_(False)
    with pytest.raises(ValueError, match="trainable"):
        ewc.consolidate(batches, loss)


def test_equal_batch_weighting_and_unused_parameter():
    model, ewc, batches = fixture()
    model.register_parameter("unused", nn.Parameter(torch.tensor(3.)))
    batches.append((torch.tensor([[1.], [1.]]), torch.zeros(2, 1)))
    state = ewc.consolidate(batches, loss)
    assert state.fisher["0.weight"].item() == 34  # (8**2 + 2**2) / 2
    assert state.fisher["unused"].item() == 0
