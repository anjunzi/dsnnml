import pytest
import torch

from dsnnml.models.transition_layer import ModalTruncationCompensator


@pytest.mark.parametrize("name", ["n_low", "n_high", "hidden"])
@pytest.mark.parametrize("value", [0, -1, True, 1.5, "2", None])
def test_invalid_dimensions_rejected_before_allocations(name, value):
    args = dict(n_low=2, n_high=3, hidden=4)
    args[name] = value
    before = torch.get_rng_state().clone()
    with pytest.raises(ValueError, match=name):
        ModalTruncationCompensator(**args)
    assert torch.equal(before, torch.get_rng_state())


def test_network_layout_gradient_and_weight_roundtrip():
    model = ModalTruncationCompensator(2, 3, hidden=4).double()
    clone = ModalTruncationCompensator(2, 3, hidden=4).double()
    clone.load_state_dict(model.state_dict(), strict=True)
    assert list(model.state_dict()) == ["net.0.weight", "net.0.bias", "net.2.weight",
                                        "net.2.bias", "net.4.weight", "net.4.bias"]
    x = torch.ones(2, 5, 2, dtype=torch.float64, requires_grad=True)
    y = model(x)
    assert y.shape == (2, 5, 3)
    assert torch.equal(y, clone(x))
    y.square().sum().backward()
    assert x.grad is not None and torch.isfinite(x.grad).all()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())
