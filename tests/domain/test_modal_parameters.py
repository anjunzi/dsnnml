import pytest

from dsnnml.domain.modal_parameters import validate_modal_parameters


def test_defaults_owned_and_explicit_supported_values():
    raw = dict(n_low=2, grad_clip=None, lr_scheduler="none")
    resolved = validate_modal_parameters(raw)
    assert resolved["hidden"] == 64 and resolved["epochs"] == 20
    resolved["n_low"] = 3
    assert raw["n_low"] == 2


@pytest.mark.parametrize("change", [dict(n_low=True), dict(n_low=512), dict(hidden=1025),
    dict(seed=-1), dict(seed=2**32), dict(epochs=0), dict(batch_size=False), dict(lr=0),
    dict(lr=float("nan")), dict(grad_clip=-1), dict(lr_scheduler="step"), dict(optimizer="sgd"),
    dict(early_stopping_patience=0), dict(early_stopping_min_delta=-1)])
def test_invalid_parameters(change):
    with pytest.raises(ValueError):
        validate_modal_parameters(dict(n_low=1, **{k: v for k, v in change.items() if k != "n_low"})
                                  if "n_low" not in change else change)
