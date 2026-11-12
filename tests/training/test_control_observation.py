"""Synthetic scalar observation checks, no policy inference or training."""

import pytest

from dsnnml.training.control_observation import build_control_observation
from tests.training.test_parameter_control import control


def rows():
    return [dict(epoch=2, train_mse=2., validation_mse=3.),
            dict(epoch=3, train_mse=1., validation_mse=2.)]


def build(data=None, **overrides):
    args = dict(gradient_l2_before_clip=4., elapsed_seconds=5., total_seconds=20., run_status="running")
    args.update(overrides)
    return build_control_observation(control(), rows() if data is None else data, **args)


def test_raw_units_and_owned_immutable_values():
    data = rows()
    result = build(data)
    data[1]["train_mse"] = 100
    assert result.train_mse == 1 and result.previous_train_mse == 2
    assert result.validation_mse == 2 and result.previous_validation_mse == 3
    assert result.remaining_epochs == 5 and result.remaining_seconds == 15
    assert result.gradient_l2_before_clip == 4 and result.learning_rate == .01


@pytest.mark.parametrize("key,value", [("test_mse", 1.), ("epoch", 4),
    ("train_mse", -1), ("validation_mse", float("nan")), ("train_mse", True)])
def test_test_metrics_invalid_values_and_nonadjacent_epochs_rejected(key, value):
    data = rows()
    data[1][key] = value
    with pytest.raises(ValueError):
        build(data)


@pytest.mark.parametrize("options", [{"gradient_l2_before_clip": None},
    {"gradient_l2_before_clip": float("inf")}, {"gradient_l2_before_clip": -1},
    {"elapsed_seconds": 20}, {"elapsed_seconds": -1}, {"total_seconds": True},
    {"run_status": "succeeded"}])
def test_missing_gradient_exhausted_budget_and_terminal_rejected(options):
    with pytest.raises(ValueError):
        build(**options)
