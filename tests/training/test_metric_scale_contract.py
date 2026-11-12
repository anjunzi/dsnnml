"""Unit/scale regressions across tensor, streaming, benchmark and field paths."""
import numpy as np
import pytest
import torch

from dsnnml.eval.benchmark import r2_score
from dsnnml.service.field_surrogate_execution import _metrics
from dsnnml.training.metrics import compute_metrics
from dsnnml.training.streaming_regression import RegressionAccumulator
from dsnnml.training.validation import _r2


@pytest.mark.parametrize("scale", [1., 1e-5, 1e-9])
@pytest.mark.parametrize("entry", ["tensor", "stream", "benchmark", "validation", "field"])
def test_r2_and_nonzero_mape_are_invariant_to_units(entry, scale):
    target = torch.tensor([[2.], [3.], [4.]], dtype=torch.float64) * scale
    pred = target - scale
    if entry == "tensor":
        result = compute_metrics(pred, target, ["value"])
        actual = result.r2
        assert result.mape == pytest.approx((1/2 + 1/3 + 1/4) / 3, rel=1e-12)
    elif entry == "stream":
        accumulator = RegressionAccumulator(["value"])
        for i in range(3):
            accumulator.update(pred[i:i+1].numpy(), target[i:i+1].numpy())
        result, _ = accumulator.finalize()
        actual = result.r2
        assert result.mape == pytest.approx((1/2 + 1/3 + 1/4) / 3, rel=1e-12)
    elif entry == "field":
        result = _metrics(pred, target)
        actual = result["r2"]
        assert result["mape"] == pytest.approx((1/2 + 1/3 + 1/4) / 3, rel=1e-12)
    else:
        actual = (r2_score if entry == "benchmark" else _r2)(pred, target)
    assert actual == pytest.approx(-.5, abs=1e-12)


def test_float64_precision_and_output_names_are_preserved():
    target = torch.tensor([[1e8], [1e8 + 1], [1e8 + 2]], dtype=torch.float64)
    result = compute_metrics(target - 1, target, ["value"])
    assert result.r2 == pytest.approx(-.5)
    assert result.rmse == 1
    with pytest.raises(ValueError):
        compute_metrics(torch.ones(3, 2), torch.ones(3, 2), ["missing"])


@pytest.mark.parametrize("offset,expected", [(0., 1.), (1., 0.)])
def test_constant_target_finite_policy_matches_streaming(offset, expected):
    target = torch.ones(3, 1, dtype=torch.float64) * 1e-9
    pred = target + offset * 1e-9
    assert compute_metrics(pred, target).r2 == expected
    accumulator = RegressionAccumulator(["value"])
    accumulator.update(pred.numpy(), target.numpy())
    assert accumulator.finalize()[0].r2 == expected


def test_many_outputs_are_scored_per_variable_not_across_units():
    target = torch.tensor([[2., 2e-9], [3., 3e-9], [4., 4e-9]], dtype=torch.float64)
    pred = target - torch.tensor([1., 1e-9], dtype=torch.float64)
    metric = compute_metrics(pred, target, ["force", "fuel"])
    assert all(v["r2"] == pytest.approx(-.5) for v in metric.per_variable.values())
    assert np.isfinite(metric.rmse)
