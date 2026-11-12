import copy
import json

import pytest
import torch

from dsnnml.analysis.sensitivity_report import plan_sensitivity, sensitivity_report


def request(method="morris"):
    return dict(method=method, bounds=[[0, 1], [-1, 1]], input_names=["a", "b"], sample_count=8, seed=3)


@pytest.mark.parametrize("method", ["sobol", "morris"])
def test_report_is_bounded_deterministic_and_serializable(method):
    value = request(method)
    before = copy.deepcopy(value)
    def predict(x):
        return 3 * x[:, 0] + x[:, 1]
    result = sensitivity_report(predict, value)
    assert result == sensitivity_report(predict, value)
    assert result["evaluated_rows"] == 8 * (4 if method == "sobol" else 3)
    assert value == before
    json.dumps(result, allow_nan=False)
    if method == "morris":
        assert result["metrics"]["mu_star"] == pytest.approx([3, 1])
        assert result["ranking"] == ["a", "b"]


@pytest.mark.parametrize("patch", [
    {"method": "unknown"}, {"sample_count": True}, {"sample_count": 1}, {"sample_count": 4097},
    {"seed": -1}, {"seed": True}, {"bounds": []}, {"bounds": [[0, 0], [0, 1]]},
    {"bounds": [[0, float("inf")], [0, 1]]}, {"bounds": [[True, 2], [0, 1]]},
    {"input_names": ["a", "a"]}, {"input_names": [""]}, {"delta_frac": 0},
    {"delta_frac": float("nan")}, {"extra": 1}, {"method": "sobol", "delta_frac": .1},
])
def test_invalid_request_never_calls_predictor(patch):
    value = dict(request(), **patch)
    with pytest.raises(ValueError):
        sensitivity_report(lambda x: pytest.fail("invalid request evaluated model"), value)


def test_aggregate_budget_and_detached_plan():
    value = dict(request(), bounds=[[0, 1]] * 32, input_names=[str(i) for i in range(32)], sample_count=4096)
    with pytest.raises(ValueError, match="budget"):
        plan_sensitivity(value)
    value = request()
    plan = plan_sensitivity(value)
    plan["bounds"][0][0] = 99
    assert value["bounds"][0][0] == 0


@pytest.mark.parametrize("bad", [lambda x: x, lambda x: torch.tensor(1.),
    lambda x: torch.full((len(x),), float("nan")), lambda x: torch.ones(len(x), dtype=torch.bool)])
def test_bad_outputs_rejected(bad):
    with pytest.raises(ValueError, match="predictor"):
        sensitivity_report(bad, request())


def test_constant_sobol_is_undefined_and_cancel_stops_before_inference():
    with pytest.raises(ValueError, match="constant"):
        sensitivity_report(lambda x: torch.ones(len(x)), request("sobol"))
    def cancel():
        raise RuntimeError("cancelled")
    with pytest.raises(RuntimeError, match="cancelled"):
        sensitivity_report(lambda x: pytest.fail("cancel ignored"), request(), check_cancelled=cancel)
