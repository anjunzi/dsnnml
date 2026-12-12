import copy

import torch

from dsnnml.training.evaluation_contract import internal_metric_summary, regression_evaluation
from dsnnml.training.metrics import compute_metrics
from dsnnml.training.report import _metrics_to_dict


def test_native_errors_are_diagnostics_not_composite_accuracy():
    target = torch.tensor([[2., 2e-9], [3., 3e-9], [4., 4e-9]], dtype=torch.float64)
    metric = compute_metrics(target - torch.tensor([1., 1e-9]), target, ["F", "SFC"])
    result = _metrics_to_dict(metric)
    assert result["metric_contract"] == "regression-evaluation-v2"
    assert set(result["summary"]) == {"r2", "mape"}
    assert result["diagnostics"]["raw_aggregate"]["rmse"] == metric.rmse
    assert result["diagnostics"]["acceptance_eligible"] is False
    assert result["per_variable"] == metric.per_variable
    assert internal_metric_summary(result)["rmse"] == metric.rmse


def test_adapter_is_nonmutating_idempotent_and_preserves_metadata():
    old = {"summary": {"r2": .1, "rmse": 3., "mae": 2., "max_error": 4.,
                       "relative_l2": .2, "mse": 9., "samples": 10},
           "per_variable": {"F": {"rmse": 3.}}, "source": "test_only"}
    before = copy.deepcopy(old)
    new = regression_evaluation(old)
    assert old == before
    assert new["source"] == "test_only" and new["summary"]["samples"] == 10
    assert regression_evaluation(new) == new
    assert internal_metric_summary(new) == old["summary"]


def test_complex_response_r2_has_no_small_scale_floor():
    from dsnnml.training.metrics import scalar_r2

    target = torch.tensor([2+2j, 3+3j, 4+4j], dtype=torch.complex128) * 1e-9
    assert abs(scalar_r2(target - (1+1j)*1e-9, target) + .5) < 1e-12


def test_card_schema_rejects_native_summary_in_v2():
    import json
    from pathlib import Path

    from tests.contracts.test_file_contracts import _matches

    schema = json.loads((Path(__file__).parents[2] / "contracts/model-card.schema.json").read_text("utf-8"))["properties"]["evaluation"]
    value = regression_evaluation({"summary": {"r2": .5, "rmse": 2.}, "per_variable": {"F": {"r2": .5, "rmse": 2.}}})
    assert _matches(schema, value)
    bad = copy.deepcopy(value)
    bad["summary"]["rmse"] = 2.
    assert not _matches(schema, bad)
    bad = copy.deepcopy(value)
    del bad["diagnostics"]
    assert not _matches(schema, bad)
