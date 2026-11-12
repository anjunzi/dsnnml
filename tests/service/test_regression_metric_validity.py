"""Metrics -> public report -> acceptance regressions, with no training."""
import copy

import pytest
import torch

from dsnnml.service.acceptance import evaluate_acceptance
from dsnnml.training.metrics import compute_metrics
from dsnnml.training.report import _metrics_to_dict
from dsnnml.training.streaming_regression import RegressionAccumulator


def rule(metric, *, scope="end_to_end", required=True):
    return dict(criterion_id=metric + scope, metric=metric, operator="gte" if metric == "r2" else "lte",
                threshold=-1 if metric == "r2" else 1000, scope=scope, unit="1", required=required)


def report(target, *, streaming=False):
    target = torch.tensor(target, dtype=torch.float64)
    names = [f"v{i}" for i in range(target.shape[1])]
    if streaming:
        acc = RegressionAccumulator(names)
        for row in target.numpy():
            acc.update(row[None], row[None])
        measured = acc.finalize()[0]
    else:
        measured = compute_metrics(target, target, names)
    return _metrics_to_dict(measured)


@pytest.mark.parametrize("streaming", [False, True])
@pytest.mark.parametrize("target,metric", [([[1.], [1.], [1.]], "r2"), ([[2.]], "r2"),
                                         ([[0.], [1.], [2.]], "mape"),
                                         ([[.1], [.1], [.1]], "r2")])
def test_degenerate_metric_cannot_publish(target, metric, streaming):
    evaluation = report(target, streaming=streaming)
    result = evaluate_acceptance([rule(metric)], {}, {"evaluation": evaluation})
    assert result["status"] == "error"
    assert result["publishable"] is False
    assert result["criteria"][0]["reason"].startswith("metric_")


def test_invalid_constituent_blocks_macro_but_not_other_output():
    evaluation = report([[1., 2.], [1., 3.], [1., 4.]])
    result = evaluate_acceptance([rule("r2"), rule("r2", scope="output.v1")], {},
                                {"evaluation": evaluation}, variable_units={"v0": "1", "v1": "1"})
    assert result["status"] == "error"
    assert [v["passed"] for v in result["criteria"]] == [False, True]


def test_small_nonzero_values_remain_eligible_and_optional_invalid_warns():
    evaluation = report([[0., 2e-9], [1., 3e-9], [2., 4e-9]])
    result = evaluate_acceptance([rule("r2"), rule("mape", required=False)], {}, {"evaluation": evaluation})
    assert result["publishable"] and result["optional_warning_count"] == 1
    assert not evaluation["metric_validity"]["per_variable"]["v0"]["metrics"]["mape"]["valid"]
    assert evaluation["metric_validity"]["per_variable"]["v1"]["metrics"]["mape"]["valid"]


@pytest.mark.parametrize("mutation", ["missing", "flag", "count", "name", "diagnostic"])
def test_missing_or_inconsistent_qualification_fails_closed(mutation):
    evaluation = report([[1.], [1.], [1.]])
    if mutation == "missing":
        evaluation.pop("metric_validity", None)
    elif mutation == "diagnostic":
        evaluation["summary"].pop("r2")
    elif "metric_validity" in evaluation:
        stats = evaluation["metric_validity"]["per_variable"]["v0"]
        if mutation == "flag":
            stats["metrics"]["r2"]["valid"] = True
        elif mutation == "count":
            stats["sample_count"] = True
        else:
            evaluation["metric_validity"]["per_variable"]["other"] = copy.deepcopy(stats)
    result = evaluate_acceptance([rule("r2")], {"r2": 1.}, {"evaluation": evaluation})
    assert not result["publishable"]


def test_validity_survives_sorted_json_and_cannot_be_shadowed_by_runtime_summary():
    import json
    evaluation = _metrics_to_dict(compute_metrics(torch.ones(3, 2), torch.ones(3, 2), ["z", "a"]))
    evaluation = json.loads(json.dumps(evaluation, sort_keys=True))
    result = evaluate_acceptance([rule("r2")], {"r2": 1.}, {"evaluation": evaluation})
    assert result["criteria"][0]["reason"] == "metric_invalid_constituent"
    assert evaluation["metric_validity"]["summary"]["r2"]["invalid_variables"] == ["a", "z"]


def test_checkpoint_payload_stays_numeric_and_does_not_invent_recovered_evidence():
    from dsnnml.training.metrics import MetricResult
    result = compute_metrics(torch.ones(3, 1), torch.ones(3, 1))
    saved = result.checkpoint_values()
    assert set(saved) == {"r2", "rmse", "mae", "mape", "max_error", "per_variable"}
    restored = MetricResult(**saved)
    assert restored.metric_validity == {}
    evaluation = _metrics_to_dict(restored)
    assert not evaluate_acceptance([rule("r2")], {}, {"evaluation": evaluation})["publishable"]


def test_min_max_and_zero_counts_agree_across_tensor_and_streaming():
    target = [[.1, 0., 1e-9], [.1, 2., 2e-9], [.1, 3., 3e-9]]
    a, b = report(target), report(target, streaming=True)
    # Floating central moments can differ for a constant .1; eligibility cannot.
    for name in a["per_variable"]:
        for key in ("sample_count", "zero_target_count", "target_constant", "metrics"):
            assert a["metric_validity"]["per_variable"][name][key] == b["metric_validity"]["per_variable"][name][key]
