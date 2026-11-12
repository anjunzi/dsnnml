import math

import pytest

from dsnnml.training.metric_validity import build_validity, variable_evidence

from dsnnml.service.acceptance import (
    AcceptanceCriteriaError,
    acceptance_metric_catalog,
    evaluate_acceptance,
    normalize_acceptance_criteria,
    variable_units_from_bindings,
)


def rule(metric="r2", threshold=0.9, operator="gte", **changes):
    return {"criterion_id": metric, "metric": metric, "operator": operator,
            "threshold": threshold, "scope": "end_to_end", "unit": "1",
            "required": True, **changes}


def qualified_summary(r2, name="value", **metrics):
    # Explicit nondegenerate scalar fixture for threshold-engine tests.
    return {"r2": r2, "summary": {"r2": r2}, "per_variable": {name: {"r2": r2, **metrics}},
            "metric_validity": build_validity({name: variable_evidence(3, 0, False, True)})}


def test_empty_criteria_are_not_requested_and_not_publishable():
    result = evaluate_acceptance([], {"r2": 0.99})

    assert result["status"] == "not_requested"
    assert result["publishable"] is False
    assert result["criteria"] == []
    assert result["error"] is None


@pytest.mark.parametrize("metric,operator", [
    ("roc_auc", "gte"), ("f1", "gte"), ("precision", "gte"),
    ("recall", "gte"), ("false_positive_rate", "lte"),
])
def test_anomaly_metrics_are_dimensionless_end_to_end_only(metric, operator):
    catalog = {item["metric"]: item for item in acceptance_metric_catalog()["metrics"]}
    assert catalog[metric]["fixed_unit"] == "1"
    assert catalog[metric]["operator"] == operator
    assert catalog[metric]["supported_scopes"] == ["end_to_end"]
    criterion = {
        "criterion_id": "anomaly-check", "metric": metric, "operator": operator,
        "threshold": 0.5, "unit": "1", "scope": "end_to_end", "required": True,
    }
    result = evaluate_acceptance(
        [criterion], {metric: 0.5, "sample_count": 8, "dataset_version": "test-v1"}
    )
    assert result["status"] == "passed"
    assert result["criteria"][0]["sample_count"] == 8
    assert result["criteria"][0]["dataset_version"] == "test-v1"
    with pytest.raises(AcceptanceCriteriaError, match="output scope"):
        normalize_acceptance_criteria([{**criterion, "scope": "output.sensor_1"}])


def test_known_criteria_pass_with_explicit_results():
    result = evaluate_acceptance(
        [rule(criterion_id="r2_min"), rule("relative_l2", 0.2, "lte")],
        {**qualified_summary(.91), "relative_l2": 0.19},
    )

    assert result["status"] == "passed"
    assert result["publishable"] is True
    assert result["passed_count"] == 2
    assert result["criteria"][0] == {
        "criterion_id": "r2_min",
        "metric": "r2",
        "operator": "gte",
        "threshold": 0.9,
        "actual": 0.91,
        "unit": "1",
        "scope": "end_to_end",
        "required": True,
        "passed": True,
        "reason": None,
        "sample_count": None,
        "dataset_version": None,
    }


def test_threshold_failure_uses_stable_error_code():
    result = evaluate_acceptance([rule(threshold=0.95)], qualified_summary(.91))

    assert result["status"] == "failed"
    assert result["publishable"] is False
    assert result["criteria"][0]["reason"] == "threshold_not_met"
    assert result["error"]["code"] == "ACCEPTANCE_FAILED"
    assert result["error"]["details"]["failed_metrics"] == ["r2"]


def test_missing_or_nonfinite_metric_is_an_evaluation_error():
    missing = evaluate_acceptance([rule("relative_l2", 0.1, "lte")], {})
    invalid = evaluate_acceptance([rule()], qualified_summary(math.nan))

    assert missing["status"] == "error"
    assert missing["criteria"][0]["reason"] == "metric_unavailable"
    assert missing["error"]["details"]["missing_metrics"] == ["relative_l2"]
    assert invalid["status"] == "error"
    assert invalid["criteria"][0]["reason"] == "metric_not_finite"


def test_metric_can_be_resolved_from_model_card():
    result = evaluate_acceptance(
        [rule("holdout_field_r2", 0.8), rule("mass_residual", 0.02, "lte")],
        {},
        {
            "evaluation": qualified_summary(.85),
            "extra": {"holdout_field_r2": 0.85},
            "physics": {
                "conservation_residual": {"mass_residual": 0.01},
            },
        },
    )

    assert result["status"] == "passed"
    assert [item["actual"] for item in result["criteria"]] == [0.85, 0.01]


def test_v2_scoped_physical_metric_and_optional_warning_are_explicit():
    criteria = [
        {
            "criterion_id": "overall-r2",
            "metric": "r2",
            "operator": "gte",
            "threshold": 0.9,
            "scope": "end_to_end",
            "unit": "1",
            "required": True,
        },
        {
            "criterion_id": "outlet-rmse",
            "metric": "rmse",
            "operator": "lte",
            "threshold": 2.0,
            "scope": "output.outlet_temperature",
            "unit": "K",
            "required": False,
        },
    ]
    result = evaluate_acceptance(
        criteria,
        {
            "r2": 0.95,
            "sample_count": 12,
            "dataset_version": "holdout-v3",
        },
        {
            "evaluation": qualified_summary(.95, "outlet_temperature", rmse=2.5)
        },
        variable_units={"outlet_temperature": "K"},
    )

    assert result["schema_version"] == "2.0"
    assert result["criteria_version"] == "v2"
    assert result["status"] == "passed"
    assert result["publishable"] is True
    assert result["required_count"] == 1
    assert result["passed_count"] == 1
    assert result["optional_warning_count"] == 1
    assert result["optional_warning_criteria"] == ["outlet-rmse"]
    assert result["criteria"][1]["actual"] == 2.5
    assert result["criteria"][1]["sample_count"] == 12
    assert result["criteria"][1]["dataset_version"] == "holdout-v3"


@pytest.mark.parametrize(
    "criteria, units, message",
    [
        ([rule(required=False)], {}, "required end_to_end"),
        (
            [
                {
                    "criterion_id": "wrong-unit",
                    "metric": "r2",
                    "operator": "gte",
                    "threshold": 0.9,
                    "scope": "end_to_end",
                    "unit": "%",
                    "required": True,
                }
            ],
            {},
            "unit must be 1",
        ),
        (
            [
                {
                    "criterion_id": "native-without-field",
                    "metric": "rmse",
                    "operator": "lte",
                    "threshold": 2.0,
                    "scope": "end_to_end",
                    "unit": "K",
                    "required": True,
                }
            ],
            {},
            "does not support scope end_to_end",
        ),
        (
            [
                {
                    "criterion_id": "overall-r2",
                    "metric": "r2",
                    "operator": "gte",
                    "threshold": 0.9,
                    "scope": "end_to_end",
                    "unit": "1",
                    "required": True,
                },
                {
                    "criterion_id": "outlet-rmse",
                    "metric": "rmse",
                    "operator": "lte",
                    "threshold": 2.0,
                    "scope": "output.outlet_temperature",
                    "unit": "Pa",
                    "required": True,
                },
            ],
            {"outlet_temperature": "K"},
            "unit mismatch",
        ),
    ],
)
def test_v2_invalid_scope_or_unit_fails_closed(criteria, units, message):
    with pytest.raises(AcceptanceCriteriaError, match=message):
        normalize_acceptance_criteria(criteria, variable_units=units)


def test_metric_catalog_and_binding_units_are_versioned_and_conflict_safe():
    catalog = acceptance_metric_catalog()
    metrics = {item["metric"]: item for item in catalog["metrics"]}
    assert catalog["criteria_versions"] == ["v2"]
    assert metrics["r2"]["fixed_unit"] == "1"
    assert metrics["rmse"]["unit_policy"] == "output_variable"
    assert metrics["rmse"]["supported_scopes"] == ["output.*"]
    assert variable_units_from_bindings(
        {
            "network.training_data": {
                "metadata": {
                    "variable_units": {"outlet_temperature": "K"},
                }
            }
        }
    ) == {"outlet_temperature": "K"}
    with pytest.raises(AcceptanceCriteriaError, match="conflicting units"):
        variable_units_from_bindings(
            {
                "a": {"metadata": {"variable_units": {"temperature": "K"}}},
                "b": {"metadata": {"variable_units": {"temperature": "degC"}}},
            }
        )
    with pytest.raises(AcceptanceCriteriaError, match="strings to strings"):
        variable_units_from_bindings(
            {"a": {"metadata": {"variable_units": {"temperature": None}}}}
        )


@pytest.mark.parametrize(
    "criteria, message",
    [
        ([rule("unknown", 1.0)], "unsupported acceptance metric"),
        ([rule(threshold=float("inf"))], "must be finite"),
        ([rule(threshold=True)], "must be numeric"),
        ([rule(operator="lte")], "conflicts with metric direction"),
        ([rule(), rule(criterion_id="other")], "specified more than once"),
    ],
)
def test_invalid_criteria_fail_closed(criteria, message):
    with pytest.raises(AcceptanceCriteriaError, match=message):
        normalize_acceptance_criteria(criteria)

@pytest.mark.parametrize("raw", [{}, {"r2": 0.9}, None, "", [rule(extra=True)]])
def test_removed_contracts_and_unknown_fields_are_rejected(raw):
    with pytest.raises(AcceptanceCriteriaError):
        normalize_acceptance_criteria(raw)
