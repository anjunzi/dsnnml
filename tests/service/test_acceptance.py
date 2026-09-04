import math

import pytest

from dsnnml.service.acceptance import (
    AcceptanceCriteriaError,
    evaluate_acceptance,
    normalize_acceptance_criteria,
)


def test_empty_criteria_are_not_requested_and_not_publishable():
    result = evaluate_acceptance({}, {"r2": 0.99})

    assert result["status"] == "not_requested"
    assert result["publishable"] is False
    assert result["criteria"] == []
    assert result["error"] is None


def test_known_criteria_pass_with_explicit_results():
    result = evaluate_acceptance(
        {"r2_min": 0.9, "relative_l2_max": 0.2},
        {"r2": 0.91, "relative_l2": 0.19},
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
    }


def test_threshold_failure_uses_stable_error_code():
    result = evaluate_acceptance({"r2": 0.95}, {"r2": 0.91})

    assert result["status"] == "failed"
    assert result["publishable"] is False
    assert result["criteria"][0]["reason"] == "threshold_not_met"
    assert result["error"]["code"] == "ACCEPTANCE_FAILED"
    assert result["error"]["details"]["failed_metrics"] == ["r2"]


def test_missing_or_nonfinite_metric_is_an_evaluation_error():
    missing = evaluate_acceptance({"rmse": 0.1}, {})
    invalid = evaluate_acceptance({"r2": 0.9}, {"r2": math.nan})

    assert missing["status"] == "error"
    assert missing["criteria"][0]["reason"] == "metric_unavailable"
    assert missing["error"]["details"]["missing_metrics"] == ["rmse"]
    assert invalid["status"] == "error"
    assert invalid["criteria"][0]["reason"] == "metric_not_finite"


def test_metric_can_be_resolved_from_model_card():
    result = evaluate_acceptance(
        {"holdout_field_r2": 0.8, "mass_residual_max": 0.02},
        {},
        {
            "extra": {"holdout_field_r2": 0.85},
            "physics": {
                "conservation_residual": {"mass_residual": 0.01},
            },
        },
    )

    assert result["status"] == "passed"
    assert [item["actual"] for item in result["criteria"]] == [0.85, 0.01]


@pytest.mark.parametrize(
    "criteria, message",
    [
        ({"unknown": 1.0}, "unsupported acceptance metric"),
        ({"r2": float("inf")}, "must be finite"),
        ({"r2": True}, "must be numeric"),
        ({"r2_max": 0.9}, "conflicts with its defined direction"),
        ({"r2": 0.9, "r2_min": 0.8}, "specified more than once"),
    ],
)
def test_invalid_criteria_fail_closed(criteria, message):
    with pytest.raises(AcceptanceCriteriaError, match=message):
        normalize_acceptance_criteria(criteria)
