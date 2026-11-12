"""Tiny numerical windows only; no training, filesystem or model mutation."""

import json

import numpy as np
import pytest

from dsnnml.training.online.assessment import assess_online_window
from dsnnml.training.online.incremental import IncrementalConfig, IncrementalTrigger


def assess(predictions=None, targets=None, **overrides):
    predictions = np.array([[1., 20.], [1., 20.]]) if predictions is None else predictions
    options = dict(output_names=["temperature", "pressure"], output_units=["K", "Pa"],
                   error_scales=np.array([100., 1000.]), runtime_hours=100.)
    options.update(overrides)
    return assess_online_window(predictions, targets, **options)


def test_unlabelled_is_insufficient_evidence_not_healthy():
    result = assess()
    assert result["status"] == "awaiting_labels" and result["metrics"] is None
    assert not result["execution_authorized"] and not result["source_binding_verified"]
    assert "不代表模型正常" in result["reason_zh"]
    json.dumps(result, allow_nan=False)


def test_explicit_physical_scales_work_for_zero_labels_without_dilution():
    predicted = np.array([[6., 0.], [0., 0.]])
    labels = np.zeros_like(predicted)
    before = predicted.copy()
    result = assess(predicted, labels)
    assert result["metrics"]["point_error"] == .06
    assert result["metrics"]["mean_error"] == .03  # NOT averaged across healthy pressure.
    assert result["recommended_action"] == "online_finetune"
    assert result["metrics"]["per_output"][0]["max_absolute_error"] == 6
    assert np.array_equal(predicted, before) and not labels.any()
    assert result["trend_status"] == "not_evaluated"


def test_batch_trigger_reuses_policy_but_never_authorizes_update():
    result = assess(np.array([[3., 0.], [3., 0.]]), np.zeros((2, 2)),
                    config=IncrementalConfig(batch_min_samples=2))
    assert result["recommended_action"] == "batch_update"
    assert not result["execution_authorized"]
    assert result["policy"]["batch_min_samples"] == 2


def test_valid_zero_error_is_distinct_from_missing_labels():
    result = assess(np.zeros((1, 2)), np.zeros((1, 2)))
    assert result["status"] == "evaluated"
    assert result["recommended_action"] == "none"
    assert result["metrics"]["mean_error"] == 0


@pytest.mark.parametrize("override", [
    {"error_scales": np.array([0., 1.])}, {"error_scales": np.array([1.])},
    {"error_scales": np.array([True, True])}, {"error_scales": np.array([np.inf, 1.])},
    {"output_names": ["x", "x"]}, {"output_units": ["K"]},
    {"output_names": [" x", "y"]}, {"runtime_hours": float("nan")},
])
def test_invalid_metadata_rejected_even_without_labels(override):
    with pytest.raises(ValueError):
        assess(**override)


@pytest.mark.parametrize("targets", [np.zeros((2, 1)), np.zeros((1, 2)),
                                      np.full((2, 2), np.nan), np.ones((2, 2), dtype=complex)])
def test_bad_labels_not_broadcast_or_dropped(targets):
    with pytest.raises(ValueError):
        assess(targets=targets)


def test_aggregate_budget_prevents_larger_combined_window(monkeypatch):
    from dsnnml.training.online import assessment

    monkeypatch.setattr(assessment, "MAX_ELEMENTS", 9)  # each array fits, combined 4+4+2 does not
    with pytest.raises(ValueError, match="combined"):
        assess(targets=np.zeros((2, 2)))


def test_nonfinite_error_rejected_without_suggesting_training():
    with pytest.raises(ValueError, match="numeric range"):
        assess(np.full((2, 2), 1e308), np.full((2, 2), -1e308))


def test_finite_large_mean_and_numpy_policy_remain_json_serializable():
    result = assess(np.full((2, 2), 1e308), np.zeros((2, 2)), error_scales=np.ones(2),
                    config=IncrementalConfig(point_err_thresh=np.float32(.1)))
    assert result["metrics"]["mean_error"] == 1e308
    json.dumps(result, allow_nan=False)


@pytest.mark.parametrize("kwargs", [
    {"point_error": float("nan")}, {"mean_error": float("inf")},
    {"point_error": -1}, {"runtime_hours": True}, {"n_new_samples": True},
    {"n_expansion_samples": -1}, {"error_rising": "false"},
])
def test_trigger_rejects_invalid_evidence_instead_of_saying_normal(kwargs):
    with pytest.raises(ValueError):
        IncrementalTrigger().decide(**kwargs)


@pytest.mark.parametrize("config", [IncrementalConfig(point_err_thresh=-1),
    IncrementalConfig(mean_err_thresh=float("nan")), IncrementalConfig(batch_min_samples=0)])
def test_invalid_policy_is_rejected(config):
    with pytest.raises(ValueError):
        IncrementalTrigger(config)


def test_policy_is_owned_and_revalidated():
    original = IncrementalConfig()
    trigger = IncrementalTrigger(original)
    original.point_err_thresh = 10
    assert trigger.decide(point_error=.06, n_new_samples=1).action == "online_finetune"
    trigger.config.point_err_thresh = float("nan")
    with pytest.raises(ValueError):
        trigger.decide()
