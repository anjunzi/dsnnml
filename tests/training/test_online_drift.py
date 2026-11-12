import copy
import json

import numpy as np
import pytest
from scipy.stats import ks_2samp

from dsnnml.training.online.drift import assess_input_drift


def assess(a, b, **changes):
    options = dict(feature_names=["x"], feature_units=["m"], thresholds=[0.5], minimum_samples=2)
    options.update(changes)
    return assess_input_drift(np.asarray(a), np.asarray(b), **options)


@pytest.mark.parametrize("a,b,expected", [
    ([[0], [0]], [[0], [0]], 0.),
    ([[0], [0]], [[1], [1]], 1.),
    ([[0], [1]], [[0], [0], [1], [1]], 0.),
    ([[0], [0]], [[0], [1]], .5),
    ([[-1e308], [1e308]], [[0], [0]], .5),
])
def test_exact_distances_ties_and_unequal_windows(a, b, expected):
    report = assess(a, b)
    assert report["metrics"]["maximum_distance"] == expected
    assert report["status"] == ("threshold_exceeded" if expected > .5 else "within_thresholds")
    assert report["execution_authorized"] is False
    json.dumps(report, allow_nan=False)


def test_matches_scipy_statistic_without_significance_claim():
    rng = np.random.RandomState(19)
    a, b = rng.normal(size=(37, 1)), rng.normal(.4, size=(29, 1))
    original = a.copy(), b.copy()
    result = assess(a, b)
    assert result["metrics"]["maximum_distance"] == pytest.approx(ks_2samp(a[:, 0], b[:, 0]).statistic)
    assert result["statistical_significance_status"] == "not_evaluated"
    np.testing.assert_array_equal(a, original[0])
    np.testing.assert_array_equal(b, original[1])


def test_channels_not_diluted_and_joint_change_not_detected():
    options = dict(feature_names=["x", "y"], feature_units=["m", "m"], thresholds=[.5, .5])
    report = assess([[0, 0], [0, 1]], [[1, 0], [1, 1]], **options)
    assert report["status"] == "threshold_exceeded"
    report = assess([[0, 0], [1, 1]], [[0, 1], [1, 0]], **options)
    assert report["status"] == "within_thresholds"
    assert report["joint_distribution_status"] == "not_evaluated"


def test_insufficient_samples_is_not_healthy():
    report = assess([[0]], [[1], [1]])
    assert report["status"] == "insufficient_samples"
    assert report["metrics"] is None


@pytest.mark.parametrize("change", [
    {"minimum_samples": True}, {"minimum_samples": 0}, {"minimum_samples": 10001},
    {"thresholds": [True]}, {"thresholds": [float("nan")]}, {"thresholds": [1.1]},
    {"thresholds": [-.1]}, {"thresholds": ["0.5"]}, {"thresholds": []},
    {"feature_names": [" x"]}, {"feature_units": [""]},
])
def test_invalid_policy(change):
    with pytest.raises(ValueError):
        assess([[0], [1]], [[0], [1]], **copy.deepcopy(change))


@pytest.mark.parametrize("bad", [
    np.array([[True]]), np.array([[complex(1)]]), np.array([["1"]]),
    np.array([[np.nan]]), np.array([[np.inf]]), np.array([1]), np.empty((0, 1)),
    np.array([[2**53 + 1]], dtype=np.int64), np.array([[2**64 - 1]], dtype=np.uint64),
    np.empty((10001, 1)), np.empty((1, 513)),
])
def test_invalid_arrays(bad):
    with pytest.raises(ValueError):
        assess(bad, [[0], [1]])


def test_combined_budget_and_duplicate_names():
    with pytest.raises(ValueError, match="budget"):
        assess(np.zeros((1000, 501)), np.zeros((1000, 501)))
    with pytest.raises(ValueError, match="unique"):
        assess([[0, 0]], [[0, 0]], feature_names=["x", "x"], feature_units=["m", "m"])
    with pytest.raises(ValueError, match="counts"):
        assess([[0, 0]], [[0]])
