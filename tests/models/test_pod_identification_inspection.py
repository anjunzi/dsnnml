"""Tiny design-only SVD versus the original fitter; no optimizer or files."""

import copy
import json

import numpy as np
import pytest

from dsnnml.models.reduction import pod_identification as module
from tests.models.test_pod_identification import trajectory


def inspect(data, basis=None):
    return module.inspect_identification_design([[1.], [0.]] if basis is None else basis,
        [3., -2.], data, sample_period_seconds=.25)


def forbid_fit(monkeypatch):
    def forbidden(*args, **kwargs):
        pytest.fail("design inspection must not solve weights, construct a predictor or roll out")
    monkeypatch.setattr(np.linalg, "lstsq", forbidden)
    monkeypatch.setattr(module._IdentifiedPOD, "__init__", forbidden)
    monkeypatch.setattr(module._IdentifiedPOD, "rollout", forbidden)
    monkeypatch.setattr(module._IdentifiedPOD, "evaluate_trajectory", forbidden)


@pytest.mark.parametrize("count,multiplier", [(1, 1), (2, 1), (1, 1e12), (2, 1e-10)])
def test_design_inspection_matches_fit_rank_without_fitting_or_changing_inputs(monkeypatch, count, multiplier):
    data = [trajectory(1, [0, 2, -1]), trajectory(-4, [1, -2, 3])][:count]
    for item in data:
        item["controls"] *= multiplier
    _, fitted = module.identify_pod_dynamics([[1.], [0.]], [3., -2.], data, sample_period_seconds=.25)
    before = copy.deepcopy(data)
    forbid_fit(monkeypatch)
    result = inspect(data)
    assert result["scope"] == "training_design_only"
    assert result["basis_orthonormal"] and result["numerical_prerequisites_verified"]
    assert result["design_rank"] == fitted["design_rank"] == 3
    assert result["scaled_condition_number"] == pytest.approx(fitted["scaled_condition_number"], rel=1e-12)
    assert result["transition_count"] == count * 3 and result["trajectory_count"] == count
    assert not result["training_performed"] and not result["full_execution_verified"]
    assert not result["physical_provenance_verified"]
    assert "identity_sha256" not in result  # This is not a trained-model identity.
    json.dumps(result, allow_nan=False)
    for actual, expected in zip(data, before):
        for name in actual:
            np.testing.assert_array_equal(actual[name], expected[name])
    assert result == inspect(data)


@pytest.mark.parametrize("fault", ["basis", "mean", "period", "rank", "zero_column", "near_collinear",
    "few", "shape", "nonfinite", "complex", "extra", "overflow"])
def test_inspection_and_actual_fit_reject_invalid_training(monkeypatch, fault):
    basis, mean = np.array([[1.], [0.]]), np.array([3., -2.])
    data = trajectory(1, [0, 2, -1])
    if fault == "basis":
        basis *= 2
    elif fault == "mean":
        mean = mean[:1]
    elif fault == "period":
        data["times_seconds"][1] += .01
    elif fault == "rank":
        data["controls"][:] = 1
    elif fault == "zero_column":
        data["controls"][:] = 0
    elif fault == "near_collinear":
        data["controls"][:, 0] = data["states"][:-1, 0] - 3 + [0, 1e-12, 0]
    elif fault == "few":
        data = trajectory(1, [2])
    elif fault == "shape":
        data["outputs"] = data["outputs"][:-1]
    elif fault == "nonfinite":
        data["states"][0, 0] = np.nan
    elif fault == "complex":
        data["controls"] = data["controls"].astype(complex)
    elif fault == "extra":
        data["validation"] = True
    else:
        data["states"][:, 0] = np.finfo(float).max
        mean[0] = -np.finfo(float).max
    with pytest.raises(ValueError):
        module.identify_pod_dynamics(basis, mean, [data], sample_period_seconds=.25)
    forbid_fit(monkeypatch)
    with pytest.raises(ValueError):
        module.inspect_identification_design(basis, mean, [data], sample_period_seconds=.25)


@pytest.mark.parametrize("smallest,valid", [(1e-8, False), (1.00001e-8, True), (0., False), (np.nan, False)])
def test_rank_cutoff_is_strict_and_nonfinite_spectrum_is_rejected(monkeypatch, smallest, valid):
    # Injected spectral boundary, not a claim of cross-LAPACK bitwise agreement.
    forbid_fit(monkeypatch)
    monkeypatch.setattr(np.linalg, "svd", lambda *args, **kwargs: np.array([1., 1., smallest]))
    if valid:
        assert inspect([trajectory(1, [0, 2, -1])])["design_rank"] == 3
    else:
        with pytest.raises(ValueError, match="病态"):
            inspect([trajectory(1, [0, 2, -1])])


def test_budget_failure_precedes_svd_and_fit(monkeypatch):
    forbid_fit(monkeypatch)
    original = module.identification_fit_cost
    monkeypatch.setattr(module, "identification_fit_cost",
        lambda *args: {**original(*args), "multiply_adds": 50000001})
    monkeypatch.setattr(np.linalg, "svd", lambda *args, **kwargs: pytest.fail("budget first"))
    with pytest.raises(ValueError, match="预算"):
        inspect([trajectory(1, [0, 2, -1])])


def test_svd_nonconvergence_is_a_bounded_failure_not_a_fit_fallback(monkeypatch):
    forbid_fit(monkeypatch)
    def broken(*args, **kwargs):
        raise np.linalg.LinAlgError("injected")
    monkeypatch.setattr(np.linalg, "svd", broken)
    with pytest.raises(ValueError, match="奇异值检查未收敛"):
        inspect([trajectory(1, [0, 2, -1])])


def test_actual_fit_still_uses_its_own_spectrum_not_prior_inspection(monkeypatch):
    data = [trajectory(1, [0, 2, -1])]
    assert inspect(data)["numerical_prerequisites_verified"]
    original = np.linalg.lstsq
    def changed(*args, **kwargs):
        weights, residual, _, singular = original(*args, **kwargs)
        return weights, residual, 2, singular
    monkeypatch.setattr(np.linalg, "lstsq", changed)
    with pytest.raises(ValueError, match="病态"):
        module.identify_pod_dynamics([[1.], [0.]], [3., -2.], data, sample_period_seconds=.25)
