"""Read-only fitted RBF checks, not permission to recover or recompute weights."""

import copy

import onnx  # noqa: F401 -- qualified native import order; isort: skip

import pytest
import torch

from dsnnml.models.reduction.rbf import RBFLifter


def fitted(dimension=1, c=None):
    axis = torch.tensor([0., .2, .6, 1.])
    source = torch.stack([axis ** (index + 1) for index in range(dimension)], dim=1)
    target = source * .8 + .1
    samples = torch.stack((axis, axis.square(), 1. - axis))
    model, report = RBFLifter.fit(source, target, c=c, samples=samples,
                                  ridge=1e-4, field_variables=["pressure"])
    values = report._asdict()
    if c is not None:
        values["loocv_error"] = None  # Actual executor's serialized convention.
    return model, values, source, target, samples


def verify(values, *, c=None):
    from dsnnml.models.reduction.rbf_validation import verify_fit

    return verify_fit(*values, c=c, ridge=1e-4, field_variables=["pressure"])


@pytest.mark.parametrize("dimension", [1, 2, 3])
@pytest.mark.parametrize("c", [None, .3])
def test_original_operator_verified_without_refitting_or_mutation(dimension, c, monkeypatch):
    values = fitted(dimension, c)
    model, report, *inputs = values
    original = {key: value.clone() for key, value in model.state_dict().items()}
    original_inputs = [value.clone() for value in inputs]
    original_report = copy.deepcopy(report)

    def forbidden(*args, **kwargs):
        raise AssertionError("read-only validation must not fit or solve new weights")

    monkeypatch.setattr(RBFLifter, "fit", forbidden)
    monkeypatch.setattr(torch.linalg, "solve", forbidden)
    monkeypatch.setattr(torch.linalg, "lstsq", forbidden)
    monkeypatch.setattr(torch.linalg, "pinv", forbidden)
    result = verify(values, c=c)
    assert result["fit_state_verified"] is True
    assert result["training_performed"] is result["recovery_authorized"] is False
    assert result["evaluation_verified"] is False
    assert all(torch.equal(original[key], value) for key, value in model.state_dict().items())
    assert all(torch.equal(before, after) for before, after in zip(original_inputs, inputs))
    assert report == original_report


@pytest.mark.parametrize("fault", ["operator", "nan", "dtype", "shape", "source", "target",
    "source_input", "config", "variables", "c", "c_bool", "loocv", "condition", "count_bool",
    "report_extra", "model_c", "fit_samples", "empty_samples", "nonfinite_samples"])
def test_resigned_numbers_cannot_replace_fitted_state(fault):
    values = list(fitted())
    model, report, source, target, samples = values
    if fault == "operator":
        model.lift_operator[0, 0] += 1
    elif fault == "nan":
        model.lift_operator[0, 0] = float("nan")
    elif fault == "dtype":
        model.lift_operator = model.lift_operator.double()
    elif fault == "shape":
        model.lift_operator = model.lift_operator[:, :-1]
    elif fault in {"source", "target"}:
        getattr(model, fault + "_coords")[0, 0] += .2
    elif fault == "source_input":
        source[0, 0] += .2
    elif fault == "config":
        model.config.source_dim = True
    elif fault == "variables":
        model.config.field_variables = ["other"]
    elif fault == "c":
        report["c"] *= 2
        model.c = report["c"]
    elif fault == "c_bool":
        report["c"] = True
    elif fault == "loocv":
        report["loocv_error"] = 0.
    elif fault == "condition":
        report["condition_number"] *= 2
    elif fault == "count_bool":
        report["coord_dim"] = True
    elif fault == "report_extra":
        report["unsupported"] = True
    elif fault == "model_c":
        model.c *= 2
    elif fault == "fit_samples":
        samples.mul_(3)
    elif fault == "empty_samples":
        values[4] = samples[:0]
    elif fault == "nonfinite_samples":
        samples[0, 0] = float("inf")
    with pytest.raises(ValueError):
        verify(values)


def test_explicit_c_must_not_claim_uncomputed_selection():
    values = fitted(c=.3)
    values[1]["loocv_error"] = 0.
    with pytest.raises(ValueError):
        verify(values, c=.3)


def test_work_budget_checked_before_distance_or_inverse(monkeypatch):
    from dsnnml.models.reduction.rbf import RBFLifterConfig

    model = RBFLifter(RBFLifterConfig(512, 1, 1, ["pressure"]))
    source = torch.arange(512, dtype=torch.float32).reshape(-1, 1)

    def forbidden(*args, **kwargs):
        raise AssertionError("budget must be checked before numeric work")

    monkeypatch.setattr(torch, "cdist", forbidden)
    monkeypatch.setattr(torch.linalg, "inv", forbidden)
    with pytest.raises(ValueError, match="budget"):
        verify((model, {}, source, source[:1], source.T.repeat(2, 1)))
