"""Six-transition CPU least squares; no optimizer, GPU, files, or production Run."""

import copy

import numpy as np
import pytest

from dsnnml.models.reduction.pod_identification import identify_pod_dynamics


def trajectory(z0, controls):
    u = np.array(controls, dtype=float).reshape(-1, 1)
    z = [z0]
    outputs = []
    for control in u[:, 0]:
        outputs.append([2 * z[-1] + .4 * control + 7])
        z.append(.8 * z[-1] + .5 * control + .2)
    return {"states": np.column_stack((np.array(z) + 3, np.full(len(z), -2))),
            "controls": u, "outputs": np.array(outputs), "times_seconds": np.arange(len(z)) * .25}


def fit(data=None, **kwargs):
    return identify_pod_dynamics(np.array([[1.], [0.]]), np.array([3., -2.]),
        data if data is not None else [trajectory(1, [0, 2, -1]), trajectory(-4, [1, -2, 3])],
        sample_period_seconds=kwargs.get("dt", .25))


def test_affine_control_identification_and_unseen_free_rollout():
    model, report = fit()
    np.testing.assert_allclose(model.A, [[.8]], atol=1e-12)
    np.testing.assert_allclose(model.B, [[.5]], atol=1e-12)
    np.testing.assert_allclose(model.drift, [.2], atol=1e-12)
    np.testing.assert_allclose(model.C, [[2]], atol=1e-12)
    np.testing.assert_allclose(model.D, [[.4]], atol=1e-12)
    np.testing.assert_allclose(model.output_offset, [7], atol=1e-12)
    heldout = trajectory(8, [-3, .2, 4])
    prediction = model.rollout(heldout["states"][0], heldout["controls"], times_seconds=heldout["times_seconds"])
    np.testing.assert_allclose(prediction["states"], heldout["states"], atol=1e-12)
    np.testing.assert_allclose(prediction["outputs"], heldout["outputs"], atol=1e-12)
    assert report["scope"] == "training_only"
    assert report["transition_count"] == 6  # No fabricated transition between the two runs.
    assert report["design_rank"] == 3


def test_fixed_basis_inputs_unchanged_and_model_immutable():
    data = [trajectory(1, [0, 2, -1])]
    before = copy.deepcopy(data)
    model, _ = fit(data)
    for key in data[0]:
        np.testing.assert_array_equal(data[0][key], before[0][key])
    with pytest.raises(ValueError):
        model.A[0, 0] = 0
    with pytest.raises(ValueError):
        model.A.setflags(write=True)
    assert fit(data)[0].identity_sha256 == model.identity_sha256
    data[0]["outputs"][0, 0] += 1
    assert fit(data)[0].identity_sha256 != model.identity_sha256


@pytest.mark.parametrize("fault", ["period", "nonfinite", "rank", "few", "shape", "complex", "extra"])
def test_invalid_training_rejected(fault):
    data = trajectory(1, [0, 2, -1])
    if fault == "period":
        data["times_seconds"][1] += .01
    elif fault == "nonfinite":
        data["states"][0, 0] = np.nan
    elif fault == "rank":
        data["controls"][:] = 1
    elif fault == "few":
        data = trajectory(1, [2])
    elif fault == "shape":
        data["outputs"] = data["outputs"][:-1]
    elif fault == "complex":
        data["states"] = data["states"].astype(complex)
    else:
        data["validation"] = True
    with pytest.raises(ValueError):
        fit([data])


@pytest.mark.parametrize("dt", [True, "0.25", 0, -1, float("inf")])
def test_invalid_period_rejected(dt):
    with pytest.raises(ValueError):
        fit(dt=dt)


def test_rollout_does_not_broadcast_or_resample():
    model, _ = fit()
    with pytest.raises(ValueError):
        model.rollout([4, -2], [[1, 2]], times_seconds=[0, .25])
    with pytest.raises(ValueError):
        model.rollout([4, -2], [[1]], times_seconds=[0, .5])


def test_nonorthogonal_basis_rejected():
    with pytest.raises(ValueError, match="正交"):
        identify_pod_dynamics([[2.], [0.]], [3., -2.], [trajectory(1, [0, 2, -1])], sample_period_seconds=.25)


def test_column_scaling_is_undone_in_physical_operator():
    data = trajectory(1, [0, 2, -1])
    data["controls"] *= 1e12
    model, _ = fit([data])
    np.testing.assert_allclose(model.B, [[.5e-12]], rtol=1e-12)
    np.testing.assert_allclose(model.D, [[.4e-12]], rtol=1e-12)
    predicted = model.rollout(data["states"][0], data["controls"], times_seconds=data["times_seconds"])
    np.testing.assert_allclose(predicted["outputs"], data["outputs"], atol=1e-12)


def test_nearly_collinear_design_is_rejected_not_regularized():
    data = trajectory(1, [0, 2, -1])
    data["controls"][:, 0] = data["states"][:-1, 0] - 3 + np.array([0, 1e-12, 0])
    with pytest.raises(ValueError, match="病态"):
        fit([data])


def evaluate(model, data):
    return model.evaluate_trajectory(data["states"][0], data["controls"], times_seconds=data["times_seconds"],
        reference_states=data["states"], reference_outputs=data["outputs"])


def test_evaluation_unseen_trajectory_and_reference_never_drives_prediction():
    model, fit_report = fit()
    data = trajectory(8, [-3, .2, 4])
    baseline = evaluate(model, data)
    assert max(baseline["output_error"]["rmse_per_coordinate"]) < 1e-12
    assert baseline["evaluation_scope"] == "supplied_trajectory_only"
    data["states"][1:, 0] += 100
    changed = evaluate(model, data)
    assert changed["state_error"]["rmse_per_coordinate"][0] > 80
    assert changed["output_error"] == baseline["output_error"]
    assert max(fit_report["output_rmse"]) < 1e-12


def test_evaluation_keeps_discarded_state_error():
    model, _ = fit()
    data = trajectory(8, [-3, .2, 4])
    data["states"][:, 1] += 10
    report = evaluate(model, data)
    assert report["initial_projection_residual"][1] == 10
    assert report["state_error"]["rmse_per_coordinate"][1] == 10
    assert report["output_error"]["rmse_per_coordinate"][0] < 1e-12


def test_zero_output_reference_is_undefined_not_epsilon():
    model, _ = fit()
    data = trajectory(8, [-3, .2, 4])
    data["outputs"][:] = 0
    assert evaluate(model, data)["output_error"]["relative_l2_per_coordinate"] == [None]


@pytest.mark.parametrize("fault", ["states", "outputs", "initial"])
def test_evaluation_rejects_bad_alignment(fault):
    model, _ = fit()
    data = trajectory(8, [-3, .2, 4])
    initial = data["states"][0].copy()
    if fault == "initial":
        initial[0] += 1
    else:
        data[fault] = data[fault][:-1]
    with pytest.raises(ValueError):
        model.evaluate_trajectory(initial, data["controls"], times_seconds=data["times_seconds"],
            reference_states=data["states"], reference_outputs=data["outputs"])
