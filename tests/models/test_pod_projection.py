"""Tiny CPU algebra only: no optimizer, GPU, service writes or training."""

import numpy as np
import pytest
import torch

from dsnnml.models.reduction import PODReducer, PODReducerConfig, StateSpaceModel
from dsnnml.models.reduction.pod_projection import project_pod_lti


def models():
    system = StateSpaceModel([[-1., 0.], [0., -2.]], [[2.], [0.]], [[2., 0.]], [[.4]])
    pod = PODReducer(PODReducerConfig(2, 1))
    pod.basis.copy_(torch.tensor([[1.], [0.]]))
    pod.field_mean.copy_(torch.tensor([3., 0.]))
    return system, pod


def test_nonzero_mean_drift_output_and_exact_zoh():
    system, pod = models()
    rom = project_pod_lti(system, pod, sample_period_seconds=.25)
    np.testing.assert_allclose(rom.derivative([2.], [1.]), [-3.])
    np.testing.assert_allclose(rom.output([2.], [1.]), [10.4])
    expected = 2. + 3. * np.exp(-.25)
    np.testing.assert_allclose(rom.decode(rom.step([2.], [1.])), [expected, 0.], atol=1e-12)
    np.testing.assert_allclose(rom.encode([5., 0.]), [2.])
    # Singular A must not need A^-1 for discretization.
    system.A.zero_()
    integrator = project_pod_lti(system, pod, sample_period_seconds=.25)
    np.testing.assert_allclose(integrator.step([2.], [1.]), [2.5])


def test_owned_state_identity_and_rng_are_preserved():
    system, pod = models()
    rng = torch.get_rng_state().clone()
    rom = project_pod_lti(system, pod, sample_period_seconds=.1)
    assert torch.equal(rng, torch.get_rng_state())
    assert rom.identity_sha256 == project_pod_lti(system, pod, sample_period_seconds=.1).identity_sha256
    assert rom.identity_sha256 != project_pod_lti(system, pod, sample_period_seconds=.2).identity_sha256
    expected = rom.step([0.], [0.])
    system.A.zero_()
    pod.field_mean.zero_()
    np.testing.assert_array_equal(rom.step([0.], [0.]), expected)
    with pytest.raises(ValueError):
        rom.basis[0, 0] = 2.


def test_reuses_existing_fitted_pod_and_projects_full_derivative():
    system, _ = models()
    snapshots = torch.tensor([[1., 0.], [2., 0.], [4., 0.], [5., 0.]])
    pod, _ = PODReducer.fit(snapshots, n_modes=1)
    rom = project_pod_lti(system, pod, sample_period_seconds=.1)
    z, u = np.array([[.5], [-.7]]), np.array([[2.], [3.]])
    x = rom.decode(z)
    expected = (x @ system.A.numpy().T + u @ system.B.numpy().T) @ rom.basis
    np.testing.assert_allclose(rom.derivative(z, u), expected)


@pytest.mark.parametrize("period", [0., -1., float("inf"), float("nan"), True, "1"])
def test_invalid_period(period):
    with pytest.raises(ValueError, match="采样周期"):
        project_pod_lti(*models(), sample_period_seconds=period)


@pytest.mark.parametrize("fault", ["basis", "nonfinite", "mean", "D", "complex"])
def test_invalid_source(fault):
    system, pod = models()
    if fault == "basis":
        pod.basis.mul_(2)
    elif fault == "nonfinite":
        system.A[0, 0] = float("nan")
    elif fault == "mean":
        pod.field_mean = torch.zeros(3)
    elif fault == "D":
        system.D = torch.zeros(2, 1)
    else:
        system.A = system.A.to(torch.complex128)
    with pytest.raises(ValueError):
        project_pod_lti(system, pod, sample_period_seconds=.1)


def test_no_broadcast_or_nonfinite_runtime_values():
    rom = project_pod_lti(*models(), sample_period_seconds=.1)
    with pytest.raises(ValueError, match="广播"):
        rom.step([[0.], [1.]], [1.])
    with pytest.raises(ValueError):
        rom.output([float("nan")], [0.])
    with pytest.raises(ValueError):
        rom.encode([1.])


def test_projection_does_not_claim_stability_preservation():
    system, pod = models()
    system.A.copy_(torch.tensor([[-1., 10.], [0., -1.]]))
    pod.basis.copy_(torch.tensor([[1.], [1.]]) / np.sqrt(2.))
    rom = project_pod_lti(system, pod, sample_period_seconds=.1)
    assert system.is_stable() and rom.A[0, 0] > 0 and rom.step_A[0, 0] > 1


def test_rollout_control_switch_output_time_and_no_hidden_state():
    rom = project_pod_lti(*models(), sample_period_seconds=.25)
    controls = np.array([[1.], [-2.], [0.]])
    times = np.arange(4) * .25
    result = rom.rollout([5., 0.], controls, times_seconds=times)
    expected = [5.]
    for control in controls[:, 0]:
        expected.append(2 * control + (expected[-1] - 2 * control) * np.exp(-.25))
    np.testing.assert_allclose(result["states"][:, 0], expected, atol=1e-12)
    np.testing.assert_allclose(result["outputs"][:, 0], 2 * np.array(expected[:-1]) + .4 * controls[:, 0])
    np.testing.assert_array_equal(result["output_times_seconds"], times[:-1])
    result["states"][:] = 99
    repeated = rom.rollout([5., 0.], controls, times_seconds=times)
    np.testing.assert_allclose(repeated["states"][:, 0], expected)
    np.testing.assert_array_equal(controls[:, 0], [1., -2., 0.])


def test_trajectory_error_separates_discarded_initial_coordinate():
    rom = project_pod_lti(*models(), sample_period_seconds=.25)
    times = np.arange(4) * .25
    controls = [[0.], [0.], [0.]]
    # Independent full-order analytic trajectory; second coordinate is lost.
    states = np.column_stack((5 * np.exp(-times), 2 * np.exp(-2 * times)))
    outputs = states[:-1, :1] * 2
    report = rom.evaluate_trajectory([5., 2.], controls, times_seconds=times,
                                     reference_states=states, reference_outputs=outputs)
    assert report["state_error"]["rmse_per_coordinate"][0] < 1e-12
    assert report["state_error"]["rmse_per_coordinate"][1] > 1
    assert report["output_error"]["max_abs_per_coordinate"][0] < 1e-12
    assert report["initial_projection_residual"] == [0., 2.]
    assert report["evaluation_scope"] == "supplied_trajectory_only"


def test_relative_error_zero_reference_is_not_hidden_by_epsilon():
    rom = project_pod_lti(*models(), sample_period_seconds=.25)
    result = rom.rollout([5., 0.], [[0.]], times_seconds=[0., .25])
    report = rom.evaluate_trajectory([5., 0.], [[0.]], times_seconds=[0., .25],
                                     reference_states=result["states"], reference_outputs=[[0.]])
    assert report["output_error"]["relative_l2_per_coordinate"] == [None]
    assert report["state_error"]["relative_l2_per_coordinate"] == [0., 0.]


@pytest.mark.parametrize("times", [[0., .25], [1., 1.25, 1.5], [0., .2, .5],
                                  [0., .25, .25], [0., .25, float("nan")],
                                  ["0", ".25", ".5"]])
def test_rollout_rejects_time_ambiguity(times):
    rom = project_pod_lti(*models(), sample_period_seconds=.25)
    with pytest.raises(ValueError):
        rom.rollout([5., 0.], [[0.], [0.]], times_seconds=times)


def test_rollout_reference_shape_initial_state_and_budget_rejections():
    rom = project_pod_lti(*models(), sample_period_seconds=.25)
    with pytest.raises(ValueError):
        rom.rollout([[5., 0.]], [[0.]], times_seconds=[0., .25])
    with pytest.raises(ValueError):
        rom.rollout([5., 0.], np.zeros((10001, 1)), times_seconds=np.arange(10002) * .25)
    for states, outputs in [([[5., 0.]], [[10.]]),
                            ([[4., 0.], [3., 0.]], [[8.]]),
                            ([[5., 0.], [3., 0.]], [[10.], [6.]])]:
        with pytest.raises(ValueError):
            rom.evaluate_trajectory([5., 0.], [[0.]], times_seconds=[0., .25],
                                    reference_states=states, reference_outputs=outputs)
