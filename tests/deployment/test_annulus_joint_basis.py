import numpy as np

from scripts.run_annulus_joint_basis import choose_rank, fit_joint


def test_joint_pod_uses_supplied_training_snapshots_and_reconstructs_union():
    first = np.array([[1., 0., 0.], [-1., 0., 0.]])
    second = np.array([[0., 2., 0.], [0., -2., 0.]])
    mean, basis, singular = fit_joint([first, second])
    np.testing.assert_allclose(mean, 0.)
    snapshots = np.concatenate([first, second])
    np.testing.assert_allclose(((snapshots - mean) @ basis[:, :2]) @ basis[:, :2].T + mean, snapshots)
    assert singular[2] == 0


def test_rank_choice_is_worst_regime_not_best_regime_and_prefers_lower_on_tie():
    assert choose_rank({"4": {"worst_regime_rmse": .2}, "8": {"worst_regime_rmse": .1}}) == "8"
    assert choose_rank({"8": {"worst_regime_rmse": .1}, "4": {"worst_regime_rmse": .1}}) == "4"
