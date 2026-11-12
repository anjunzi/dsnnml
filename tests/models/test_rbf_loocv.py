"""LOOCV must agree with actually leaving out each observed source point."""

import pytest
import torch

from dsnnml.models.reduction.rbf import RBFLifter, _loocv_error


def _leave_one_out_rmse(phi, samples, ridge):
    # Independent oracle: solve N smaller systems, never use inverse diagonals.
    errors = []
    for held_out in range(phi.shape[0]):
        keep = torch.arange(phi.shape[0]) != held_out
        reduced = phi[keep][:, keep]
        scale = reduced.diagonal().mean().abs() + 1e-12
        regularized = reduced + ridge * scale * torch.eye(len(reduced), dtype=phi.dtype)
        weights = torch.linalg.solve(regularized, samples[:, keep].t())
        predicted = phi[held_out, keep] @ weights
        errors.append(samples[:, held_out] - predicted)
    return float(torch.stack(errors).square().mean().sqrt())


def test_negative_inverse_diagonal_matches_actual_leave_one_out():
    # Smallest multiquadric example: two source points, one observed field.
    coords = torch.tensor([[0.], [1.]], dtype=torch.float64)
    phi = (torch.cdist(coords, coords).square() + 1.).sqrt()
    samples = torch.tensor([[1., 2.]], dtype=torch.float64)
    expected = _leave_one_out_rmse(phi, samples, 1e-6)
    assert _loocv_error(phi, samples, 1e-6) == pytest.approx(expected, rel=1e-10)


@pytest.mark.parametrize("c", [.05, .2, .8])
@pytest.mark.parametrize("ridge", [1e-6, .1])
def test_multiple_samples_match_independent_reduced_solves(c, ridge):
    coords = torch.tensor([[0.], [.2], [.6], [1.]], dtype=torch.float64)
    phi = (torch.cdist(coords, coords).square() + c * c).sqrt()
    samples = torch.tensor([[1., 2., -1., 0.], [0., .5, 2., -2.]], dtype=torch.float64)
    assert _loocv_error(phi, samples, ridge) == pytest.approx(
        _leave_one_out_rmse(phi, samples, ridge), rel=1e-9, abs=1e-10)


def test_automatic_shape_choice_minimizes_actual_leave_one_out_error():
    coords = torch.tensor([[0.], [.2], [.6], [1.]])
    samples = torch.stack((coords[:, 0], coords[:, 0].square()))
    candidates = torch.tensor([.1, .3, 1.])
    errors = [_leave_one_out_rmse(
        (torch.cdist(coords, coords).square() + float(c) ** 2).sqrt(), samples, 1e-6)
        for c in candidates]
    model, report = RBFLifter.fit(coords, coords, samples=samples, c_candidates=candidates)
    winner = min(range(len(errors)), key=errors.__getitem__)
    assert winner == 2  # Old clamping chose candidate 0 on these smooth fields.
    assert report.c == pytest.approx(float(candidates[winner]))
    assert report.loocv_error == pytest.approx(errors[winner], rel=5e-5)
    # Selecting the same explicit c must construct the same fixed operator.
    explicit, explicit_report = RBFLifter.fit(coords, coords, c=report.c)
    assert torch.equal(model.lift_operator, explicit.lift_operator)
    assert explicit_report.loocv_error != explicit_report.loocv_error  # Not computed.


@pytest.mark.parametrize("fault", ["zero_diagonal", "nonfinite"])
def test_undefined_loocv_rejected_not_turned_into_finite_score(fault):
    phi = torch.tensor([[0., 1.], [1., 0.]], dtype=torch.float64)
    if fault == "nonfinite":
        phi[0, 0] = float("nan")
    with pytest.raises(ValueError, match="LOOCV"):
        _loocv_error(phi, torch.tensor([[1., 2.]], dtype=torch.float64), 0.)
