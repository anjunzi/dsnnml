import numpy as np
import pytest

from scripts.diagnose_annulus_pod_gnn import decompose


def test_pod_projection_separates_representable_and_truncated_error():
    result = decompose(np.array([[3., 4.]]), np.array([[0., 0.]]), np.array([[1.], [0.]]), np.zeros(2))
    assert result["full_rmse"] ** 2 == pytest.approx(12.5)
    assert result["pod_oracle_rmse"] ** 2 == pytest.approx(8.)
    assert result["retained_coefficient_field_rmse"] ** 2 == pytest.approx(4.5)
    assert result["retained_coefficient_mse_share"] == pytest.approx(.36)


def test_a_prediction_outside_the_basis_is_not_misattributed_to_coefficients():
    result = decompose(np.array([[3., 4.]]), np.array([[3., 2.]]), np.array([[1.], [0.]]), np.zeros(2))
    assert result["prediction_outside_pod_rmse"] ** 2 == pytest.approx(2.)
    assert result["orthogonal_remainder_mse"] == pytest.approx(2.)
    assert result["retained_coefficient_mse_share"] == 0.
