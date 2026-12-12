import io

import numpy as np
import pytest

from scripts.verify_annulus_coefficient_followup import load_regressor, proposed_conditions


def test_new_conditions_cannot_reuse_known_rows():
    conditions, fields = proposed_conditions(np.empty((0, 4)))
    assert conditions.shape == (128, 4) and fields.shape == (128, 512)
    with pytest.raises(ValueError, match="not disjoint"):
        proposed_conditions(conditions[:1])


@pytest.mark.parametrize("degree,dtype,valid", [(2, np.float64, True), (1, np.float64, False), (2, np.float32, False)])
def test_coefficients_require_frozen_quadratic_rank_four_contract(degree, dtype, valid):
    payload = io.BytesIO()
    np.savez_compressed(payload, degree=np.asarray(degree), weights=np.zeros((15, 4), dtype=dtype),
                        basis=np.eye(512, 4), mean=np.zeros(512))
    if valid:
        assert load_regressor(payload.getvalue())[0].shape == (15, 4)
    else:
        with pytest.raises(ValueError, match="invalid frozen"):
            load_regressor(payload.getvalue())
