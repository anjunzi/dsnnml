import numpy as np
import pytest

from scripts.run_annulus_field_benchmark import RINGS, SECTORS, reference_arrays
from scripts.verify_annulus_physics_shift import INNER, SHIFT_SEED, harmonic_field, radial_mode


def test_shift_keeps_outer_trace_and_changes_inner_boundary():
    x, original = reference_arrays(32, SHIFT_SEED)
    original = original.reshape(-1, RINGS, SECTORS)
    shifted = harmonic_field(x).reshape(-1, RINGS, SECTORS)
    np.testing.assert_allclose(shifted[:, -1], original[:, -1], atol=1e-7)
    np.testing.assert_allclose(shifted[:, 0], 0., atol=1e-12)
    assert np.max(np.abs(shifted[:, 0] - original[:, 0])) > .1


@pytest.mark.parametrize("mode", [1, 2, 3])
def test_radial_profiles_satisfy_separated_laplace_equation(mode):
    r = np.linspace(INNER + .01, .99, 10)
    delta = 1e-4
    left, middle, right = (radial_mode(r + offset, mode) for offset in (-delta, 0, delta))
    residual = (right - 2 * middle + left) / delta**2 + (right - left) / (2 * delta * r) - mode**2 * middle / r**2
    np.testing.assert_allclose(residual, 0., atol=1e-5)
