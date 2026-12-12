import numpy as np
import pytest

from scripts.run_annulus_coefficient_candidates import features, fit_coefficients


def test_quadratic_column_order_includes_all_pairs_once():
    x = np.asarray([[2., 3., 5., 7.]])
    np.testing.assert_array_equal(features(x, 1), [[1., 2., 3., 5., 7.]])
    np.testing.assert_array_equal(features(x, 2), [[1., 2., 3., 5., 7., 4., 6., 10., 14., 9., 15., 21., 25., 35., 49.]])
    with pytest.raises(ValueError, match="four-column"):
        features(x[:, :3], 2)


def test_quadratic_can_recover_cross_products_from_train_only():
    rng = np.random.default_rng(12)
    x = rng.uniform(-1, 1, (256, 4))

    def target(a):
        return np.column_stack((a[:, 0] + a[:, 1], a[:, 2] * a[:, 3] + a[:, 2] ** 2))

    train, val = x[:192], x[192:]
    linear = features(val, 1) @ fit_coefficients(train, target(train), 1)
    quadratic = features(val, 2) @ fit_coefficients(train, target(train), 2)
    assert np.sqrt(np.square(quadratic - target(val)).mean()) < .001
    assert np.sqrt(np.square(linear - target(val)).mean()) > .1
