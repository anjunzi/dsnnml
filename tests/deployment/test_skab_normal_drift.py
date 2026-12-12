import numpy as np
import pytest

from scripts.diagnose_skab_normal_drift import coverage


def test_drift_is_based_on_training_range_not_probe_range():
    train = np.asarray([[[0., 0.], [2., 2.]]])
    probe = np.asarray([[[3., 1.], [4., 1.]]])
    result = coverage(train, probe, np.ones(2), np.ones(2))
    assert result[0]["outside_training_range_fraction"] == 1.
    assert result[1]["outside_training_range_fraction"] == 0.
    assert result[0]["standardized_input_energy_share"] == 1.
    assert result[1]["rms_z"] == 0.


def test_coverage_rejects_bad_scales():
    data = np.ones((1, 2, 2))
    with pytest.raises(ValueError, match="positive sensor scales"):
        coverage(data, data, np.ones(2), np.zeros(2))
