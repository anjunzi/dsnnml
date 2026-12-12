import numpy as np
import pytest

from scripts.diagnose_skab_reconstruction import attribution


def test_channel_errors_reproduce_window_score():
    values = np.zeros((2, 16, 8), dtype=np.float32)
    recon = values.copy()
    recon[:, :, 1] = 2.
    result = attribution(values, recon, np.array([.5, .5]))
    assert result["sensors"][1]["error_share"] == 1.
    assert result["mean_score"] == .5


def test_parity_failure_stops_attribution():
    values = np.zeros((2, 16, 8))
    with pytest.raises(AssertionError):
        attribution(values, values, np.ones(2))


def test_zero_error_is_not_fabricated_as_equal_shares():
    values = np.zeros((2, 16, 8))
    assert all(row["error_share"] is None for row in attribution(values, values, np.zeros(2))["sensors"])


@pytest.mark.parametrize("bad", [float("nan"), float("inf")])
def test_nonfinite_reconstruction_rejected(bad):
    values = np.zeros((2, 16, 8))
    recon = values.copy()
    recon[0, 0, 0] = bad
    with pytest.raises(ValueError):
        attribution(values, recon, np.zeros(2))
