import numpy as np
import pytest

from scripts.diagnose_frozen_benchmarks import delta_ridge, paired_metrics, pinned, summarize


def test_alarm_fraction_uses_strict_frozen_threshold():
    report = summarize(np.asarray([1., 2., 3.]), 2.)
    assert report["alarm_count"] == 1 and report["alarm_fraction"] == pytest.approx(1 / 3)


def test_delta_probe_does_not_fit_validation_labels():
    train = np.asarray([[1., 11.], [2., 12.], [3., 13.]])
    np.testing.assert_allclose(delta_ridge(train, np.asarray([[4., -100.], [5., 100.]])), [14., 15.])
    assert paired_metrics(np.asarray([0., 2.]), np.asarray([1., 1.])) == dict(mae=1., rmse=1., bias=0.)


def test_frozen_identity_rejects_mismatch(tmp_path):
    path = tmp_path / "artifact"
    path.write_bytes(b"changed")
    with pytest.raises(ValueError, match="artifact changed"):
        pinned(path, "0" * 64)
