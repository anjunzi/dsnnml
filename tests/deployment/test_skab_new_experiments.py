import hashlib

import numpy as np
import pytest

from scripts.verify_skab_new_experiments import score, verify_blob


def test_source_identity_fails_closed():
    raw = b"test"
    digest = hashlib.sha1(b"blob 4\0test").hexdigest()
    verify_blob(raw, 4, digest)
    with pytest.raises(ValueError, match="identity changed"):
        verify_blob(raw + b"x", 4, digest)


def test_scores_are_not_used_to_recalibrate_threshold():
    class Model:
        def run(self, names, feed):
            return [np.array([[1., 0.], [3., 1.], [4., 1.], [2., 0.]])]

    scores, report = score(Model(), np.zeros((4, 16, 8)), np.array([0, 0, 1, 1]), 2.)
    assert report["confusion_matrix"] == dict(true_positive=1, false_positive=1, true_negative=1, false_negative=1)
    assert scores.tolist() == [1., 3., 4., 2.]
    with pytest.raises(ValueError, match="threshold"):
        score(Model(), np.zeros((4, 16, 8)), np.array([0, 0, 1, 1]), 3.)
