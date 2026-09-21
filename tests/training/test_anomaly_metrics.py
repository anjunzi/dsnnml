import numpy as np
import pytest

from dsnnml.training.anomaly_metrics import binary_anomaly_report


def test_tied_rank_auc_matches_independent_pairwise_definition():
    scores = np.array([0., 1., 1., 2., 3., 3.])
    labels = np.array([0, 0, 1, 0, 1, 1])
    positive, negative = scores[labels == 1, None], scores[None, labels == 0]
    expected = np.mean((positive > negative) + .5 * (positive == negative))
    result = binary_anomaly_report(scores, labels, 1.)
    assert result["metrics"]["roc_auc"] == pytest.approx(expected)
    assert result["metrics"]["recall"] == 2 / 3
    assert result["metrics"]["false_positive_rate"] == 1 / 3
    assert result["confusion_matrix"] == {"true_positive": 2, "false_positive": 1,
                                           "true_negative": 2, "false_negative": 1}


def test_no_detections_and_all_ties_are_explicit():
    result = binary_anomaly_report(np.ones(4), np.array([0, 1, 0, 1]), 1.)
    assert result["metrics"] == {"roc_auc": .5, "f1": 0., "precision": 0., "recall": 0., "false_positive_rate": 0.}


@pytest.mark.parametrize("scores,labels,threshold", [
    ([1, float("nan")], [0, 1], 1.), ([-1, 2], [0, 1], 1.),
    ([1, 2], [0, 0], 1.), ([1, 2], [0, 2], 1.), ([1], [0, 1], 1.),
    ([1, 2], [0, 1], True), ([1, 2], [0, 1], float("nan")), ([1, 2], [0, 1], -1.),
])
def test_invalid_metrics_inputs_are_rejected(scores, labels, threshold):
    with pytest.raises(ValueError):
        binary_anomaly_report(scores, labels, threshold)
