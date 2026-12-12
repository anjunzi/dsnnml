import math

import numpy as np
import pytest

from scripts.run_cifar100_validation import validation_metrics, winner


def test_winner_is_selected_by_loss_not_accuracy_or_input_order():
    candidates = {"lr-010": {"validation_cross_entropy": 4.5, "top1": 1.},
                  "lr-003": {"validation_cross_entropy": 4.4, "top1": 0.}}
    assert winner(candidates) == "lr-003"
    candidates["lr-010"]["validation_cross_entropy"] = 4.4
    assert winner(candidates) == "lr-003"
    candidates["lr-010"]["validation_cross_entropy"] = float("nan")
    with pytest.raises(ValueError, match="invalid validation"):
        winner(candidates)
    with pytest.raises(ValueError, match="both frozen"):
        winner({"lr-003": candidates["lr-003"]})


def test_tied_classifier_ranks_are_stable_and_loss_is_finite():
    logits = np.full((2, 100), 10000., dtype=np.float32)
    y = np.asarray([0, 4])
    result = validation_metrics(logits, y)
    assert result["top1"] == .5 and result["top5"] == 1.
    assert result["validation_cross_entropy"] == pytest.approx(math.log(100))
    with pytest.raises(ValueError, match="invalid classification"):
        validation_metrics(logits, np.asarray([0, 100]))
