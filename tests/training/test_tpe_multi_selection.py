import copy

import pytest

from dsnnml.training.tpe_multi_selection import summarize_tpe_multi_objective
from dsnnml.training.tpe_replay import next_tpe_event
from tests.training.test_tpe_multi_objective_replay import specification


def completed(values, priority=None):
    pytest.importorskip("optuna")
    spec, history = specification(), []
    spec["startup_trials"] = 16
    if priority:
        spec["multi_objective"]["selection"]["priority"] = priority
    index = 0
    while True:
        result = next_tpe_event(spec, history)
        if result["status"] != "append_event":
            assert result["status"] == "complete"
            return spec, history
        item = result["event"]
        history.append(item)
        if item["kind"] == "pending":
            item.update(kind="completed", value=list(values[index]))
            index += 1


def test_pareto_and_explicit_priority_do_not_authorize_delivery():
    spec, history = completed([[0.1, 100], [0.2, 50], [0.3, 200]])
    before = copy.deepcopy((spec, history))
    report = summarize_tpe_multi_objective(spec, history)
    numbers = [item["number"] + 1 for item in history if item["kind"] == "completed"]
    assert report["pareto_trials"] == numbers[:2]
    assert report["selected_trial"] == numbers[0]
    assert not report["numerical_evidence_verified"] and not report["delivery_authorized"]
    assert not report["training_performed"]
    assert (spec, history) == before


def test_parameter_first_uses_predeclared_priority_not_weighted_sum():
    spec, history = completed([[0.1, 100], [0.2, 50], [0.3, 200]],
                              ["trainable_parameter_count", "validation_standardized_mse"])
    report = summarize_tpe_multi_objective(spec, history)
    assert report["selection_values"] == {"validation_standardized_mse": 0.2,
                                          "trainable_parameter_count": 50}


def test_equal_vectors_keep_first_proposal_not_smallest_dense_index():
    spec, history = completed([[0.1, 100]] * 3)
    report = summarize_tpe_multi_objective(spec, history)
    assert len(report["pareto_trials"]) == 3
    assert report["selected_trial"] == report["pareto_trials"][0]


def test_pending_and_failed_histories_do_not_produce_partial_delivery():
    spec, history = completed([[0.1, 100]] * 3)
    last = next(item for item in reversed(history) if item["kind"] == "completed")
    for kind in ("pending", "failed"):
        changed = copy.deepcopy(history[:last["number"] + 1])
        changed[-1].update(kind=kind, value=None)
        with pytest.raises(ValueError, match="complete search"):
            summarize_tpe_multi_objective(spec, changed)


def test_changed_delivery_priority_cannot_reuse_old_history():
    spec, history = completed([[0.1, 100]] * 3)
    spec["multi_objective"]["selection"]["priority"].reverse()
    with pytest.raises(ValueError, match="identity"):
        summarize_tpe_multi_objective(spec, history)
