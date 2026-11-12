"""Actual Optuna replay with pure seed receipts; no model training."""

import copy

import pytest

from dsnnml.training.tpe_replay import next_tpe_event
from dsnnml.training.tpe_seed_observation import seeded_tpe_observation


def setup():
    spec = dict(version="finite-tpe-replay-v1", optuna_version="4.5.0",
                space={"lr": [.001, .002]}, seed=7, startup_trials=2, max_trials=2, max_suggestions=8)
    history = [next_tpe_event(spec, [])["event"]]
    policy = dict(training_seeds=[3, 7], aggregation="mean", delivery_seed=7, max_evaluations=4)
    return spec, history, policy


def run(spec, history, policy, rows, **kwargs):
    return seeded_tpe_observation(spec, history, policy, rows, epochs=2,
                                  max_reserved_epochs=kwargs.get("budget", 10))


def receipts(identity):
    return [dict(identity=identity, seed=s, value=v, evidence_sha256=d * 64)
            for s, v, d in [(3, 2., "a"), (7, 6., "b")]]


@pytest.mark.parametrize("aggregation,expected", [("mean", 4.), ("worst", 6.)])
def test_ordered_partial_recovery_single_feedback_and_frozen_delivery(aggregation, expected):
    spec, history, policy = setup()
    policy["aggregation"] = aggregation
    pending = run(spec, history, policy, [])
    assert pending["next_seed"] == 3 and pending["event"] is None
    rows = receipts(pending["identity"])
    partial = run(spec, history, policy, rows[:1])
    assert partial["next_seed"] == 7 and partial["event"] is None
    result = run(spec, history, policy, rows)
    assert result["event"]["value"] == expected and result["population_std"] == 2
    assert result["delivery_seed"] == 7  # Not the better-scoring seed 3.
    assert result["planned_epochs"] == 8 and result["planned_evaluations"] == 4
    assert run(spec, history, policy, copy.deepcopy(rows)) == result
    assert history[0]["kind"] == "pending" and history[0]["value"] is None
    with pytest.raises(ValueError, match="pending"):
        run(spec, [result["event"]], policy, rows)
    result["observations"][0]["value"] = 99
    assert rows[0]["value"] == 2


@pytest.mark.parametrize("change", ["seed", "identity", "nan", "bool", "digest", "duplicate", "extra", "reorder"])
def test_reject_invalid_or_wrong_candidate_evidence(change):
    spec, history, policy = setup()
    rows = receipts(run(spec, history, policy, [])["identity"])
    if change == "seed":
        rows[0]["seed"] = True
    elif change == "identity":
        rows[0]["identity"] = "0" * 64
    elif change == "nan":
        rows[0]["value"] = float("nan")
    elif change == "bool":
        rows[0]["value"] = True
    elif change == "digest":
        rows[0]["evidence_sha256"] = "bad"
    elif change == "duplicate":
        rows[1]["evidence_sha256"] = rows[0]["evidence_sha256"]
    elif change == "extra":
        rows[0]["test_loss"] = 0
    else:
        rows.reverse()
    with pytest.raises(ValueError):
        run(spec, history, policy, rows)


@pytest.mark.parametrize("field,value", [("aggregation", "worst"), ("delivery_seed", 3),
                                        ("training_seeds", [7, 3]), ("max_evaluations", 5)])
def test_policy_change_invalidates_partial_evidence(field, value):
    spec, history, policy = setup()
    rows = receipts(run(spec, history, policy, [])["identity"])[:1]
    policy[field] = value
    with pytest.raises(ValueError, match="identity"):
        run(spec, history, policy, rows)


def test_budget_and_failed_candidate_cannot_be_skipped():
    spec, history, policy = setup()
    with pytest.raises(ValueError, match="budget"):
        run(spec, history, policy, [], budget=7)
    history[0]["kind"] = "failed"
    with pytest.raises(ValueError, match="pending"):
        run(spec, history, policy, [])
