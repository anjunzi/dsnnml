import copy
import hashlib
import json

import pytest

from dsnnml.training.tpe_replay import _validate, next_tpe_event


def specification():
    return {
        "version": "finite-tpe-multi-objective-replay-v1", "optuna_version": "4.5.0",
        "space": {"kernel_size": [1, 3, 5, 7]}, "seed": 7, "startup_trials": 1,
        "max_trials": 3, "max_suggestions": 32,
        "multi_objective": {
            "objectives": ["validation_standardized_mse", "trainable_parameter_count"],
            "selection": {"strategy": "lexicographic",
                          "priority": ["validation_standardized_mse", "trainable_parameter_count"]},
        },
    }


def event(spec, value):
    identity = hashlib.sha256(json.dumps(spec, sort_keys=True, separators=(",", ":"),
                                        allow_nan=False).encode()).hexdigest()
    return {"identity": identity, "number": 0, "params": {"kernel_size": 1},
            "kind": "completed", "value": value}


@pytest.mark.parametrize("value", [0.2, [0.2], [0.2, 10, 20], [True, 10], [-0.1, 10],
                                 [float("nan"), 10], [float("inf"), 10], [0.2, True],
                                 [0.2, 0], [0.2, 3.5], [0.2, 2**53 + 1]])
def test_invalid_vector_is_rejected_without_optuna(value):
    spec = specification()
    with pytest.raises(ValueError):
        _validate(spec, [event(spec, value)])


def test_priority_and_vector_order_are_part_of_recovery_identity():
    spec = specification()
    history = [event(spec, [0.2, 10])]
    _validate(spec, history)
    for field in ("objectives", "priority"):
        changed = copy.deepcopy(spec)
        target = changed["multi_objective"]
        if field == "priority":
            target = target["selection"]
        target[field].reverse()
        with pytest.raises(ValueError, match="identity"):
            _validate(changed, history)


def test_old_scalar_contract_cannot_accept_vector_or_new_fields():
    spec = specification()
    spec["version"] = "finite-tpe-replay-v1"
    with pytest.raises(ValueError, match="fields"):
        _validate(spec, [])
    del spec["multi_objective"]
    with pytest.raises(ValueError, match="observation"):
        _validate(spec, [event(spec, [0.2, 10])])


@pytest.mark.parametrize("startup,terminal", [(1, "suggestion_budget_exhausted"), (16, "complete")])
def test_real_multi_objective_tpe_replays_startup_and_adaptive_paths(startup, terminal):
    optuna = pytest.importorskip("optuna")
    assert optuna.__version__ == "4.5.0"
    spec, history = specification(), []
    spec["startup_trials"] = startup
    while True:
        before = copy.deepcopy(history)
        result = next_tpe_event(spec, history)
        assert history == before
        assert result == next_tpe_event(copy.deepcopy(spec), copy.deepcopy(history))
        if result["status"] != "append_event":
            assert result["status"] == terminal
            break
        item = result["event"]
        history.append(item)
        if item["kind"] == "pending":
            assert next_tpe_event(spec, history)["status"] == "resume_pending"
            item.update(kind="completed", value=[1 / item["params"]["kernel_size"],
                                                 item["params"]["kernel_size"] * 10])
    completed = sum(item["kind"] == "completed" for item in history)
    if terminal == "complete":
        assert completed == 3
    else:
        assert completed < 3 and len(history) == spec["max_suggestions"]
        assert any(item["kind"] == "duplicate" for item in history)
    assert len(history) <= spec["max_suggestions"]
