"""Real categorical architecture replay; no training or public admission."""

import copy
import json

import pytest

from dsnnml.domain.cnn_architecture import validate_cnn_definition
from dsnnml.training.tpe_replay import next_tpe_event
from tests.domain.test_cnn_architecture import draft


def specification():
    first = draft()
    second = copy.deepcopy(first)
    second["component_version"] = "2"
    second["architecture"]["blocks"][0]["out_channels"] = 8
    return {"version": "finite-tpe-architecture-replay-v1", "optuna_version": "4.5.0",
            "space": {"component_definition": [validate_cnn_definition(v, require_digest=False)
                                                for v in (first, second)], "lr": [.001, .002]},
            "seed": 7, "startup_trials": 2, "max_trials": 4, "max_suggestions": 24}


def test_architecture_events_match_continuous_real_sampler_and_are_detached():
    optuna = pytest.importorskip("optuna")
    spec, history = specification(), []
    before = copy.deepcopy(spec)
    choices = spec["space"]["component_definition"]
    mapping = {v["definition_sha256"]: v for v in choices}
    study = optuna.create_study(direction="minimize", sampler=optuna.samplers.TPESampler(
        seed=7, n_startup_trials=2, n_ei_candidates=24))
    seen = set()
    for _ in range(24):
        proposal = next_tpe_event(spec, history)
        if proposal["status"] == "complete":
            break
        assert proposal["status"] == "append_event"
        event = proposal["event"]
        trial = study.ask()
        digest = trial.suggest_categorical("component_definition", list(mapping))
        lr = trial.suggest_categorical("lr", [.001, .002])
        assert event["params"] == {"component_definition": mapping[digest], "lr": lr}
        assert event["number"] == trial.number
        history.append(event)
        key = (digest, lr)
        if key in seen:
            assert event["kind"] == "duplicate"
            study.tell(trial, state=optuna.trial.TrialState.FAIL)
        else:
            assert event["kind"] == "pending"
            pending = next_tpe_event(spec, json.loads(json.dumps(history)))
            assert pending == {"status": "resume_pending", "event": event}
            pending["event"]["params"]["component_definition"]["display_name"] = "changed"
            assert event["params"]["component_definition"] == mapping[digest]
            score = float(mapping[digest]["architecture"]["blocks"][0]["out_channels"]) + lr
            event.update(kind="completed", value=score)
            study.tell(trial, score)
        seen.add(key)
    assert len(history) > 2  # Includes suggestions beyond startup.
    assert next_tpe_event(spec, history)["status"] in {"complete", "suggestion_budget_exhausted"}
    assert spec == before


@pytest.mark.parametrize("fault", ["digest", "duplicate", "conflict", "legacy", "missing", "other_object"])
def test_invalid_architecture_space_never_creates_study(monkeypatch, fault):
    optuna = pytest.importorskip("optuna")
    spec = specification()
    values = spec["space"]["component_definition"]
    if fault == "digest":
        values[0]["architecture"]["blocks"][0]["out_channels"] = 7
    elif fault == "duplicate":
        values[1] = copy.deepcopy(values[0])
    elif fault == "conflict":
        raw = draft()
        raw["architecture"]["blocks"][0]["out_channels"] = 9
        values[1] = validate_cnn_definition(raw, require_digest=False)
    elif fault == "legacy":
        spec["version"] = "finite-tpe-replay-v1"
    elif fault == "missing":
        del spec["space"]["component_definition"]
    else:
        spec["space"]["other"] = [{"arbitrary": "object"}]
    monkeypatch.setattr(optuna, "create_study", lambda **kw: pytest.fail("invalid input reached sampler"))
    with pytest.raises(ValueError):
        next_tpe_event(spec, [])


@pytest.mark.parametrize("fault", ["nested_boolean_type", "other_valid_definition"])
def test_architecture_history_is_typed_and_must_replay(monkeypatch, fault):
    optuna = pytest.importorskip("optuna")
    spec = specification()
    event = next_tpe_event(spec, [])["event"]
    value = event["params"]["component_definition"]
    if fault == "nested_boolean_type":
        value["architecture"]["blocks"][0]["batch_norm"] = 1
        monkeypatch.setattr(optuna, "create_study", lambda **kw: pytest.fail("bad typed history reached sampler"))
    else:
        event["params"]["component_definition"] = next(
            copy.deepcopy(v) for v in spec["space"]["component_definition"] if v != value)
    with pytest.raises(ValueError, match="outside space|does not replay"):
        next_tpe_event(spec, [event])
