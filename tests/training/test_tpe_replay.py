import copy

import pytest

from dsnnml.training.tpe_replay import next_tpe_event


def spec():
    return {"version": "finite-tpe-replay-v1", "optuna_version": "4.5.0", "space": {"width": [1, 2, 3, 4]},
            "seed": 7, "startup_trials": 2, "max_trials": 4, "max_suggestions": 16}


def test_real_tpe_owned_pending_resume_and_bounded_duplicates():
    pytest.importorskip("optuna")
    config, history = spec(), []
    for _ in range(16):
        before = copy.deepcopy((config, history))
        result = next_tpe_event(config, history)
        assert (config, history) == before
        if result["status"] == "complete":
            break
        assert result["status"] == "append_event"
        event = result["event"]
        history.append(event)
        if event["kind"] == "pending":
            resumed = next_tpe_event(config, history)
            assert resumed == {"status": "resume_pending", "event": event}
            resumed["event"]["params"]["width"] = 999
            assert event["params"]["width"] != 999
            event.update(kind="completed", value=float(event["params"]["width"]))
    terminal = next_tpe_event(config, history)
    assert terminal["status"] in ("complete", "suggestion_budget_exhausted")
    assert len({tuple(e["params"].items()) for e in history if e["kind"] == "completed"}) == sum(
        e["kind"] == "completed" for e in history)


def test_failed_candidate_stops_and_cannot_have_following_event():
    pytest.importorskip("optuna")
    config = spec()
    event = next_tpe_event(config, [])["event"]
    event["kind"] = "failed"
    assert next_tpe_event(config, [event])["status"] == "failed"
    with pytest.raises(ValueError, match="must be last"):
        next_tpe_event(config, [event, event])


@pytest.mark.parametrize("bad", [True, float("nan"), float("inf"), "1", 10**1000])
def test_invalid_observations_rejected(bad):
    pytest.importorskip("optuna")
    config = spec()
    event = next_tpe_event(config, [])["event"]
    event.update(kind="completed", value=bad)
    with pytest.raises(ValueError, match="observation"):
        next_tpe_event(config, [event])


@pytest.mark.parametrize("field,value", [("seed", True), ("max_trials", 5), ("max_suggestions", 0),
                                        ("optuna_version", "unknown"), ("space", {"x": [1, True]}),
                                        ("space", {"x": [10**1000]})])
def test_bad_spec_rejected(field, value):
    config = spec()
    config[field] = value
    with pytest.raises(ValueError):
        next_tpe_event(config, [])


def test_tampered_history_and_version_rejected(monkeypatch):
    optuna = pytest.importorskip("optuna")
    config = spec()
    event = next_tpe_event(config, [])["event"]
    event["params"]["width"] = event["params"]["width"] % 4 + 1
    with pytest.raises(ValueError, match="does not replay"):
        next_tpe_event(config, [event])
    monkeypatch.setattr(optuna, "__version__", "other")
    with pytest.raises(ValueError, match="installed Optuna"):
        next_tpe_event(config, [])


def test_cancellation_stops_before_sampler_creation(monkeypatch):
    optuna = pytest.importorskip("optuna")
    monkeypatch.setattr(optuna, "create_study", lambda **kw: pytest.fail("unexpected Study"))
    class Token:
        def raise_if_requested(self, point):
            assert point == "tpe_replay_boundary"
            raise TimeoutError("root budget exhausted")
    with pytest.raises(TimeoutError, match="root budget"):
        next_tpe_event(spec(), [], cancellation_token=Token())


@pytest.mark.parametrize("seed", [0, 7, 41])
def test_replay_matches_continuous_real_study(seed):
    optuna = pytest.importorskip("optuna")
    config = spec()
    config.update(seed=seed, max_trials=8, max_suggestions=24,
                  space={"width": [1, 2, 3, 4], "lr": [0.001, 0.01]})
    continuous = optuna.create_study(direction="minimize", sampler=optuna.samplers.TPESampler(
        seed=seed, n_startup_trials=2, n_ei_candidates=24))
    history, seen = [], set()
    for _ in range(config["max_suggestions"]):
        result = next_tpe_event(config, history)
        if result["status"] == "complete":
            break
        assert result["status"] == "append_event"
        event = result["event"]
        trial = continuous.ask()
        expected = {name: trial.suggest_categorical(name, config["space"][name]) for name in sorted(config["space"])}
        assert event["number"] == trial.number and event["params"] == expected
        key = tuple(sorted(expected.items()))
        if key in seen:
            assert event["kind"] == "duplicate"
            continuous.tell(trial, state=optuna.trial.TrialState.FAIL)
        else:
            assert event["kind"] == "pending"
            score = float((expected["width"] - 2) ** 2 + expected["lr"])
            continuous.tell(trial, score)
            event.update(kind="completed", value=score)
            seen.add(key)
        history.append(event)
    assert len(seen) >= 2  # Exercise both startup and adaptive branches.
    expected_status = "complete" if len(seen) == config["max_trials"] else "suggestion_budget_exhausted"
    assert next_tpe_event(config, history) == {"status": expected_status, "event": None}


def test_budget_exhaustion_is_not_completion_and_pending_still_resumes():
    pytest.importorskip("optuna")
    config = spec()
    config.update(max_trials=4, max_suggestions=4)
    history = []
    for _ in range(4):
        event = next_tpe_event(config, history)["event"]
        history.append(event)
        if event["kind"] == "pending":
            assert next_tpe_event(config, history)["status"] == "resume_pending"
            event.update(kind="completed", value=float(event["params"]["width"]))
    assert sum(e["kind"] == "completed" for e in history) < 4
    assert next_tpe_event(config, history) == {"status": "suggestion_budget_exhausted", "event": None}


def test_cancel_during_replay_does_not_mutate_history():
    pytest.importorskip("optuna")
    config = spec()
    event = next_tpe_event(config, [])["event"]
    event.update(kind="completed", value=1.)
    history = [event]
    before = copy.deepcopy(history)
    class Token:
        calls = 0
        def raise_if_requested(self, point):
            self.calls += 1
            if self.calls == 3:
                raise TimeoutError("during replay")
    with pytest.raises(TimeoutError, match="during replay"):
        next_tpe_event(config, history, cancellation_token=Token())
    assert history == before


@pytest.mark.parametrize("change", ["identity", "number", "unknown", "duplicate", "score"])
def test_corrupt_event_rejected_before_optuna_creation(monkeypatch, change):
    optuna = pytest.importorskip("optuna")
    config = spec()
    event = next_tpe_event(config, [])["event"]
    if change == "identity":
        event["identity"] = "0" * 64
    elif change == "number":
        event["number"] = False
    elif change == "unknown":
        event["extra"] = "not allowed"
    elif change == "duplicate":
        event["kind"] = "duplicate"
    else:
        event["value"] = 1.
    monkeypatch.setattr(optuna, "create_study", lambda **kw: pytest.fail("invalid history reached Study"))
    with pytest.raises(ValueError):
        next_tpe_event(config, [event])
