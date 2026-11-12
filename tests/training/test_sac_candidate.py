"""Bounded internal candidate CPU checks, at most two four-step episodes per fit."""

from copy import deepcopy

import onnx  # noqa: F401 -- native import order
import pytest
import torch

from dsnnml.models.drl.sac import SACAgent
from dsnnml.training.sac_offline import fit_sac, load_control_environment
from tests.models.test_sac_designed import definition
from tests.service.test_sac_simulation import environment


@pytest.fixture(scope="module", params=["preset", "designed"])
def parent(tmp_path_factory, request):
    path = tmp_path_factory.mktemp("sac-candidate") / "environment.npz"
    data = load_control_environment(environment(path).local_path())
    parameters = dict(episodes=2, horizon=4, batch_size=2)
    if request.param == "preset":
        parameters["hidden"] = 4
    else:
        parameters["component_definition"] = definition([4, 3], [5])
    emitted = []
    policy, _ = fit_sac(data, parameters, training_id="parent-order", on_selected_weights=emitted.append)
    weights = emitted[0]
    source = dict(weights=weights, context=weights["context"], policy_state=deepcopy(policy.state_dict()), environment=data)
    new_data = deepcopy(data)
    for split in ("train", "validation", "test"):
        new_data[split + "_initial_states"] *= .7
    return source, new_data, dict(parameters, lr=.0001, seed=19)


def test_inherits_all_networks_but_resets_optimizer_budget_and_replay(parent, monkeypatch):
    source, data, parameters = deepcopy(parent)
    before = deepcopy(source)
    original, starts = SACAgent.update, []

    def update(agent, batch):
        if not starts:
            for name, state in source["weights"]["networks"].items():
                assert all(torch.equal(value, getattr(agent, name).state_dict()[key]) for key, value in state.items())
            assert torch.equal(agent.log_alpha, source["weights"]["log_alpha"])
            assert not agent.actor_opt.state and not agent.q_opt.state and not agent.alpha_opt.state
            assert agent.actor_opt.param_groups[0]["lr"] == parameters["lr"]
        starts.append(True)
        return original(agent, batch)

    monkeypatch.setattr(SACAgent, "update", update)
    states = []
    _, report = fit_sac(data, parameters, training_id="child-order", candidate=source, on_episode=states.append)
    assert report["updates"] == len(starts) == 7 and report["resumed_from_episode"] == 0
    assert states[0]["replay"]["size"] == 4 and states[0]["updates"] == 3
    assert states[0]["optimizers"]["actor_opt"]["state"][0]["step"].item() == 3
    assert report["candidate_initialization"]["parent_training_id"] == "parent-order"
    assert states[0]["context"]["training_id"] == "child-order"
    assert all(torch.equal(value, source["weights"]["networks"][name][key])
               for name, state in before["weights"]["networks"].items() for key, value in state.items())


@pytest.mark.parametrize("episode", [0, 1])
def test_retry_restores_child_without_installing_parent_again(parent, monkeypatch, episode):
    source, data, parameters = deepcopy(parent)
    states = []
    expected, before = fit_sac(data, parameters, training_id="child-order", candidate=source, on_episode=states.append)

    def forbidden(*a, **k):
        pytest.fail("retry must not overwrite child state with parent")

    monkeypatch.setattr("dsnnml.training.sac_candidate.initialize_candidate", forbidden)
    rng = torch.get_rng_state().clone()
    actual, after = fit_sac(data, parameters, training_id="child-order", candidate=source, resume=states[episode])
    assert torch.equal(rng, torch.get_rng_state())
    assert after["resumed_from_episode"] == episode + 1
    for key in ("history", "best_episode", "updates", "test", "candidate_initialization"):
        assert before[key] == after[key]
    assert all(torch.equal(value, actual.state_dict()[key]) for key, value in expected.state_dict().items())
    with pytest.raises(ValueError):
        fit_sac(data, parameters, training_id="child-order", resume=states[episode])


@pytest.mark.parametrize("fault", ["weights", "gamma", "dynamics", "overlap", "same_order", "candidate_parent", "architecture", "width", "no_owner"])
def test_invalid_candidate_rejected_before_update(parent, monkeypatch, fault):
    source, data, parameters = deepcopy(parent)
    owner = "child-order"
    if fault == "weights":
        source["weights"]["content_sha256"] = "0" * 64
    elif fault == "gamma":
        parameters["gamma"] = .9
    elif fault == "dynamics":
        data["A"] *= .5
    elif fault == "overlap":
        data["test_initial_states"] = source["environment"]["train_initial_states"].copy()
    elif fault == "same_order":
        owner = "parent-order"
    elif fault == "candidate_parent":
        source["context"]["candidate"] = {}
    elif fault == "architecture":
        if "component_definition" in parameters:
            del parameters["component_definition"]
            parameters["hidden"] = 4
        else:
            del parameters["hidden"]
            parameters["component_definition"] = definition([4, 4], [4, 4])
    elif fault == "width":
        if "component_definition" in parameters:
            parameters["component_definition"] = definition([5, 3], [5])
        else:
            parameters["hidden"] = 5
    else:
        owner = None
    monkeypatch.setattr(SACAgent, "update", lambda *a, **k: pytest.fail("must reject before update"))
    with pytest.raises(ValueError):
        fit_sac(data, parameters, training_id=owner, candidate=source)


@pytest.mark.parametrize("change", ["valid_other_parent", "budget", "ordinary_progress"])
def test_retry_identity_cannot_be_rebound(parent, monkeypatch, change):
    from dsnnml.models.drl.sac import SACConfig
    from dsnnml.training.sac_parent_weights import capture_selected_weights
    from dsnnml.training.sac_resume import recovery_context

    source, data, parameters = deepcopy(parent)
    states = []
    fit_sac(data, parameters, training_id="child-order",
            candidate=None if change == "ordinary_progress" else source, on_episode=states.append)
    if change == "budget":
        parameters["episodes"] = 1
    elif change == "valid_other_parent":
        # Construct a different, internally consistent parent, not just a bad hash.
        p = source["context"]["parameters"]
        with torch.random.fork_rng(devices=[]):
            agent = SACAgent(SACConfig(1, 1, hidden=p.get("hidden"), gamma=p["gamma"], tau=p["tau"],
                                      lr=p["lr"], component_definition=p.get("component_definition")))
        for name, state in source["weights"]["networks"].items():
            getattr(agent, name).load_state_dict(state)
        with torch.no_grad():
            agent.log_alpha.copy_(source["weights"]["log_alpha"])
        source["context"] = recovery_context(source["environment"], p, "other-parent-order")
        source["weights"] = capture_selected_weights(agent, source["context"], source["weights"]["selected_episode"])
    monkeypatch.setattr(SACAgent, "update", lambda *a, **k: pytest.fail("identity mismatch must reject before update"))
    with pytest.raises(ValueError, match="identity/configuration"):
        fit_sac(data, parameters, training_id="child-order", candidate=source, resume=states[0])


@pytest.fixture(scope="module")
def candidate_parent(parent):
    source, data, parameters = deepcopy(parent)
    selected = []
    policy, _ = fit_sac(data, parameters, training_id="generation-one", candidate=source,
                        on_selected_weights=selected.append)
    weights = selected[0]
    source = dict(weights=weights, context=weights["context"],
                  policy_state=deepcopy(policy.state_dict()), environment=data)
    new_data = deepcopy(data)
    for split in ("train", "validation", "test"):
        new_data[split + "_initial_states"] *= .7
    return source, new_data, parameters


def test_second_generation_inherits_direct_parent_and_retries(candidate_parent, monkeypatch):
    source, data, parameters = deepcopy(candidate_parent)
    original, updates = SACAgent.update, []

    def update(agent, batch):
        if not updates:
            for name, state in source["weights"]["networks"].items():
                assert all(torch.equal(value, getattr(agent, name).state_dict()[key])
                           for key, value in state.items())
            assert torch.equal(agent.log_alpha, source["weights"]["log_alpha"])
            assert not agent.actor_opt.state and not agent.q_opt.state and not agent.alpha_opt.state
        updates.append(True)
        return original(agent, batch)

    monkeypatch.setattr(SACAgent, "update", update)
    states = []
    expected, report = fit_sac(data, parameters, training_id="generation-two", candidate=source,
                               on_episode=states.append)
    assert len(updates) == 7 and states[0]["replay"]["size"] == 4
    identity = report["candidate_initialization"]
    assert identity["parent_training_id"] == "generation-one"
    assert identity["parent_weights_sha256"] == source["weights"]["content_sha256"]
    assert len(identity) == 5  # Only direct lineage, no nested ancestry.
    monkeypatch.setattr("dsnnml.training.sac_candidate.initialize_candidate",
                        lambda *a, **k: pytest.fail("retry cannot reinstall direct parent"))
    actual, resumed = fit_sac(data, parameters, training_id="generation-two", candidate=source,
                              resume=states[0])
    for key in ("history", "best_episode", "updates", "test", "candidate_initialization"):
        assert report[key] == resumed[key]
    assert all(torch.equal(value, actual.state_dict()[key]) for key, value in expected.state_dict().items())


@pytest.mark.parametrize("fault", ["self", "digest", "bool_episode", "nested", "changed_lineage"])
def test_candidate_parent_lineage_rejected_before_updates(candidate_parent, monkeypatch, fault):
    source, data, parameters = deepcopy(candidate_parent)
    identity = source["context"]["candidate"]
    if fault == "self":
        identity["parent_training_id"] = source["context"]["training_id"]
    elif fault == "digest":
        identity["parent_environment_sha256"] = "bad"
    elif fault == "bool_episode":
        identity["parent_selected_episode"] = True
    elif fault == "nested":
        identity["candidate"] = deepcopy(identity)
    else:
        identity["parent_training_id"] = "another-valid-order"
    monkeypatch.setattr(SACAgent, "update", lambda *a, **k: pytest.fail("must reject before updates"))
    rng = torch.get_rng_state().clone()
    with pytest.raises(ValueError):
        fit_sac(data, parameters, training_id="generation-two", candidate=source)
    assert torch.equal(rng, torch.get_rng_state())
