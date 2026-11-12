"""Minimal synthetic CPU complete-episode recovery, never the long SAC benchmark."""

from copy import deepcopy

import onnx  # noqa: F401 -- native import order
import pytest
import torch

from dsnnml.models.drl.sac import SACAgent
from dsnnml.training.sac_offline import fit_sac, load_control_environment
from tests.models.test_sac_designed import definition
from tests.service.test_sac_simulation import environment


@pytest.fixture(scope="module")
def case(tmp_path_factory):
    path = tmp_path_factory.mktemp("sac-resume") / "environment.npz"
    data = load_control_environment(environment(path).local_path())
    p = dict(episodes=2, horizon=4, batch_size=2, component_definition=definition([4, 3], [5]))
    states = []
    policy, report = fit_sac(data, p, training_id="order-one", on_episode=states.append)
    unchanged, original = fit_sac(data, p)
    assert report["history"] == original["history"] and report["test"] == original["test"]
    assert all(torch.equal(value, unchanged.state_dict()[key]) for key, value in policy.state_dict().items())
    return data, p, states, policy, report


@pytest.mark.parametrize("index", [0, 1])
def test_episode_resume_matches_uninterrupted(case, index, monkeypatch):
    data, p, snapshots, expected, before = case
    state = deepcopy(snapshots[index])
    copied, calls = [], []
    original = SACAgent.update

    def update(*a, **k):
        calls.append(True)
        return original(*a, **k)

    monkeypatch.setattr(SACAgent, "update", update)
    global_rng = torch.get_rng_state().clone()
    actual, after = fit_sac(data, p, training_id="order-one", resume=state, on_resume=copied.append)
    assert torch.equal(global_rng, torch.get_rng_state())
    assert after["resumed_from_episode"] == index + 1
    assert after["resume_supported"] and after["recovery_granularity"] == "completed_episode"
    assert len(calls) == (4 if index == 0 else 0)
    assert state["optimizers"]["actor_opt"]["state"][0]["step"].item() == snapshots[index]["updates"]
    assert copied[0]["completed_episode"] == index + 1
    for key in ("history", "updates", "best_episode", "test"):
        assert before[key] == after[key]
    assert all(torch.equal(value, actual.state_dict()[key]) for key, value in expected.state_dict().items())


def test_warmup_without_updates_can_resume(case):
    data = case[0]
    p = dict(episodes=2, horizon=4, batch_size=6, hidden=4)
    states = []
    expected, before = fit_sac(data, p, training_id="warmup", on_episode=states.append)
    assert states[0]["updates"] == 0 and states[0]["best_state_dict"] is None
    actual, after = fit_sac(data, p, training_id="warmup", resume=states[0])
    assert after["updates"] == 3 and before["history"] == after["history"]
    assert all(torch.equal(value, actual.state_dict()[key]) for key, value in expected.state_dict().items())


def test_safety_termination_replay_and_selection(case):
    data = deepcopy(case[0])
    data["B"][:] = 100
    p = dict(episodes=2, horizon=4, batch_size=1, hidden=4)
    states = []
    expected, before = fit_sac(data, p, training_id="safety", on_episode=states.append)
    assert states[0]["episode_lengths"] == [1]
    actual, after = fit_sac(data, p, training_id="safety", resume=states[0])
    assert before["history"] == after["history"] and before["updates"] == after["updates"]
    assert all(torch.equal(value, actual.state_dict()[key]) for key, value in expected.state_dict().items())


@pytest.mark.parametrize("fault", ["policy_only", "identity", "parameters", "environment", "episode", "length",
    "updates", "q_target", "network_nan", "best", "history", "temperature", "optimizer", "moment", "adam_step",
    "replay_shape", "replay_ptr", "replay_reward", "replay_terminal", "torch_rng", "numpy_rng"])
def test_corrupt_state_rejected_before_update_without_rng_change(case, monkeypatch, fault):
    data, p, states, _, _ = case
    state, data, p = deepcopy(states[0]), deepcopy(data), deepcopy(p)
    if fault == "policy_only":
        state = dict(schema="sac-designed-policy-v1", state_dict={})
    elif fault == "identity":
        state["context"]["training_id"] = "foreign"
    elif fault == "parameters":
        p["episodes"] = 3
    elif fault == "environment":
        data["test_initial_states"] *= .5
    elif fault == "episode":
        state["completed_episode"] = True
    elif fault == "length":
        state["episode_lengths"] = [2]
    elif fault == "updates":
        state["updates"] += 1
    elif fault == "q_target":
        del state["networks"]["q1_t"]
    elif fault == "network_nan":
        next(iter(state["networks"]["actor"].values())).fill_(float("nan"))
    elif fault == "best":
        state["best_episode"] = 0
    elif fault == "history":
        state["history"][0]["mean_return"] = float("nan")
    elif fault == "temperature":
        state["log_alpha"].fill_(float("inf"))
    elif fault == "optimizer":
        del state["optimizers"]["alpha_opt"]
    elif fault == "moment":
        state["optimizers"]["alpha_opt"]["state"][0]["exp_avg_sq"].fill_(-1)
    elif fault == "adam_step":
        state["optimizers"]["actor_opt"]["state"][0]["step"] += 1
    elif fault == "replay_shape":
        state["replay"]["s"] = torch.zeros(1, 1)
    elif fault == "replay_ptr":
        state["replay"]["ptr"] = 0
    elif fault == "replay_reward":
        state["replay"]["r"][0] += 1
    elif fault == "replay_terminal":
        state["replay"]["done"][0] = 1
    elif fault == "torch_rng":
        state["torch_rng_state"] = torch.zeros(1, dtype=torch.uint8)
    else:
        state["numpy_rng_state"]["state"]["inc"] = 2
    monkeypatch.setattr(SACAgent, "update", lambda *a: pytest.fail("invalid state must not update"))
    before = torch.get_rng_state().clone()
    with pytest.raises(ValueError):
        fit_sac(data, p, training_id="order-one", resume=state)
    assert torch.equal(before, torch.get_rng_state())


def test_weights_only_roundtrip_and_owned_callback(case, tmp_path):
    data, p, states, _, before = case
    path = tmp_path / "own-state.pt"
    torch.save(states[0], path)
    state = torch.load(path, map_location="cpu", weights_only=True)
    _, after = fit_sac(data, p, training_id="order-one", resume=state)
    assert before["history"] == after["history"]
    with pytest.raises(ValueError, match="owned"):
        fit_sac(data, p, resume=state)
    with pytest.raises(ValueError, match="CPU-only"):
        fit_sac(data, {"hidden": 4}, training_id="order-one", device="cuda:0")


def test_failure_inside_episode_replays_only_uncommitted_work(case):
    data, p, _, expected, before = case
    states, steps = [], []

    def check(point):
        if point == "sac_train_step":
            steps.append(True)
            if len(steps) == 7:
                raise RuntimeError("injected middle episode failure")

    with pytest.raises(RuntimeError, match="injected"):
        fit_sac(data, p, training_id="order-one", check=check, on_episode=states.append)
    assert len(states) == 1
    actual, after = fit_sac(data, p, training_id="order-one", resume=states[0])
    assert before["history"] == after["history"]
    assert all(torch.equal(value, actual.state_dict()[key]) for key, value in expected.state_dict().items())
