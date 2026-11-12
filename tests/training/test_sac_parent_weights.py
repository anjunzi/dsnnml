"""Internal weight contract only: no optimizer steps, fit, service or file loads."""

from copy import deepcopy

import onnx  # noqa: F401 -- Windows native import order
import pytest
import torch

from dsnnml.domain.sac_contract import sac_parameters
from dsnnml.models.drl.sac import SACAgent, SACConfig
from dsnnml.training.sac_parent_weights import capture_selected_weights, validate_selected_weights
from tests.models.test_sac_designed import definition


@pytest.fixture(params=["designed", "preset"])
def case(request):
    with torch.random.fork_rng(devices=[]):
        if request.param == "designed":
            agent = SACAgent(SACConfig(2, 1, hidden=None, component_definition=definition([4, 3], [5])))
        else:
            agent = SACAgent(SACConfig(2, 1, hidden=4))
    architecture = (dict(component_definition=agent.config.component_definition)
                    if request.param == "designed" else dict(hidden=4))
    context = dict(training_id="parent-order", device="cpu", state_dim=2, action_dim=1,
                   environment_sha256="a" * 64,
                   parameters=sac_parameters(dict(episodes=2, **architecture)))
    policy = {"actor." + key: value.detach().clone() for key, value in agent.actor.state_dict().items()}
    return agent, context, policy


def test_capture_is_detached_complete_and_does_not_change_rng_or_agent(case):
    agent, context, policy = case
    rng = torch.get_rng_state().clone()
    payload = capture_selected_weights(agent, context, 1)
    validate_selected_weights(payload, agent, context, 1, policy)
    assert set(payload["networks"]) == {"actor", "q1", "q2", "q1_t", "q2_t"}
    assert not {"optimizers", "replay", "torch_rng_state", "updates"} & set(payload)
    for name, state in payload["networks"].items():
        for key, tensor in state.items():
            assert not tensor.requires_grad and tensor.device.type == "cpu"
            assert tensor.data_ptr() != getattr(agent, name).state_dict()[key].data_ptr()
    assert torch.equal(rng, torch.get_rng_state())
    assert not agent.actor_opt.state and not agent.q_opt.state and not agent.alpha_opt.state
    context["training_id"] = "changed"
    assert payload["context"]["training_id"] == "parent-order"


@pytest.mark.parametrize("fault", ["missing_network", "extra_network", "tensor_key", "shape", "dtype",
                                  "nan", "temperature", "digest", "episode", "context", "extra_field", "policy"])
def test_bad_or_mixed_content_rejected_without_installing(case, fault):
    agent, context, policy = case
    payload = capture_selected_weights(agent, context, 1)
    before = deepcopy(agent.q1.state_dict())
    key = next(iter(payload["networks"]["q1"]))
    if fault == "missing_network":
        del payload["networks"]["q2_t"]
    elif fault == "extra_network":
        payload["networks"]["unknown"] = {}
    elif fault == "tensor_key":
        del payload["networks"]["q1"][key]
    elif fault == "shape":
        payload["networks"]["q1"][key] = torch.zeros(1)
    elif fault == "dtype":
        payload["networks"]["q1"][key] = payload["networks"]["q1"][key].double()
    elif fault == "nan":
        payload["networks"]["q1"][key].fill_(float("nan"))
    elif fault == "temperature":
        payload["log_alpha"].fill_(1000)
    elif fault == "digest":
        payload["networks"]["q1"][key].add_(1)
    elif fault == "episode":
        payload["selected_episode"] = True
    elif fault == "context":
        payload["context"]["training_id"] = "foreign"
    elif fault == "extra_field":
        payload["optimizers"] = {}
    else:
        policy[next(iter(policy))].add_(1)
    with pytest.raises(ValueError):
        validate_selected_weights(payload, agent, context, 1, policy)
    assert all(torch.equal(value, agent.q1.state_dict()[name]) for name, value in before.items())


@pytest.mark.parametrize("episode", [True, 0, 3, 1.0])
def test_capture_requires_real_selected_episode(case, episode):
    agent, context, _ = case
    with pytest.raises(ValueError):
        capture_selected_weights(agent, context, episode)


def test_pinned_file_roundtrip_and_digest_rejection(case, tmp_path, monkeypatch):
    import hashlib

    from dsnnml.service.sac_parent_artifact import read_selected_weights

    agent, context, policy = case
    payload = capture_selected_weights(agent, context, 1)
    path = tmp_path / "selected_weights.pt"
    torch.save(payload, path)
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    actual = read_selected_weights(path, digest, agent, context, 1, policy)
    assert actual["content_sha256"] == payload["content_sha256"]
    with pytest.raises(ValueError, match="digest"):
        read_selected_weights(path, "0" * 64, agent, context, 1, policy)
    monkeypatch.setattr("dsnnml.service.sac_parent_artifact.MAX_BYTES", 1)
    with pytest.raises(ValueError, match="file"):
        read_selected_weights(path, digest, agent, context, 1, policy)
    with pytest.raises(ValueError, match="file"):
        read_selected_weights(tmp_path / "missing.pt", digest, agent, context, 1, policy)


def test_preset_width_and_architecture_kind_are_not_interchangeable():
    with torch.random.fork_rng(devices=[]):
        preset = SACAgent(SACConfig(2, 1, hidden=4))
        designed = SACAgent(SACConfig(2, 1, hidden=None, component_definition=definition([4, 4], [4, 4])))
    context = dict(training_id="parent-order", device="cpu", state_dim=2, action_dim=1,
                   environment_sha256="a" * 64, parameters=sac_parameters(dict(episodes=2, hidden=4)))
    with pytest.raises(ValueError, match="architecture"):
        capture_selected_weights(designed, context, 1)
    context["parameters"]["hidden"] = 5
    with pytest.raises(ValueError, match="hidden width"):
        capture_selected_weights(preset, context, 1)
    context["parameters"] = sac_parameters(dict(episodes=2, component_definition=designed.config.component_definition))
    with pytest.raises(ValueError, match="architecture"):
        capture_selected_weights(preset, context, 1)
