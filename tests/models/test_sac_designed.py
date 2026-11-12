"""Construction/identity only: no optimizer step, training or environment IO."""

from copy import deepcopy

import onnx  # noqa: F401 -- Windows native import order
import pytest
import torch

from dsnnml.domain.sac_architecture import sac_architecture_plan, validate_sac_definition
from dsnnml.domain.sac_contract import DEFAULTS, sac_parameters
from dsnnml.models.drl.sac import SACAgent, SACConfig
from dsnnml.training.sac_offline import DeterministicSACPolicy, fit_sac
from tests.domain.test_sac_architecture import draft


def definition(actor, critic):
    raw = draft()
    raw["architecture"].update(actor_hidden_dims=actor, critic_hidden_dims=critic)
    return validate_sac_definition(raw, require_digest=False)


@pytest.mark.parametrize("actor,critic", [([4], [5, 3]), ([7, 3, 2], [8]), ([3]*4, [4]*4)])
def test_construct_matches_plan_without_optimizer_step(actor, critic):
    pinned = definition(actor, critic)
    before = deepcopy(pinned)
    with torch.random.fork_rng(devices=[]):
        agent = SACAgent(SACConfig(2, 1, hidden=None, component_definition=pinned))
        plan = sac_architecture_plan(pinned, state_dim=2, action_dim=1)
        optimizers = (agent.actor_opt, agent.q_opt, agent.alpha_opt)
        parameters = [p for opt in optimizers for group in opt.param_groups for p in group["params"]]
        assert len(parameters) == len({id(p) for p in parameters})
        assert sum(p.numel() for p in parameters) == plan["optimizer_parameter_count"]
        for name in ("q1", "q2", "q1_t", "q2_t"):
            model = getattr(agent, name)
            assert sum(p.numel() for p in model.parameters()) == plan["critic_parameter_count"]
            assert model(torch.zeros(3, 2), torch.zeros(3, 1)).shape == (3, 1)
        assert not {id(p) for p in parameters} & {id(p) for p in agent.q1_t.parameters()}
        for name in ("q1", "q2"):
            live, target = getattr(agent, name), getattr(agent, name + "_t")
            for key, value in live.state_dict().items():
                assert torch.equal(value, target.state_dict()[key])
                assert value.data_ptr() != target.state_dict()[key].data_ptr()
        assert all(not opt.state for opt in optimizers)
        output = DeterministicSACPolicy(agent.actor)(torch.zeros(3, 2))
        assert output.shape == (3, 1) and torch.isfinite(output).all() and output.abs().max() <= 1
    assert pinned == before
    pinned["architecture"]["actor_hidden_dims"][0] += 1
    assert agent.config.component_definition == before


def test_equal_width_definition_preserves_keys_weights_and_rng():
    pinned = definition([8, 8], [8, 8])
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(19)
        preset = SACAgent(SACConfig(2, 1, hidden=8))
        rng = torch.get_rng_state().clone()
        torch.manual_seed(19)
        custom = SACAgent(SACConfig(2, 1, hidden=None, component_definition=pinned))
        assert torch.equal(rng, torch.get_rng_state())
        for name in ("actor", "q1", "q2", "q1_t", "q2_t"):
            a, b = getattr(preset, name).state_dict(), getattr(custom, name).state_dict()
            assert a.keys() == b.keys()
            assert all(torch.equal(value, b[key]) for key, value in a.items())
    assert sac_parameters({}) == DEFAULTS and SACConfig(2, 1).hidden == 256


@pytest.mark.parametrize("extra", [{"hidden": 8}, {"device": "cuda:0"}, {"action_low": -2},
                                  {"action_high": 2}, {"target_entropy": -3}])
def test_custom_library_rejects_conflicting_semantics(extra):
    config = {**dict(state_dim=2, action_dim=1, hidden=None, component_definition=definition([4], [5])), **extra}
    with pytest.raises(ValueError):
        SACAgent(SACConfig(**config))


@pytest.mark.parametrize("extra", [{"hidden": 32}, {"hpo": {}}, {"incremental": {}}, {"actor_hidden_dims": [8]}])
def test_raw_parameters_do_not_mix_definition_and_structural_overrides(extra):
    with pytest.raises(ValueError):
        sac_parameters({"component_definition": definition([4], [5]), **extra})


def test_parameter_snapshot_detached_and_cpu_before_hardware_discovery(monkeypatch):
    pinned = definition([4], [5])
    raw = dict(component_definition=pinned, episodes=2, horizon=4, batch_size=2)
    p = sac_parameters(raw)
    assert "hidden" not in p and sac_parameters(p) == p
    pinned["component_version"] = "changed"
    assert p["component_definition"]["component_version"] == "1"
    monkeypatch.setattr(torch.cuda, "device", lambda *a: pytest.fail("must not discover GPU"))
    with pytest.raises(ValueError, match="CPU-only"):
        fit_sac({}, p, device="cuda:0")
