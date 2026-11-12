"""Internal partial-episode validation only; not yet step-training or HTTP."""

from copy import deepcopy

import pytest
import torch

from dsnnml.models.drl.replay import ReplayBuffer
from dsnnml.models.drl.sac import SACAgent, SACConfig
from dsnnml.training.sac_offline import fit_sac, load_control_environment
from dsnnml.training.sac_resume import CUSTOM_STEP_SCHEMA, STEP_SCHEMA, validate_resume
from tests.models.test_sac_designed import definition
from tests.service.test_sac_simulation import environment


@pytest.fixture(scope="module", params=[(False, 2), (True, 2), (False, 6), (True, 6)])
def step_case(tmp_path_factory, request):
    custom, batch = request.param
    data = load_control_environment(environment(tmp_path_factory.mktemp("sac-step-state") / "data.npz").local_path())
    params = dict(episodes=2, horizon=4, batch_size=batch)
    params.update(component_definition=definition([4, 3], [5])) if custom else params.update(hidden=4)
    saved = []
    fit_sac(data, params, training_id="step-order", on_episode=saved.append)
    # Validation is deterministic and consumes no RNG; these current networks,
    # Adam, replay and RNG are also the state just before first-episode selection.
    value = deepcopy(saved[0])
    context = deepcopy(value["context"])
    context["checkpoint_interval_steps"] = 1
    value.update(schema=CUSTOM_STEP_SCHEMA if custom else STEP_SCHEMA, context=context,
                 checkpoint_interval_steps=1, completed_episode=0, episode_lengths=[], completed_steps=4,
                 step_progress={"state": value["replay"]["s2"][-1].clone(), "terminal": False},
                 history=[], best_episode=0, best_state_dict=None, selected_weights=None)
    return data, context, value


def validate(case, state=None, context=None, interval=1):
    data, expected, original = case
    context = expected if context is None else context
    p = context["parameters"]
    with torch.random.fork_rng(devices=[]):
        agent = SACAgent(SACConfig(context["state_dim"], context["action_dim"], hidden=p.get("hidden"),
                                   component_definition=p.get("component_definition"),
                                   gamma=p["gamma"], tau=p["tau"], lr=p["lr"], device="cpu"))
        buffer = ReplayBuffer(p["episodes"] * p["horizon"], context["state_dim"], context["action_dim"])
    before = torch.get_rng_state().clone()
    try:
        validate_resume(original if state is None else state, agent, buffer, context, data,
                        check=lambda _: None, step_interval=interval)
    finally:
        assert torch.equal(before, torch.get_rng_state())
        assert len(buffer) == 0 and not agent.actor_opt.state


def test_first_episode_pending_selection_and_warmup(step_case):
    validate(step_case)


@pytest.mark.parametrize("fault", ["state", "terminal", "count", "bool", "updates", "optimizer", "replay",
                                    "schema", "interval", "no_opt_in", "premature_best"])
def test_partial_state_rejected_without_installing(step_case, fault):
    state = deepcopy(step_case[2])
    if fault == "state":
        state["step_progress"]["state"].add_(1)
    elif fault == "terminal":
        state["step_progress"]["terminal"] = True
    elif fault == "count":
        state["completed_steps"] = 3
    elif fault == "bool":
        state["completed_steps"] = True
    elif fault == "updates":
        state["updates"] += 1
    elif fault == "optimizer":
        state["optimizers"].pop("alpha_opt")
    elif fault == "replay":
        state["replay"]["s2"][-1].add_(1)
    elif fault == "schema":
        state["schema"] = "sac-completed-episode-v2"
    elif fault == "interval":
        state["checkpoint_interval_steps"] = 2
    elif fault == "premature_best":
        state["best_episode"] = 1
    with pytest.raises(ValueError):
        validate(step_case, state, interval=0 if fault == "no_opt_in" else 1)
