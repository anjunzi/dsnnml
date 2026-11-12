"""At most two four-step CPU episodes; force best != last to check selection."""

from copy import deepcopy

import onnx  # noqa: F401 -- Windows native import order
import pytest
import torch

from dsnnml.models.drl.sac import SACAgent
from dsnnml.training import sac_offline
from tests.models.test_sac_designed import definition
from tests.service.test_sac_simulation import environment


@pytest.fixture(params=["preset", "designed"])
def selected(tmp_path, monkeypatch, request):
    data = sac_offline.load_control_environment(environment(tmp_path / "environment.npz").local_path())
    parameters = dict(episodes=2, horizon=4, batch_size=2)
    if request.param == "preset":
        parameters["hidden"] = 4
    else:
        parameters["component_definition"] = definition([4, 3], [5])
    original = sac_offline.evaluate_policy
    evaluations = []

    def evaluate(policy, data, split, horizon, check):
        result = original(policy, data, split, horizon, check)
        if split == "validation":
            evaluations.append(True)
            result["mean_return"] = -float(len(evaluations))
        return result

    monkeypatch.setattr(sac_offline, "evaluate_policy", evaluate)
    states, emitted = [], []
    policy, report = sac_offline.fit_sac(data, parameters, training_id="selected-order",
                                       on_episode=states.append, on_selected_weights=emitted.append)
    return data, parameters, states, emitted[0], policy, report


def test_best_networks_survive_later_updates_and_final_episode_retry(selected, monkeypatch):
    data, parameters, states, weights, policy, report = selected
    assert report["best_episode"] == weights["selected_episode"] == 1
    for name, state in weights["networks"].items():
        assert all(torch.equal(value, states[0]["networks"][name][key]) for key, value in state.items())
    assert any(not torch.equal(value, states[1]["networks"]["q1"][key])
               for key, value in weights["networks"]["q1"].items())
    assert all(torch.equal(value, policy.state_dict()["actor." + key])
               for key, value in weights["networks"]["actor"].items())

    def forbidden(*args, **kwargs):
        pytest.fail("final episode retry must not update again")

    monkeypatch.setattr(SACAgent, "update", forbidden)
    emitted = []
    actual, after = sac_offline.fit_sac(data, parameters, training_id="selected-order",
                                      resume=states[1], on_selected_weights=emitted.append)
    assert after["resumed_from_episode"] == 2
    assert emitted[0]["content_sha256"] == weights["content_sha256"]
    assert all(torch.equal(value, actual.state_dict()[key]) for key, value in policy.state_dict().items())


@pytest.mark.parametrize("fault", ["missing", "old_schema", "mixed_critic", "actor"])
def test_invalid_selected_state_rejected_before_updates(selected, monkeypatch, fault):
    data, parameters, states, _, _, _ = selected
    saved = deepcopy(states[1])
    if fault == "missing":
        del saved["selected_weights"]
    elif fault == "old_schema":
        saved["schema"] = "sac-completed-episode-v1"
    else:
        name = "q1" if fault == "mixed_critic" else "actor"
        key = next(iter(saved["selected_weights"]["networks"][name]))
        saved["selected_weights"]["networks"][name][key].add_(1)
    monkeypatch.setattr(SACAgent, "update", lambda *a, **k: pytest.fail("must reject before update"))
    with pytest.raises(ValueError):
        sac_offline.fit_sac(data, parameters, training_id="selected-order", resume=saved)
