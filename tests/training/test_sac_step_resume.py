"""Two episodes x four simulator steps; internal full-step recovery only."""

from copy import deepcopy

import pytest
import torch

from dsnnml.models.drl.sac import SACAgent
from dsnnml.training.sac_offline import fit_sac, load_control_environment
from tests.models.test_sac_designed import definition
from tests.service.test_sac_simulation import environment


@pytest.fixture(scope="module", params=[(False, 2), (True, 2), (False, 6), (True, 6)])
def case(tmp_path_factory, request):
    custom, batch = request.param
    data = load_control_environment(environment(tmp_path_factory.mktemp("sac-step-fit") / "data.npz").local_path())
    params = dict(episodes=2, horizon=4, batch_size=batch)
    if custom:
        params["component_definition"] = definition([4, 3], [5])
    else:
        params["hidden"] = 4
    expected, report = fit_sac(data, params, training_id="step-owned")
    return data, params, expected, report


@pytest.mark.parametrize("boundary", [1, 2, 4, 5, 8])
def test_disk_step_resume_equals_default(case, tmp_path, monkeypatch, boundary):
    data, params, expected, before = case
    path = tmp_path / "owned-progress.pt"
    calls = []
    def save(value):
        calls.append(1)
        if len(calls) == boundary:
            torch.save(value, path)
            raise OSError("test SAC step saved")
    rng = torch.get_rng_state().clone()
    with pytest.raises(OSError, match="step saved"):
        fit_sac(data, params, training_id="step-owned", checkpoint_interval_steps=1,
                on_step=save, on_episode=lambda _: None)
    original = path.read_bytes()
    resume = torch.load(path, map_location="cpu", weights_only=True)
    states = []
    actual, after = fit_sac(data, params, training_id="step-owned", checkpoint_interval_steps=1,
                           on_step=lambda _: None, on_episode=states.append, resume=resume)
    assert after["resumed_from_step"] == ((boundary - 1) % 4) + 1
    for key in ("history", "updates", "best_episode", "test"):
        assert after[key] == before[key]
    assert all(torch.equal(value, actual.state_dict()[key]) for key, value in expected.state_dict().items())
    assert path.read_bytes() == original and torch.equal(rng, torch.get_rng_state())
    monkeypatch.setattr(SACAgent, "update", lambda *a, **k: pytest.fail("terminal must not update"))
    final, report = fit_sac(data, params, training_id="step-owned", checkpoint_interval_steps=1,
                           on_step=lambda _: pytest.fail("terminal step"), on_episode=lambda _: pytest.fail("terminal episode"),
                           resume=states[-1])
    assert report["resumed_from_episode"] == 2 and report["resumed_from_step"] == 0
    assert all(torch.equal(value, final.state_dict()[key]) for key, value in expected.state_dict().items())


@pytest.mark.parametrize("mode", ["sparse_tail", "safety_stop", "cancel"])
def test_complete_step_boundaries(case, mode):
    data, params, expected, before = deepcopy(case)
    if mode == "safety_stop":
        data["B"][:] = 100
        params["batch_size"] = 1
        expected, before = fit_sac(data, params, training_id="step-owned")
    saved = []
    interval = 3 if mode == "sparse_tail" else 1
    def save(value):
        saved.append(value)
        if mode != "cancel" and (mode == "safety_stop" or value["completed_steps"] == 4):
            raise OSError("test durable step boundary")
    def check(point):
        if mode == "cancel" and point == "sac_train_step_complete":
            raise OSError("test durable step boundary")
    with pytest.raises(OSError, match="durable step boundary"):
        fit_sac(data, params, training_id="step-owned", checkpoint_interval_steps=interval,
                on_step=save, on_episode=lambda _: None, check=check)
    if mode == "safety_stop":
        assert saved[-1]["step_progress"]["terminal"] and saved[-1]["completed_steps"] == 1
    actual, after = fit_sac(data, params, training_id="step-owned", checkpoint_interval_steps=interval,
                           on_step=lambda _: None, on_episode=lambda _: None, resume=saved[-1])
    assert after["history"] == before["history"] and after["updates"] == before["updates"]
    assert all(torch.equal(value, actual.state_dict()[key]) for key, value in expected.state_dict().items())


@pytest.mark.parametrize("extra", [dict(checkpoint_interval_steps=True), dict(checkpoint_interval_steps=-1),
    dict(checkpoint_interval_steps=1), dict(checkpoint_interval_steps=1, on_step=lambda _: None),
    dict(on_step=lambda _: None)])
def test_bad_options_before_agent_construction(case, monkeypatch, extra):
    monkeypatch.setattr(SACAgent, "__init__", lambda *a, **k: pytest.fail("invalid options construct agent"))
    with pytest.raises(ValueError):
        fit_sac(case[0], case[1], training_id="step-owned", **extra)
