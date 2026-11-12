import copy
import io

import pytest
import torch

from dsnnml.training.rar import RARState
from tests.training.test_rar_contract import sampler


def test_weights_only_snapshot_continues_exact_sampling():
    original = sampler(n_max=10)
    state = RARState(original.initial_points(), 0)
    state.points = original.refine(state.points, lambda x: x[:, 0])
    state.step = 1
    stream = io.BytesIO()
    torch.save(original.state_dict(state), stream)
    stream.seek(0)
    payload = torch.load(stream, weights_only=True)
    resumed = sampler(n_max=10)
    restored = resumed.load_state_dict(payload)
    assert restored.step == state.step
    for _ in range(3):
        state.points = original.refine(state.points, lambda x: x[:, 0])
        restored.points = resumed.refine(restored.points, lambda x: x[:, 0])
        assert torch.equal(state.points, restored.points)
    assert torch.equal(original.candidate_pool(), resumed.candidate_pool())


@pytest.mark.parametrize("mutation", ["version", "config", "bool_config", "step", "points", "rng_type", "rng_shape", "rng_content"])
def test_bad_restore_is_atomic(mutation):
    model = sampler()
    state = RARState(model.initial_points(), 1)
    payload = copy.deepcopy(model.state_dict(state))
    before = model._gen.get_state().clone()
    if mutation == "version":
        payload["schema_version"] = "old"
    elif mutation == "config":
        payload["configuration"]["top_k"] += 1
    elif mutation == "bool_config":
        payload["configuration"]["refine_every"] = True
    elif mutation == "step":
        payload["step"] = True
    elif mutation == "points":
        payload["points"][0] = float("nan")
    elif mutation == "rng_type":
        payload["rng_state"] = payload["rng_state"].float()
    elif mutation == "rng_shape":
        payload["rng_state"] = payload["rng_state"][:1]
    else:
        payload["rng_state"].zero_()
    with pytest.raises(ValueError):
        model.load_state_dict(payload)
    assert torch.equal(before, model._gen.get_state())


def test_snapshots_and_restored_points_do_not_alias():
    model = sampler()
    state = RARState(model.initial_points(), 1)
    payload = model.state_dict(state)
    restored = model.load_state_dict(payload)
    expected = restored.points.clone()
    payload["points"].zero_()
    state.points.fill_(1)
    assert torch.equal(restored.points, expected)
