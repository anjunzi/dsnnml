"""Small synthetic CPU learning/recovery; no public API or GPU coverage."""

from copy import deepcopy

import numpy as np
import pytest
import torch

from dsnnml.training.field_candidate import fit_field_candidate, validate_field_candidate_arrays
from dsnnml.training.field_candidate_identity import field_training_evidence
from tests.service.test_field_snapshot import fitted  # noqa: F401


@pytest.fixture
def case(fitted):  # noqa: F811
    model, _, arrays, _ = fitted
    original = deepcopy(arrays)
    evidence = field_training_evidence(original, sequence_length=2, stride=1,
        condition_variables=model.config.cond_variables, field_variables=model.config.field_variables)
    changed = deepcopy(original)
    changed["coarse_fields"][:28] += .05
    return model, evidence, original, changed


def train(case, **options):
    model, evidence, _, changed = case
    return fit_field_candidate(model, evidence, changed,
        **{**dict(epochs=2, batch_size=8, candidate_id="candidate-1", seed=7), **options})


def test_inherits_network_freezes_all_buffers_and_preserves_parent_rng(case):
    before = deepcopy(case[0].state_dict())
    rng = torch.get_rng_state().clone()
    result = train(case)
    assert torch.equal(rng, torch.get_rng_state())
    assert len(result.history) == 2 and result.resumed_from_epoch == 0
    assert any(not torch.equal(value, result.model.state_dict()[name]) for name, value in case[0].named_parameters())
    for name, value in case[0].named_buffers():
        assert torch.equal(value, result.model.state_dict()[name])
    for name, value in before.items():
        assert torch.equal(value, case[0].state_dict()[name])
    assert all(np.array_equal(case[2][key], case[3][key]) for key in case[2] if key != "coarse_fields")


def test_complete_epoch_recovery_matches_uninterrupted(case):
    snapshots = []
    expected = train(case, on_epoch=snapshots.append)
    recovered = train(case, resume=snapshots[0])
    assert recovered.resumed_from_epoch == 1
    assert recovered.history == expected.history
    for key, value in expected.model.state_dict().items():
        torch.testing.assert_close(value, recovered.model.state_dict()[key], rtol=0, atol=0)
    final = train(case, resume=snapshots[-1])
    assert final.history == expected.history and final.resumed_from_epoch == 2


@pytest.mark.parametrize("problem", ["candidate", "schema", "buffer", "optimizer", "sampler", "parent", "data"])
def test_invalid_recovery_rejected_without_parent_mutation(case, problem):
    snapshots = []
    train(case, on_epoch=snapshots.append)
    state = deepcopy(snapshots[0])
    if problem in {"candidate", "parent"}:
        state["context"]["candidate_id" if problem == "candidate" else "parent_identity"] = "wrong"
    elif problem == "schema":
        state["schema"] = "temporal-candidate-epoch-v1"
    elif problem == "buffer":
        state["model_state_dict"]["pod.field_mean"] += 1
    elif problem == "optimizer":
        state["optimizer_state_dict"]["state"].clear()
    elif problem == "sampler":
        state["sampler_state"] = torch.Generator().manual_seed(999).get_state()
    else:
        state["context"]["dataset_fingerprint"]["training_sha256"] = "0" * 64
    before = deepcopy(case[0].state_dict())
    rng = torch.get_rng_state().clone()
    with pytest.raises(ValueError):
        train(case, resume=state)
    assert torch.equal(rng, torch.get_rng_state())
    assert all(torch.equal(value, case[0].state_dict()[name]) for name, value in before.items())


@pytest.mark.parametrize("problem", ["same", "dense_only", "test_only", "coords"])
def test_requires_actual_new_training_and_fixed_coordinates(case, problem):
    arrays = deepcopy(case[2])
    if problem == "dense_only":
        arrays["dense_fields"] += 1
    elif problem == "test_only":
        arrays["conditions"][35:] += 1
    elif problem == "coords":
        arrays["coarse_fields"][:28] += 1
        arrays["coarse_coords"] = arrays["coarse_coords"][::-1].copy()
    with pytest.raises(ValueError):
        validate_field_candidate_arrays(case[0], case[1], arrays, 8)


def test_cancelled_candidate_does_not_mutate_parent(case):
    before = deepcopy(case[0].state_dict())
    rng = torch.get_rng_state().clone()

    def cancel(point):
        if point == "field_candidate_epoch_complete":
            raise RuntimeError("cancelled")

    with pytest.raises(RuntimeError, match="cancelled"):
        train(case, check=cancel)
    assert torch.equal(rng, torch.get_rng_state())
    assert all(torch.equal(value, case[0].state_dict()[name]) for name, value in before.items())
