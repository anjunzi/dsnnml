"""Ordinary CPU progress is distinct from inference and candidate state."""

from copy import deepcopy

import pytest
import torch

from dsnnml.training.temporal_field_training import (
    prepare_temporal_projection,
    train_temporal_coefficients,
)
from tests.training.test_temporal_field_training import dataset


@pytest.fixture
def inputs(tmp_path):
    data = dataset(tmp_path)
    projection = prepare_temporal_projection(data, n_modes=2)
    return data, projection


def options():
    return dict(hidden_dims=[4, 3], dropout=.2, epochs=3, batch_size=7, training_id="order-1:config-1")


def test_exact_recovery_and_final_epoch_without_refitting(inputs, monkeypatch):
    data, projection = inputs
    saved = []
    full = train_temporal_coefficients(data, projection, **options(), on_epoch=saved.append)
    from dsnnml.models.reduction import PODReducer

    def forbidden(*args, **kwargs):
        pytest.fail("recovery must never fit a new POD")

    monkeypatch.setattr(PODReducer, "fit", forbidden)
    before = torch.get_rng_state().clone()
    baseline = {k: v.clone() for k, v in projection.pod.state_dict().items()}
    for checkpoint in (saved[0], saved[-1]):
        visited = []
        resumed = train_temporal_coefficients(data, projection, **options(), resume=checkpoint, check=visited.append)
        assert resumed.resumed_from_epoch == checkpoint["completed_epoch"]
        assert resumed.history == full.history and resumed.best_epoch == full.best_epoch
        for key, value in full.model.state_dict().items():
            torch.testing.assert_close(value, resumed.model.state_dict()[key], rtol=0, atol=0)
        if checkpoint is saved[-1]:
            assert "temporal_train_batch" not in visited
    assert torch.equal(before, torch.get_rng_state())
    for key, value in baseline.items():
        assert torch.equal(value, projection.pod.state_dict()[key])


@pytest.mark.parametrize("problem", ["schema", "order", "source", "basis", "architecture", "epoch", "best",
    "history", "frozen", "scale", "adam", "moment", "step", "sampler", "rng", "cuda", "extra"])
def test_reject_corrupt_or_foreign_state(inputs, problem):
    data, projection = inputs
    saved = []
    train_temporal_coefficients(data, projection, **options(), on_epoch=saved.append)
    state = deepcopy(saved[0])
    if problem == "schema":
        state["schema"] = "temporal-candidate-epoch-v1"
    elif problem in {"order", "source", "basis", "architecture"}:
        key = {"order": "training_id", "source": "source_identity", "basis": "basis_identity",
               "architecture": "architecture"}[problem]
        state["context"][key] = "different"
    elif problem == "epoch":
        state["completed_epoch"] = True
    elif problem == "best":
        state["best_epoch"] = 2
    elif problem == "history":
        state["history"][0]["val_loss"] = float("nan")
    elif problem in {"frozen", "scale"}:
        state["model_state_dict"]["pod.field_mean" if problem == "frozen" else "network.input_std"].add_(1)
    elif problem == "adam":
        state["optimizer_state_dict"]["param_groups"][0]["lr"] = .5
    elif problem == "moment":
        state["optimizer_state_dict"]["state"][0]["exp_avg_sq"].fill_(-1)
    elif problem == "step":
        state["optimizer_state_dict"]["state"][0]["step"].add_(1)
    elif problem == "sampler":
        state["sampler_state"] = torch.Generator().manual_seed(9).get_state()
    elif problem == "rng":
        state["torch_rng_state"] = torch.zeros(1)
    elif problem == "cuda":
        state["cuda_rng_state"] = torch.get_rng_state()
    else:
        state["extra"] = True
    before = torch.get_rng_state().clone()
    with pytest.raises(ValueError):
        train_temporal_coefficients(data, projection, **options(), resume=state)
    assert torch.equal(before, torch.get_rng_state())


def test_interruption_preserves_detached_snapshot(inputs):
    data, projection = inputs
    saved = []

    def persist(payload):
        saved.append(payload)
        raise RuntimeError("durable epoch then interruption")

    with pytest.raises(RuntimeError, match="interruption"):
        train_temporal_coefficients(data, projection, **options(), on_epoch=persist)
    full = train_temporal_coefficients(data, projection, **options())
    restored = train_temporal_coefficients(data, projection, **options(), resume=saved[0])
    assert restored.history == full.history


@pytest.mark.parametrize("change", [{"training_id": None}, {"training_id": "../other"},
                                   {"epochs": 257}, {"batch_size": 1025}])
def test_recovery_identity_and_budget_required(inputs, change):
    with pytest.raises(ValueError):
        train_temporal_coefficients(*inputs, **dict(options(), **change), on_epoch=lambda value: None)
