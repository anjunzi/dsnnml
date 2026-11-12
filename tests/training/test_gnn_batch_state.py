"""Internal CPU state contract only; not public batch recovery acceptance."""

import copy

import numpy as np
import pytest
import torch

from dsnnml.training.cnn_batch_progress import start_epoch
from dsnnml.training.fixed_field_physics import FixedFieldPhysics
from dsnnml.training.gnn_candidate_resume import validate_resume
from tests.service.test_gnn_candidate_physics import contract
from tests.service.test_gnn_candidate_training import fit_gnn_candidate, prepared


def partial_state(tmp_path, physics=False):
    model, data, budget, lineage, _, _ = prepared(tmp_path)
    budget["epochs"] = 2
    rules = contract(model) if physics else None
    optimizer = torch.optim.Adam(model.parameters(), lr=budget["lr"])
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=2)
    generator = torch.Generator().manual_seed(budget["seed"])
    progress = start_epoch(generator, len(data.train))
    selected = data.train[progress["permutation"][:budget["batch_size"]].numpy()]
    inputs = torch.from_numpy(np.array(data.conditions[selected], copy=True))
    fields = torch.from_numpy(np.array(data.fields[selected], copy=True))
    model.train()
    coefficients = model(inputs)
    loss = torch.nn.functional.mse_loss(coefficients, (fields - model.field_mean) @ model.basis)
    total, physical_total = loss, 0.
    if rules:
        physical = FixedFieldPhysics.from_manifest(
            rules, n_rings=model.config.n_rings, n_sectors=model.config.n_sectors, n_vars=model.config.n_vars,
        ).loss(coefficients @ model.basis.T + model.field_mean)
        total = loss + physical.weighted
        physical_total = float(physical.unweighted.detach()) * len(selected)
    total.backward()
    optimizer.step()
    progress.update(cursor=len(selected), train_total=float(loss.detach()) * len(selected))
    payload = {
        "gnn_candidate_epoch_version": "2.1" if rules else "2.0", "candidate_id": "candidate",
        "completed_epoch": 0, "training_parameters": dict(budget), "training_device": "cpu",
        "model_config": copy.deepcopy(vars(model.config)),
        "dataset_fingerprint": copy.deepcopy(lineage["candidate_dataset_fingerprint"]), "lineage": copy.deepcopy(lineage),
        "model_state_dict": copy.deepcopy(model.state_dict()), "best_state_dict": None,
        "optimizer_state_dict": copy.deepcopy(optimizer.state_dict()),
        "scheduler_state_dict": copy.deepcopy(scheduler.state_dict()), "history": [],
        "best_epoch": 0, "best_val_loss": float("inf"), "torch_rng_state": torch.get_rng_state().clone(),
        "data_loader_generator_state": generator.get_state(), "cuda_rng_state": None,
        "checkpoint_interval_batches": 1, "completed_batches": 1, "batch_progress": progress,
        "physics_total": physical_total,
    }
    if rules:
        payload["physics_contract"] = rules
    return model, optimizer, budget, lineage, payload, rules, len(data.train)


def validate(parts, interval=1):
    model, optimizer, budget, lineage, payload, rules, count = parts
    validate_resume(payload, model, optimizer, budget, lineage, lineage["candidate_dataset_fingerprint"],
                    "candidate", count, torch.device("cpu"), physics_contract=rules, batch_interval=interval)


@pytest.mark.parametrize("physics", [False, True])
def test_first_update_before_any_validation_is_valid_and_read_only(tmp_path, physics):
    parts = partial_state(tmp_path, physics)
    model, optimizer = parts[:2]
    before, rng = copy.deepcopy(model.state_dict()), torch.get_rng_state().clone()
    steps = [v["step"].clone() for v in optimizer.state.values()]
    validate(parts)
    assert torch.equal(rng, torch.get_rng_state())
    assert all(torch.equal(value, before[key]) for key, value in model.state_dict().items())
    assert all(torch.equal(a, b["step"]) for a, b in zip(steps, optimizer.state.values()))


@pytest.mark.parametrize("problem", ["interval", "cursor", "count", "loss", "physics", "best", "epoch",
                                    "step", "pod", "sampler", "origin", "no_opt_in", "schema"])
def test_bad_partial_state_rejected_before_install(tmp_path, problem):
    parts = partial_state(tmp_path)
    model, _, _, _, payload, _, count = parts
    if problem == "interval":
        payload["checkpoint_interval_batches"] = True
    elif problem == "cursor":
        payload["batch_progress"]["cursor"] = 1
    elif problem == "count":
        payload["completed_batches"] = 2
    elif problem == "loss":
        payload["batch_progress"]["train_total"] = float("nan")
    elif problem == "physics":
        payload["physics_total"] = 1.
    elif problem == "best":
        payload["best_state_dict"] = copy.deepcopy(model.state_dict())
    elif problem == "epoch":
        payload["completed_epoch"] = 2
    elif problem == "step":
        payload["optimizer_state_dict"]["state"][0]["step"].fill_(2)
    elif problem == "pod":
        payload["model_state_dict"]["basis"][0, 0] += 1
    elif problem == "sampler":
        payload["data_loader_generator_state"] = torch.Generator().manual_seed(99).get_state()
    elif problem == "origin":
        other = torch.Generator().manual_seed(99)
        progress = start_epoch(other, count)
        progress.update(cursor=4, train_total=1.)
        payload["batch_progress"] = progress
        payload["data_loader_generator_state"] = other.get_state()
    elif problem == "schema":
        payload["gnn_candidate_epoch_version"] = "1.0"
    before, rng = copy.deepcopy(model.state_dict()), torch.get_rng_state().clone()
    with pytest.raises(ValueError):
        validate(parts, interval=0 if problem == "no_opt_in" else 1)
    assert torch.equal(rng, torch.get_rng_state())
    assert all(torch.equal(value, before[key]) for key, value in model.state_dict().items())


@pytest.mark.parametrize("physics", [False, True])
def test_default_two_epoch_recovery_still_matches(tmp_path, physics):
    initial, data, budget, lineage, _, _ = prepared(tmp_path)
    budget["epochs"] = 2
    rules = contract(initial) if physics else None
    baseline, restored = copy.deepcopy(initial), copy.deepcopy(initial)
    snapshots = []
    expected = fit_gnn_candidate(baseline, data, budget, lineage, physics_contract=rules, on_epoch=snapshots.append)
    actual = fit_gnn_candidate(restored, data, budget, lineage, physics_contract=rules, resume=snapshots[0])
    assert actual.history == expected.history
    assert all(torch.equal(value, restored.state_dict()[key]) for key, value in baseline.state_dict().items())
