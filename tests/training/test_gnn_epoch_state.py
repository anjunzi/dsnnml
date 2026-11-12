"""Ordinary full-batch CPU state admission, before runtime integration."""

import copy

import numpy as np
import pytest
import torch

from dsnnml.training.gnn_epoch_state import capture, validate
from tests.service.test_gnn_candidate_training import prepared


def state(tmp_path):
    model, data, _, lineage, _, _ = prepared(tmp_path)
    contract = {"model_config": copy.deepcopy(vars(model.config)), "physics_contract": None,
                "dataset_fingerprint": lineage["candidate_dataset_fingerprint"],
                "training_parameters": {"epochs": 2, "lr": .001, "patience": 2}}
    optimizer = torch.optim.Adam(model.parameters(), lr=.001)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=2)
    x = torch.from_numpy(np.array(data.conditions[data.train], copy=True))
    target = torch.from_numpy(np.array(data.fields[data.train], copy=True))
    model.train()
    loss = torch.nn.functional.mse_loss(model(x), (target - model.field_mean) @ model.basis)
    loss.backward()
    optimizer.step()
    scheduler.step()
    history = [{"epoch": 1, "train_loss": float(loss.detach()), "val_loss": .5, "val_r2": -.2, "lr": .0005}]
    payload = capture(model, optimizer, scheduler, contract=contract, completed_epoch=1, history=history,
                      best_epoch=1, best_val_loss=.5, best_state_dict=model.state_dict(), first_loss=history[0]["train_loss"])
    return model, optimizer, contract, payload


def test_actual_full_update_capture_is_independent_and_validation_is_read_only(tmp_path):
    model, optimizer, contract, payload = state(tmp_path)
    before, rng = copy.deepcopy(model.state_dict()), torch.get_rng_state().clone()
    validate(payload, model, optimizer, contract=contract)
    assert torch.equal(rng, torch.get_rng_state())
    assert all(torch.equal(v, before[k]) for k, v in model.state_dict().items())
    payload["model_state_dict"]["input_proj.weight"].add_(1)
    assert torch.equal(model.state_dict()["input_proj.weight"], before["input_proj.weight"])


def test_fabricated_history_cannot_continue_after_patience_exhaustion(tmp_path):
    model, optimizer, contract, payload = state(tmp_path)
    # Fabricated metadata only: state() performs one actual model update.
    contract["training_parameters"].update(epochs=3, patience=1)
    payload["contract"] = copy.deepcopy(contract)
    payload["completed_epoch"] = 3
    reference = torch.optim.Adam([torch.nn.Parameter(torch.zeros(1))], lr=.001)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(reference, T_max=3)
    history = []
    for number in range(1, 4):
        reference.step()
        schedule.step()
        history.append(dict(payload["history"][0], epoch=number, lr=reference.param_groups[0]["lr"]))
    payload["history"] = history
    with pytest.raises(ValueError, match="history continues after early stopping"):
        validate(payload, model, optimizer, contract=contract)


@pytest.mark.parametrize("problem", ["contract", "version", "epoch", "history", "lr", "best", "first",
                                    "weights", "pod", "step", "moment", "rng", "extra"])
def test_invalid_state_is_rejected_before_install(tmp_path, problem):
    model, optimizer, contract, payload = state(tmp_path)
    if problem == "contract":
        payload["contract"]["training_parameters"]["lr"] = .2
    elif problem == "version":
        payload["gnn_epoch_version"] = "candidate"
    elif problem == "epoch":
        payload["completed_epoch"] = True
    elif problem == "history":
        payload["history"][0]["val_r2"] = float("nan")
    elif problem == "lr":
        payload["history"][0]["lr"] = .001
    elif problem == "best":
        payload["best_epoch"] = 0
    elif problem == "first":
        payload["first_loss"] += 1
    elif problem == "weights":
        payload["best_state_dict"]["input_proj.weight"].add_(1)
    elif problem == "pod":
        payload["model_state_dict"]["basis"].add_(1)
    elif problem == "step":
        payload["optimizer_state_dict"]["state"][0]["step"].fill_(2)
    elif problem == "moment":
        payload["optimizer_state_dict"]["state"][0]["exp_avg_sq"].fill_(-1)
    elif problem == "rng":
        payload["torch_rng_state"] = torch.zeros(1, dtype=torch.uint8)
    else:
        payload["extra"] = True
    before, rng = copy.deepcopy(model.state_dict()), torch.get_rng_state().clone()
    with pytest.raises(ValueError):
        validate(payload, model, optimizer, contract=contract)
    assert torch.equal(rng, torch.get_rng_state())
    assert all(torch.equal(v, before[k]) for k, v in model.state_dict().items())
