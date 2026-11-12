"""Owned CPU full-batch GNN epoch state, independent of candidate minibatches."""

import copy
import json
import math

import torch


def _same(left, right):
    return json.dumps(left, sort_keys=True, allow_nan=False) == json.dumps(right, sort_keys=True, allow_nan=False)


def _cpu(value):
    if isinstance(value, torch.Tensor):
        return value.detach().cpu().clone()
    if isinstance(value, dict):
        return {key: _cpu(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_cpu(item) for item in value]
    return copy.deepcopy(value)


def capture(model, optimizer, scheduler, *, contract, completed_epoch, history,
            best_epoch, best_val_loss, best_state_dict, first_loss):
    if next(model.parameters()).device.type != "cpu":
        raise ValueError("ordinary GNN exact epoch state requires CPU")
    return {"gnn_epoch_version": "1.0", "contract": copy.deepcopy(contract),
            "completed_epoch": completed_epoch, "history": copy.deepcopy(history),
            "best_epoch": best_epoch, "best_val_loss": best_val_loss, "first_loss": first_loss,
            "model_state_dict": _cpu(model.state_dict()), "best_state_dict": _cpu(best_state_dict),
            "optimizer_state_dict": _cpu(optimizer.state_dict()),
            "scheduler_state_dict": _cpu(scheduler.state_dict()), "torch_rng_state": torch.get_rng_state().clone()}


def _tensor(value, reference, *, finite=True):
    return (isinstance(value, torch.Tensor) and value.device.type == "cpu" and value.layout == torch.strided
            and value.dtype == reference.dtype and value.shape == reference.shape
            and (not finite or torch.isfinite(value).all()))


def validate(payload, model, optimizer, *, contract, check=lambda point: None):
    """Pure admission: caller installs state only after this function succeeds.

    Contract includes model_config, dataset_fingerprint, physics_contract and
    training_parameters (epochs/lr/patience). One Adam update per complete epoch.
    Never converts candidate snapshots or selects a source Run.
    """
    required = {"gnn_epoch_version", "contract", "completed_epoch", "history", "best_epoch", "best_val_loss",
                "first_loss", "model_state_dict", "best_state_dict", "optimizer_state_dict", "scheduler_state_dict", "torch_rng_state"}
    if (next(model.parameters()).device.type != "cpu" or not isinstance(payload, dict) or set(payload) != required
            or payload["gnn_epoch_version"] != "1.0" or not _same(payload["contract"], contract)
            or not _same(contract["model_config"], vars(model.config))):
        raise ValueError("ordinary GNN epoch contract mismatch")
    budget = contract["training_parameters"]
    epoch, history = payload["completed_epoch"], payload["history"]
    if type(epoch) is not int or not 1 <= epoch <= budget["epochs"] or not isinstance(history, list) or len(history) != epoch:
        raise ValueError("ordinary GNN invalid completed epoch/history")
    reference = torch.optim.Adam([torch.nn.Parameter(torch.zeros(1))], lr=budget["lr"])
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(reference, T_max=budget["epochs"])
    best_epoch, best_val = 0, float("inf")
    losses = {"train_loss", "val_loss"}
    if contract["physics_contract"] is not None:
        losses.add("phys_residual")
    for number, row in enumerate(history, 1):
        check("gnn_epoch_history")
        if number > 1 and number - 1 - best_epoch >= budget["patience"]:
            raise ValueError("ordinary GNN history continues after early stopping")
        reference.step()
        schedule.step()
        if (not isinstance(row, dict) or set(row) != {"epoch", "lr", "val_r2", *losses}
                or type(row["epoch"]) is not int or row["epoch"] != number
                or any(type(row[k]) not in (int, float) or not math.isfinite(row[k]) or row[k] < 0 for k in losses)
                or type(row["val_r2"]) not in (int, float) or not math.isfinite(row["val_r2"])
                or type(row["lr"]) not in (int, float) or row["lr"] != reference.param_groups[0]["lr"]):
            raise ValueError("ordinary GNN invalid history values")
        if row["val_loss"] < best_val - 1e-9:
            best_epoch, best_val = number, row["val_loss"]
    if (type(payload["best_epoch"]) is not int or payload["best_epoch"] != best_epoch
            or type(payload["best_val_loss"]) not in (int, float) or payload["best_val_loss"] != best_val
            or type(payload["first_loss"]) not in (int, float) or payload["first_loss"] != history[0]["train_loss"]
            or not _same(payload["scheduler_state_dict"], schedule.state_dict())):
        raise ValueError("ordinary GNN invalid selection/scheduler state")
    buffers = dict(model.named_buffers())
    for key in ("model_state_dict", "best_state_dict"):
        state = payload[key]
        if not isinstance(state, dict) or set(state) != set(model.state_dict()):
            raise ValueError("ordinary GNN invalid model state keys")
        for name, expected in model.state_dict().items():
            check("gnn_epoch_tensor")
            if (not _tensor(state[name], expected, finite=name != "nbr_mask")
                    or (name in buffers and not torch.equal(state[name], buffers[name]))
                    or (best_epoch == epoch and not torch.equal(state[name], payload["model_state_dict"][name]))):
                raise ValueError("ordinary GNN invalid weights or frozen topology/POD")
    groups = copy.deepcopy(optimizer.state_dict()["param_groups"])
    groups[0]["lr"] = history[-1]["lr"]
    saved = payload["optimizer_state_dict"]
    if (not isinstance(saved, dict) or set(saved) != {"state", "param_groups"}
            or not _same(saved["param_groups"], groups) or not isinstance(saved["state"], dict)
            or set(saved["state"]) != set(groups[0]["params"]) or any(type(k) is not int for k in saved["state"])):
        raise ValueError("ordinary GNN invalid Adam configuration")
    for identifier, parameter in zip(groups[0]["params"], model.parameters()):
        state = saved["state"][identifier]
        if (not isinstance(state, dict) or set(state) != {"step", "exp_avg", "exp_avg_sq"}
                or not _tensor(state["step"], torch.tensor(0.)) or state["step"].item() != epoch
                or not _tensor(state["exp_avg"], parameter) or not _tensor(state["exp_avg_sq"], parameter)
                or (state["exp_avg_sq"] < 0).any()):
            raise ValueError("ordinary GNN invalid Adam state")
    rng = payload["torch_rng_state"]
    if not _tensor(rng, torch.get_rng_state()):
        raise ValueError("ordinary GNN invalid CPU RNG")
    torch.Generator().set_state(rng)
