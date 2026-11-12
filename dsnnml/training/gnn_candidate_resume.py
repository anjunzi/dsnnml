"""Pure complete-epoch validation for a candidate's own fixed-POD training."""

import json
import math

import torch


def _same(left, right):
    return json.dumps(left, sort_keys=True, allow_nan=False) == json.dumps(right, sort_keys=True, allow_nan=False)


def _tensor(actual, expected, *, finite=True):
    return (isinstance(actual, torch.Tensor) and actual.device.type == "cpu" and actual.layout == torch.strided
            and actual.dtype == expected.dtype and actual.shape == expected.shape
            and (not finite or torch.isfinite(actual).all()))


def validate_resume(payload, model, optimizer, budget, lineage, identity, candidate_id, train_count, device, *,
                    physics_contract=None, check=lambda point: None, batch_interval=0):
    """Validate before installing weights/optimizer/RNG; never selects a source.

    Candidate identity and ownership are distinct from parent-model lineage.
    Same-device determinism is tested, not promised across Torch/CUDA versions.
    """
    required = {"gnn_candidate_epoch_version", "candidate_id", "completed_epoch", "training_parameters", "training_device",
                "model_config", "dataset_fingerprint", "lineage", "model_state_dict", "best_state_dict", "optimizer_state_dict",
                "scheduler_state_dict", "history", "best_epoch", "best_val_loss", "torch_rng_state",
                "data_loader_generator_state", "cuda_rng_state"}
    version = "1.0"
    if type(batch_interval) is not int or batch_interval < 0:
        raise ValueError("invalid GNN candidate batch interval")
    if batch_interval:
        if device.type != "cpu":
            raise ValueError("GNN candidate batch recovery requires CPU")
        required.update({"checkpoint_interval_batches", "completed_batches", "batch_progress", "physics_total"})
    if physics_contract is not None:
        required.add("physics_contract")
        version = "1.1"
    if batch_interval:
        version = "2.1" if physics_contract is not None else "2.0"
    if (not isinstance(payload, dict) or set(payload) != required or payload["gnn_candidate_epoch_version"] != version
            or (physics_contract is not None and not _same(payload["physics_contract"], physics_contract))
            or payload["candidate_id"] != candidate_id or payload["training_device"] != str(device)
            or not _same(payload["training_parameters"], budget) or not _same(payload["model_config"], vars(model.config))
            or not _same(payload["dataset_fingerprint"], identity) or not _same(payload["lineage"], lineage)):
        raise ValueError("GNN candidate recovery identity/configuration mismatch")
    epoch, history = payload["completed_epoch"], payload["history"]
    partial = 0
    if batch_interval:
        from dsnnml.training.cnn_batch_progress import validate_progress

        if (type(payload["checkpoint_interval_batches"]) is not int
                or payload["checkpoint_interval_batches"] != batch_interval):
            raise ValueError("GNN candidate checkpoint interval changed")
        partial = validate_progress(payload["batch_progress"], count=train_count, batch_size=budget["batch_size"],
                                    completed_batches=payload["completed_batches"],
                                    generator_state=payload["data_loader_generator_state"])
        physical = payload["physics_total"]
        if (type(physical) not in (int, float) or not math.isfinite(physical) or physical < 0
                or ((physics_contract is None or not partial) and physical != 0)):
            raise ValueError("invalid GNN candidate partial physics loss")
    if (type(epoch) is not int or not (0 if partial else 1) <= epoch <= budget["epochs"]
            or (partial and epoch == budget["epochs"])
            or not isinstance(history, list) or len(history) != epoch):
        raise ValueError("invalid GNN candidate completed epoch/history")
    reference_optimizer = torch.optim.Adam([torch.nn.Parameter(torch.zeros(1))], lr=budget["lr"])
    reference_scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(reference_optimizer, T_max=budget["epochs"])
    sampler = torch.Generator().manual_seed(budget["seed"])
    best_epoch, best_val = 0, float("inf")
    for number, record in enumerate(history, 1):
        check("gnn_candidate_resume_history")
        if number > 1 and number - 1 - best_epoch >= budget["patience"]:
            raise ValueError("GNN candidate history continues after early stopping")
        reference_optimizer.step()
        reference_scheduler.step()
        torch.randperm(train_count, generator=sampler)
        loss_keys = ("train_loss", "val_loss") if physics_contract is None else ("train_loss", "val_loss", "phys_residual", "train_total_loss")
        if (not isinstance(record, dict) or set(record) != {"epoch", "lr", *loss_keys}
                or type(record["epoch"]) is not int or record["epoch"] != number
                or any(type(record[k]) not in (int, float) or not math.isfinite(record[k]) or record[k] < 0 for k in loss_keys)
                or type(record["lr"]) not in (int, float) or record["lr"] != reference_optimizer.param_groups[0]["lr"]):
            raise ValueError("invalid GNN candidate history values or scheduler")
        if physics_contract is not None and record["train_total_loss"] != record["train_loss"] + physics_contract["lambda_pde"] * record["phys_residual"]:
            raise ValueError("GNN candidate physics history loss mismatch")
        if record["val_loss"] < best_val - 1e-9:
            best_epoch, best_val = number, record["val_loss"]
    if partial:
        if epoch and epoch - best_epoch >= budget["patience"]:
            raise ValueError("GNN candidate batch continues after early stopping")
        if not torch.equal(payload["batch_progress"]["permutation_rng_state"], sampler.get_state()):
            raise ValueError("GNN candidate partial permutation starts from wrong epoch")
        torch.randperm(train_count, generator=sampler)
    if (type(payload["best_epoch"]) is not int or payload["best_epoch"] != best_epoch
            or type(payload["best_val_loss"]) not in (int, float) or payload["best_val_loss"] != best_val):
        raise ValueError("GNN candidate best state does not match validation selection")
    if not _same(payload["scheduler_state_dict"], reference_scheduler.state_dict()):
        raise ValueError("invalid GNN candidate scheduler state")
    fixed = {key: value.detach().cpu() for key, value in model.named_buffers()}
    expected = model.state_dict()
    for key in ("model_state_dict", "best_state_dict"):
        state = payload[key]
        if key == "best_state_dict" and epoch == 0:
            if state is not None:
                raise ValueError("GNN candidate has best weights before validation")
            continue
        if not isinstance(state, dict) or set(state) != set(expected):
            raise ValueError("invalid GNN candidate model state keys")
        for name, reference in expected.items():
            check("gnn_candidate_resume_tensor")
            if not _tensor(state[name], reference, finite=name != "nbr_mask"):
                raise ValueError("invalid GNN candidate model tensor")
            if name in fixed and not torch.equal(state[name], fixed[name]):
                raise ValueError("GNN candidate recovery changed frozen topology/POD")
            if not partial and best_epoch == epoch and not torch.equal(state[name], payload["model_state_dict"][name]):
                raise ValueError("GNN candidate final best state mismatch")
    saved = payload["optimizer_state_dict"]
    groups = optimizer.state_dict()["param_groups"]
    groups[0]["lr"] = history[-1]["lr"] if history else budget["lr"]
    if (not isinstance(saved, dict) or set(saved) != {"state", "param_groups"}
            or not _same(saved["param_groups"], groups)):
        raise ValueError("invalid GNN candidate Adam settings")
    identifiers, states = groups[0]["params"], saved["state"]
    if not isinstance(states, dict) or set(states) != set(identifiers) or any(type(key) is not int for key in states):
        raise ValueError("incomplete GNN candidate Adam state")
    expected_steps = epoch * math.ceil(train_count / budget["batch_size"]) + partial
    for identifier, parameter in zip(identifiers, model.parameters()):
        state = states[identifier]
        if not isinstance(state, dict) or set(state) != {"step", "exp_avg", "exp_avg_sq"}:
            raise ValueError("invalid GNN candidate Adam moments")
        for name in ("exp_avg", "exp_avg_sq"):
            if not _tensor(state[name], parameter) or (name == "exp_avg_sq" and (state[name] < 0).any()):
                raise ValueError("invalid GNN candidate Adam moment tensor")
        if not _tensor(state["step"], torch.tensor(0.)) or state["step"].item() != expected_steps:
            raise ValueError("invalid GNN candidate Adam step")
    for name in ("torch_rng_state", "data_loader_generator_state"):
        state = payload[name]
        if not _tensor(state, torch.get_rng_state()):
            raise ValueError("invalid GNN candidate CPU random state")
        torch.Generator().set_state(state)
    if not torch.equal(payload["data_loader_generator_state"], sampler.get_state()):
        raise ValueError("GNN candidate sampler state does not match completed epochs")
    state = payload["cuda_rng_state"]
    if device.type == "cuda":
        if not _tensor(state, torch.cuda.get_rng_state(device)):
            raise ValueError("invalid GNN candidate CUDA random state")
        torch.Generator(device=device).set_state(state)
    elif state is not None:
        raise ValueError("CPU GNN candidate cannot restore CUDA state")
