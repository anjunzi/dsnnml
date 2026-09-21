"""Internal minibatch training of an already admitted fixed-POD GNN candidate.

Does not admit external models/data, enable API routes or choose restore sources.
The caller supplies a model installed by controlled parent preparation.
"""

import copy
import math
import re
from dataclasses import dataclass

import numpy as np
import torch

from dsnnml.service.gnn_snapshot import gnn_dataset_fingerprint

MAX_ACTIVATION_ELEMENTS = 64 * 1024 * 1024


def validate_candidate_batch_budget(n_nodes, hidden_dim, n_layers, batch_size, split_counts):
    """Shared coarse admission for training and delivery, including cached stages."""
    if (any(type(value) is not int or value < 1 for value in (n_nodes, hidden_dim, n_layers, batch_size))
            or len(split_counts) != 3 or any(type(value) is not int or value < 1 for value in split_counts)):
        raise ValueError("invalid GNN candidate activation estimate dimensions")
    if min(batch_size, max(split_counts)) * n_nodes * hidden_dim * (n_layers + 1) > MAX_ACTIVATION_ELEMENTS:
        raise ValueError("GNN candidate batch exceeds activation estimate budget; reduce batch_size")


@dataclass(frozen=True)
class GnnCandidateFit:
    history: list
    best_epoch: int
    best_val_loss: float
    completed_epoch: int
    stopped_early: bool
    resumed_from_epoch: int = 0


def _cpu(value):
    if isinstance(value, torch.Tensor):
        return value.detach().cpu().clone()
    if isinstance(value, dict):
        return {key: _cpu(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_cpu(item) for item in value]
    if isinstance(value, tuple):
        return tuple(_cpu(item) for item in value)
    return copy.deepcopy(value)


def fit_gnn_candidate(model, data, parameters, lineage, *, candidate_id, resume=None,
                      physics_contract=None, check=lambda point: None, on_epoch=None):
    """Fit only train batches, select by validation coefficient MSE, freeze POD.

    Epoch callback receives an independent CPU progress snapshot after a complete
    epoch. Persistence failures propagate; the caller must preserve it until full
    delivery succeeds. Caller verifies source ownership/hash before passing a
    candidate's own snapshot; candidate_id stays fixed along its retry chain.
    RNG isolation is for sequential/process callers, not concurrent Torch threads.
    Optional physics evidence must come from the admitted parent snapshot; this
    function verifies rule consistency, not parent ownership or eligibility.
    """
    if not isinstance(parameters, dict):
        raise ValueError("GNN candidate training parameters must be an object")
    if not isinstance(candidate_id, str) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]{0,127}", candidate_id):
        raise ValueError("GNN training requires a stable candidate identity")
    for key, minimum, maximum in (("epochs", 1, 256), ("batch_size", 1, 1024), ("seed", 0, 2**32 - 1), ("patience", 1, 256)):
        if type(parameters.get(key)) is not int or not minimum <= parameters[key] <= maximum:
            raise ValueError("invalid GNN candidate training parameter: " + key)
    if type(parameters.get("lr")) not in (int, float) or not 0 < parameters["lr"] <= 1:
        raise ValueError("GNN candidate lr must be in (0,1]")
    if not model._pod_attached or any(value.requires_grad for value in (model.field_mean, model.basis)):
        raise ValueError("GNN candidate requires frozen attached parent POD")
    physics = None
    if physics_contract is not None:
        from dsnnml.training.fixed_field_physics import FixedFieldPhysics

        physics = FixedFieldPhysics.from_manifest(
            physics_contract,
            n_rings=model.config.n_rings, n_sectors=model.config.n_sectors, n_vars=model.config.n_vars,
        )
        physics_contract = physics.manifest
    identity = gnn_dataset_fingerprint(data.conditions, data.fields, data.train, data.validation, data.holdout,
                                      check=lambda: check("gnn_candidate_identity"))
    if (not isinstance(lineage, dict) or lineage.get("candidate_dataset_fingerprint") != identity
            or lineage.get("pod_policy") != "frozen_parent_basis_and_mean"
            or lineage.get("auto_publish") is not False):
        raise ValueError("GNN candidate data does not match prepared parent lineage")
    if data.conditions.shape[1] != model.config.cond_dim or data.fields.shape[1] != model.field_dim:
        raise ValueError("GNN candidate arrays do not match the prepared model")
    device = next(model.parameters()).device
    if device.type not in {"cpu", "cuda"}:
        raise ValueError("GNN candidate training requires CPU or CUDA")
    devices = [] if device.type == "cpu" else [device.index]
    budget = {key: parameters[key] for key in ("epochs", "batch_size", "lr", "seed", "patience")}
    batch_size, epochs = budget["batch_size"], budget["epochs"]
    # Coarse admission estimate only, not an allocator/RSS promise.
    # Decoder uses the same batch size: tiny train/validation splits must not
    # admit an oversized full-field holdout batch after training has completed.
    validate_candidate_batch_budget(model.n_nodes, model.config.hidden_dim, model.config.n_layers, batch_size,
                                     (len(data.train), len(data.validation), len(data.holdout)))
    initial_pod = {key: value.detach().clone() for key, value in (("field_mean", model.field_mean), ("basis", model.basis))}
    with torch.random.fork_rng(devices=devices):
        torch.random.default_generator.manual_seed(budget["seed"])
        if devices:
            with torch.cuda.device(devices[0]):
                torch.cuda.manual_seed(budget["seed"])
        generator = torch.Generator().manual_seed(budget["seed"])
        optimizer = torch.optim.Adam(model.parameters(), lr=budget["lr"])
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
        history, best_state, best_epoch, best_val = [], None, 0, float("inf")
        completed_epoch = 0
        if resume is not None:
            from dsnnml.training.gnn_candidate_resume import validate_resume

            validate_resume(resume, model, optimizer, budget, lineage, identity, candidate_id,
                            len(data.train), device, physics_contract=physics_contract, check=check)
            model.load_state_dict(resume["model_state_dict"])
            optimizer.load_state_dict(resume["optimizer_state_dict"])
            scheduler.load_state_dict(resume["scheduler_state_dict"])
            generator.set_state(resume["data_loader_generator_state"])
            torch.set_rng_state(resume["torch_rng_state"])
            if devices:
                torch.cuda.set_rng_state(resume["cuda_rng_state"], device)
            history = copy.deepcopy(resume["history"])
            best_state = _cpu(resume["best_state_dict"])
            best_epoch, best_val, completed_epoch = resume["best_epoch"], resume["best_val_loss"], resume["completed_epoch"]
        finished = completed_epoch > 0 and completed_epoch - best_epoch >= budget["patience"]
        epoch = completed_epoch
        for epoch in range(completed_epoch + 1, (completed_epoch if finished else epochs) + 1):
            totals = {}
            physics_total = 0.
            for split, indices in (("train", data.train), ("validation", data.validation)):
                training = split == "train"
                model.train(training)
                order = indices[torch.randperm(len(indices), generator=generator).numpy()] if training else indices
                total = 0.
                for start in range(0, len(order), batch_size):
                    check("gnn_candidate_" + split + "_batch")
                    selected = order[start:start + batch_size]
                    conditions = torch.from_numpy(np.array(data.conditions[selected], copy=True)).to(device)
                    fields = torch.from_numpy(np.array(data.fields[selected], copy=True)).to(device)
                    with torch.no_grad():
                        target = (fields - model.field_mean) @ model.basis
                    with torch.set_grad_enabled(training):
                        coefficients = model(conditions)
                        data_loss = torch.nn.functional.mse_loss(coefficients, target)
                        loss = data_loss
                        if training and physics is not None:
                            # Decode the SAME dropout realization, without a second forward.
                            physical = physics.loss(coefficients @ model.basis.T + model.field_mean)
                            loss = loss + physical.weighted
                            physics_total += float(physical.unweighted.detach()) * len(selected)
                        if not torch.isfinite(loss):
                            raise ValueError("nonfinite GNN candidate loss")
                        if training:
                            optimizer.zero_grad()
                            loss.backward()
                            if any(p.grad is None or not torch.isfinite(p.grad).all() for p in model.parameters()):
                                raise ValueError("nonfinite or missing GNN candidate gradients")
                            optimizer.step()
                    total += float(data_loss.detach()) * len(selected)
                    check("gnn_candidate_" + split + "_batch_complete")
                totals[split] = total / len(order)
                if not math.isfinite(totals[split]):
                    raise ValueError("nonfinite GNN candidate epoch loss")
            scheduler.step()
            history.append({"epoch": epoch, "train_loss": totals["train"], "val_loss": totals["validation"],
                            "lr": optimizer.param_groups[0]["lr"]})
            if physics is not None:
                residual = physics_total / len(data.train)
                total_loss = totals["train"] + physics_contract["lambda_pde"] * residual
                if not math.isfinite(residual) or not math.isfinite(total_loss):
                    raise ValueError("nonfinite GNN candidate physics epoch loss")
                history[-1].update(phys_residual=residual, train_total_loss=total_loss)
            if totals["validation"] < best_val - 1e-9:
                best_val, best_epoch, best_state = totals["validation"], epoch, _cpu(model.state_dict())
            if any(not torch.equal(getattr(model, key), value) for key, value in initial_pod.items()):
                raise ValueError("GNN candidate changed its frozen POD")
            if on_epoch is not None:
                on_epoch({"gnn_candidate_epoch_version": "1.1" if physics is not None else "1.0", "candidate_id": candidate_id,
                          **({"physics_contract": copy.deepcopy(physics_contract)} if physics is not None else {}),
                          "completed_epoch": epoch, "training_parameters": dict(budget),
                          "training_device": str(device), "model_config": copy.deepcopy(vars(model.config)),
                          "dataset_fingerprint": dict(identity), "lineage": copy.deepcopy(lineage),
                          "model_state_dict": _cpu(model.state_dict()), "best_state_dict": _cpu(best_state),
                          "optimizer_state_dict": _cpu(optimizer.state_dict()), "scheduler_state_dict": _cpu(scheduler.state_dict()),
                          "history": copy.deepcopy(history), "best_epoch": best_epoch, "best_val_loss": best_val,
                          "torch_rng_state": torch.get_rng_state().clone(), "data_loader_generator_state": generator.get_state().clone(),
                          "cuda_rng_state": torch.cuda.get_rng_state(device).clone() if devices else None})
            check("gnn_candidate_epoch_complete")
            if epoch - best_epoch >= budget["patience"]:
                break
        model.load_state_dict(best_state)
        model.eval()
    return GnnCandidateFit(history, best_epoch, best_val, epoch, epoch < epochs, completed_epoch)
