"""Internal inherited one-step field learning, not public admission or resume.

Only controlled, numerically validated parent fits may be supplied. The caller
freezes the recipe and pins data versions. This kernel never refits POD/scales,
mutates the parent, publishes artifacts or claims engineering acceptance.
"""

from copy import deepcopy
from dataclasses import dataclass

import numpy as np
import torch

from dsnnml.models.temporal_field import TemporalFieldPredictor
from dsnnml.training.temporal_candidate_identity import (
    temporal_candidate_fingerprint,
    validate_temporal_training_evidence,
)
from dsnnml.training.temporal_field_training import _validate_training, basis_identity

MAX_ACTIVATION_ELEMENTS = 64 * 1024 * 1024


@dataclass(frozen=True)
class TemporalCandidateFit:
    model: TemporalFieldPredictor
    history: list
    best_epoch: int
    dataset_fingerprint: dict
    normalization_policy: str = "frozen_parent_pod_coefficient_normalization"


def fit_temporal_candidate(parent, evidence, data, *, epochs=4, batch_size=8, lr=0.001,
                           seed=42, device="cpu", check=lambda point: None):
    """New Adam on inherited network; normalized coefficient validation selects.

    Uses lazy history indices and sample-weighted tail batches. No parent Adam,
    scheduler or unfinished progress is inherited. A failed call leaves no files
    or parent mutations. fork_rng isolates sequential/process callers, not Torch
    threads. Complete-epoch recovery is intentionally not implemented here yet.
    """
    if type(parent.model) is not TemporalFieldPredictor:
        raise ValueError("candidate requires the fixed same-grid temporal model")
    config = parent.model.network.config
    selected = _validate_training(config.hidden_dims, epochs, batch_size, lr, seed, config.dropout, device)
    if epochs > 256 or batch_size > 1024 or lr > 1:
        raise ValueError("temporal candidate training budget exceeded")
    validate_temporal_training_evidence(evidence, source_identity=parent.source_identity,
                                         sequence_length=parent.model.sequence_length)
    identity = temporal_candidate_fingerprint(data, check=lambda: check("temporal_candidate_identity"))
    if identity["training_sha256"] == evidence["dataset_fingerprint"]["training_sha256"]:
        raise ValueError("temporal candidate requires different actual training observations")
    if (tuple(data.field_variables) != parent.field_variables or tuple(data.point_ids) != parent.point_ids
            or not np.isclose(float(data.times[1] - data.times[0]), parent.time_step, rtol=1e-6, atol=0)
            or data.plans["train"].sequence_length != parent.model.sequence_length
            or data.plans["train"].stride != evidence["window_plans"]["train"]["stride"]):
        raise ValueError("temporal candidate physical axes, interval or window rules differ from parent")
    if basis_identity(parent.model.pod, field_variables=parent.field_variables,
                      point_ids=parent.point_ids) != parent.basis_identity:
        raise ValueError("temporal candidate parent POD has changed")
    scale = parent.model.network.output_std.detach()
    if (not torch.isfinite(scale).all() or not (scale > 0).all()
            or not torch.equal(scale, parent.model.network.input_std)
            or not torch.equal(parent.model.network.input_mean, parent.model.network.output_mean)):
        raise ValueError("invalid frozen temporal coefficient normalization")
    actual_batch = min(batch_size, max(len(plan) for plan in data.plans.values()))
    width = parent.model.sequence_length * (parent.model.field_dim + parent.model.pod.config.n_modes
                                            + 4 * sum(config.hidden_dims))
    if actual_batch * width > MAX_ACTIVATION_ELEMENTS:
        raise ValueError("temporal candidate activation estimate budget exceeded")
    check("temporal_candidate_before_copy")
    model = deepcopy(parent.model).cpu()
    with torch.no_grad():
        coefficients = model.pod.encode(torch.from_numpy(np.array(data.flat_fields, copy=True)))
    if not torch.isfinite(coefficients).all():
        raise ValueError("nonfinite frozen-POD candidate coefficients")
    devices = [] if selected.type == "cpu" else [selected.index if selected.index is not None else torch.cuda.current_device()]
    with torch.random.fork_rng(devices=devices):
        torch.random.default_generator.manual_seed(seed)
        if devices:
            with torch.cuda.device(devices[0]):
                torch.cuda.manual_seed(seed)
        model.to(selected)
        optimizer = torch.optim.Adam(model.network.parameters(), lr=lr)
        generator = torch.Generator().manual_seed(seed)
        loss_scale = model.network.output_std
        history, best_state, best_loss, best_epoch = [], None, float("inf"), 0
        check("temporal_candidate_initialized")
        for epoch in range(1, epochs + 1):
            totals = {}
            for split in ("train", "validation"):
                plan, training = data.plans[split], split == "train"
                model.train(training)
                order = torch.randperm(len(plan), generator=generator).tolist() if training else range(len(plan))
                total = 0.0
                for offset in range(0, len(plan), batch_size):
                    check("temporal_candidate_" + split + "_batch")
                    pairs = [plan[index] for index in order[offset:offset + batch_size]]
                    x = torch.stack([coefficients[window] for window, _ in pairs]).to(selected)
                    y = torch.stack([coefficients[target] for _, target in pairs]).to(selected)
                    with torch.set_grad_enabled(training):
                        loss = torch.nn.functional.mse_loss(model.predict_coefficients(x) / loss_scale, y / loss_scale)
                        if not torch.isfinite(loss):
                            raise ValueError("nonfinite temporal candidate loss")
                        if training:
                            optimizer.zero_grad()
                            loss.backward()
                            if any(p.grad is not None and not torch.isfinite(p.grad).all() for p in model.network.parameters()):
                                raise ValueError("nonfinite temporal candidate gradient")
                            optimizer.step()
                    total += float(loss.detach()) * len(pairs)
                totals[split] = total / len(plan)
            history.append({"epoch": epoch, "train_loss": totals["train"], "val_loss": totals["validation"]})
            if totals["validation"] < best_loss:
                best_epoch, best_loss = epoch, totals["validation"]
                best_state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
            check("temporal_candidate_epoch_complete")
        model.load_state_dict(best_state)
        model.cpu().eval()
    return TemporalCandidateFit(model, history, best_epoch, identity)
