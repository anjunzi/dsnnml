"""Internal inherited one-step field learning, not public admission or persistence.

Only controlled, numerically validated parent fits may be supplied. The caller
freezes the recipe and pins data versions. This kernel never refits POD/scales,
mutates the parent, publishes artifacts or claims engineering acceptance.
"""

import re
from copy import deepcopy
from dataclasses import dataclass

import numpy as np
import torch

from dsnnml.models.temporal_field import TemporalFieldPredictor
from dsnnml.training.cnn_batch_progress import start_epoch
from dsnnml.training.temporal_candidate_identity import (
    temporal_candidate_fingerprint,
    validate_temporal_training_evidence,
)
from dsnnml.training.temporal_candidate_resume import (
    capture_resume,
    cpu_copy,
    parent_identity,
    validate_batch_options,
    validate_resume,
)
from dsnnml.training.temporal_field_training import _validate_training, basis_identity

MAX_ACTIVATION_ELEMENTS = 64 * 1024 * 1024


@dataclass(frozen=True)
class TemporalCandidateFit:
    model: TemporalFieldPredictor
    history: list
    best_epoch: int
    dataset_fingerprint: dict
    parent_identity: str
    normalization_policy: str = "frozen_parent_pod_coefficient_normalization"
    resumed_from_epoch: int = 0
    resumed_from_batch: int = 0


def validate_temporal_candidate_data(parent, evidence, data, batch_size, *, check=lambda point: None):
    """Shared preview/worker checks; no device transfer, optimizer or fitting."""
    if type(parent.model) is not TemporalFieldPredictor:
        raise ValueError("candidate requires the fixed same-grid temporal model")
    if type(batch_size) is not int or not 1 <= batch_size <= 1024:
        raise ValueError("invalid temporal candidate batch size")
    config = parent.model.network.config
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
    return identity


def fit_temporal_candidate(parent, evidence, data, *, epochs=4, batch_size=8, lr=0.001,
                           seed=42, device="cpu", check=lambda point: None, candidate_id=None,
                           resume=None, on_epoch=None, checkpoint_interval_batches=0, on_batch=None):
    """New Adam on inherited network; normalized coefficient validation selects.

    Uses lazy history indices and sample-weighted tail batches. No parent Adam,
    scheduler or unfinished progress is inherited. A failed call leaves no files
    or parent mutations. fork_rng isolates sequential/process callers, not Torch
    threads. Recovery/callback require a stable candidate ID. The caller pins
    ownership/digest of its own saved epoch and persists callback snapshots.
    """
    identity = validate_temporal_candidate_data(parent, evidence, data, batch_size, check=check)
    config = parent.model.network.config
    selected = _validate_training(config.hidden_dims, epochs, batch_size, lr, seed, config.dropout, device)
    interval = checkpoint_interval_batches
    validate_batch_options(interval, selected, on_batch, on_epoch)
    if selected.type == "cuda" and selected.index is None:
        selected = torch.device("cuda", torch.cuda.current_device())
    if epochs > 256 or lr > 1:
        raise ValueError("temporal candidate training budget exceeded")
    if ((candidate_id is not None or resume is not None or on_epoch is not None)
            and (not isinstance(candidate_id, str) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]{0,127}", candidate_id))):
        raise ValueError("temporal candidate recovery requires a stable candidate ID")
    context = {"candidate_id": candidate_id, "parent_identity": parent_identity(parent, evidence),
               "dataset_fingerprint": identity, "device": str(selected),
               "budget": {"epochs": epochs, "batch_size": batch_size, "lr": lr, "seed": seed}}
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
        history, best_state, best_loss, best_epoch, completed = [], None, float("inf"), 0, 0
        progress, resumed_batch = None, 0
        if resume is not None:
            validate_resume(resume, model, optimizer, context, len(data.plans["train"]), selected, check=check,
                            batch_interval=interval)
            model.load_state_dict(resume["model_state_dict"], strict=True)
            optimizer.load_state_dict(cpu_copy(resume["optimizer_state_dict"]))
            generator.set_state(resume["sampler_state"])
            torch.set_rng_state(resume["torch_rng_state"])
            if devices:
                torch.cuda.set_rng_state(resume["cuda_rng_state"], devices[0])
            history, best_state = cpu_copy(resume["history"]), cpu_copy(resume["best_state_dict"])
            best_epoch, completed = resume["best_epoch"], resume["completed_epoch"]
            best_loss = history[best_epoch - 1]["val_loss"] if best_epoch else float("inf")
            if interval:
                progress, resumed_batch = cpu_copy(resume["batch_progress"]), resume["completed_batches"]
        def snapshot():
            return capture_resume("candidate", context, model, optimizer, generator, history, best_epoch, best_state,
                                  interval=interval, progress=progress,
                                  cuda_state=torch.cuda.get_rng_state(devices[0]) if devices else None)
        check("temporal_candidate_initialized")
        for epoch in range(completed + 1, epochs + 1):
            totals = {}
            for split in ("train", "validation"):
                plan, training = data.plans[split], split == "train"
                model.train(training)
                if training and interval:
                    if progress is None:
                        progress = start_epoch(generator, len(plan))
                    order = progress["permutation"].tolist()
                else:
                    order = torch.randperm(len(plan), generator=generator).tolist() if training else range(len(plan))
                total = progress["train_total"] if training and interval else 0.0
                start = progress["cursor"] if training and interval else 0
                for offset in range(start, len(plan), batch_size):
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
                    if training and interval:
                        progress.update(cursor=offset + len(pairs), train_total=total)
                        batches = (progress["cursor"] + batch_size - 1) // batch_size
                        if batches % interval == 0 or progress["cursor"] == len(plan):
                            on_batch(snapshot())
                        check("temporal_candidate_train_batch_complete")
                totals[split] = total / len(plan)
            history.append({"epoch": epoch, "train_loss": totals["train"], "val_loss": totals["validation"]})
            if totals["validation"] < best_loss:
                best_epoch, best_loss = epoch, totals["validation"]
                best_state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
            progress = None
            if on_epoch is not None:
                on_epoch(snapshot())
            check("temporal_candidate_epoch_complete")
        model.load_state_dict(best_state)
        model.cpu().eval()
    return TemporalCandidateFit(model, history, best_epoch, identity, context["parent_identity"],
                                resumed_from_epoch=completed, resumed_from_batch=resumed_batch)
