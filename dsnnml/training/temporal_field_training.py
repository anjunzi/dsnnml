"""Train-only POD fitting and one-step coefficient learning, not an API runner."""

from __future__ import annotations

import hashlib
import json
import math
import re
import typing as _typing
from copy import deepcopy
from dataclasses import asdict, dataclass

import numpy as np
import torch

from dsnnml.domain.temporal_geometry import temporal_rank_bound
from dsnnml.models.reduction import PODReducer
from dsnnml.models.temporal_field import TemporalFieldPredictor


@dataclass(frozen=True)
class TemporalFieldFit:
    model: TemporalFieldPredictor
    history: _typing.List[dict]
    best_epoch: int
    basis_identity: str
    pod_report: dict
    field_variables: _typing.Tuple[str, ...]
    point_ids: _typing.Tuple[str, ...]
    time_step: float
    source_identity: str = ""
    resumed_from_epoch: int = 0
    resumed_from_batch: int = 0


@dataclass(frozen=True)
class TemporalProjection:
    """Completed POD stage, bound to source values, axes and split semantics."""

    pod: PODReducer
    report: dict
    source_identity: str
    basis_identity: str


def temporal_source_identity(data):
    digest = hashlib.sha256(json.dumps({
        "schema": "temporal-projection-source-v1",
        "field_variables": data.field_variables, "point_ids": data.point_ids,
        "plans": {name: asdict(plan) for name, plan in sorted(data.plans.items())},
    }, sort_keys=True).encode("utf-8"))
    for array in (data.times, data.snapshots):
        digest.update(json.dumps({"shape": list(array.shape), "dtype": array.dtype.str}, sort_keys=True).encode())
        # Bound temporary copies even for a non-contiguous internal array.
        for start in range(0, len(array), 256):
            digest.update(np.ascontiguousarray(array[start:start + 256]).tobytes())
    return digest.hexdigest()


def prepare_temporal_projection(data, *, n_modes=None, energy_threshold=0.99, check=None):
    """Fit only the training segment. No network or optimizer is constructed."""
    train = data.plans["train"]
    if (isinstance(energy_threshold, bool) or not isinstance(energy_threshold, (int, float))
            or not math.isfinite(energy_threshold) or not 0 < energy_threshold <= 1):
        raise ValueError("energy_threshold must be finite and in (0, 1]")
    if n_modes is not None and (type(n_modes) is not int or not 1 <= n_modes <= temporal_rank_bound(
        train.stop - train.start, data.flat_fields.shape[1]
    )):
        raise ValueError("n_modes exceeds centered training-data dimensions")
    if check:
        check("before_pod_fit")
    fields = torch.from_numpy(np.array(data.flat_fields[train.start:train.stop], copy=True))
    pod, report = PODReducer.fit(fields, n_modes=n_modes, energy_threshold=energy_threshold,
                                 field_variables=list(data.field_variables))
    if not all(torch.isfinite(value).all() for value in pod.buffers()):
        raise ValueError("POD fitting produced nonfinite state")
    projection = TemporalProjection(pod, report._asdict(), temporal_source_identity(data),
                                    basis_identity(pod, field_variables=data.field_variables, point_ids=data.point_ids))
    if check:
        check("after_pod_fit")
    return projection


def basis_identity(pod, *, field_variables, point_ids):
    """Bind both numeric projection and ordered physical axes, not merely rank."""
    digest = hashlib.sha256(json.dumps({"field_variables": list(field_variables),
                                       "point_ids": list(point_ids)}, sort_keys=True).encode("utf-8"))
    for tensor in (pod.field_mean, pod.basis):
        array = tensor.detach().cpu().numpy().astype("<f4", copy=False)
        digest.update(json.dumps(list(array.shape)).encode("ascii"))
        digest.update(array.tobytes(order="C"))
    return digest.hexdigest()


def fit_temporal_field(data, *, n_modes=None, energy_threshold=0.99,
                       hidden_dims=(16,), epochs=4, batch_size=8, lr=0.001,
                       seed=42, dropout=0.0, device="cpu", check=None):
    """Compatibility entry point composing the two independently callable stages."""
    _validate_training(hidden_dims, epochs, batch_size, lr, seed, dropout, device)
    projection = prepare_temporal_projection(data, n_modes=n_modes, energy_threshold=energy_threshold, check=check)
    return train_temporal_coefficients(data, projection, hidden_dims=hidden_dims, epochs=epochs,
                                       batch_size=batch_size, lr=lr, seed=seed, dropout=dropout,
                                       device=device, check=check)


def _validate_training(hidden_dims, epochs, batch_size, lr, seed, dropout, device):
    """Reject invalid network requests before fitting a potentially costly POD."""
    for name, value, minimum in (("epochs", epochs, 1), ("batch_size", batch_size, 1), ("seed", seed, 0)):
        if type(value) is not int or value < minimum:
            raise ValueError(f"{name} must be an integer >= {minimum}")
    if seed >= 2**32:
        raise ValueError("seed must be below 2**32")
    if (not isinstance(hidden_dims, (list, tuple)) or not hidden_dims
            or any(type(value) is not int or value < 1 for value in hidden_dims)):
        raise ValueError("hidden_dims must contain positive integers")
    for name, value in (("lr", lr), ("dropout", dropout)):
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
            raise ValueError(f"{name} must be finite numeric")
    if lr <= 0 or not 0 <= dropout < 1:
        raise ValueError("invalid learning rate or dropout")
    selected = torch.device(device)
    if selected.type not in {"cpu", "cuda"}:
        raise ValueError("temporal training supports only CPU or CUDA")
    if selected.type == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA unavailable; no CPU fallback")
    return selected


def train_temporal_coefficients(data, projection, *, hidden_dims=(16,), epochs=4,
                                batch_size=8, lr=0.001, seed=42, dropout=0.0,
                                device="cpu", check=None, training_id=None, resume=None, on_epoch=None, on_resume=None,
                                checkpoint_interval_batches=0, on_batch=None):
    """Consume a completed projection without refitting or mutating its POD.

    CPU complete-epoch snapshots are returned through on_epoch; the caller owns
    persistence and must bind training_id to its immutable order/configuration.
    Inference weights and candidate checkpoints cannot substitute for progress.
    """
    selected = _validate_training(hidden_dims, epochs, batch_size, lr, seed, dropout, device)
    from dsnnml.training.cnn_batch_progress import start_epoch
    from dsnnml.training.temporal_candidate_resume import capture_resume, validate_batch_options

    interval = checkpoint_interval_batches
    validate_batch_options(interval, selected, on_batch, on_epoch)
    if resume is not None or on_epoch is not None or on_resume is not None:
        if selected.type != "cpu":
            raise ValueError("ordinary temporal epoch recovery is CPU only")
        if not isinstance(training_id, str) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._:-]{0,255}", training_id):
            raise ValueError("ordinary temporal recovery requires a stable training identity")
        if epochs > 256 or batch_size > 1024:
            raise ValueError("ordinary temporal recovery budget exceeds 256 epochs or batch size 1024")
    def cancel(point):
        if check:
            check(point)

    cancel("before_projection_validation")
    if not isinstance(projection, TemporalProjection) or projection.source_identity != temporal_source_identity(data):
        raise ValueError("temporal projection source identity mismatch")
    identity = basis_identity(projection.pod, field_variables=data.field_variables, point_ids=data.point_ids)
    if identity != projection.basis_identity:
        raise ValueError("temporal projection basis identity mismatch")
    # Own the model: a CUDA transfer or later caller mutation must not modify
    # the upstream completed stage that can be reused for another training run.
    pod = deepcopy(projection.pod).cpu()
    train = data.plans["train"]
    # Own memory before exposing the read-only source to PyTorch.
    fields = torch.from_numpy(np.array(data.flat_fields, copy=True))
    with torch.no_grad():
        coefficients = pod.encode(fields)
        fitted = coefficients[train.start:train.stop].double()
        mean, scale = fitted.mean(dim=0).float(), fitted.std(dim=0, unbiased=False).float()
        scale = torch.where(scale < 1e-6, torch.ones_like(scale), scale)
    if not torch.isfinite(coefficients).all() or not torch.isfinite(scale).all():
        raise ValueError("POD coefficients or normalization are nonfinite")
    cancel("after_projection_validation")
    # Restore RNG state for sequential callers. fork_rng is not thread isolation;
    # production integration must use the existing isolated node-worker policy.
    devices = [] if selected.type == "cpu" else [selected.index if selected.index is not None else torch.cuda.current_device()]
    with torch.random.fork_rng(devices=devices):
        torch.random.default_generator.manual_seed(seed)
        if devices:
            with torch.cuda.device(devices[0]):
                torch.cuda.manual_seed(seed)
        model = TemporalFieldPredictor(pod, sequence_length=train.sequence_length,
                                       hidden_dims=hidden_dims, coefficient_mean=mean.tolist(),
                                       coefficient_scale=scale.tolist(), dropout=dropout).to(selected)
        optimizer = torch.optim.Adam(model.network.parameters(), lr=lr)
        generator = torch.Generator().manual_seed(seed)
        from dsnnml.training.temporal_candidate_resume import cpu_copy, validate_resume

        context = {"training_id": training_id, "source_identity": projection.source_identity,
                   "basis_identity": identity, "pod_report": projection.report,
                   "pod_definition": getattr(projection.pod, "component_definition", None),
                   "architecture": vars(model.network.config), "device": str(selected),
                   "budget": {"epochs": epochs, "batch_size": batch_size, "lr": lr, "seed": seed}}
        history, best_state = [], None
        best_epoch, best_loss, completed = 0, float("inf"), 0
        progress, resumed_batch = None, 0
        if resume is not None:
            validate_resume(resume, model, optimizer, context, len(train), selected, check=cancel,
                            expected_schema="temporal-ordinary-epoch-v1", batch_interval=interval)
            model.load_state_dict(resume["model_state_dict"], strict=True)
            optimizer.load_state_dict(cpu_copy(resume["optimizer_state_dict"]))
            generator.set_state(resume["sampler_state"])
            torch.set_rng_state(resume["torch_rng_state"])
            history, best_state = cpu_copy(resume["history"]), cpu_copy(resume["best_state_dict"])
            best_epoch, completed = resume["best_epoch"], resume["completed_epoch"]
            best_loss = history[best_epoch - 1]["val_loss"] if best_epoch else float("inf")
            if interval:
                progress, resumed_batch = cpu_copy(resume["batch_progress"]), resume["completed_batches"]
            if on_resume is not None:
                on_resume(cpu_copy(resume))
        loss_scale = scale.to(selected)
        def snapshot():
            return capture_resume("ordinary", context, model, optimizer, generator, history, best_epoch, best_state,
                                  interval=interval, progress=progress)

        for epoch in range(completed + 1, epochs + 1):
            totals = {}
            for split in ("train", "validation"):
                plan = data.plans[split]
                training = split == "train"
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
                    cancel("temporal_" + split + "_batch")
                    pairs = [plan[index] for index in order[offset:offset + batch_size]]
                    x = torch.stack([coefficients[window] for window, _ in pairs]).to(selected)
                    y = torch.stack([coefficients[target] for _, target in pairs]).to(selected)
                    with torch.set_grad_enabled(training):
                        predicted = model.predict_coefficients(x)
                        loss = torch.nn.functional.mse_loss(predicted / loss_scale, y / loss_scale)
                        if not torch.isfinite(loss):
                            raise ValueError("temporal training or validation loss is nonfinite")
                        if training:
                            optimizer.zero_grad()
                            loss.backward()
                            optimizer.step()
                    total += float(loss.detach()) * len(pairs)
                    if training and interval:
                        progress.update(cursor=offset + len(pairs), train_total=total)
                        batches = (progress["cursor"] + batch_size - 1) // batch_size
                        if batches % interval == 0 or progress["cursor"] == len(plan):
                            on_batch(snapshot())
                        cancel("temporal_train_batch_complete")
                totals[split] = total / len(plan)
            history.append({"epoch": epoch, "train_loss": totals["train"], "val_loss": totals["validation"]})
            if totals["validation"] < best_loss:
                best_epoch, best_loss = epoch, totals["validation"]
                best_state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
            progress = None
            if on_epoch is not None:
                on_epoch(snapshot())
            cancel("temporal_epoch_complete")
        model.load_state_dict(best_state)
        model = model.cpu().eval()
    return TemporalFieldFit(model, history, best_epoch, identity, deepcopy(projection.report),
                            data.field_variables, data.point_ids, float(data.times[1] - data.times[0]),
                            projection.source_identity, completed, resumed_batch)


def evaluate_temporal_field(fit, data, *, batch_size=64, check=None, predict=None):
    """Physical test error with observed histories, not recursive rollout.

    Keep aggregation in float64 and retain no full prediction array. Per-variable
    errors retain their physical units; aggregate errors mix variables and must
    not be used as an engineering acceptance threshold for heterogeneous units.
    """
    if type(batch_size) is not int or batch_size < 1:
        raise ValueError("batch_size must be a positive integer")
    if fit.field_variables != data.field_variables or fit.point_ids != data.point_ids:
        raise ValueError("evaluation physical axes differ from the fitted axes")
    if not np.isclose(fit.time_step, float(data.times[1] - data.times[0]), rtol=1e-6, atol=0):
        raise ValueError("evaluation sampling interval differs from training")
    model = fit.model
    if basis_identity(model.pod, field_variables=fit.field_variables,
                      point_ids=fit.point_ids) != fit.basis_identity:
        raise ValueError("evaluation POD basis identity mismatch")
    plan = data.plans["test"]
    if plan.sequence_length != model.sequence_length:
        raise ValueError("evaluation sequence_length differs from the model")
    variables = len(data.field_variables)
    squared, absolute = np.zeros(variables), np.zeros(variables)
    maximum = np.zeros(variables)
    projection_squared = np.zeros(variables)
    persistence_squared = np.zeros(variables)
    count = 0
    # Preserve heterogeneous submodule modes even if an evaluation fails.
    modes = [(module, module.training) for module in model.modules()]
    device = next(model.parameters()).device
    try:
        model.eval()
        with torch.no_grad():
            for offset in range(0, len(plan), batch_size):
                if check:
                    check("temporal_test_batch")
                pairs = [plan[index] for index in range(offset, min(offset + batch_size, len(plan)))]
                histories = np.stack([data.flat_fields[window] for window, _ in pairs])
                target = np.stack([data.flat_fields[index] for _, index in pairs])
                x = torch.from_numpy(histories.reshape(len(pairs), -1)).to(device)
                y = torch.from_numpy(target).to(device)
                predicted = model(x).cpu().numpy() if predict is None else np.asarray(predict(x))
                if predicted.shape != target.shape:
                    raise ValueError("temporal prediction shape differs from target")
                projected = model.pod(y).cpu().numpy()
                if not np.isfinite(predicted).all() or not np.isfinite(projected).all():
                    raise ValueError("temporal evaluation produced nonfinite predictions")
                target64 = target.astype(np.float64)
                error = (predicted.astype(np.float64) - target64).reshape(-1, variables)
                squared += np.square(error).sum(axis=0)
                absolute += np.abs(error).sum(axis=0)
                maximum = np.maximum(maximum, np.abs(error).max(axis=0))
                projection_squared += np.square(
                    (projected.astype(np.float64) - target64).reshape(-1, variables)).sum(axis=0)
                persistence_squared += np.square(
                    (histories[:, -1].astype(np.float64) - target64).reshape(-1, variables)).sum(axis=0)
                count += len(error)
    finally:
        for module, training in modes:
            module.training = training
    return {
        "split": "test", "evaluation_mode": "observed_history_one_step",
        "sample_count": len(plan), "point_count": len(data.point_ids),
        "basis_identity": fit.basis_identity, "time_step": fit.time_step,
        "aggregate_mse": float(squared.sum() / (count * variables)),
        "aggregate_mae": float(absolute.sum() / (count * variables)),
        "per_variable": {
            name: {"mse": float(squared[index] / count),
                   "rmse": float(np.sqrt(squared[index] / count)),
                   "mae": float(absolute[index] / count),
                   "max_absolute_error": float(maximum[index]),
                   "pod_projection_mse": float(projection_squared[index] / count),
                   "persistence_mse": float(persistence_squared[index] / count)}
            for index, name in enumerate(data.field_variables)
        },
    }
