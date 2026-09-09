"""Production execution for the fixed POD+LSTM+RBF temporal field surrogate."""

from __future__ import annotations

import copy
import json
import math
import os
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from dsnnml.domain.cancellation import CancellationRequested
from dsnnml.service.checkpoint_index import CheckpointIndex
from dsnnml.service.node_runner import NodeExecutionContext, NodeExecutionResult


def _cancel(context: NodeExecutionContext, safe_point: str) -> None:
    if context.cancellation_token is not None:
        context.cancellation_token.raise_if_requested(safe_point)


def _write_json(path: Path, value: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
    temp.write_text(
        json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False),
        encoding="utf-8",
    )
    os.replace(temp, path)


def _positive_int(parameters: dict[str, Any], name: str, default: int) -> int:
    value = parameters.get(name, default)
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ValueError(f"{name} must be a positive integer")
    return value


def _load_training_data(context: NodeExecutionContext):
    import numpy as np
    import torch

    if set(context.inputs) != {"training_data"}:
        raise ValueError("FieldSurrogate requires exactly one training_data input")
    artifact = context.inputs["training_data"]
    if artifact.format and artifact.format.lower() not in {
        "npz",
        "application/x-npz",
    }:
        raise ValueError("FieldSurrogate training_data format must be npz")
    path = artifact.local_path()
    if path is None:
        raise ValueError("algorithm runtime cannot materialize remote training_data artifact")
    if not path.is_file() or path.suffix.lower() != ".npz":
        raise ValueError("FieldSurrogate training_data must be one local .npz file")

    required = {
        "conditions",
        "coarse_fields",
        "dense_fields",
        "coarse_coords",
        "dense_coords",
    }
    with np.load(path, allow_pickle=False) as payload:
        missing = sorted(required - set(payload.files))
        if missing:
            raise ValueError("FieldSurrogate NPZ is missing arrays: " + ", ".join(missing))
        arrays = {name: np.asarray(payload[name], dtype=np.float32) for name in required}
    if any(array.ndim != 2 for array in arrays.values()):
        raise ValueError("all FieldSurrogate NPZ arrays must be two-dimensional")
    if not all(np.isfinite(array).all() for array in arrays.values()):
        raise ValueError("FieldSurrogate NPZ contains NaN or infinite values")

    conditions = arrays["conditions"]
    coarse_fields = arrays["coarse_fields"]
    dense_fields = arrays["dense_fields"]
    coarse_coords = arrays["coarse_coords"]
    dense_coords = arrays["dense_coords"]
    n_samples = conditions.shape[0]
    if n_samples != coarse_fields.shape[0] or n_samples != dense_fields.shape[0]:
        raise ValueError("conditions, coarse_fields and dense_fields must share sample count")
    if n_samples < 12 or conditions.shape[1] < 1:
        raise ValueError("FieldSurrogate requires at least 12 samples and one condition")
    if (
        coarse_coords.shape[0] < 2
        or dense_coords.shape[0] < 2
        or coarse_coords.shape[1] not in (2, 3)
        or dense_coords.shape[1] != coarse_coords.shape[1]
    ):
        raise ValueError("coarse/dense coordinates require at least two 2D or 3D points")
    coarse_nodes = coarse_coords.shape[0]
    dense_nodes = dense_coords.shape[0]
    if coarse_fields.shape[1] % coarse_nodes:
        raise ValueError("coarse_fields width must equal coarse node count times n_vars")
    n_vars = coarse_fields.shape[1] // coarse_nodes
    if n_vars < 1 or dense_fields.shape[1] != dense_nodes * n_vars:
        raise ValueError("dense_fields width must equal dense node count times n_vars")
    return (
        {name: torch.from_numpy(value) for name, value in arrays.items()},
        int(n_vars),
        path,
    )


def _windows(values, seq_len: int, stride: int):
    import torch

    if values.shape[0] < seq_len:
        raise ValueError(f"temporal split has {values.shape[0]} rows, below seq_len={seq_len}")
    return torch.stack(
        [
            values[start : start + seq_len]
            for start in range(0, values.shape[0] - seq_len + 1, stride)
        ]
    )


def _metrics(prediction, target) -> dict[str, float]:
    import torch

    error = prediction - target
    centered = target - target.mean()
    absolute = error.abs()
    return {
        "r2": float(1.0 - error.square().sum() / centered.square().sum().clamp_min(1e-12)),
        "rmse": float(error.square().mean().sqrt()),
        "mae": float(absolute.mean()),
        "mape": float((absolute / target.abs().clamp_min(1e-8)).mean()),
        "max_error": float(absolute.max()),
        "relative_l2": float(torch.linalg.norm(error) / torch.linalg.norm(target).clamp_min(1e-12)),
    }


def execute_field_surrogate(
    context: NodeExecutionContext,
) -> NodeExecutionResult:
    """Fit, evaluate and export one fixed POD+LSTM+RBF composite model."""
    import torch
    from torch.utils.data import DataLoader, TensorDataset

    from dsnnml.models.field_surrogate import (
        FieldSurrogate,
        FieldSurrogateStepWrapper,
    )
    from dsnnml.training.logger import TrainingLogger
    from dsnnml.training.resume_checkpoint import RunCheckpointStore

    if context.runtime is None:
        raise ValueError("FieldSurrogate requires node runtime resources")
    runtime = context.runtime
    workspace = runtime.local_workspace()
    metadata = runtime.metadata
    overrides = metadata.get("overrides") or {}
    if not isinstance(overrides, dict):
        raise ValueError("FieldSurrogate runtime overrides must be an object")
    parameters = context.parameters
    for name in ("epochs", "seq_len", "stride", "batch_size"):
        if name in overrides:
            parameters[name] = overrides[name]
    _cancel(context, "field_surrogate_before_read")
    arrays, n_vars, source_path = _load_training_data(context)
    _cancel(context, "field_surrogate_after_read")
    conditions = arrays["conditions"]
    coarse_fields = arrays["coarse_fields"]
    dense_fields = arrays["dense_fields"]
    coarse_coords = arrays["coarse_coords"]
    dense_coords = arrays["dense_coords"]

    seq_len = _positive_int(parameters, "seq_len", 16)
    stride = _positive_int(parameters, "stride", 1)
    epochs = _positive_int(
        parameters,
        "epochs",
        int(overrides.get("epochs", 20)),
    )
    batch_size = _positive_int(parameters, "batch_size", 16)
    hidden_dims = parameters.get("hidden_dims", [64, 32])
    if (
        not isinstance(hidden_dims, list)
        or not hidden_dims
        or any(
            isinstance(item, bool) or not isinstance(item, int) or item < 1 for item in hidden_dims
        )
    ):
        raise ValueError("hidden_dims must be a non-empty list of positive integers")
    dropout = float(parameters.get("dropout", 0.1))
    lr = float(parameters.get("lr", 1e-3))
    energy_threshold = float(parameters.get("energy_threshold", 0.99))
    n_modes = parameters.get("n_modes")
    if n_modes is not None and (
        isinstance(n_modes, bool) or not isinstance(n_modes, int) or n_modes < 1
    ):
        raise ValueError("n_modes must be a positive integer or null")
    if not 0 <= dropout < 1:
        raise ValueError("dropout must be in [0, 1)")
    if not math.isfinite(lr) or lr <= 0:
        raise ValueError("lr must be a finite positive number")
    if not 0 < energy_threshold <= 1:
        raise ValueError("energy_threshold must be in (0, 1]")

    n_samples = int(conditions.shape[0])
    n_train = int(math.floor(n_samples * 0.7))
    n_val = int(math.floor(n_samples * 0.15))
    n_test = n_samples - n_train - n_val
    if min(n_train, n_val, n_test) < seq_len:
        raise ValueError("each temporal train/validation/test split must contain seq_len rows")
    train_slice = slice(0, n_train)
    val_slice = slice(n_train, n_train + n_val)
    test_slice = slice(n_train + n_val, n_samples)

    _cancel(context, "field_surrogate_before_fit")
    torch.manual_seed(0)
    model, fit_report = FieldSurrogate.assemble(
        coarse_fields[train_slice],
        coarse_coords,
        dense_coords,
        cond_dim=int(conditions.shape[1]),
        n_vars=n_vars,
        n_modes=n_modes,
        energy_threshold=energy_threshold,
        hidden_dims=list(hidden_dims),
        seq_len=seq_len,
        dropout=dropout,
        cond_variables=[f"condition_{index}" for index in range(conditions.shape[1])],
        field_variables=[f"field_{index}" for index in range(n_vars)],
    )
    _cancel(context, "field_surrogate_after_fit")
    with torch.no_grad():
        train_coefficients = model.encode_field(coarse_fields[train_slice])
        all_coefficients = model.encode_field(coarse_fields)
        model.lstm.input_mean.copy_(conditions[train_slice].mean(dim=0))
        model.lstm.input_std.copy_(conditions[train_slice].std(dim=0).clamp_min(1e-6))
        model.lstm.output_mean.copy_(train_coefficients.mean(dim=0))
        model.lstm.output_std.copy_(train_coefficients.std(dim=0).clamp_min(1e-6))

    train_x = _windows(conditions[train_slice], seq_len, stride)
    train_y = _windows(all_coefficients[train_slice], seq_len, stride)
    val_x = _windows(conditions[val_slice], seq_len, stride)
    val_y = _windows(all_coefficients[val_slice], seq_len, stride)
    loader_generator = torch.Generator().manual_seed(0)
    loader = DataLoader(
        TensorDataset(train_x, train_y),
        batch_size=min(batch_size, len(train_x)),
        shuffle=True,
        generator=loader_generator,
    )

    device = torch.device(runtime.device)
    model = model.to(device)

    def build_optimizer():
        return torch.optim.AdamW(model.lstm.parameters(), lr=lr)

    optimizer = build_optimizer()
    best_val = float("inf")
    best_epoch = 0
    best_state = copy.deepcopy(model.state_dict())
    history: list[dict[str, float | int]] = []
    resumed_from_epoch = 0
    resume_status = "not_requested"
    resume_source_job_id = str(metadata.get("resume_source_run_id") or "")
    resume_source_root = (
        runtime.sibling_workspace(resume_source_job_id)
        if resume_source_job_id
        else None
    )
    resume_store = RunCheckpointStore(
        workspace / "checkpoints" / "in_progress",
        component=context.component,
        node_id=context.node_id,
        execution_fingerprint=context.execution_fingerprint,
        run_id=runtime.run_id,
        checkpoint_index=CheckpointIndex(workspace.parent),
    )
    restore = resume_store.restore(
        (
            Path(resume_source_root) / "checkpoints" / "in_progress"
            if resume_source_root is not None
            else None
        ),
        source_job_id=resume_source_job_id,
    )
    resume_payload = restore.payload
    resume_status = restore.status
    resume_source_job_id = restore.source_job_id
    if resume_payload is not None:
        initial_state = copy.deepcopy(model.state_dict())
        initial_rng_state = torch.get_rng_state()
        try:
            completed_epoch = int(resume_payload["completed_epoch"])
            restored_history = resume_payload["history"]
            if (
                int(resume_payload["total_epochs"]) != epochs
                or completed_epoch < 1
                or completed_epoch > epochs
                or not isinstance(restored_history, list)
                or len(restored_history) != completed_epoch
            ):
                raise ValueError("invalid epoch/history")
            model.load_state_dict(resume_payload["model_state_dict"])
            optimizer.load_state_dict(resume_payload["optimizer_state_dict"])
            best_val = float(resume_payload["best_val_loss"])
            best_epoch = int(resume_payload["best_epoch"])
            if best_epoch < 0 or best_epoch > completed_epoch:
                raise ValueError("invalid best epoch")
            raw_best_state = resume_payload["best_state_dict"]
            if not isinstance(raw_best_state, dict):
                raise ValueError("best state missing")
            best_state = raw_best_state
            history = [dict(item) for item in restored_history]
            loader_state = resume_payload["data_loader_generator_state"]
            if not isinstance(loader_state, torch.Tensor):
                raise ValueError("data loader generator state missing")
            loader_generator.set_state(loader_state)
            torch_rng_state = resume_payload["torch_rng_state"]
            if not isinstance(torch_rng_state, torch.Tensor):
                raise ValueError("torch RNG state missing")
            torch.set_rng_state(torch_rng_state)
            if device.type == "cuda":
                cuda_rng_states = resume_payload.get("cuda_rng_states")
                if not isinstance(cuda_rng_states, list):
                    raise ValueError("CUDA RNG states missing")
                torch.cuda.set_rng_state_all(cuda_rng_states)
            resumed_from_epoch = completed_epoch
        except (KeyError, TypeError, ValueError, RuntimeError):
            model.load_state_dict(initial_state)
            optimizer = build_optimizer()
            best_val = float("inf")
            best_epoch = 0
            best_state = copy.deepcopy(initial_state)
            history = []
            loader_generator.manual_seed(0)
            torch.set_rng_state(initial_rng_state)
            resumed_from_epoch = 0
            resume_status = "checkpoint_state_invalid"
    with TrainingLogger(
        workspace / "events.jsonl",
        job_id=runtime.run_id,
        subject_id=runtime.run_id,
        context={
            "stage_id": context.stage_id,
            "node_id": context.node_id,
            "component": context.component,
        },
    ) as event_log:
        event_log.run_start(
            epochs=epochs,
            lr=lr,
            device=str(device),
            num_params=sum(item.numel() for item in model.parameters()),
            output_variables=[f"field_{index}" for index in range(n_vars)],
            split_strategy="temporal_before_windowing",
            resumed_from_epoch=resumed_from_epoch,
            resume_status=resume_status,
            resume_source_job_id=(resume_source_job_id if resumed_from_epoch else ""),
        )
        for epoch in range(resumed_from_epoch + 1, epochs + 1):
            _cancel(context, "field_surrogate_epoch")
            model.train()
            losses = []
            for batch_x, batch_y in loader:
                _cancel(context, "field_surrogate_train_batch")
                optimizer.zero_grad()
                prediction = model(batch_x.to(device))
                loss = torch.nn.functional.mse_loss(
                    prediction,
                    batch_y.to(device),
                )
                loss.backward()
                optimizer.step()
                losses.append(float(loss.detach()))
                _cancel(context, "field_surrogate_after_train_batch")
            model.eval()
            with torch.no_grad():
                validation_total = 0.0
                for start in range(0, len(val_x), batch_size):
                    _cancel(context, "field_surrogate_validation_batch")
                    batch_x = val_x[start : start + batch_size]
                    batch_y = val_y[start : start + batch_size]
                    val_prediction = model(batch_x.to(device))
                    batch_loss = torch.nn.functional.mse_loss(
                        val_prediction,
                        batch_y.to(device),
                    )
                    # Every window has the same shape. Weight the final short
                    # batch by its sample count to retain full-tensor MSE.
                    validation_total += float(batch_loss) * len(batch_x)
                    _cancel(context, "field_surrogate_after_validation_batch")
                val_loss = validation_total / len(val_x)
            train_loss = sum(losses) / len(losses)
            record = {
                "epoch": epoch,
                "train_loss": train_loss,
                "val_loss": val_loss,
                "lr": lr,
            }
            history.append(record)
            event_log.epoch(record)
            if val_loss < best_val:
                best_val = val_loss
                best_epoch = epoch
                best_state = copy.deepcopy(model.state_dict())
            try:
                resume_store.save(
                    {
                        "total_epochs": epochs,
                        "model_state_dict": model.state_dict(),
                        "optimizer_state_dict": optimizer.state_dict(),
                        "history": history,
                        "best_val_loss": best_val,
                        "best_epoch": best_epoch,
                        "best_state_dict": best_state,
                        "data_loader_generator_state": (loader_generator.get_state()),
                        "torch_rng_state": torch.get_rng_state(),
                        "cuda_rng_states": (
                            torch.cuda.get_rng_state_all() if device.type == "cuda" else []
                        ),
                    },
                    completed_epoch=epoch,
                )
            except CancellationRequested:
                raise
            except (OSError, RuntimeError, ValueError):
                pass
            _cancel(context, "field_surrogate_epoch_complete")
        model.load_state_dict(best_state)
        event_log.run_end(
            best_epoch=best_epoch,
            best_val_loss=best_val,
            stopped_early=False,
            resumed_from_epoch=resumed_from_epoch,
        )

    _cancel(context, "field_surrogate_before_test")
    model.eval()
    with torch.no_grad():
        test_conditions = conditions[test_slice].unsqueeze(0).to(device)
        dense_prediction = model.reconstruct(test_conditions).cpu().squeeze(0)
        coefficient_prediction = model(test_conditions).cpu().squeeze(0)
    dense_metrics = _metrics(dense_prediction, dense_fields[test_slice])
    coefficient_metrics = _metrics(
        coefficient_prediction,
        all_coefficients[test_slice],
    )
    _cancel(context, "field_surrogate_after_test")

    checkpoint_path = workspace / "checkpoints" / "field_surrogate.pt"
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "schema_version": "1.0",
            "component": context.component,
            "node_id": context.node_id,
            "execution_fingerprint": context.execution_fingerprint,
            "parameters": parameters,
            "config": vars(model.config),
            "pod_config": vars(model.pod.config),
            "rbf_config": vars(model.rbf.config),
            "state_dict": model.state_dict(),
            "fit_report": fit_report._asdict(),
            "best_epoch": best_epoch,
            "best_val_loss": best_val,
            "history": history,
            "resumed_from_epoch": resumed_from_epoch,
            "resume_status": resume_status,
            "resume_source_job_id": (resume_source_job_id if resumed_from_epoch else ""),
        },
        checkpoint_path,
    )

    onnx_path: str | None = None
    _cancel(context, "field_surrogate_before_export")
    if overrides.get("export_onnx", True):
        raw_model_path = metadata.get("model_path") or "onnx/field_surrogate_step.onnx"
        if not isinstance(raw_model_path, str):
            raise ValueError("FieldSurrogate runtime model_path must be a string")
        destination = runtime.workspace_path(raw_model_path)
        destination.parent.mkdir(parents=True, exist_ok=True)
        wrapper = FieldSurrogateStepWrapper(model.cpu()).eval()
        temporary_model = destination.with_name(f".{destination.name}.{uuid.uuid4().hex}.tmp")
        try:
            torch.onnx.export(
                wrapper,
                wrapper.dummy_inputs(),
                str(temporary_model),
                input_names=wrapper.input_names(),
                output_names=wrapper.output_names(),
                opset_version=18,
                dynamo=False,
            )
            _cancel(context, "field_surrogate_after_export")
            os.replace(temporary_model, destination)
        finally:
            # Only clean this export attempt; never remove a prior delivery.
            try:
                temporary_model.unlink(missing_ok=True)
            except OSError:
                pass
        onnx_path = str(destination)

    _cancel(context, "field_surrogate_before_card")
    card = {
        "schema_version": "1.0",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "job_id": runtime.run_id,
        "subject_id": runtime.run_id,
        "subject_name": "POD+LSTM+RBF temporal field surrogate",
        "architecture": "FieldSurrogate",
        "framework": f"PyTorch {torch.__version__}",
        "num_params": sum(item.numel() for item in model.parameters()),
        "input_variables": [f"condition_{index}" for index in range(conditions.shape[1])],
        "output_variables": [f"field_{index}" for index in range(n_vars)],
        "normalization": {"applied": True, "source": "training_split_only"},
        "training": {
            "mode": "fixed_composite",
            "best_epoch": best_epoch,
            "best_val_loss": best_val,
            "history": history,
            "resumed_from_epoch": resumed_from_epoch,
            "resume_status": resume_status,
            "resume_source_job_id": (resume_source_job_id if resumed_from_epoch else ""),
            "split": {
                "strategy": "temporal_before_windowing",
                "train_rows": n_train,
                "validation_rows": n_val,
                "test_rows": n_test,
            },
        },
        "evaluation": {
            "summary": dense_metrics,
            "per_variable": {},
            "coefficient_metrics": coefficient_metrics,
        },
        "physics": {
            "enabled": False,
            "pod_modes": fit_report.pod_modes,
            "pod_energy_captured": fit_report.pod_energy_captured,
            "rbf_loocv_error": fit_report.rbf_loocv_error,
        },
        "artifacts": {
            "data_source": str(source_path),
            "checkpoint": str(checkpoint_path),
            "event_log": str(workspace / "events.jsonl"),
            "onnx_step_model": onnx_path,
        },
        "extra": {
            "delivery_type": "realtime_model",
            "internal_components": [
                "PODReducer",
                "LSTMBlackbox",
                "RBFLifter",
            ],
            "n_vars": n_vars,
            "resumed_from_epoch": resumed_from_epoch,
            "resume_status": resume_status,
            "resume_source_job_id": (resume_source_job_id if resumed_from_epoch else ""),
        },
    }
    _write_json(workspace / "card.json", card)
    resume_store.clear()
    summary = {
        **dense_metrics,
        "component": context.component,
        "delivery_type": "realtime_model",
        "onnx_step_model": onnx_path,
        "best_epoch": best_epoch,
        "best_val_loss": best_val,
        "resumed_from_epoch": resumed_from_epoch,
        "resume_status": resume_status,
        "resume_source_job_id": (resume_source_job_id if resumed_from_epoch else ""),
        "internal_components": [
            "PODReducer",
            "LSTMBlackbox",
            "RBFLifter",
        ],
        "stage_results": [
            {
                "stage_id": context.stage_id,
                "node_id": context.node_id,
                "component": context.component,
                "status": "succeeded",
                "metrics": dense_metrics,
            }
        ],
    }
    return NodeExecutionResult(
        metrics=dense_metrics,
        artifacts={
            "checkpoint": str(checkpoint_path),
            **({"onnx_step_model": onnx_path} if onnx_path else {}),
        },
        outputs={"summary": summary},
    )
