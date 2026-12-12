"""Production execution for the fixed POD+LSTM+RBF temporal field surrogate."""

from __future__ import annotations

import copy
import hashlib
import json
import math
import os
import typing as _typing
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from dsnnml.domain.cancellation import CancellationRequested
from dsnnml.export.torchscript import torchscript_export
from dsnnml.inference.storage_scope import ManagedStorageError, require_independent_path
from dsnnml.service.checkpoint_index import CheckpointIndex
from dsnnml.service.node_runner import NodeExecutionContext, NodeExecutionResult
from dsnnml.training.evaluation_contract import regression_evaluation


def _cancel(context: NodeExecutionContext, safe_point: str) -> None:
    if context.cancellation_token is not None:
        context.cancellation_token.raise_if_requested(safe_point)


def _write_json(path: Path, value: _typing.Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
    temp.write_text(
        json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False),
        encoding="utf-8",
    )
    os.replace(temp, path)


def _positive_int(parameters: _typing.Dict[str, Any], name: str, default: int) -> int:
    value = parameters.get(name, default)
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ValueError(f"{name} must be a positive integer")
    return value


def _load_training_data(context: NodeExecutionContext):
    import torch

    from dsnnml.training.field_candidate_data import load_field_candidate_data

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

    arrays, _ = load_field_candidate_data(path,
        sequence_length=_positive_int(context.parameters, "seq_len", 16),
        stride=_positive_int(context.parameters, "stride", 1),
        check=lambda: _cancel(context, "field_surrogate_data_read"))
    n_vars = arrays["coarse_fields"].shape[1] // len(arrays["coarse_coords"])
    return (
        {name: torch.from_numpy(value.copy()) for name, value in arrays.items()},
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


def _metrics(prediction, target) -> _typing.Dict[str, float]:
    import torch

    from dsnnml.training.metrics import relative_absolute_error, scalar_r2

    prediction, target = prediction.double(), target.double()
    error = prediction - target
    absolute = error.abs()
    return {
        "r2": scalar_r2(prediction, target),
        "rmse": float(error.square().mean().sqrt()),
        "mae": float(absolute.mean()),
        "mape": float(relative_absolute_error(prediction, target).mean()),
        "max_error": float(absolute.max()),
        "relative_l2": float(torch.linalg.norm(error) / torch.linalg.norm(target).clamp_min(1e-12)),
    }


def _assembly_identity(model, fit_report) -> str:
    """Bind non-learned state and metadata; never certify an old checkpoint retroactively."""
    from dataclasses import asdict

    evidence = {
        "schema_version": 1,
        "config": asdict(model.config),
        "pod_config": asdict(model.pod.config),
        "rbf_config": asdict(model.rbf.config),
        "rbf_shape_parameter": model.rbf.c,
        "fit_report": fit_report._asdict(),
        "buffers": {},
    }
    for name, value in model.named_buffers():
        array = value.detach().cpu().contiguous().numpy()
        evidence["buffers"][name] = {
            "shape": list(array.shape), "dtype": str(array.dtype),
            "sha256": hashlib.sha256(array.tobytes()).hexdigest(),
        }
    return hashlib.sha256(json.dumps(evidence, sort_keys=True, allow_nan=False,
                                     separators=(",", ":")).encode("utf-8")).hexdigest()


def _validate_model_state(model, state) -> None:
    import torch

    expected_state = model.state_dict()
    if not isinstance(state, dict) or set(state) != set(expected_state):
        raise ValueError("model state keys mismatch")
    for name, expected in expected_state.items():
        value = state[name]
        if (not isinstance(value, torch.Tensor) or value.device.type != "cpu"
                or value.layout != torch.strided or value.dtype != expected.dtype
                or value.shape != expected.shape or not torch.isfinite(value).all()):
            raise ValueError("invalid model tensor: " + name)
    for name, expected in model.named_buffers():
        actual = state.get(name)
        if (not isinstance(actual, torch.Tensor) or actual.dtype != expected.dtype
                or actual.shape != expected.shape
                or not torch.equal(actual.cpu(), expected.detach().cpu())):
            raise ValueError("fixed assembly buffer mismatch: " + name)


def _validate_optimizer_state(optimizer, saved, steps) -> None:
    """Validate the CPU-mapped AdamW payload before load_state_dict can coerce it."""
    import torch

    groups = optimizer.state_dict()["param_groups"]
    if (not isinstance(saved, dict) or set(saved) != {"state", "param_groups"}
            or json.dumps(saved["param_groups"], sort_keys=True, allow_nan=False)
            != json.dumps(groups, sort_keys=True, allow_nan=False)):
        raise ValueError("AdamW parameter groups mismatch")
    identifiers = [identifier for group in groups for identifier in group["params"]]
    states = saved["state"]
    if (not isinstance(states, dict) or any(type(key) is not int for key in states)
            or set(states) != set(identifiers)):
        raise ValueError("AdamW parameter states mismatch")
    parameters = [parameter for group in optimizer.param_groups for parameter in group["params"]]
    for identifier, parameter in zip(identifiers, parameters):
        state = states[identifier]
        if not isinstance(state, dict) or set(state) != {"step", "exp_avg", "exp_avg_sq"}:
            raise ValueError("invalid AdamW moment keys")
        for name in ("exp_avg", "exp_avg_sq"):
            value = state[name]
            if (not isinstance(value, torch.Tensor) or value.device.type != "cpu"
                    or value.layout != torch.strided or value.dtype != parameter.dtype
                    or value.shape != parameter.shape or not torch.isfinite(value).all()
                    or (name == "exp_avg_sq" and (value < 0).any())):
                raise ValueError("invalid AdamW moment tensor")
        step = state["step"]
        if (not isinstance(step, torch.Tensor) or step.device.type != "cpu"
                or step.layout != torch.strided or step.dtype != torch.tensor(0.).dtype
                or step.shape != torch.Size([]) or not torch.isfinite(step)
                or step.item() != steps):
            raise ValueError("AdamW step differs from completed epochs")


def _validate_random_state(state, generator) -> None:
    """Use a private generator; malformed state never reaches the global RNG."""
    import torch

    expected = generator.get_state()
    if (not isinstance(state, torch.Tensor) or state.device.type != "cpu"
            or state.layout != torch.strided or state.dtype != expected.dtype
            or state.shape != expected.shape):
        raise ValueError("invalid random state tensor")
    generator.set_state(state)


def execute_field_surrogate(
    context: NodeExecutionContext,
) -> NodeExecutionResult:
    """Fit, evaluate and export one fixed POD+LSTM+RBF composite model."""
    if "incremental" in context.parameters:
        from dsnnml.service.field_candidate_execution import execute_field_candidate_node

        return execute_field_candidate_node(context)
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
    parameters = context.parameters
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
        20,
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

    assembly_sha256 = _assembly_identity(model, fit_report)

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
    history: _typing.List[_typing.Dict[str, _typing.Union[float, int]]] = []
    resumed_from_epoch = 0
    resume_status = "not_requested"
    resume_source_job_id = str(metadata.get("resume_source_run_id") or "")
    resume_source_root = (
        runtime.sibling_workspace(resume_source_job_id) if resume_source_job_id else None
    )
    resume_store = RunCheckpointStore(
        workspace / "checkpoints" / "in_progress",
        component=context.component,
        node_id=context.node_id,
        execution_fingerprint=context.execution_fingerprint,
        run_id=runtime.run_id,
        checkpoint_index=CheckpointIndex(workspace.parent),
        read_guard=require_independent_path,
    )
    # An explicit recovery is bound to that Run, not a global same-fingerprint
    # candidate. A new training request must not silently inherit any Run.
    resume_payload = None
    if resume_source_root is not None:
        resume_payload, resume_status = resume_store.load(
            Path(resume_source_root) / "checkpoints" / "in_progress")
        if resume_payload is None:
            raise ValueError("FieldSurrogate resume rejected: " + resume_status)
    if resume_payload is not None:
        try:
            if "completed_batches" in resume_payload:
                raise ValueError("ordinary FieldSurrogate requires an epoch checkpoint, not batch progress")
            if resume_payload.get("assembly_sha256") != assembly_sha256:
                raise ValueError("fixed assembly identity missing or changed")
            _validate_model_state(model, resume_payload["model_state_dict"])
            _validate_model_state(model, resume_payload["best_state_dict"])
            completed_epoch = resume_payload["completed_epoch"]
            restored_history = resume_payload["history"]
            if (
                type(resume_payload["total_epochs"]) is not int
                or resume_payload["total_epochs"] != epochs
                or type(completed_epoch) is not int
                or completed_epoch < 1
                or completed_epoch > epochs
                or not isinstance(restored_history, list)
                or len(restored_history) != completed_epoch
            ):
                raise ValueError("invalid epoch/history")
            for number, record in enumerate(restored_history, 1):
                if (not isinstance(record, dict)
                        or set(record) != {"epoch", "train_loss", "val_loss", "lr"}
                        or type(record["epoch"]) is not int or record["epoch"] != number
                        or any(type(record[key]) not in (int, float)
                               or not math.isfinite(record[key]) or record[key] < 0
                               for key in ("train_loss", "val_loss", "lr"))
                        or record["lr"] != lr):
                    raise ValueError("invalid loss history")
            selected = min(range(completed_epoch), key=lambda i: restored_history[i]["val_loss"])
            best_val = resume_payload["best_val_loss"]
            best_epoch = resume_payload["best_epoch"]
            if (type(best_epoch) is not int or best_epoch != selected + 1
                    or type(best_val) not in (int, float) or not math.isfinite(best_val)
                    or best_val != restored_history[selected]["val_loss"]):
                raise ValueError("best selection differs from history")
            raw_best_state = resume_payload["best_state_dict"]
            if best_epoch == completed_epoch and any(
                    not torch.equal(value, resume_payload["model_state_dict"][name])
                    for name, value in raw_best_state.items()):
                raise ValueError("current best weights differ from current model")
            _validate_optimizer_state(optimizer, resume_payload["optimizer_state_dict"],
                                      completed_epoch * len(loader))
            loader_state = resume_payload["data_loader_generator_state"]
            torch_rng_state = resume_payload["torch_rng_state"]
            _validate_random_state(loader_state, torch.Generator())
            _validate_random_state(torch_rng_state, torch.Generator())
            cuda_rng_states = resume_payload["cuda_rng_states"]
            if not isinstance(cuda_rng_states, list):
                raise ValueError("CUDA RNG states missing")
            if device.type == "cuda":
                if len(cuda_rng_states) != torch.cuda.device_count():
                    raise ValueError("CUDA RNG device count mismatch")
                for index, state in enumerate(cuda_rng_states):
                    _validate_random_state(state, torch.Generator(device=torch.device("cuda", index)))
            elif cuda_rng_states:
                raise ValueError("CPU recovery cannot restore CUDA random states")
            # Every numerical/selection/random contract is checked before any
            # checkpoint state is installed. Never repair it by restarting Adam.
            model.load_state_dict(resume_payload["model_state_dict"])
            optimizer.load_state_dict(resume_payload["optimizer_state_dict"])
            best_state = raw_best_state
            history = [dict(item) for item in restored_history]
            loader_generator.set_state(loader_state)
            torch.set_rng_state(torch_rng_state)
            if device.type == "cuda":
                torch.cuda.set_rng_state_all(cuda_rng_states)
            resumed_from_epoch = completed_epoch
        except (KeyError, TypeError, ValueError, RuntimeError, OverflowError) as exc:
            raise ValueError("FieldSurrogate resume rejected: checkpoint state invalid: "
                             + str(exc)) from exc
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
                        "assembly_sha256": assembly_sha256,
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
                    access_guard=require_independent_path,
                )
            except (CancellationRequested, ManagedStorageError):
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
    from dsnnml.training.metrics import compute_metrics

    # Point-major fields: pool time and space, never mix different variables.
    dense_by_variable = compute_metrics(dense_prediction.reshape(-1, n_vars),
        dense_fields[test_slice].reshape(-1, n_vars), [f"field_{i}" for i in range(n_vars)])
    dense_metrics["r2"] = dense_by_variable.r2
    dense_metrics["mape"] = dense_by_variable.mape
    coefficient_metrics = _metrics(
        coefficient_prediction,
        all_coefficients[test_slice],
    )
    _cancel(context, "field_surrogate_after_test")

    checkpoint_path = workspace / "checkpoints" / "field_surrogate.pt"
    from dsnnml.service.field_snapshot import save_field_snapshot

    save_field_snapshot(checkpoint_path, model, fit_report._asdict(),
        {name: value.numpy() for name, value in arrays.items()}, history, best_epoch,
        stride=stride, node_id=context.node_id, execution_fingerprint=context.execution_fingerprint,
        check=lambda: _cancel(context, "field_surrogate_snapshot"))

    onnx_path: _typing.Union[str, None] = None
    _cancel(context, "field_surrogate_before_export")
    raw_model_path = metadata.get("model_path") or "onnx/field_surrogate_step.onnx"
    if not isinstance(raw_model_path, str):
        raise ValueError("FieldSurrogate runtime model_path must be a string")
    destination = runtime.workspace_path(raw_model_path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    wrapper = FieldSurrogateStepWrapper(model.cpu()).eval()
    temporary_model = destination.with_name(f".{destination.name}.{uuid.uuid4().hex}.tmp")
    try:
        torchscript_export(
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
        "evaluation": regression_evaluation({
            "summary": dense_metrics,
            "per_variable": dense_by_variable.per_variable,
            "metric_validity": dense_by_variable.metric_validity,
            "coefficient_metrics": coefficient_metrics,
        }),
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
    from dsnnml.service.field_inference_metadata import write_fixed_metadata

    inference_metadata = write_fixed_metadata(
        context, model_path=destination, dense_coords=dense_coords,
        n_inputs=int(conditions.shape[1]), n_vars=n_vars, hidden_dims=list(hidden_dims))
    resume_store.clear(access_guard=require_independent_path)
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
            **({"inference_metadata": str(workspace / inference_metadata["path"])} if inference_metadata else {}),
        },
        outputs={"summary": summary, **({"inference_metadata": inference_metadata} if inference_metadata else {})},
    )
