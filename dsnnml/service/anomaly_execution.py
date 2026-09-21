"""Train, calibrate, and deliver an offline bidirectional window detector."""

from __future__ import annotations

import hashlib
import json
import math
import os
import shutil
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from dsnnml.domain.artifacts import ArtifactRef
from dsnnml.service.node_runner import NodeExecutionContext, NodeExecutionResult

_DEFAULTS = {
    "d_model": 32,
    "n_heads": 4,
    "n_layers": 2,
    "ffn_dim": 64,
    "dropout": 0.1,
    "epochs": 20,
    "batch_size": 16,
    "lr": 0.001,
    "threshold_quantile": 0.99,
    "seed": 42,
}


def _parameters(context: NodeExecutionContext) -> dict[str, Any]:
    supplied = context.parameters
    unknown = set(supplied) - set(_DEFAULTS) - {"sensor_variables", "seq_len", "incremental"}
    if unknown:
        raise ValueError("unknown anomaly parameters: " + ", ".join(sorted(unknown)))
    parameters = {**_DEFAULTS, **supplied}
    sensors = parameters.get("sensor_variables")
    if (
        not isinstance(sensors, list)
        or not sensors
        or not all(isinstance(name, str) and name.strip() for name in sensors)
    ):
        raise ValueError("sensor_variables must be a non-empty list of names")
    sensors = [name.strip() for name in sensors]
    if len(set(sensors)) != len(sensors):
        raise ValueError("sensor_variables must not contain duplicates")
    parameters["sensor_variables"] = sensors
    for name in (
        "seq_len",
        "d_model",
        "n_heads",
        "n_layers",
        "ffn_dim",
        "epochs",
        "batch_size",
        "seed",
    ):
        value = parameters.get(name)
        minimum = 2 if name == "seq_len" else 0 if name == "seed" else 1
        if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
            raise ValueError(f"{name} must be an integer >= {minimum}")
    if parameters["seed"] > 2**64 - 1:
        raise ValueError("seed must be <= 2**64-1")
    if parameters["d_model"] % parameters["n_heads"]:
        raise ValueError("d_model must be divisible by n_heads")
    for name in ("dropout", "lr", "threshold_quantile"):
        value = parameters[name]
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ValueError(f"{name} must be a finite number")
        try:
            value = float(value)
        except (ValueError, OverflowError) as exc:
            raise ValueError(f"{name} must be a finite number") from exc
        if not math.isfinite(value):
            raise ValueError(f"{name} must be a finite number")
        parameters[name] = value
    if not 0 <= parameters["dropout"] < 1:
        raise ValueError("dropout must be in [0, 1)")
    if parameters["lr"] <= 0:
        raise ValueError("lr must be greater than zero")
    if not 0 < parameters["threshold_quantile"] < 1:
        raise ValueError("threshold_quantile must be in (0, 1)")
    if "incremental" in parameters:
        from dsnnml.domain.incremental import validate_incremental

        validate_incremental(parameters["incremental"], parameters, "TransformerAnomalyDetector")
        if (parameters["epochs"] > 256 or parameters["batch_size"] > 1024
                or parameters["lr"] > 1 or parameters["seed"] >= 2**32):
            raise ValueError("anomaly candidate epochs/batch_size/lr/seed exceed the candidate contract")
    return parameters


def build_anomaly_model_config(parameters):
    """One structure construction rule for training and shape-only parent checks."""
    from dsnnml.models.transformer_anomaly import TransformerAnomalyConfig

    return TransformerAnomalyConfig(
        n_sensors=len(parameters["sensor_variables"]), d_model=parameters["d_model"],
        n_heads=parameters["n_heads"], n_layers=parameters["n_layers"], ffn_dim=parameters["ffn_dim"],
        max_len=parameters["seq_len"], dropout=parameters["dropout"],
    )


def _cancel(context: NodeExecutionContext, safe_point: str) -> None:
    if context.cancellation_token is not None:
        context.cancellation_token.raise_if_requested(safe_point)


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
    temporary.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8"
    )
    os.replace(temporary, path)


def _training_fingerprint(context, source_path, parameters):
    """Bind epoch state to actual NPZ bytes, even without a supplied checksum."""
    digest = hashlib.sha256()
    with source_path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            _cancel(context, "anomaly_dataset_fingerprint")
            digest.update(chunk)
    dataset_sha256 = digest.hexdigest()
    encoded = json.dumps(
        {
            "training_contract": "transformer-anomaly-epoch-v1",
            "parameters": parameters,
            "dataset_sha256": dataset_sha256,
        },
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest(), dataset_sha256


def _cpu_state(value):
    """Copy state tensors off the training device before atomic persistence."""
    import torch

    if torch.is_tensor(value):
        return value.detach().cpu().clone()
    if isinstance(value, dict):
        return {key: _cpu_state(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_cpu_state(item) for item in value]
    if isinstance(value, tuple):
        return tuple(_cpu_state(item) for item in value)
    return value


def _validate_epoch_state(payload, model, optimizer, mean, scale, parameters, train_count):
    """Reject incomplete or incompatible state before mutating the live fit."""
    import torch

    epoch = payload["completed_epoch"]
    if (
        isinstance(epoch, bool)
        or not isinstance(epoch, int)
        or not 1 <= epoch <= parameters["epochs"]
        or payload["total_epochs"] != parameters["epochs"]
    ):
        raise ValueError("invalid completed epoch")
    history = payload["history"]
    if not isinstance(history, list) or len(history) != epoch:
        raise ValueError("incomplete epoch history")
    for number, record in enumerate(history, start=1):
        if (
            not isinstance(record, dict)
            or record.get("epoch") != number
            or isinstance(record.get("train_loss"), bool)
            or not isinstance(record.get("train_loss"), (int, float))
            or not math.isfinite(record["train_loss"])
            or record["train_loss"] < 0
            or record.get("lr") != parameters["lr"]
        ):
            raise ValueError("invalid epoch history")
    for name, expected in (("normalization_mean", mean), ("normalization_scale", scale)):
        actual = payload[name]
        if (
            not torch.is_tensor(actual)
            or actual.dtype != expected.dtype
            or actual.shape != expected.shape
            or not torch.equal(actual, expected)
        ):
            raise ValueError("normalization does not match training data")
    state = payload["model_state_dict"]
    expected_state = model.state_dict()
    if not isinstance(state, dict) or set(state) != set(expected_state):
        raise ValueError("invalid model state")
    for name, expected in expected_state.items():
        actual = state[name]
        if (
            not torch.is_tensor(actual)
            or actual.shape != expected.shape
            or actual.dtype != expected.dtype
            or not torch.isfinite(actual).all()
        ):
            raise ValueError("invalid model tensor")
    saved_optimizer = payload["optimizer_state_dict"]
    current_group = optimizer.state_dict()["param_groups"][0]
    saved_groups = saved_optimizer["param_groups"]
    if not isinstance(saved_groups, list) or len(saved_groups) != 1:
        raise ValueError("invalid Adam parameter groups")
    if saved_groups[0] != current_group:
        raise ValueError("Adam settings do not match recipe parameters")
    saved_states = saved_optimizer["state"]
    identifiers = saved_groups[0]["params"]
    if set(saved_states) != set(identifiers):
        raise ValueError("incomplete Adam state")
    expected_steps = epoch * math.ceil(train_count / parameters["batch_size"])
    for identifier, parameter in zip(identifiers, model.parameters()):
        state = saved_states[identifier]
        for name in ("exp_avg", "exp_avg_sq"):
            value = state[name]
            if (
                not torch.is_tensor(value)
                or value.shape != parameter.shape
                or value.dtype != parameter.dtype
                or not torch.isfinite(value).all()
                or (name == "exp_avg_sq" and (value < 0).any())
            ):
                raise ValueError("invalid Adam moments")
        step = state["step"]
        if not torch.is_tensor(step) or step.numel() != 1 or step.item() != expected_steps:
            raise ValueError("invalid Adam step")
    return epoch, [dict(record) for record in history]


def execute_transformer_anomaly(context: NodeExecutionContext) -> NodeExecutionResult:
    """Train only normal training windows, calibrate separately, then evaluate test."""
    from dsnnml.training.anomaly_data import open_anomaly_dataset

    if context.component != "TransformerAnomalyDetector" or context.runtime is None:
        raise ValueError("TransformerAnomalyDetector requires its node runtime resources")
    if set(context.inputs) != {"training_data"}:
        raise ValueError("TransformerAnomalyDetector requires exactly one training_data input")
    parameters = _parameters(context)
    runtime = context.runtime
    if runtime.metadata.get("overrides"):
        raise ValueError("anomaly v1 does not support runtime overrides; use recipe parameters")
    workspace = runtime.local_workspace()
    artifact = context.inputs["training_data"]
    if artifact.format and artifact.format.lower() not in {
        "npz",
        "application/x-npz",
    }:
        raise ValueError("anomaly training_data format must be npz")
    if artifact.metadata.get("contract_id", "window-anomaly-v1") != "window-anomaly-v1":
        raise ValueError("anomaly training_data contract_id must be window-anomaly-v1")
    source_path = artifact.local_path()
    if source_path is None or not source_path.is_file() or source_path.suffix.lower() != ".npz":
        raise ValueError("anomaly training_data must be one local NPZ file")
    _cancel(context, "anomaly_before_training")
    if "incremental" in parameters:
        from dsnnml.service.anomaly_candidate_data import open_anomaly_candidate_data

        with open_anomaly_candidate_data(artifact.to_dict(), parameters, workspace=workspace,
                                         check=lambda point: _cancel(context, point)) as (_, data, identity):
            return _execute_dataset(context, parameters, source_path, data, validated_fingerprint=identity)
    with open_anomaly_dataset(
        source_path,
        parameters,
        workspace=workspace,
        cancellation_check=lambda: _cancel(context, "anomaly_dataset_loading"),
    ) as data:
        return _execute_dataset(context, parameters, source_path, data)


def _execute_dataset(context, parameters, source_path, data, *, validated_fingerprint=None):
    import numpy as np
    import torch
    from torch.utils.data import DataLoader, Dataset

    from dsnnml.models.transformer_anomaly import TransformerAnomalyDetector
    from dsnnml.service.anomaly_snapshot import anomaly_dataset_fingerprint, save_anomaly_snapshot
    from dsnnml.service.checkpoint_index import CheckpointIndex
    from dsnnml.training.anomaly_metrics import binary_anomaly_report
    from dsnnml.training.logger import TrainingLogger
    from dsnnml.training.resume_checkpoint import RunCheckpointStore

    runtime = context.runtime
    workspace = runtime.local_workspace()
    artifact = context.inputs["training_data"]
    if data.seq_len != parameters["seq_len"] or data.n_sensors != len(
        parameters["sensor_variables"]
    ):
        raise ValueError("seq_len/sensor_variables do not match anomaly window dimensions")
    device = torch.device(runtime.device)
    if device.type not in {"cpu", "cuda"}:
        raise ValueError("anomaly training supports cpu or cuda devices")
    device_index = (
        (device.index if device.index is not None else torch.cuda.current_device())
        if device.type == "cuda"
        else None
    )
    source_run_id = runtime.metadata.get("resume_source_run_id") or ""
    source_workspace = runtime.sibling_workspace(source_run_id) if source_run_id else None
    fingerprint, dataset_sha256 = _training_fingerprint(context, source_path, parameters)
    dataset_fingerprint = validated_fingerprint or anomaly_dataset_fingerprint(
        data, check=lambda: _cancel(context, "anomaly_window_fingerprint"),
    )
    incremental = parameters.get("incremental")
    mean = scale = None
    if incremental is None:
        train_mean, train_scale = data.training_statistics(
            batch_size=parameters["batch_size"],
            cancellation_check=lambda: _cancel(context, "anomaly_training_statistics"),
        )
        mean = torch.as_tensor(train_mean, dtype=torch.float32)
        scale = torch.as_tensor(train_scale, dtype=torch.float32)

    def normalized(values):
        # One writable batch copy avoids exposing the read-only memory map to
        # Torch; neither the training nor evaluation split is normalized whole.
        batch = values if torch.is_tensor(values) else torch.from_numpy(np.array(values, copy=True))
        result = (batch - mean) / scale
        if not torch.isfinite(result).all():
            raise ValueError("normalized anomaly windows contain non-finite values")
        return result

    class TrainingWindows(Dataset):
        def __len__(self):
            return len(data.train_windows)

        def __getitem__(self, index):
            return torch.from_numpy(np.array(data.train_windows[index], copy=True))

    torch.manual_seed(parameters["seed"])
    config = build_anomaly_model_config(parameters)
    model = TransformerAnomalyDetector(config).to(device)
    lineage = None
    if incremental is not None:
        from dsnnml.service.anomaly_incremental import load_anomaly_parent

        mean, scale, lineage = load_anomaly_parent(
            workspace, incremental, model, parameters["sensor_variables"], dataset_fingerprint,
            parameters["threshold_quantile"],
        )
    optimizer = torch.optim.Adam(model.parameters(), lr=parameters["lr"])
    generator = torch.Generator().manual_seed(parameters["seed"])
    loader = DataLoader(
        TrainingWindows(), batch_size=parameters["batch_size"], shuffle=True, generator=generator
    )
    history = []
    completed_epoch = 0
    resume_store = RunCheckpointStore(
        workspace / "checkpoints" / "in_progress",
        component=context.component,
        node_id=context.node_id,
        execution_fingerprint=context.execution_fingerprint,
        run_id=runtime.run_id,
        checkpoint_index=CheckpointIndex(workspace.parent) if incremental is None else None,
    )
    # A same-Run retry is preferred over explicit or globally indexed sources.
    resume_payload, local_status = resume_store.load(resume_store.root)
    resume_status = "not_requested"
    resume_source_job_id = ""
    if resume_payload is not None:
        resume_status = local_status
        resume_source_job_id = runtime.run_id
    else:
        restored = resume_store.restore(
            source_workspace / "checkpoints" / "in_progress" if source_workspace else None,
            source_job_id=source_run_id,
        )
        resume_payload = restored.payload
        resume_status = restored.status
        resume_source_job_id = restored.source_job_id
        if resume_payload is None and local_status != "manifest_not_found":
            resume_status = local_status
    if resume_payload is not None:
        if resume_payload.get("training_fingerprint") != fingerprint:
            resume_status = "checkpoint_training_fingerprint_mismatch"
        elif (
            resume_payload.get("training_device_type") != device.type
            or resume_payload.get("training_device_index") != device_index
        ):
            # CPU and CUDA have different RNG streams. Do not silently claim
            # an exact continuation when moving training between device kinds.
            resume_status = "checkpoint_device_mismatch"
        else:
            initial_model = _cpu_state(model.state_dict())
            initial_rng = torch.get_rng_state()
            initial_cuda_rng = torch.cuda.get_rng_state_all() if device.type == "cuda" else []
            try:
                completed_epoch, history = _validate_epoch_state(
                    resume_payload,
                    model,
                    optimizer,
                    mean,
                    scale,
                    parameters,
                    len(data.train_windows),
                )
                model.load_state_dict(resume_payload["model_state_dict"])
                optimizer.load_state_dict(resume_payload["optimizer_state_dict"])
                generator.set_state(resume_payload["data_loader_generator_state"])
                torch.set_rng_state(resume_payload["torch_rng_state"])
                if device.type == "cuda":
                    cuda_rng = resume_payload["cuda_rng_states"]
                    if not isinstance(cuda_rng, list) or len(cuda_rng) != torch.cuda.device_count():
                        raise ValueError("incompatible CUDA random state")
                    torch.cuda.set_rng_state_all(cuda_rng)
                # Values match ordinary training statistics or frozen parent moments.
                mean = resume_payload["normalization_mean"].clone()
                scale = resume_payload["normalization_scale"].clone()
            except (KeyError, TypeError, ValueError, RuntimeError, AttributeError):
                model.load_state_dict(initial_model)
                optimizer = torch.optim.Adam(model.parameters(), lr=parameters["lr"])
                generator.manual_seed(parameters["seed"])
                torch.set_rng_state(initial_rng)
                if device.type == "cuda":
                    torch.cuda.set_rng_state_all(initial_cuda_rng)
                completed_epoch, history = 0, []
                resume_status = "checkpoint_state_invalid"
    if completed_epoch == 0:
        resume_source_job_id = ""
    resume_info = {
        "resumed_from_epoch": completed_epoch,
        "resume_status": resume_status,
        "resume_source_job_id": resume_source_job_id,
    }
    with TrainingLogger(
        workspace / "events.jsonl",
        job_id=runtime.run_id,
        subject_id=runtime.run_id,
        mode="a",
        context={
            "stage_id": context.stage_id,
            "node_id": context.node_id,
            "component": context.component,
        },
    ) as log:
        log.run_start(
            epochs=parameters["epochs"],
            lr=parameters["lr"],
            device=str(device),
            num_params=sum(item.numel() for item in model.parameters()),
            output_variables=["anomaly_score", "is_anomaly"],
            training_mode="fixed_epochs_normal_windows",
            resume_supported=True,
            **resume_info,
        )
        if completed_epoch == parameters["epochs"]:
            # A retry that only repeats delivery still owns a recoverable epoch
            # until its enclosing Run commits, independent of source retention.
            resume_store.save(resume_payload, completed_epoch=completed_epoch)
        for epoch in range(completed_epoch + 1, parameters["epochs"] + 1):
            _cancel(context, "anomaly_epoch")
            model.train()
            total_loss = 0.0
            for batch in loader:
                _cancel(context, "anomaly_batch")
                batch = normalized(batch).to(device)
                optimizer.zero_grad()
                loss = (model(batch) - batch).square().mean()
                if not torch.isfinite(loss):
                    raise ValueError("anomaly training loss became non-finite")
                loss.backward()
                optimizer.step()
                total_loss += float(loss.detach()) * len(batch)
            record = {
                "epoch": epoch,
                "train_loss": total_loss / len(data.train_windows),
                "lr": parameters["lr"],
            }
            history.append(record)
            resume_store.save(
                {
                    "total_epochs": parameters["epochs"],
                    "training_fingerprint": fingerprint,
                    "dataset_sha256": dataset_sha256,
                    "training_device_type": device.type,
                    "training_device_index": device_index,
                    "model_state_dict": _cpu_state(model.state_dict()),
                    "optimizer_state_dict": _cpu_state(optimizer.state_dict()),
                    "normalization_mean": mean.clone(),
                    "normalization_scale": scale.clone(),
                    "history": history,
                    "torch_rng_state": torch.get_rng_state(),
                    "cuda_rng_states": torch.cuda.get_rng_state_all()
                    if device.type == "cuda"
                    else [],
                    "data_loader_generator_state": generator.get_state(),
                },
                completed_epoch=epoch,
            )
            log.epoch(record)
            _cancel(context, "anomaly_epoch_complete")
        # This is a fixed-epoch fit: neither calibration nor test chooses weights.
        log.run_end(
            best_epoch=parameters["epochs"],
            best_val_loss=None,
            stopped_early=False,
            model_selection="final_epoch",
            validation_used=False,
            **resume_info,
        )

    _cancel(context, "anomaly_before_calibration")
    model = model.cpu().eval()

    def scores_for(values, safe_point):
        scores = []
        with torch.no_grad():
            for start in range(0, len(values), parameters["batch_size"]):
                _cancel(context, safe_point)
                scores.append(
                    model.anomaly_score(
                        normalized(values[start : start + parameters["batch_size"]])
                    ).numpy()
                )
        scores = np.concatenate(scores)
        if not np.isfinite(scores).all():
            raise ValueError("anomaly reconstruction scores became non-finite")
        return scores

    calibration_scores = scores_for(data.calibration_windows, "anomaly_calibration")
    threshold = float(np.float32(np.quantile(calibration_scores, parameters["threshold_quantile"])))
    test_scores = scores_for(data.test_windows, "anomaly_test")
    _cancel(context, "anomaly_before_export")

    class WindowDetector(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.detector = model
            self.register_buffer("mean", mean)
            self.register_buffer("scale", scale)
            self.register_buffer("threshold", torch.tensor(threshold, dtype=torch.float32))

        def forward(self, windows):
            windows = windows.reshape(-1, data.seq_len, data.n_sensors)
            values = (windows - self.mean) / self.scale
            scores = self.detector.anomaly_score(values)
            return torch.stack((scores, (scores > self.threshold).to(scores.dtype)), dim=1)

    model_path = runtime.workspace_path("onnx/blackbox_step.onnx")
    model_path.parent.mkdir(parents=True, exist_ok=True)
    temporary_model = model_path.with_name(f".{model_path.name}.{uuid.uuid4().hex}.tmp")
    import onnxruntime as ort

    try:
        # Keep gradient mode enabled during tracing to avoid the eval-only
        # fused Transformer kernel unsupported by the legacy ONNX exporter.
        with torch.enable_grad():
            torch.onnx.export(
                WindowDetector().eval(),
                torch.zeros(1, data.seq_len * data.n_sensors),
                str(temporary_model),
                input_names=["windows"],
                output_names=["anomaly_results"],
                dynamic_axes={"windows": {0: "batch"}, "anomaly_results": {0: "batch"}},
                opset_version=17,
            )
        session = ort.InferenceSession(str(temporary_model), providers=["CPUExecutionProvider"])
        delivered_scores = []
        for start in range(0, len(data.test_windows), parameters["batch_size"]):
            _cancel(context, "anomaly_onnx_validation")
            batch = data.test_windows[start : start + parameters["batch_size"]]
            result = session.run(None, {"windows": batch.reshape(len(batch), -1)})[0]
            if result.shape != (len(batch), 2) or not np.isfinite(result).all():
                raise ValueError("exported anomaly model returned invalid outputs")
            if not np.allclose(
                result[:, 0], test_scores[start : start + len(batch)], rtol=1e-4, atol=1e-5
            ):
                raise ValueError("exported anomaly scores do not match the trained model")
            if not np.array_equal(result[:, 1], result[:, 0] > threshold):
                raise ValueError("exported anomaly decisions do not match the calibrated threshold")
            delivered_scores.append(result[:, 0])
        test_scores = np.concatenate(delivered_scores)
        metrics = binary_anomaly_report(test_scores, data.test_labels, threshold)["metrics"]
        _cancel(context, "anomaly_after_export")
        os.replace(temporary_model, model_path)
    finally:
        # Only this invocation's unpublished temporary is removed. A failed
        # exporter or canceled ORT verification cannot damage an existing model.
        temporary_model.unlink(missing_ok=True)
    artifact_dir = workspace / "anomaly"
    artifact_dir.mkdir(parents=True, exist_ok=True)
    assessment = None
    if incremental is not None and incremental.get("assessment") is not None:
        from dsnnml.service.anomaly_candidate_assessment import compare_anomaly_models
        from dsnnml.service.candidate_parent import _read_file

        parent_bytes = _read_file(workspace.parent / incremental["parent_job_id"] / "onnx/blackbox_step.onnx",
                                  128 * 1024 * 1024, missing_code="PARENT_ARTIFACT_MISSING")
        if hashlib.sha256(parent_bytes).hexdigest() != incremental["model_sha256"]:
            raise ValueError("anomaly assessment parent model checksum mismatch")
        candidate_bytes = _read_file(model_path, 128 * 1024 * 1024, missing_code="PARENT_ARTIFACT_MISSING")
        assessment = compare_anomaly_models(
            parent_bytes, candidate_bytes, incremental["assessment"], parameters,
            parent_threshold=lineage["parent_threshold"], candidate_threshold=threshold,
            workspace=workspace, check=lambda point: _cancel(context, point),
        )
        lineage["retention_regression_evaluated"] = True
    checkpoint_path = artifact_dir / "transformer_anomaly.pt"
    save_anomaly_snapshot(
        checkpoint_path, model, parameters["sensor_variables"], mean, scale, threshold,
        parameters["threshold_quantile"], dataset_fingerprint,
        check=lambda: _cancel(context, "anomaly_native_snapshot"),
    )

    split_sizes = {
        "train": len(data.train_windows),
        "calibration": len(data.calibration_windows),
        "test": len(data.test_windows),
    }
    normalization = {
        "applied": True,
        "source": "frozen_parent_training_statistics" if lineage is not None else "train_windows_only",
        "axes": ["window", "time"],
        "mean": mean.tolist(),
        "scale": scale.tolist(),
        "std_ddof": 0,
        "near_zero_rule": "population std < 1e-6 uses scale=1",
    }
    calibration = {
        "source": "calibration_windows_only",
        "sample_count": split_sizes["calibration"],
        "normal_windows_required": True,
        "threshold": threshold,
        "quantile": parameters["threshold_quantile"],
        "quantile_method": "linear",
        "comparison": "score > threshold",
        "score": "whole-window MSE in standardized sensor space; not a probability",
        "scores": calibration_scores.tolist(),
    }
    evaluation = {
        "source": "test_windows_only",
        "sample_count": split_sizes["test"],
        "runtime": "onnxruntime_cpu",
        "onnx_score_parity": {"rtol": 1e-4, "atol": 1e-5, "passed": True},
        "summary": metrics,
        "per_variable": {},
        "granularity": "window",
        "scores": test_scores.tolist(),
        "labels": data.test_labels.tolist(),
    }
    if assessment is not None:
        evaluation["candidate_assessment"] = assessment
    report_path = artifact_dir / "report.json"
    _write_json(
        report_path,
        {
            "schema_version": "1.0",
            "component": context.component,
            "source_artifact": artifact.to_dict(),
            "parameters": parameters,
            "training_fingerprint": fingerprint,
            "dataset_sha256": dataset_sha256,
            "dataset_fingerprint": dataset_fingerprint,
            "native_snapshot_schema": "2.0",
            **({"incremental": lineage} if lineage is not None else {}),
            "resume": resume_info,
            "split_sizes": split_sizes,
            "normalization": normalization,
            "calibration": calibration,
            "evaluation": evaluation,
        },
    )
    base_card_path = artifact_dir / "card.json"
    artifacts = {
        "onnx_step_model": str(model_path),
        "checkpoint": str(checkpoint_path),
        "report": str(report_path),
    }
    card = {
        "schema_version": "1.0",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "job_id": runtime.run_id,
        "subject_id": runtime.run_id,
        "subject_name": "Offline Transformer window anomaly detection",
        "architecture": context.component,
        "framework": f"PyTorch {torch.__version__}",
        "num_params": sum(item.numel() for item in model.parameters()),
        "input_variables": parameters["sensor_variables"],
        "output_variables": ["anomaly_score", "is_anomaly"],
        "normalization": normalization,
        "training": {
            **({"incremental": lineage} if lineage is not None else {}),
            "mode": "fixed_epochs_normal_windows",
            "epochs": parameters["epochs"],
            "history": history,
            "split_sizes": split_sizes,
            "device": str(device),
            "resume_supported": True,
            "resume_granularity": "completed_epoch",
            "resume_device_policy": "same device type and CUDA index; incompatible states restart from epoch 1",
            **resume_info,
            "seed": parameters["seed"],
        },
        "evaluation": {
            name: value for name, value in evaluation.items() if name not in {"scores", "labels"}
        },
        "physics": {"enabled": False},
        "artifacts": artifacts,
        "extra": {
            "delivery_type": "offline_anomaly_detector",
            "native_snapshot_schema": "2.0",
            "dataset_fingerprint": dataset_fingerprint,
            "calibration": {name: value for name, value in calibration.items() if name != "scores"},
            "seq_len": data.seq_len,
            "n_sensors": data.n_sensors,
            "input_dim": data.seq_len * data.n_sensors,
            "output_dim": 2,
            "window_layout": "time-major, sensor-minor",
            "bidirectional": True,
            "causal": False,
            "fmu_supported": False,
            "realtime_1ms_guarantee": False,
            "runtime_metadata": dict(runtime.metadata),
            "limitations": [
                "Normal train/calibration data and disjoint trajectories must be supplied by the producer.",
                "Synthetic test success does not establish engineering detection accuracy.",
                "No online window accumulation; epoch resume requires identical data, parameters, device type and CUDA index.",
            ],
        },
    }
    _write_json(base_card_path, card)
    shutil.copyfile(base_card_path, workspace / "card.json")
    summary = {
        **({"incremental": lineage} if lineage is not None else {}),
        **({"candidate_assessment": assessment} if assessment is not None else {}),
        **metrics,
        "component": context.component,
        "delivery_type": "offline_anomaly_detector",
        "onnx_step_model": str(model_path),
        "threshold": threshold,
        "seq_len": data.seq_len,
        "n_sensors": data.n_sensors,
        "split_sizes": split_sizes,
        "sample_count": split_sizes["test"],
        "dataset_version": artifact.metadata.get("dataset_version", artifact.version),
        "dataset_fingerprint": dataset_fingerprint,
        **resume_info,
        "stages": [
            {
                "stage_id": context.stage_id,
                "node_id": context.node_id,
                "component": context.component,
                "status": "succeeded",
                "metrics": metrics,
            }
        ],
    }
    result = NodeExecutionResult(
        metrics=metrics,
        artifacts={
            "model": str(model_path),
            "checkpoint": str(checkpoint_path),
            "report": str(report_path),
            "base_card": str(base_card_path),
        },
        output_artifacts={
            "anomaly_scores": ArtifactRef.from_local_file(
                f"{runtime.run_id}:{context.node_id}:anomaly_scores",
                model_path,
                kind="model",
                format="onnx",
                metadata={
                    "component": context.component,
                    "seq_len": data.seq_len,
                    "sensor_variables": parameters["sensor_variables"],
                    "threshold": threshold,
                },
            )
        },
        outputs={"summary": summary},
    )
    # Retain the recoverable final epoch through calibration, export, and all
    # artifact writes. Any failure or cancellation before this point can retry.
    _cancel(context, "anomaly_complete")
    if runtime.metadata.get("defer_anomaly_checkpoint_cleanup") is not True:
        resume_store.clear()
    return result
