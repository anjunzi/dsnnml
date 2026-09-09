"""Independent supervised grid regression with a physical-value ONNX contract."""

from __future__ import annotations

import hashlib
import json
import logging
import math
import os
import shutil
import tempfile
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from dsnnml.domain.artifacts import ArtifactRef
from dsnnml.service.node_runner import NodeExecutionContext, NodeExecutionResult

_LOGGER = logging.getLogger(__name__)


class _PublicationRollbackError(RuntimeError):
    """A prior delivery remains in the recovery directory for operator repair."""


@contextmanager
def _staging_directory(workspace: Path):
    directory = Path(tempfile.mkdtemp(prefix=".cnn-delivery-", dir=workspace))
    preserve = False
    try:
        yield directory
    except _PublicationRollbackError:
        preserve = True
        raise
    finally:
        if not preserve:
            try:
                shutil.rmtree(directory)
            except OSError as error:
                # Cleanup cannot invalidate an already published delivery or
                # hide the original training/export failure.
                _LOGGER.warning("CNN staging cleanup failed for %s: %s", directory, error)


def _cancel(context: NodeExecutionContext, point: str) -> None:
    if context.cancellation_token is not None:
        context.cancellation_token.raise_if_requested(point)


def _parameters(context: NodeExecutionContext) -> dict[str, Any]:
    defaults = {
        "channels": [16, 32], "kernel_size": 3, "epochs": 20,
        "batch_size": 16, "lr": 0.001, "seed": 42,
    }
    required = {"input_variables", "output_variables", "grid_height", "grid_width"}
    raw = context.parameters
    unknown = set(raw) - set(defaults) - required
    if unknown:
        raise ValueError(f"unknown CNN parameters: {sorted(unknown)}")
    if required - set(raw):
        raise ValueError(f"CNN requires parameters: {sorted(required - set(raw))}")
    parameters = {**defaults, **raw}
    for name in ("input_variables", "output_variables"):
        value = parameters[name]
        if not isinstance(value, list) or not value or not all(
            isinstance(item, str) and item.strip() for item in value
        ):
            raise ValueError(f"{name} must be a non-empty list of variable names")
        names = [item.strip() for item in value]
        if len(set(names)) != len(names):
            raise ValueError(f"{name} must contain unique variable names")
        parameters[name] = names
    for name in ("grid_height", "grid_width", "kernel_size", "epochs", "batch_size", "seed"):
        value = parameters[name]
        minimum = 0 if name == "seed" else (2 if name.startswith("grid_") else 1)
        if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
            raise ValueError(f"{name} must be an integer >= {minimum}")
    if parameters["seed"] >= 2**32:
        raise ValueError("seed must be smaller than 2**32")
    if parameters["kernel_size"] % 2 != 1:
        raise ValueError("kernel_size must be odd to preserve grid dimensions")
    channels = parameters["channels"]
    if not isinstance(channels, list) or not channels or any(
        isinstance(item, bool) or not isinstance(item, int) or item < 1 for item in channels
    ):
        raise ValueError("channels must be a non-empty list of positive integers")
    parameters["channels"] = list(channels)
    lr = parameters["lr"]
    if isinstance(lr, bool) or not isinstance(lr, (int, float)) or not math.isfinite(lr) or lr <= 0:
        raise ValueError("lr must be a finite positive number")
    parameters["lr"] = float(lr)
    return parameters


def _sha256(path: Path, context: NodeExecutionContext) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            _cancel(context, "cnn_artifact_hash")
            digest.update(chunk)
    return digest.hexdigest()


def _physical_metrics(prediction, target, names):
    """The shared regression definitions, accumulated in stable float64."""
    from dsnnml.training.metrics import MetricResult

    predicted, actual = prediction.double(), target.double()
    error = predicted - actual
    square, absolute = error.square(), error.abs()
    by_metric = {
        "r2": 1.0 - square.sum(dim=0) / (
            (actual - actual.mean(dim=0)).square().sum(dim=0) + 1e-8
        ),
        "rmse": square.mean(dim=0).sqrt(),
        "mae": absolute.mean(dim=0),
        "mape": (absolute / (actual.abs() + 1e-8)).mean(dim=0),
        "max_error": absolute.max(dim=0).values,
    }
    per_variable = {
        name: {metric: float(values[index]) for metric, values in by_metric.items()}
        for index, name in enumerate(names)
    }
    return MetricResult(
        **{metric: float(values.max() if metric == "max_error" else values.mean())
           for metric, values in by_metric.items()},
        per_variable=per_variable,
    )


def _publish(staged: list[tuple[Path, Path]], context: NodeExecutionContext) -> None:
    """Commit one delivery, restoring pre-existing files on a failed commit."""
    touched = []
    _cancel(context, "cnn_before_publish")
    for _source, destination in staged:
        if destination.exists() and not destination.is_file():
            raise ValueError(f"CNN output target must be a regular file: {destination.name}")
    try:
        for number, (source, destination) in enumerate(staged):
            _cancel(context, "cnn_publish")
            destination.parent.mkdir(parents=True, exist_ok=True)
            backup = source.parent / f"backup-{number}" if destination.exists() else None
            if backup is not None:
                os.replace(destination, backup)
            touched.append((destination, backup))
            os.replace(source, destination)
        _cancel(context, "cnn_after_publish")
    except BaseException as error:
        # Do not check cancellation during rollback: restoration must finish.
        unrestored = []
        for destination, backup in reversed(touched):
            try:
                if backup is not None:
                    os.replace(backup, destination)
                else:
                    destination.unlink(missing_ok=True)
            except OSError as restore_error:
                unrestored.append({
                    "destination": str(destination), "backup": str(backup) if backup else None,
                    "error": str(restore_error),
                })
        if unrestored:
            recovery = staged[0][0].parent / "recovery.json"
            try:
                recovery.write_text(json.dumps({
                    "publication_error": str(error), "unrestored_files": unrestored,
                }, ensure_ascii=False, indent=2), encoding="utf-8")
            except OSError:
                # Preserve the directory even if its recovery index cannot be
                # written; the exception still names every retained backup.
                pass
            raise _PublicationRollbackError(
                f"CNN rollback incomplete; recovery directory {recovery.parent}; "
                f"unrestored files: {unrestored}"
            ) from error
        raise


def execute_cnn_field(context: NodeExecutionContext) -> NodeExecutionResult:
    """Train one CNN regression head; no embedding delivery or epoch resume."""
    import torch

    from dsnnml.training.cnn_data import load_cnn_dataset

    if context.component != "CNNFieldEncoder":
        raise ValueError("CNN execution requires component CNNFieldEncoder")
    if context.runtime is None:
        raise ValueError("CNNFieldEncoder requires node runtime resources")
    if set(context.inputs) != {"training_data"}:
        raise ValueError("CNNFieldEncoder requires exactly one training_data input")
    overrides = context.runtime.metadata.get("overrides")
    if overrides is not None and (not isinstance(overrides, dict) or overrides):
        raise ValueError("CNN runtime overrides are unsupported; use recipe parameters")
    parameters = _parameters(context)
    artifact = context.inputs["training_data"]
    if artifact.format and artifact.format.lower() not in {"npz", "application/x-npz"}:
        raise ValueError("CNN training_data format must be npz")
    if artifact.metadata.get("contract_id", "grid-supervised-v1") != "grid-supervised-v1":
        raise ValueError("CNN training_data contract_id must be grid-supervised-v1")
    path = artifact.local_path()
    if path is None or not path.is_file() or path.suffix.lower() != ".npz":
        raise ValueError("CNN training_data must be one local NPZ file")
    _cancel(context, "cnn_before_read")
    dataset_sha256 = _sha256(path, context)
    if artifact.checksum and artifact.checksum.split(":")[-1].lower() != dataset_sha256:
        raise ValueError("CNN training_data checksum mismatch")
    data = load_cnn_dataset(path, parameters)
    _cancel(context, "cnn_after_read")
    device = torch.device(context.runtime.device)
    if device.type not in {"cpu", "cuda"}:
        raise ValueError("CNN training supports only cpu or cuda")
    cuda_index = None
    if device.type == "cuda":
        if not torch.cuda.is_available():
            raise ValueError("CNN CUDA training requested but CUDA is unavailable")
        cuda_index = device.index if device.index is not None else torch.cuda.current_device()
        if cuda_index >= torch.cuda.device_count():
            raise ValueError("CNN CUDA device index is unavailable")
        device = torch.device("cuda", cuda_index)
    with torch.random.fork_rng(devices=[] if cuda_index is None else [cuda_index]):
        # torch.manual_seed would also reseed unrelated CUDA devices.
        torch.random.default_generator.manual_seed(parameters["seed"])
        if cuda_index is not None:
            with torch.cuda.device(cuda_index):
                torch.cuda.manual_seed(parameters["seed"])
        return _execute_dataset(context, parameters, data, device, dataset_sha256)


def _execute_dataset(context, parameters, data, device, dataset_sha256):
    import numpy as np
    import onnxruntime as ort
    import torch
    from torch.utils.data import DataLoader, TensorDataset

    from dsnnml.models.cnn_field import CNNFieldConfig, CNNFieldEncoder
    from dsnnml.training.logger import TrainingLogger

    runtime = context.runtime
    workspace = runtime.local_workspace()
    artifact = context.inputs["training_data"]
    dataset_version = artifact.metadata.get("dataset_version", artifact.version)
    dataset_version = dataset_version if isinstance(dataset_version, str) else ""
    split_sizes = {
        "train": len(data.train_grids), "validation": len(data.validation_grids),
        "test": len(data.test_grids),
    }

    def statistics(values, axes):
        mean = values.mean(axis=axes, dtype=np.float64).astype(np.float32)
        scale = values.std(axis=axes, dtype=np.float64)
        scale = np.where(scale < 1e-6, 1.0, scale).astype(np.float32)
        if not np.isfinite(mean).all() or not np.isfinite(scale).all():
            raise ValueError("CNN training normalization is not finite")
        return torch.from_numpy(mean), torch.from_numpy(scale)

    input_mean, input_scale = statistics(data.train_grids, (0, 2, 3))
    output_mean, output_scale = statistics(data.train_targets, 0)
    config = CNNFieldConfig(
        in_channels=data.in_channels, n_outputs=data.n_outputs,
        channels=parameters["channels"], kernel_size=parameters["kernel_size"],
    )
    model = CNNFieldEncoder(config).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=parameters["lr"])
    generator = torch.Generator().manual_seed(parameters["seed"])
    loader = DataLoader(
        TensorDataset(torch.from_numpy(data.train_grids), torch.from_numpy(data.train_targets)),
        batch_size=parameters["batch_size"], shuffle=True, generator=generator,
    )
    channel_mean = input_mean.to(device).reshape(1, -1, 1, 1)
    channel_scale = input_scale.to(device).reshape(1, -1, 1, 1)
    target_mean, target_scale = output_mean.to(device), output_scale.to(device)

    def normalized(batch_x, batch_y):
        x = (batch_x.to(device) - channel_mean) / channel_scale
        y = (batch_y.to(device) - target_mean) / target_scale
        if not torch.isfinite(x).all() or not torch.isfinite(y).all():
            raise ValueError("CNN normalized inputs or targets are not finite")
        return x, y

    history, best_state = [], None
    best_epoch, best_val = 0, float("inf")
    _cancel(context, "cnn_before_training")
    with TrainingLogger(
        workspace / "events.jsonl", job_id=runtime.run_id, subject_id=runtime.run_id,
        context={"stage_id": context.stage_id, "node_id": context.node_id,
                 "component": context.component},
    ) as log:
        log.run_start(
            epochs=parameters["epochs"], lr=parameters["lr"], device=str(device),
            num_params=sum(parameter.numel() for parameter in model.parameters()),
            output_variables=parameters["output_variables"],
            model_selection="minimum_validation_standardized_mse", resume_supported=False,
        )
        for epoch in range(1, parameters["epochs"] + 1):
            model.train()
            train_total = 0.0
            for batch_x, batch_y in loader:
                _cancel(context, "cnn_train_batch")
                x, y = normalized(batch_x, batch_y)
                optimizer.zero_grad()
                loss = torch.nn.functional.mse_loss(model(x), y)
                if not torch.isfinite(loss):
                    raise ValueError("CNN training loss became non-finite")
                loss.backward()
                optimizer.step()
                train_total += float(loss.detach()) * len(batch_x)
                _cancel(context, "cnn_after_train_batch")
            model.eval()
            validation_total = 0.0
            with torch.no_grad():
                for start in range(0, split_sizes["validation"], parameters["batch_size"]):
                    _cancel(context, "cnn_validation_batch")
                    stop = start + parameters["batch_size"]
                    batch_x = torch.from_numpy(data.validation_grids[start:stop])
                    batch_y = torch.from_numpy(data.validation_targets[start:stop])
                    x, y = normalized(batch_x, batch_y)
                    loss = torch.nn.functional.mse_loss(model(x), y)
                    if not torch.isfinite(loss):
                        raise ValueError("CNN validation loss became non-finite")
                    validation_total += float(loss) * len(batch_x)
            validation_loss = validation_total / split_sizes["validation"]
            record = {
                "epoch": epoch, "train_loss": train_total / split_sizes["train"],
                "val_loss": validation_loss, "lr": parameters["lr"],
            }
            history.append(record)
            log.epoch(record)
            if validation_loss < best_val:
                best_epoch, best_val = epoch, validation_loss
                best_state = {
                    name: value.detach().cpu().clone() for name, value in model.state_dict().items()
                }
            _cancel(context, "cnn_epoch_complete")
        log.run_end(best_epoch=best_epoch, best_val_loss=best_val, resume_supported=False)
    model.load_state_dict(best_state)
    model = model.cpu().eval()

    class PhysicalGridRegressor(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.regressor = model
            self.register_buffer("input_mean", input_mean.reshape(1, -1, 1, 1))
            self.register_buffer("input_scale", input_scale.reshape(1, -1, 1, 1))
            self.register_buffer("output_mean", output_mean)
            self.register_buffer("output_scale", output_scale)

        def forward(self, grids):
            grids = grids.reshape(-1, data.in_channels, data.grid_height, data.grid_width)
            normalized_grids = (grids - self.input_mean) / self.input_scale
            return self.regressor(normalized_grids) * self.output_scale + self.output_mean

    export_model = PhysicalGridRegressor().eval()
    flat_width = data.in_channels * data.grid_height * data.grid_width
    model_path = runtime.workspace_path("onnx/blackbox_step.onnx")
    checkpoint_path = runtime.workspace_path("cnn/cnn_field.pt")
    report_path = runtime.workspace_path("cnn/report.json")
    base_card_path = runtime.workspace_path("cnn/card.json")
    root_card_path = runtime.workspace_path("card.json")
    with _staging_directory(workspace) as staging:
        temporary_model = staging / "model.onnx"
        _cancel(context, "cnn_before_export")
        torch.onnx.export(
            export_model, torch.zeros(1, flat_width), str(temporary_model),
            input_names=["grids"], output_names=["predictions"],
            dynamic_axes={"grids": {0: "batch"}, "predictions": {0: "batch"}},
            opset_version=17,
        )
        _cancel(context, "cnn_after_export")
        session = ort.InferenceSession(str(temporary_model), providers=["CPUExecutionProvider"])
        predictions = []
        for start in range(0, split_sizes["test"], parameters["batch_size"]):
            _cancel(context, "cnn_test_batch")
            batch = data.test_grids[start : start + parameters["batch_size"]]
            flat = batch.reshape(len(batch), flat_width)
            with torch.no_grad():
                expected = export_model(torch.from_numpy(flat)).numpy()
            actual = session.run(None, {"grids": flat})[0]
            if actual.shape != (len(batch), data.n_outputs) or not np.isfinite(actual).all():
                raise ValueError("CNN exported model produced invalid predictions")
            if not np.allclose(actual, expected, rtol=1e-4, atol=1e-5):
                raise ValueError("CNN exported model does not match PyTorch predictions")
            predictions.append(actual)
        # Release the session before temporary files are moved/deleted on Windows.
        del session
        prediction = torch.from_numpy(np.concatenate(predictions))
        target = torch.from_numpy(data.test_targets)
        measured = _physical_metrics(prediction, target, parameters["output_variables"])
        metrics = {name: float(getattr(measured, name)) for name in (
            "r2", "rmse", "mae", "mape", "max_error",
        )}
        metrics["relative_l2"] = float(
            torch.linalg.norm(prediction.double() - target.double())
            / torch.linalg.norm(target.double()).clamp_min(1e-12)
        )
        if not all(math.isfinite(value) for value in metrics.values()):
            raise ValueError("CNN physical evaluation metrics are not finite")
        normalization = {
            "applied": True, "source": "train_grids_and_train_targets_only", "std_ddof": 0,
            "input_mean": input_mean.tolist(), "input_scale": input_scale.tolist(),
            "output_mean": output_mean.tolist(), "output_scale": output_scale.tolist(),
            "input_axes": ["sample", "row", "column"], "output_axes": ["sample"],
            "near_zero_rule": "population std < 1e-6 uses scale=1",
        }
        training = {
            "mode": "supervised_grid_regression", "device": str(device),
            "epochs": parameters["epochs"], "batch_size": parameters["batch_size"],
            "seed": parameters["seed"], "lr": parameters["lr"],
            "best_epoch": best_epoch, "best_val_loss": best_val, "history": history,
            "loss": "standardized_target_mse", "split_sizes": split_sizes,
            "model_selection": "minimum_validation_standardized_mse", "resume_supported": False,
        }
        evaluation = {
            "source": "test_grids_only", "target_source": "test_targets",
            "runtime": "onnxruntime_cpu", "sample_count": split_sizes["test"],
            "dataset_version": dataset_version, "scope": "end_to_end",
            "metrics_accumulation": "float64",
            "summary": metrics, "per_variable": measured.per_variable,
            "onnx_parity": {"rtol": 1e-4, "atol": 1e-5, "passed": True},
        }
        card = {
            "schema_version": "1.0", "generated_at": datetime.now(timezone.utc).isoformat(),
            "job_id": runtime.run_id, "subject_id": runtime.run_id,
            "subject_name": "CNN independent regular-grid regression",
            "architecture": context.component, "framework": f"PyTorch {torch.__version__}",
            "num_params": sum(parameter.numel() for parameter in model.parameters()),
            "input_variables": parameters["input_variables"],
            "output_variables": parameters["output_variables"],
            "normalization": normalization, "training": training, "evaluation": evaluation,
            "physics": {"enabled": False},
            "artifacts": {"onnx_step_model": str(model_path), "checkpoint": str(checkpoint_path),
                          "report": str(report_path), "event_log": str(workspace / "events.jsonl")},
            "extra": {
                "delivery_type": "grid_regression_model", "flatten_order": "NCHW_C_order",
                "input_shape": [None, data.in_channels, data.grid_height, data.grid_width],
                "onnx_input_shape": [None, flat_width], "onnx_output_shape": [None, data.n_outputs],
                "dynamic_axes": ["batch"], "dataset_sha256": dataset_sha256,
                "limitations": [
                    "Independent grid-to-target regression only; no feature-vector delivery",
                    "No epoch resume, FMU, PINN or component-composition contract",
                    "NPZ required-member uncompressed size <= 256 MiB; not a training RSS limit",
                    "Caller owns channel/target semantics, grid alignment and split independence",
                ],
            },
        }
        torch.save({
            "schema_version": "1.0", "kind": "inference_snapshot", "resume_supported": False,
            "component": context.component, "node_id": context.node_id,
            "execution_fingerprint": context.execution_fingerprint,
            "parameters": parameters, "config": vars(config), "state_dict": model.state_dict(),
            "input_mean": input_mean, "input_scale": input_scale,
            "output_mean": output_mean, "output_scale": output_scale,
            "best_epoch": best_epoch, "best_val_loss": best_val, "dataset_sha256": dataset_sha256,
        }, staging / "checkpoint.pt")
        report = {"schema_version": "1.0", "component": context.component,
                  "source_artifact": artifact.to_dict(), "parameters": parameters,
                  "normalization": normalization, "training": training, "evaluation": evaluation}
        for name, content in (("report.json", report), ("base-card.json", card), ("card.json", card)):
            (staging / name).write_text(
                json.dumps(content, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8",
            )
        output = ArtifactRef(
            artifact_id=f"{runtime.run_id}:{context.node_id}:predictions", uri=model_path.as_uri(),
            kind="model", format="onnx", checksum=f"sha256:{_sha256(temporary_model, context)}",
            version="1.0", metadata={"component": context.component, "input_dim": flat_width,
                                     "output_dim": data.n_outputs, "flatten_order": "NCHW_C_order"},
        )
        output.validate()
        summary = {
            **metrics, "component": context.component, "delivery_type": "grid_regression_model",
            "onnx_step_model": str(model_path), "best_epoch": best_epoch, "best_val_loss": best_val,
            "sample_count": split_sizes["test"], "dataset_version": dataset_version,
            "split_sizes": split_sizes, "resume_supported": False,
        }
        result = NodeExecutionResult(
            metrics=metrics, outputs={"summary": summary}, output_artifacts={"predictions": output},
            artifacts={"model": str(model_path), "checkpoint": str(checkpoint_path),
                       "report": str(report_path), "base_card": str(base_card_path)},
        )
        _publish([
            (staging / "checkpoint.pt", checkpoint_path), (staging / "report.json", report_path),
            (staging / "base-card.json", base_card_path), (staging / "card.json", root_card_path),
            (temporary_model, model_path),
        ], context)
        return result
