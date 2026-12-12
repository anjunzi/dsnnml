"""Standalone RBF spatial reconstruction and ONNX delivery."""

from __future__ import annotations

import hashlib
import json
import math
import os
import shutil
import typing as _typing
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from dsnnml.domain.artifacts import ArtifactRef
from dsnnml.export.torchscript import torchscript_export
from dsnnml.service.node_runner import NodeExecutionContext, NodeExecutionResult
from dsnnml.training.evaluation_contract import regression_evaluation

_REQUIRED_ARRAYS = {
    "source_coords",
    "target_coords",
    "fit_samples",
    "validation_source_values",
    "validation_target_values",
}


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _write_json(path: Path, value: _typing.Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
    temporary.write_text(
        json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False),
        encoding="utf-8",
    )
    os.replace(temporary, path)


def _load_data(context: NodeExecutionContext) -> _typing.Tuple[Any, Any, Any, Any, Any, Path]:
    import numpy as np
    import torch

    if set(context.inputs) != {"interpolation_data"}:
        raise ValueError(
            "standalone RBFLifter requires exactly one interpolation_data input"
        )
    artifact = context.inputs["interpolation_data"]
    if artifact.format and artifact.format.lower() not in {
        "npz",
        "application/x-npz",
    }:
        raise ValueError("interpolation_data artifact format must be npz")
    path = artifact.local_path()
    if path is None:
        raise ValueError(
            "algorithm runtime cannot materialize remote interpolation_data artifact"
        )
    if not path.is_file() or path.suffix.lower() != ".npz":
        raise ValueError("interpolation_data input must be one local NPZ file")

    with np.load(path, allow_pickle=False) as archive:
        missing = sorted(_REQUIRED_ARRAYS - set(archive.files))
        if missing:
            raise ValueError(
                "interpolation_data is missing arrays: " + ", ".join(missing)
            )
        arrays = {
            name: torch.as_tensor(archive[name], dtype=torch.float32)
            for name in _REQUIRED_ARRAYS
        }

    source_coords = arrays["source_coords"]
    target_coords = arrays["target_coords"]
    fit_samples = arrays["fit_samples"]
    validation_source = arrays["validation_source_values"]
    validation_target = arrays["validation_target_values"]
    if source_coords.ndim != 2 or target_coords.ndim != 2:
        raise ValueError("source_coords and target_coords must be two-dimensional")
    if source_coords.shape[0] < 2 or target_coords.shape[0] < 1:
        raise ValueError("RBF requires at least two source points and one target point")
    if source_coords.shape[1] != target_coords.shape[1]:
        raise ValueError("source_coords and target_coords coordinate dimensions differ")
    if source_coords.shape[1] not in {1, 2, 3}:
        raise ValueError("RBF coordinate dimension must be 1, 2, or 3")
    if validation_source.ndim not in {2, 3}:
        raise ValueError("validation_source_values must have shape (M,S) or (M,S,V)")
    if validation_target.ndim != validation_source.ndim:
        raise ValueError("validation source and target values must have equal ranks")
    if validation_source.shape[0] < 1:
        raise ValueError("at least one validation sample is required")
    if validation_source.shape[0] != validation_target.shape[0]:
        raise ValueError("validation source and target sample counts differ")
    if validation_source.shape[1] != source_coords.shape[0]:
        raise ValueError("validation source width does not match source_coords")
    if validation_target.shape[1] != target_coords.shape[0]:
        raise ValueError("validation target width does not match target_coords")
    if validation_source.ndim == 3 and (
        validation_source.shape[2] != validation_target.shape[2]
    ):
        raise ValueError("validation source and target channel counts differ")
    if fit_samples.ndim not in {2, 3} or fit_samples.shape[1] != source_coords.shape[0]:
        raise ValueError("fit_samples must have shape (M,S) or (M,S,V)")
    if fit_samples.shape[0] < 2:
        raise ValueError("fit_samples requires at least two samples")
    if not all(torch.isfinite(value).all() for value in arrays.values()):
        raise ValueError("interpolation_data contains NaN or infinite values")
    return (
        source_coords,
        target_coords,
        fit_samples,
        validation_source,
        validation_target,
        path,
    )


def _flatten_fit_samples(samples):
    if samples.ndim == 2:
        return samples
    return samples.permute(0, 2, 1).reshape(-1, samples.shape[1])


def _as_metric_matrix(values):
    if values.ndim == 2:
        return values.reshape(-1, 1)
    return values.reshape(-1, values.shape[2])


def execute_rbf_lifter(context: NodeExecutionContext) -> NodeExecutionResult:
    """Fit, validate and export one stateless RBF lifting operator."""
    import torch

    from dsnnml.models.reduction import RBFLifter
    from dsnnml.training.metrics import compute_metrics

    if context.runtime is None:
        raise ValueError("standalone RBFLifter requires node runtime resources")
    if context.runtime.device != "cpu":
        raise ValueError("standalone RBFLifter production fitting is CPU-only")
    if context.component != "RBFLifter":
        raise ValueError(f"unsupported reconstruction component: {context.component}")
    workspace = context.runtime.local_workspace()
    from dsnnml.domain.algorithm_definition import (
        algorithm_definition_plan,
        resolve_algorithm_parameters,
    )

    parameters = resolve_algorithm_parameters(context.component, context.parameters)
    (
        source_coords,
        target_coords,
        fit_samples,
        validation_source,
        validation_target,
        source_path,
    ) = _load_data(context)

    if "component_definition" in parameters:
        algorithm_definition_plan(parameters["component_definition"], {
            "source_points": int(source_coords.shape[0]), "target_points": int(target_coords.shape[0]),
            "coordinate_dim": int(source_coords.shape[1]), "fit_samples": int(_flatten_fit_samples(fit_samples).shape[0])})
    raw_c = parameters.get("c")
    c = None if raw_c is None else float(raw_c)
    if c is not None and (not math.isfinite(c) or c <= 0):
        raise ValueError("c must be null or a finite positive number")
    ridge = float(parameters.get("ridge", 0.000001))
    if not math.isfinite(ridge) or ridge <= 0:
        raise ValueError("ridge must be a finite positive number")
    channel_count = 1 if validation_source.ndim == 2 else int(validation_source.shape[2])
    raw_variables = parameters.get("field_variables") or []
    if not isinstance(raw_variables, list) or not all(
        isinstance(item, str) and item.strip() for item in raw_variables
    ):
        raise ValueError("field_variables must be an array of non-empty strings")
    field_variables = [item.strip() for item in raw_variables]
    if field_variables and len(field_variables) != channel_count:
        raise ValueError("field_variables count does not match validation channels")
    if not field_variables:
        field_variables = [f"field_{index + 1}" for index in range(channel_count)]

    model, fit_report = RBFLifter.fit(
        source_coords,
        target_coords,
        c=c,
        samples=_flatten_fit_samples(fit_samples),
        ridge=ridge,
        field_variables=field_variables,
    )
    model.eval()
    with torch.no_grad():
        predictions = (
            model.lift(validation_source)
            if validation_source.ndim == 2
            else model.lift_channels(validation_source)
        )
    if not torch.isfinite(predictions).all():
        raise ValueError("RBFLifter produced non-finite validation predictions")
    prediction_matrix = _as_metric_matrix(predictions)
    target_matrix = _as_metric_matrix(validation_target)
    metrics = compute_metrics(prediction_matrix, target_matrix, field_variables)
    relative_l2 = float(
        torch.linalg.norm(predictions - validation_target)
        / torch.linalg.norm(validation_target).clamp(min=1e-12)
    )
    fit_report_data = fit_report._asdict()
    if c is not None and math.isnan(fit_report_data["loocv_error"]):
        # Explicit c skips selection: absent evidence is null, never a fake zero.
        fit_report_data["loocv_error"] = None
    metric_summary = {
        "r2": float(metrics.r2),
        "rmse": float(metrics.rmse),
        "mae": float(metrics.mae),
        "mape": float(metrics.mape),
        "max_error": float(metrics.max_error),
        "relative_l2": relative_l2,
        "condition_number": float(fit_report.condition_number),
        "loocv_error": fit_report_data["loocv_error"],
    }

    if context.cancellation_token is not None:
        context.cancellation_token.raise_if_requested("rbf_before_export")
    model_path = context.runtime.workspace_path("onnx/blackbox_step.onnx")
    model_path.parent.mkdir(parents=True, exist_ok=True)
    temporary_model = model_path.with_name(f".{model_path.name}.{uuid.uuid4().hex}.tmp")
    class _OnnxRbfOperator(torch.nn.Module):
        """Export-only module; source width is fixed by the fitted operator."""

        def __init__(self, lift_operator):
            super().__init__()
            self.register_buffer("lift_operator", lift_operator)

        def forward(self, source_values):
            return source_values @ self.lift_operator.t()

    export_model = _OnnxRbfOperator(model.lift_operator.detach()).eval()
    torchscript_export(
        export_model,
        torch.zeros(1, source_coords.shape[0], dtype=torch.float32),
        str(temporary_model),
        input_names=["source_values"],
        output_names=["dense_values"],
        dynamic_axes={"source_values": {0: "batch"}, "dense_values": {0: "batch"}},
        opset_version=17, dynamo=False,
    )
    os.replace(temporary_model, model_path)

    artifact_dir = workspace / "rbf"
    artifact_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_path = artifact_dir / "rbf_lifter.pt"
    torch.save(
        {
            "schema_version": "1.0",
            "component": context.component,
            "node_id": context.node_id,
            "execution_fingerprint": context.execution_fingerprint,
            "parameters": parameters,
            "config": vars(model.config),
            "state_dict": model.state_dict(),
            "fit_report": fit_report_data,
        },
        checkpoint_path,
    )
    report_path = artifact_dir / "report.json"
    report = {
        "schema_version": "1.0",
        "component": context.component,
        "source_artifact": context.inputs["interpolation_data"].to_dict(),
        "source_file": source_path.name,
        "parameters": parameters,
        "field_variables": field_variables,
        "fit_report": fit_report_data,
        "validation": {
            "samples": int(validation_source.shape[0]),
            "channels": channel_count,
            "metrics": metric_summary,
            "per_variable": metrics.per_variable,
            "metric_validity": metrics.metric_validity,
        },
    }
    _write_json(report_path, report)

    generated_at = datetime.now(timezone.utc).isoformat()
    base_card_path = artifact_dir / "card.json"
    card = {
        "schema_version": "1.0",
        "generated_at": generated_at,
        "job_id": context.runtime.run_id,
        "subject_id": context.runtime.run_id,
        "subject_name": "RBFLifter standalone spatial reconstruction",
        "architecture": "RBFLifter",
        "framework": f"PyTorch {torch.__version__}",
        "num_params": 0,
        "input_variables": field_variables,
        "output_variables": field_variables,
        "normalization": {"applied": False},
        "training": {
            "mode": "offline_fit",
            "fit_samples": int(fit_samples.shape[0]),
        },
        "evaluation": regression_evaluation({
            "summary": metric_summary,
            "per_variable": metrics.per_variable,
            "metric_validity": metrics.metric_validity,
        }),
        "physics": {"enabled": False},
        "artifacts": {
            "onnx_step_model": str(model_path),
            "checkpoint": str(checkpoint_path),
            "report": str(report_path),
        },
        "extra": {
            "delivery_type": "spatial_reconstruction_operator",
            "online_operation": "dense_values = source_values @ lift_operator.T",
            "source_points": int(source_coords.shape[0]),
            "target_points": int(target_coords.shape[0]),
            "coordinate_dimension": int(source_coords.shape[1]),
            "fit_report": fit_report_data,
        },
    }
    if "component_definition" in parameters:
        card["extra"]["component_definition"] = parameters["component_definition"]
    _write_json(base_card_path, card)
    shutil.copyfile(base_card_path, workspace / "card.json")

    output_artifact = ArtifactRef.from_local_file(
        f"{context.runtime.run_id}:{context.node_id}:dense_field",
        model_path,
        kind="model",
        format="onnx",
        metadata={
            "component": context.component,
            "source_dim": int(source_coords.shape[0]),
            "target_dim": int(target_coords.shape[0]),
        },
    )
    summary = {
        **metric_summary,
        "component": context.component,
        "delivery_type": "spatial_reconstruction_operator",
        "onnx_step_model": str(model_path),
        "source_points": int(source_coords.shape[0]),
        "target_points": int(target_coords.shape[0]),
        "coordinate_dimension": int(source_coords.shape[1]),
        "validation_samples": int(validation_source.shape[0]),
        "stages": [
            {
                "stage_id": context.stage_id,
                "node_id": context.node_id,
                "component": context.component,
                "status": "succeeded",
                "metrics": metric_summary,
            }
        ],
    }
    return NodeExecutionResult(
        metrics=metric_summary,
        artifacts={
            "model": str(model_path),
            "checkpoint": str(checkpoint_path),
            "report": str(report_path),
            "base_card": str(base_card_path),
        },
        output_artifacts={"dense_field": output_artifact},
        outputs={"summary": summary},
    )
