"""Standalone POD/DMD production execution and bundle delivery."""

from __future__ import annotations

import hashlib
import json
import math
import os
import typing as _typing
import uuid
import zipfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from dsnnml.service.node_runner import NodeExecutionContext, NodeExecutionResult
from dsnnml.training.evaluation_contract import regression_evaluation


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _write_json(path: Path, value: _typing.Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
    temp.write_text(
        json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False),
        encoding="utf-8",
    )
    os.replace(temp, path)


def _load_snapshots(
    context: NodeExecutionContext,
    parameters: _typing.Dict[str, Any],
) -> _typing.Tuple[Any, _typing.List[str], Path]:
    import pandas as pd
    import torch

    if set(context.inputs) != {"snapshots"}:
        raise ValueError("standalone reduction requires exactly one snapshots input")
    artifact = context.inputs["snapshots"]
    if artifact.format and artifact.format.lower() not in {
        "parquet",
        "application/parquet",
    }:
        raise ValueError("snapshots artifact format must be parquet")
    path = artifact.local_path()
    if path is None:
        raise ValueError("algorithm runtime cannot materialize remote snapshots artifact")
    if not path.is_file() or path.suffix.lower() not in {".parquet", ".pq"}:
        raise ValueError("snapshots input must be one local Parquet file")

    frame = pd.read_parquet(path)
    time_column = parameters.get("time_column")
    if time_column:
        if not isinstance(time_column, str) or time_column not in frame.columns:
            raise ValueError(f"time_column does not exist: {time_column}")
        frame = frame.sort_values(time_column, kind="stable")

    raw_columns = parameters.get("columns")
    if raw_columns is None:
        columns = [
            str(column)
            for column in frame.select_dtypes(include="number").columns
            if column != time_column
        ]
    else:
        if (
            not isinstance(raw_columns, list)
            or not raw_columns
            or not all(isinstance(column, str) for column in raw_columns)
        ):
            raise ValueError("columns must be a non-empty list of strings")
        columns = list(raw_columns)
    missing = [column for column in columns if column not in frame.columns]
    if missing:
        raise ValueError("snapshot columns do not exist: " + ", ".join(missing))
    if not columns:
        raise ValueError("no numeric snapshot columns were selected")

    numeric = frame[columns]
    non_numeric = [
        column for column in columns if not pd.api.types.is_numeric_dtype(numeric[column])
    ]
    if non_numeric:
        raise ValueError("snapshot columns must be numeric: " + ", ".join(non_numeric))
    snapshots = torch.as_tensor(numeric.to_numpy(), dtype=torch.float32)
    if not torch.isfinite(snapshots).all():
        raise ValueError("snapshots contain NaN or infinite values")
    minimum = 4 if context.component == "DMDReducer" else 3
    if snapshots.shape[0] < minimum:
        raise ValueError(f"{context.component} requires at least {minimum} snapshots")
    if snapshots.shape[1] < 1:
        raise ValueError("snapshots must contain at least one field column")
    return snapshots, columns, path


def execute_reduction(
    context: NodeExecutionContext,
) -> NodeExecutionResult:
    """Fit one reducer, evaluate a temporal holdout, and emit a portable bundle."""
    import torch

    from dsnnml.domain.algorithm_definition import (
        algorithm_definition_plan,
        resolve_algorithm_parameters,
    )
    from dsnnml.models.reduction import DMDReducer, PODReducer
    from dsnnml.training.metrics import compute_metrics

    parameters = resolve_algorithm_parameters(context.component, context.parameters)
    if context.runtime is None:
        raise ValueError("standalone reduction requires node runtime resources")
    workspace = context.runtime.local_workspace()
    job_id = context.runtime.run_id
    card_path = workspace / "reduction" / "card.json"
    snapshots, columns, source_path = _load_snapshots(context, parameters)
    n_samples = int(snapshots.shape[0])
    from dsnnml.domain.reduction_geometry import snapshot_training_rows

    n_train = snapshot_training_rows(n_samples, context.component)
    train = snapshots[:n_train]
    holdout = snapshots[n_train:]
    if "component_definition" in parameters:
        if context.runtime.device != "cpu":
            raise ValueError("custom algorithm fitting requires CPU")
        algorithm_definition_plan(parameters["component_definition"], {"samples": n_train, "features": int(train.shape[1])})

    n_modes = parameters.get("n_modes")
    if n_modes is not None:
        if isinstance(n_modes, bool) or not isinstance(n_modes, int) or n_modes < 1:
            raise ValueError("n_modes must be a positive integer or null")
    energy_threshold = float(parameters.get("energy_threshold", 0.99))
    if not 0.0 < energy_threshold <= 1.0:
        raise ValueError("energy_threshold must be in (0, 1]")

    if context.component == "PODReducer":
        model, fit_report = PODReducer.fit(
            train,
            n_modes=n_modes,
            energy_threshold=energy_threshold,
            field_variables=columns,
        )
        predictions = model(holdout)
    elif context.component == "DMDReducer":
        dt = float(parameters.get("dt", 1.0))
        if not math.isfinite(dt) or dt <= 0:
            raise ValueError("dt must be a finite positive number")
        model, fit_report = DMDReducer.fit(
            train,
            n_modes=n_modes,
            energy_threshold=energy_threshold,
            dt=dt,
            field_variables=columns,
        )
        predictions = model.predict(n_samples)[n_train:]
    else:
        raise ValueError(f"unsupported reduction component: {context.component}")
    if not torch.isfinite(predictions).all():
        raise ValueError("reducer produced non-finite holdout predictions")

    metrics = compute_metrics(predictions, holdout, columns)
    relative_l2 = float(
        (
            torch.linalg.norm(predictions - holdout, dim=-1)
            / torch.linalg.norm(holdout, dim=-1).clamp(min=1e-12)
        ).mean()
    )
    metric_summary = {
        "r2": metrics.r2,
        "rmse": metrics.rmse,
        "mae": metrics.mae,
        "mape": metrics.mape,
        "max_error": metrics.max_error,
        "relative_l2": relative_l2,
        "energy_captured": float(fit_report.energy_captured),
        "n_modes": int(fit_report.n_modes),
    }

    bundle_dir = workspace / "bundle"
    bundle_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_path = bundle_dir / "reducer.pt"
    torch.save(
        {
            "schema_version": "1.0",
            "component": context.component,
            "node_id": context.node_id,
            "execution_fingerprint": context.execution_fingerprint,
            "parameters": parameters,
            "columns": columns,
            "config": vars(model.config),
            "state_dict": model.state_dict(),
            "fit_report": fit_report._asdict(),
        },
        checkpoint_path,
    )
    report_path = bundle_dir / "report.json"
    report = {
        "schema_version": "1.0",
        "component": context.component,
        "source_artifact": context.inputs["snapshots"].to_dict(),
        "source_file": source_path.name,
        "columns": columns,
        "split": {
            "total_snapshots": n_samples,
            "train_snapshots": n_train,
            "holdout_snapshots": n_samples - n_train,
        },
        "parameters": parameters,
        "fit_report": fit_report._asdict(),
        "holdout_metrics": metric_summary,
        "per_variable": metrics.per_variable,
        "metric_validity": metrics.metric_validity,
    }
    _write_json(report_path, report)
    manifest_path = bundle_dir / "manifest.json"
    manifest = {
        "schema_version": "1.0",
        "bundle_type": "reduction",
        "component": context.component,
        "framework": f"PyTorch {torch.__version__}",
        "files": {
            "reducer.pt": {"sha256": _sha256(checkpoint_path)},
            "report.json": {"sha256": _sha256(report_path)},
        },
    }
    _write_json(manifest_path, manifest)
    bundle_path = bundle_dir / "reduction_bundle.zip"
    temp_bundle = bundle_path.with_name(f".{bundle_path.name}.{uuid.uuid4().hex}.tmp")
    with zipfile.ZipFile(temp_bundle, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        for item in (manifest_path, checkpoint_path, report_path):
            archive.write(item, arcname=item.name)
    os.replace(temp_bundle, bundle_path)

    generated_at = datetime.now(timezone.utc).isoformat()
    card = {
        "schema_version": "1.0",
        "generated_at": generated_at,
        "job_id": job_id,
        "subject_id": job_id,
        "subject_name": f"{context.component} standalone reduction",
        "architecture": context.component,
        "framework": f"PyTorch {torch.__version__}",
        "num_params": sum(parameter.numel() for parameter in model.parameters()),
        "input_variables": columns,
        "output_variables": columns,
        "normalization": {"applied": False},
        "training": {
            "mode": "offline_fit",
            "train_snapshots": n_train,
            "holdout_snapshots": n_samples - n_train,
        },
        "evaluation": regression_evaluation({
            "summary": metric_summary,
            "per_variable": metrics.per_variable,
            "metric_validity": metrics.metric_validity,
        }),
        "physics": {"enabled": False},
        "artifacts": {
            "reduction_bundle": str(bundle_path),
            "checkpoint": str(checkpoint_path),
            "report": str(report_path),
            "onnx_step_model": None,
        },
        "extra": {
            "delivery_type": "offline_reduction_bundle",
            "fit_report": fit_report._asdict(),
        },
    }
    if "component_definition" in parameters:
        card["extra"]["component_definition"] = parameters["component_definition"]
    _write_json(card_path, card)
    summary = {
        **metric_summary,
        "component": context.component,
        "bundle": str(bundle_path),
        "delivery_type": "offline_reduction_bundle",
        "train_snapshots": n_train,
        "holdout_snapshots": n_samples - n_train,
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
            "bundle": str(bundle_path),
            "card": str(card_path),
            "checkpoint": str(checkpoint_path),
            "report": str(report_path),
        },
        outputs={
            "summary": summary,
            "stage_state": {
                "schema_version": "1.0",
                "component": context.component,
                "execution_fingerprint": context.execution_fingerprint,
                "checkpoint_sha256": _sha256(checkpoint_path),
            },
        },
    )
