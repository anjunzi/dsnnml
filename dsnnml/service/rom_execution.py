"""Standalone Krylov/balanced-truncation ROM production execution."""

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


def _load_lti(context: NodeExecutionContext):
    import numpy as np

    from dsnnml.models.reduction import StateSpaceModel

    if set(context.inputs) != {"lti_system"}:
        raise ValueError("standalone ROM requires exactly one lti_system input")
    artifact = context.inputs["lti_system"]
    if artifact.format and artifact.format.lower() not in {
        "npz",
        "application/x-npz",
    }:
        raise ValueError("lti_system artifact format must be npz")
    path = artifact.local_path()
    if path is None:
        raise ValueError("algorithm runtime cannot materialize remote LTI artifact")
    if not path.is_file() or path.suffix.lower() != ".npz":
        raise ValueError("lti_system input must be one local .npz file")

    with np.load(path, allow_pickle=False) as payload:
        missing = sorted({"A", "B", "C", "D"} - set(payload.files))
        if missing:
            raise ValueError("LTI NPZ is missing matrices: " + ", ".join(missing))
        matrices = {
            name: np.asarray(payload[name], dtype=np.float64) for name in ("A", "B", "C", "D")
        }
    if any(matrix.ndim != 2 for matrix in matrices.values()):
        raise ValueError("LTI matrices A/B/C/D must all be two-dimensional")
    if not all(np.isfinite(matrix).all() for matrix in matrices.values()):
        raise ValueError("LTI matrices contain NaN or infinite values")
    A, B, C, D = (matrices[name] for name in ("A", "B", "C", "D"))
    n = A.shape[0]
    if A.shape != (n, n) or n < 2:
        raise ValueError("A must be a square matrix with at least two states")
    if B.shape[0] != n or C.shape[1] != n:
        raise ValueError("B/C dimensions do not match A")
    if D.shape != (C.shape[0], B.shape[1]):
        raise ValueError("D shape must be (n_outputs, n_inputs)")
    if not np.allclose(D, 0.0, rtol=0.0, atol=1e-12):
        raise ValueError("H2 ROM production currently requires a strictly proper system (D=0)")

    model = StateSpaceModel(A, B, C, D)
    if not model.is_stable():
        raise ValueError("ROM production requires a stable continuous-time A matrix")
    if context.component == "KrylovReducer" and B.shape[1] != 1:
        raise ValueError(
            "production Krylov currently supports one input; block-Arnoldi MIMO is not implemented"
        )
    return model, matrices, path


def execute_rom(context: NodeExecutionContext) -> NodeExecutionResult:
    import numpy as np
    import torch

    from dsnnml.domain.algorithm_definition import (
        algorithm_definition_plan,
        resolve_algorithm_parameters,
    )
    from dsnnml.models.reduction import (
        BalancedTruncationReducer,
        KrylovReducer,
    )

    parameters = resolve_algorithm_parameters(context.component, context.parameters)
    if context.runtime is None:
        raise ValueError("standalone ROM requires node runtime resources")
    workspace = context.runtime.local_workspace()
    job_id = context.runtime.run_id
    card_path = workspace / "reduction" / "card.json"
    full, matrices, source_path = _load_lti(context)
    if "component_definition" in parameters:
        if context.runtime.device != "cpu":
            raise ValueError("custom algorithm fitting requires CPU")
        algorithm_definition_plan(parameters["component_definition"], {"states": int(matrices["A"].shape[0]),
            "inputs": int(matrices["B"].shape[1]), "outputs": int(matrices["C"].shape[0])})
    order = parameters.get("order")
    if isinstance(order, bool) or not isinstance(order, int):
        raise ValueError("order must be an integer")
    if not 1 <= order < full.config.n_states:
        raise ValueError(f"order must be in 1..{full.config.n_states - 1}")

    if context.component == "KrylovReducer":
        expansion_point = float(parameters.get("expansion_point", 0.0))
        if not math.isfinite(expansion_point):
            raise ValueError("expansion_point must be finite")
        reduced, fit_report, (left, right) = KrylovReducer.reduce_with_projection(
            full,
            order=order,
            expansion_point=expansion_point,
        )
    elif context.component == "BalancedTruncationReducer":
        reduced, fit_report, (left, right) = BalancedTruncationReducer.reduce_with_projection(
            full,
            order=order,
        )
    else:
        raise ValueError(f"unsupported ROM component: {context.component}")
    if not reduced.is_stable():
        raise ValueError("reduced ROM is unstable")

    # Retain this invocation's transforms, separate from inference state buffers.
    # Their presence is not a recovery license; strict source/stop checks still apply.
    projection = {
        "contract_id": "rom-projection-v1",
        "kind": "orthogonal_arnoldi" if context.component == "KrylovReducer"
        else "balanced_petrov_galerkin",
        "left": torch.as_tensor(left, dtype=torch.float64).detach().cpu().clone(),
        "right": torch.as_tensor(right, dtype=torch.float64).detach().cpu().clone(),
    }

    frequency_min = float(parameters.get("frequency_min", 1e-3))
    frequency_max = float(parameters.get("frequency_max", 1e3))
    frequency_points = int(parameters.get("frequency_points", 128))
    if (
        not math.isfinite(frequency_min)
        or not math.isfinite(frequency_max)
        or frequency_min <= 0
        or frequency_max <= frequency_min
    ):
        raise ValueError("frequency_min/frequency_max must be finite and satisfy 0 < min < max")
    if not 16 <= frequency_points <= 4096:
        raise ValueError("frequency_points must be in 16..4096")

    omega = torch.logspace(
        math.log10(frequency_min),
        math.log10(frequency_max),
        frequency_points,
        dtype=torch.float64,
    )
    full_response = full.transfer_function(1j * omega)
    reduced_response = reduced.transfer_function(1j * omega)
    absolute_error = (full_response - reduced_response).abs()
    from dsnnml.training.metrics import scalar_r2

    denominator = torch.where(full_response.abs() == 0, 1e-8, full_response.abs())
    relative_error = absolute_error / denominator
    residual = full_response - reduced_response
    response_r2 = scalar_r2(reduced_response, full_response)
    metric_summary = {
        "r2": response_r2,
        "rmse": float(absolute_error.pow(2).mean().sqrt()),
        "mae": float(absolute_error.mean()),
        "mape": float(relative_error.mean()),
        "max_error": float(absolute_error.max()),
        "relative_l2": float(
            torch.linalg.norm(residual) / torch.linalg.norm(full_response).clamp_min(1e-12)
        ),
        "frequency_relative_error_max": float(relative_error.max()),
        "h2_relative_error": float(fit_report.h2_relative_error),
        "full_order": int(fit_report.full_order),
        "reduced_order": int(fit_report.reduced_order),
        "reduced_stable": True,
    }
    if hasattr(fit_report, "hinf_error_bound"):
        metric_summary["hinf_error_bound"] = float(fit_report.hinf_error_bound)

    bundle_dir = workspace / "bundle"
    bundle_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_path = bundle_dir / "rom.pt"
    torch.save(
        {
            "schema_version": "1.0",
            "component": context.component,
            "node_id": context.node_id,
            "execution_fingerprint": context.execution_fingerprint,
            "parameters": parameters,
            "config": vars(reduced.config),
            "state_dict": reduced.state_dict(),
            "fit_report": fit_report._asdict(),
            "projection": projection,
        },
        checkpoint_path,
    )
    matrices_path = bundle_dir / "rom_matrices.npz"
    np.savez(
        matrices_path,
        A=reduced.A.numpy(),
        B=reduced.B.numpy(),
        C=reduced.C.numpy(),
        D=reduced.D.numpy(),
    )
    report_path = bundle_dir / "report.json"
    report = {
        "schema_version": "1.0",
        "component": context.component,
        "source_artifact": context.inputs["lti_system"].to_dict(),
        "source_file": source_path.name,
        "projection": {
            "contract_id": projection["contract_id"],
            "kind": projection["kind"],
            "shape": list(projection["right"].shape),
            "checkpoint_key": "projection",
        },
        "input_shape": {name: list(matrix.shape) for name, matrix in matrices.items()},
        "parameters": parameters,
        "frequency_grid": {
            "minimum_rad_s": frequency_min,
            "maximum_rad_s": frequency_max,
            "points": frequency_points,
        },
        "fit_report": fit_report._asdict(),
        "metrics": metric_summary,
    }
    _write_json(report_path, report)
    manifest_path = bundle_dir / "manifest.json"
    manifest = {
        "schema_version": "1.0",
        "bundle_type": "state_space_rom",
        "component": context.component,
        "framework": f"PyTorch {torch.__version__}",
        "files": {
            item.name: {"sha256": _sha256(item)}
            for item in (checkpoint_path, matrices_path, report_path)
        },
    }
    _write_json(manifest_path, manifest)
    bundle_path = bundle_dir / "reduction_bundle.zip"
    temp_bundle = bundle_path.with_name(f".{bundle_path.name}.{uuid.uuid4().hex}.tmp")
    with zipfile.ZipFile(temp_bundle, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        for item in (
            manifest_path,
            checkpoint_path,
            matrices_path,
            report_path,
        ):
            archive.write(item, arcname=item.name)
    os.replace(temp_bundle, bundle_path)

    card = {
        "schema_version": "1.0",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "job_id": job_id,
        "subject_id": job_id,
        "subject_name": f"{context.component} standalone ROM",
        "architecture": context.component,
        "framework": f"PyTorch {torch.__version__}",
        "num_params": 0,
        "input_variables": ["u"] if full.config.n_inputs == 1 else [f"u_{i}" for i in range(full.config.n_inputs)],
        "output_variables": ["y"] if full.config.n_outputs == 1 else [f"y_{i}" for i in range(full.config.n_outputs)],
        "normalization": {"applied": False},
        "training": {
            "mode": "offline_model_reduction",
            "full_order": full.config.n_states,
            "reduced_order": reduced.config.n_states,
        },
        "evaluation": regression_evaluation({
            "summary": metric_summary,
            "per_variable": {},
        }),
        "physics": {"enabled": False},
        "artifacts": {
            "reduction_bundle": str(bundle_path),
            "checkpoint": str(checkpoint_path),
            "rom_matrices": str(matrices_path),
            "report": str(report_path),
            "onnx_step_model": None,
        },
        "extra": {
            "delivery_type": "offline_rom_bundle",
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
        "delivery_type": "offline_rom_bundle",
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
            "matrices": str(matrices_path),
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
