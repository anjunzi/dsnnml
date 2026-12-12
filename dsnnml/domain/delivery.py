"""Delivery capability contract for production graphs and completed runs.

The contract separates downloadable artifacts from compatibility checks.  An
ONNX model that passes an FMI-style emulator is not itself an FMU package.
"""

from __future__ import annotations

import typing as _typing
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from dsnnml.domain.execution import ExecutionShape, GraphExecutionProfile


class DeliveryCapabilityError(ValueError):
    """Raised when a production order requests an unavailable format."""


class DeliveryArtifactMissingError(RuntimeError):
    """Raised when an explicitly requested artifact was not produced."""


@dataclass(frozen=True)
class DeliveryCapability:
    execution_shape: str
    delivery_type: str
    primary_format: str
    downloadable_formats: _typing.Tuple[str, ...]
    deployable_formats: _typing.Tuple[str, ...] = ()
    readiness_checks: _typing.Tuple[str, ...] = ()
    planned_formats: _typing.Tuple[str, ...] = ()
    notes: _typing.Tuple[str, ...] = ()

    def to_dict(self) -> _typing.Dict[str, Any]:
        data = asdict(self)
        for key in (
            "downloadable_formats",
            "deployable_formats",
            "readiness_checks",
            "planned_formats",
            "notes",
        ):
            data[key] = list(data[key])
        return data

    def require(self, requested_format: str) -> str:
        normalized = str(requested_format).strip().lower()
        known = {"onnx", "fmu", "bundle"}
        if normalized not in known:
            raise DeliveryCapabilityError(
                f"unknown delivery format: {requested_format}; expected one of {sorted(known)}"
            )
        if normalized not in self.downloadable_formats:
            if normalized in self.planned_formats:
                reason = (
                    f"{normalized} packaging is planned but is not generated "
                    "by the production runner"
                )
            else:
                reason = f"{normalized} is not supported by execution shape {self.execution_shape}"
            raise DeliveryCapabilityError(reason)
        return normalized


def delivery_capability_for_profile(
    profile: GraphExecutionProfile,
) -> DeliveryCapability:
    """Return the formats that the current runner can actually deliver."""

    components = {
        node.component for node in profile.graph.nodes if node.component != "PINNConstraint"
    }
    if profile.shape is ExecutionShape.SAC_SIMULATION and any(
        "component_definition" in node.parameters or "incremental" in node.parameters for node in profile.graph.nodes
    ):
        return DeliveryCapability(
            execution_shape=profile.shape.value, delivery_type="offline_simulation_policy",
            primary_format="onnx", downloadable_formats=("onnx",), deployable_formats=("onnx",),
            notes=("Custom or candidate SAC is controlled CPU/ONNX only; no inherited FMU capability.",
                   "Deterministic Actor policy is not a full training recovery checkpoint or safety approval."),
        )
    if profile.shape is ExecutionShape.JOINT_TEMPORAL and any(
        "incremental" in node.parameters for node in profile.graph.nodes
    ):
        return DeliveryCapability(
            execution_shape=profile.shape.value, delivery_type="same_grid_temporal_predictor",
            primary_format="onnx", downloadable_formats=("onnx",), deployable_formats=("onnx",),
            notes=("Controlled CPU Joint candidate: use the dedicated candidate HTTP endpoint; raw incremental orders are rejected.",
                   "No inherited FMU capability or automatic release approval."),
        )
    if profile.shape is ExecutionShape.IMAGE_CLASSIFICATION:
        return DeliveryCapability(execution_shape=profile.shape.value, delivery_type="image_classifier",
                                  primary_format="onnx", downloadable_formats=("onnx",),
                                  notes=("Fixed local CPU classification benchmark; no production accuracy approval.",))
    if profile.shape is ExecutionShape.CNN_TEMPORAL:
        return DeliveryCapability(
            execution_shape=profile.shape.value, delivery_type="frozen_cnn_temporal_predictor",
            primary_format="onnx", downloadable_formats=("onnx",), deployable_formats=("onnx",),
            notes=("Controlled frozen CNN/LSTM CPU production; release approval remains separate.",
                   "Fixed physical history to next target vector; no recursive rollout or FMU."),
        )
    if profile.shape in {
        ExecutionShape.GRID_REGRESSION,
        ExecutionShape.JOINT_TEMPORAL,
        ExecutionShape.SAC_SIMULATION,
    }:
        from dsnnml.fmu.packaging import available

        enabled = available()
        types = {
            ExecutionShape.GRID_REGRESSION: "grid_regression_model",
            ExecutionShape.JOINT_TEMPORAL: "same_grid_temporal_predictor",
            ExecutionShape.SAC_SIMULATION: "offline_simulation_policy",
        }
        return DeliveryCapability(
            execution_shape=profile.shape.value,
            delivery_type=types[profile.shape],
            primary_format="onnx",
            downloadable_formats=("onnx", "fmu") if enabled else ("onnx",),
            deployable_formats=("onnx",),
            planned_formats=() if enabled else ("fmu",),
            notes=(
                "FMU is optional FMI 2.0 CS, stateless batch-one, width<=4096, with external Python/ONNX Runtime dependencies.",
                "Native package verification is not target simulation-tool approval or a real-time guarantee.",
            ),
        )
    if profile.shape is ExecutionShape.REDUCTION:
        delivery_type = (
            "pod_identification_bundle" if components == {"PODIdentification"} else
            "pod_projection_bundle" if components == {"PODProjection"} else
            "offline_reduction_bundle"
            if components & {"PODReducer", "DMDReducer"}
            else "offline_rom_bundle"
        )
        return DeliveryCapability(
            execution_shape=profile.shape.value,
            delivery_type=delivery_type,
            primary_format="bundle",
            downloadable_formats=("bundle",),
            notes=("Offline bundle; it is not an ONNX model or an FMU package.",),
        )

    if profile.shape is ExecutionShape.RECONSTRUCTION:
        return DeliveryCapability(
            execution_shape=profile.shape.value,
            delivery_type="spatial_reconstruction_operator",
            primary_format="onnx",
            downloadable_formats=("onnx",),
            deployable_formats=("onnx",),
            notes=(
                "Stateless RBF spatial lifting operator; each ONNX input row "
                "represents one source-grid field channel.",
            ),
        )

    if profile.shape is ExecutionShape.MODAL_COMPENSATION:
        return DeliveryCapability(
            execution_shape=profile.shape.value,
            delivery_type="modal_coefficient_compensator",
            primary_format="onnx",
            downloadable_formats=("onnx",),
            deployable_formats=("onnx",),
            notes=(
                "Stateless low-to-high POD coefficient prediction in one fixed basis; "
                "not full-field reconstruction, FMU, or a physical stability guarantee.",
            ),
        )

    if profile.shape is ExecutionShape.ANOMALY_DETECTION:
        return DeliveryCapability(
            execution_shape=profile.shape.value,
            delivery_type="offline_anomaly_detector",
            primary_format="onnx",
            downloadable_formats=("onnx",),
            deployable_formats=("onnx",),
            notes=(
                "Bidirectional fixed-window anomaly detection, not causal streaming "
                "prediction, an FMU, or a 1 ms real-time guarantee.",
                "Each input row is a complete physical-value window flattened "
                "time-major/sensor-minor; outputs are anomaly_score and is_anomaly.",
                "The score is standardized-space reconstruction MSE, not a probability.",
            ),
        )

    if profile.shape is ExecutionShape.TEMPORAL_FIELD:
        return DeliveryCapability(
            execution_shape=profile.shape.value,
            delivery_type="same_grid_temporal_predictor",
            primary_format="onnx",
            downloadable_formats=("onnx",),
            deployable_formats=("onnx",),
            notes=(
                "Observed-history one-step same-grid prediction, not recursive rollout or FMU.",
                "Input rows flatten time/point/variable; output rows flatten point/variable in C order.",
                "Recovery is conditional on the execution path and verified checkpoints; "
                "inspect training_capabilities.recovery, not delivery formats, for path-specific constraints.",
            ),
        )

    readiness_checks: _typing.Tuple[str, ...] = ()
    if profile.shape is ExecutionShape.BLACKBOX or (
        profile.shape is ExecutionShape.FIELD_SURROGATE and "FieldSurrogate" not in components
    ):
        readiness_checks = ("fmu_emulation",)
    return DeliveryCapability(
        execution_shape=profile.shape.value,
        delivery_type="realtime_model",
        primary_format="onnx",
        downloadable_formats=("onnx",),
        deployable_formats=("onnx",),
        readiness_checks=readiness_checks,
        planned_formats=("fmu",),
        notes=("FMU readiness is a compatibility check only; no .fmu package is generated.",),
    )


def validate_delivery_request(
    capability: DeliveryCapability,
    requested_format: _typing.Union[str, None],
) -> _typing.Union[str, None]:
    if requested_format is None:
        return None
    normalized = capability.require(requested_format)
    return normalized


def evaluate_run_delivery(
    capability: DeliveryCapability,
    *,
    requested_format: _typing.Union[str, None],
    model_path: _typing.Union[Path, None],
    bundle_path: Path,
    summary: _typing.Dict[str, Any],
) -> _typing.Dict[str, Any]:
    """Describe actual artifacts and enforce an explicit delivery request."""

    available_formats = []
    if model_path is not None and model_path.is_file():
        available_formats.append("onnx")
    if bundle_path.is_file():
        available_formats.append("bundle")
    if (
        bundle_path.parent.parent / "fmu/model.fmu"
    ).is_file() and "fmu" in capability.downloadable_formats:
        available_formats.append("fmu")

    readiness: _typing.Dict[str, str] = {}
    if "fmu_emulation" in capability.readiness_checks:
        if summary.get("fmu_ready") is True:
            readiness["fmu_emulation"] = "passed"
        elif summary.get("fmu_ready") is False:
            readiness["fmu_emulation"] = "not_run_or_failed"

    normalized = capability.require(requested_format) if requested_format is not None else None
    if normalized is not None and normalized not in available_formats:
        raise DeliveryArtifactMissingError(f"requested {normalized} artifact was not produced")

    result = capability.to_dict()
    result.update(
        requested_format=normalized,
        available_formats=available_formats,
        primary_artifact_ready=(capability.primary_format in available_formats),
        readiness=readiness,
    )
    return result
