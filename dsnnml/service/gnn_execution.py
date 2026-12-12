"""Graph-native execution inputs for the staged POD -> GNN -> decoder model."""

from __future__ import annotations

import math
import typing as _typing
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch

from dsnnml.domain.artifacts import ArtifactBindingSet
from dsnnml.domain.execution import GraphExecutionProfile
from dsnnml.domain.field_geometry import field_split_sizes
from dsnnml.domain.model_graph import ComponentKind
from dsnnml.domain.pod_identity import resolve_field_pod_parameters, validate_pod_identity
from dsnnml.export.torchscript import torchscript_export
from dsnnml.inference.storage_scope import ManagedStorageError, require_independent_path
from dsnnml.service.checkpoint_index import CheckpointIndex
from dsnnml.training.config import PINNTrainConfig
from dsnnml.training.fixed_field_physics import FixedFieldPhysics


@dataclass(frozen=True)
class GraphNativeFieldSnapshot:
    """Validated, row-aligned data and execution parameters from one model graph."""

    conditions: torch.Tensor
    fields: torch.Tensor
    condition_variables: _typing.List[str]
    field_variables: _typing.List[str]
    n_rings: int
    n_sectors: int
    n_vars: int
    hidden_dim: int
    n_layers: int
    dropout: float
    aggregator: str
    n_heads: int
    attn_leaky_slope: float
    epochs: int
    lr: float
    patience: int
    energy_threshold: float
    n_modes: _typing.Union[int, None]
    train_ratio: float
    val_ratio: float
    test_ratio: float
    split_seed: int
    fmu_step_ms: float
    pinn: _typing.Union[PINNTrainConfig, None]
    source_path: Path
    source_artifact_id: str
    pod_definition: _typing.Union[_typing.Dict[str, Any], None] = None


def _positive_int(parameters: _typing.Dict[str, Any], name: str, default: int) -> int:
    value = parameters.get(name, default)
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ValueError(f"{name} must be a positive integer")
    return value


def _optional_positive_int(
    parameters: _typing.Dict[str, Any],
    name: str,
) -> _typing.Union[int, None]:
    value = parameters.get(name)
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ValueError(f"{name} must be a positive integer")
    return value


def _nonnegative_int(parameters: _typing.Dict[str, Any], name: str, default: int) -> int:
    value = parameters.get(name, default)
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError(f"{name} must be a non-negative integer")
    return value


def _finite_float(
    parameters: _typing.Dict[str, Any],
    name: str,
    default: float,
    *,
    minimum: _typing.Union[float, None] = None,
    maximum: _typing.Union[float, None] = None,
    minimum_inclusive: bool = True,
) -> float:
    value = parameters.get(name, default)
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a finite number")
    result = float(value)
    if not math.isfinite(result):
        raise ValueError(f"{name} must be a finite number")
    if minimum is not None:
        invalid = result < minimum if minimum_inclusive else result <= minimum
        if invalid:
            operator = ">=" if minimum_inclusive else ">"
            raise ValueError(f"{name} must be {operator} {minimum}")
    if maximum is not None and result > maximum:
        raise ValueError(f"{name} must be <= {maximum}")
    return result


def _string_list(parameters: _typing.Dict[str, Any], name: str) -> _typing.List[str]:
    value = parameters.get(name)
    if (
        not isinstance(value, list)
        or not value
        or not all(isinstance(item, str) and item.strip() for item in value)
    ):
        raise ValueError(f"{name} must be a non-empty list of strings")
    normalized = [item.strip() for item in value]
    if len(set(normalized)) != len(normalized):
        raise ValueError(f"{name} must not contain duplicates")
    return normalized


def _field_pinn_config(
    profile: GraphExecutionProfile,
    target_node_id: str,
) -> _typing.Union[PINNTrainConfig, None]:
    constraints = [
        node
        for node in profile.graph.nodes
        if (
            node.kind is ComponentKind.PHYSICS_CONSTRAINT
            and str(node.parameters.get("target_node")) == target_node_id
        )
    ]
    if not constraints:
        return None

    equations: _typing.List[str] = []
    weights: _typing.List[float] = []
    for node in constraints:
        if node.parameters.get("weight_strategy", "fixed") != "fixed":
            raise ValueError("field constraints require fixed weight_strategy")
        raw_equations = node.parameters.get("equations", [])
        if not isinstance(raw_equations, list) or not all(
            isinstance(equation, str) and equation.strip() for equation in raw_equations
        ):
            raise ValueError(f"constraint {node.node_id} equations must be a list of strings")
        equations.extend(equation.strip() for equation in raw_equations)
        weights.append(
            _finite_float(
                node.parameters,
                "lambda_pde",
                0.1,
                minimum=0.0,
            )
        )
    if len({round(weight, 15) for weight in weights}) > 1:
        raise ValueError("field constraint nodes must use the same lambda_pde")
    unique_equations = list(dict.fromkeys(equations))
    if len(unique_equations) != len(equations):
        raise ValueError("field constraint equations must not be duplicated")
    return PINNTrainConfig(
        enabled=bool(unique_equations),
        equations=unique_equations,
        lambda_pde=weights[0],
    )


def _local_npz(
    artifact_bindings: ArtifactBindingSet,
    pod_node_id: str,
    network_node_id: str,
) -> _typing.Tuple[Path, str]:
    pod_inputs = artifact_bindings.for_node(pod_node_id)
    network_inputs = artifact_bindings.for_node(network_node_id)
    if set(pod_inputs) != {"snapshots"}:
        raise ValueError("PODReducer requires exactly one snapshots input")
    if set(network_inputs) != {"conditions"}:
        raise ValueError("GNNTopologyModel requires exactly one conditions input")

    snapshots_ref = pod_inputs["snapshots"]
    conditions_ref = network_inputs["conditions"]
    accepted_formats = {"npz", "application/x-npz", "application/npz"}
    for label, artifact in (
        ("snapshots", snapshots_ref),
        ("conditions", conditions_ref),
    ):
        if artifact.format and artifact.format.lower() not in accepted_formats:
            raise ValueError(f"{label} artifact format must be npz")

    snapshots_path = snapshots_ref.local_path()
    conditions_path = conditions_ref.local_path()
    if snapshots_path is None or conditions_path is None:
        raise ValueError("algorithm runtime cannot materialize remote field training artifacts")
    if not snapshots_path.is_file() or snapshots_path.suffix.lower() != ".npz":
        raise ValueError("field training artifact must be an NPZ file")
    if snapshots_path.resolve() != conditions_path.resolve():
        raise ValueError(
            "pod.snapshots and network.conditions must reference the same NPZ "
            "artifact to guarantee row alignment"
        )
    return snapshots_path, snapshots_ref.artifact_id


def build_graph_native_field_snapshot(
    profile: GraphExecutionProfile,
    artifact_bindings: ArtifactBindingSet,
) -> GraphNativeFieldSnapshot:
    """Load and validate a complete explicit field-surrogate graph contract."""
    if not profile.graph_native_explicit_field:
        raise ValueError("explicit field-surrogate graph-native contract is incomplete")

    pod = next(node for node in profile.graph.nodes if node.component == "PODReducer")
    network = next(node for node in profile.graph.nodes if node.component == "GNNTopologyModel")
    pod_parameters = resolve_field_pod_parameters(pod.parameters)
    from dsnnml.domain.gnn_architecture import gnn_defaults, resolve_gnn_parameters

    parameters = resolve_gnn_parameters(network.parameters)
    defaults = gnn_defaults()
    source_path, artifact_id = _local_npz(
        artifact_bindings,
        pod.node_id,
        network.node_id,
    )

    try:
        with np.load(source_path, allow_pickle=False) as payload:
            if "conditions" not in payload or "fields" not in payload:
                raise ValueError("field training NPZ must contain conditions and fields arrays")
            conditions_np = np.asarray(payload["conditions"])
            fields_np = np.asarray(payload["fields"])
    except (OSError, ValueError) as exc:
        if isinstance(exc, ValueError) and str(exc).startswith("field training NPZ"):
            raise
        raise ValueError(f"cannot read field training NPZ: {exc}") from exc

    if conditions_np.ndim != 2 or fields_np.ndim != 2:
        raise ValueError("conditions and fields must both be two-dimensional")
    if conditions_np.shape[0] != fields_np.shape[0]:
        raise ValueError("conditions and fields must have the same row count")
    if conditions_np.shape[0] < 4:
        raise ValueError("field training data requires at least four rows")
    if not np.issubdtype(conditions_np.dtype, np.number) or not np.issubdtype(
        fields_np.dtype,
        np.number,
    ):
        raise ValueError("conditions and fields must be numeric arrays")
    if np.iscomplexobj(conditions_np) or np.iscomplexobj(fields_np):
        raise ValueError("conditions and fields must be real-valued arrays")
    if not np.isfinite(conditions_np).all() or not np.isfinite(fields_np).all():
        raise ValueError("conditions and fields must contain only finite values")

    condition_variables = _string_list(parameters, "condition_variables")
    field_variables = _string_list(parameters, "field_variables")
    if conditions_np.shape[1] != len(condition_variables):
        raise ValueError("conditions column count must match condition_variables")

    n_rings = _positive_int(parameters, "n_rings", defaults["n_rings"])
    n_sectors = _positive_int(parameters, "n_sectors", defaults["n_sectors"])
    n_vars = _positive_int(parameters, "n_vars", len(field_variables))
    if n_vars != len(field_variables):
        raise ValueError("n_vars must match the number of field_variables")
    expected_field_dim = n_rings * n_sectors * n_vars
    if fields_np.shape[1] != expected_field_dim:
        raise ValueError("fields column count must equal n_rings * n_sectors * n_vars")
    aggregator = str(parameters.get("aggregator", defaults["aggregator"]))
    if aggregator not in {"sage", "gat"}:
        raise ValueError("aggregator must be sage or gat")
    hidden_dim = _positive_int(parameters, "hidden_dim", defaults["hidden_dim"])
    n_heads = _positive_int(parameters, "n_heads", defaults["n_heads"])
    if aggregator == "gat" and hidden_dim % n_heads:
        raise ValueError("hidden_dim must be divisible by n_heads for gat")

    train_ratio = _finite_float(
        parameters,
        "train_ratio",
        0.7,
        minimum=0.0,
        maximum=1.0,
        minimum_inclusive=False,
    )
    val_ratio = _finite_float(
        parameters,
        "val_ratio",
        0.15,
        minimum=0.0,
        maximum=1.0,
        minimum_inclusive=False,
    )
    test_ratio = _finite_float(
        parameters,
        "test_ratio",
        0.15,
        minimum=0.0,
        maximum=1.0,
        minimum_inclusive=False,
    )
    if not math.isclose(
        train_ratio + val_ratio + test_ratio,
        1.0,
        rel_tol=0.0,
        abs_tol=1e-9,
    ):
        raise ValueError("train_ratio + val_ratio + test_ratio must sum to 1")

    row_count = conditions_np.shape[0]
    n_train, n_val, n_test = field_split_sizes(row_count, train_ratio, val_ratio)
    if n_train < 2 or n_val < 1 or n_test < 1:
        raise ValueError(
            "field training split requires at least 2 train, 1 validation, and 1 holdout rows"
        )

    pinn = _field_pinn_config(profile, network.node_id)
    if pinn is not None and pinn.enabled and n_vars != 1:
        raise ValueError("field physics constraints currently require exactly one field variable")
    if pinn is not None and pinn.enabled and pinn.lambda_pde > 0:
        FixedFieldPhysics(
            {"enabled": True, "equations": pinn.equations, "lambda_pde": pinn.lambda_pde},
            n_rings=n_rings, n_sectors=n_sectors, n_vars=n_vars,
        )

    return GraphNativeFieldSnapshot(
        conditions=torch.from_numpy(np.ascontiguousarray(conditions_np, dtype=np.float32)),
        fields=torch.from_numpy(np.ascontiguousarray(fields_np, dtype=np.float32)),
        condition_variables=condition_variables,
        field_variables=field_variables,
        n_rings=n_rings,
        n_sectors=n_sectors,
        n_vars=n_vars,
        hidden_dim=hidden_dim,
        n_layers=_positive_int(parameters, "n_layers", defaults["n_layers"]),
        dropout=_finite_float(
            parameters,
            "dropout",
            defaults["dropout"],
            minimum=0.0,
            maximum=1.0,
        ),
        aggregator=aggregator,
        n_heads=n_heads,
        attn_leaky_slope=_finite_float(
            parameters,
            "attn_leaky_slope",
            defaults["attn_leaky_slope"],
            minimum=0.0,
            minimum_inclusive=False,
        ),
        epochs=_positive_int(parameters, "epochs", 400),
        lr=_finite_float(
            parameters,
            "lr",
            5e-3,
            minimum=0.0,
            minimum_inclusive=False,
        ),
        patience=_positive_int(parameters, "early_stopping_patience", 40),
        energy_threshold=_finite_float(
            pod_parameters,
            "energy_threshold",
            0.99,
            minimum=0.0,
            maximum=1.0,
            minimum_inclusive=False,
        ),
        n_modes=_optional_positive_int(pod_parameters, "n_modes"),
        train_ratio=train_ratio,
        val_ratio=val_ratio,
        test_ratio=test_ratio,
        split_seed=_nonnegative_int(parameters, "split_seed", 42),
        fmu_step_ms=_finite_float(
            parameters,
            "fmu_step_ms",
            1.0,
            minimum=0.0,
            minimum_inclusive=False,
        ),
        pinn=pinn,
        source_path=source_path,
        source_artifact_id=artifact_id,
        pod_definition=pod_parameters.get("component_definition"),
    )


def execute_pod_component(context):
    """Dispatch POD by production shape inside a spawn-safe worker."""
    if context.runtime is not None and "gnn_candidate" in context.runtime.metadata:
        from dsnnml.service.gnn_candidate_stages import execute_candidate_pod

        return execute_candidate_pod(context)
    runtime = context.runtime
    execution_shape = "" if runtime is None else str(runtime.metadata.get("execution_shape") or "")
    if execution_shape == "graph_native_explicit_field":
        return execute_graph_field_pod(context)
    if execution_shape == "same_grid_temporal_v1":
        from dsnnml.service.temporal_field_execution import execute_temporal_node

        return execute_temporal_node(context)

    from dsnnml.service.reduction_execution import execute_reduction

    return execute_reduction(context)


def execute_graph_field_pod(context):
    """Fit the explicit field graph POD stage from ArtifactRef-only inputs."""
    import hashlib

    from dsnnml.domain.artifacts import ArtifactRef
    from dsnnml.models.reduction import PODReducer
    from dsnnml.service.node_runner import NodeExecutionResult

    runtime = context.runtime
    if runtime is None:
        raise ValueError("graph field POD requires node runtime resources")
    metadata = runtime.metadata
    if metadata.get("execution_shape") != "graph_native_explicit_field":
        raise ValueError("graph field POD execution shape is invalid")

    field_variables = metadata.get("field_variables")
    if (
        not isinstance(field_variables, list)
        or not field_variables
        or not all(isinstance(item, str) and item.strip() for item in field_variables)
    ):
        raise ValueError("graph field POD field_variables must be non-empty strings")
    normalized_field_variables = [item.strip() for item in field_variables]
    if len(set(normalized_field_variables)) != len(normalized_field_variables):
        raise ValueError("graph field POD field_variables must not contain duplicates")
    split_seed = metadata.get("split_seed")
    train_rows = metadata.get("train_rows")
    if isinstance(split_seed, bool) or not isinstance(split_seed, int) or split_seed < 0:
        raise ValueError("graph field POD split_seed must be a non-negative integer")
    if isinstance(train_rows, bool) or not isinstance(train_rows, int) or train_rows < 2:
        raise ValueError("graph field POD train_rows must be at least two")
    pod_n_modes = metadata.get("pod_n_modes")
    if pod_n_modes is not None and (
        isinstance(pod_n_modes, bool) or not isinstance(pod_n_modes, int) or pod_n_modes < 1
    ):
        raise ValueError("graph field POD pod_n_modes must be a positive integer or null")
    raw_energy_threshold = metadata.get("pod_energy_threshold", 0.99)
    if isinstance(raw_energy_threshold, bool) or not isinstance(raw_energy_threshold, (int, float)):
        raise ValueError("graph field POD energy threshold must be numeric")
    energy_threshold = float(raw_energy_threshold)
    if not math.isfinite(energy_threshold) or not 0.0 < energy_threshold <= 1.0:
        raise ValueError("graph field POD energy threshold must be in (0, 1]")
    resolved = resolve_field_pod_parameters(context.parameters)
    definition = resolved.get("component_definition")
    if definition != metadata.get("pod_component_definition"):
        raise ValueError("POD node definition differs from runtime identity")
    if definition is not None:
        if str(runtime.device) != "cpu":
            raise ValueError("derived field POD requires CPU")
        if resolved["n_modes"] != pod_n_modes or resolved["energy_threshold"] != energy_threshold:
            raise ValueError("POD runtime configuration differs from definition")

    source = context.inputs.get("snapshots")
    if source is None or set(context.inputs) != {"snapshots"}:
        raise ValueError("graph field POD requires exactly one snapshots input")
    if source.format.lower() not in {"npz", "application/x-npz", "application/npz"}:
        raise ValueError("graph field POD snapshots artifact format must be npz")
    source_path = source.local_path()
    if source_path is None or not source_path.is_file() or source_path.suffix.lower() != ".npz":
        raise ValueError("graph field POD snapshots must be a local NPZ file")

    try:
        with np.load(source_path, allow_pickle=False) as loaded:
            if "fields" not in loaded:
                raise ValueError("field training NPZ must contain fields array")
            fields_np = np.asarray(loaded["fields"])
    except (OSError, ValueError) as exc:
        if isinstance(exc, ValueError) and str(exc).startswith("field training NPZ"):
            raise
        raise ValueError(f"cannot read field training NPZ: {exc}") from exc
    if fields_np.ndim != 2 or fields_np.shape[0] < 4:
        raise ValueError("field training fields must be two-dimensional with at least four rows")
    if not np.issubdtype(fields_np.dtype, np.number) or np.iscomplexobj(fields_np):
        raise ValueError("field training fields must be real numeric values")
    if not np.isfinite(fields_np).all():
        raise ValueError("field training fields must contain only finite values")
    if train_rows > fields_np.shape[0] - 2:
        raise ValueError("graph field POD split must retain validation and holdout rows")
    if definition is not None:
        from dsnnml.domain.algorithm_definition import algorithm_definition_plan

        algorithm_definition_plan(definition, {"samples": train_rows, "features": fields_np.shape[1]})

    token = context.cancellation_token
    if token is not None:
        token.raise_if_requested("graph_field_pod_start")
    generator = torch.Generator().manual_seed(split_seed)
    order = torch.randperm(fields_np.shape[0], generator=generator)
    fields = torch.from_numpy(np.ascontiguousarray(fields_np, dtype=np.float32))
    training_fields = fields[order[:train_rows]]
    reducer, report = PODReducer.fit(
        training_fields,
        n_modes=pod_n_modes,
        energy_threshold=energy_threshold,
        field_variables=normalized_field_variables,
    )
    if token is not None:
        token.raise_if_requested("graph_field_pod_complete")

    checkpoint_path = runtime.workspace_path(f"checkpoints/{context.node_id}-pod.pt")
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    checkpoint_payload = {
            "schema_version": "1.0",
            "component": context.component,
            "node_id": context.node_id,
            "config": vars(reducer.config),
            "state_dict": reducer.state_dict(),
            "fit_report": report._asdict(),
            **({"component_definition": definition} if definition is not None else {}),
        }
    validate_pod_identity(checkpoint_payload, expected_definition=definition)
    torch.save(checkpoint_payload, checkpoint_path)
    checkpoint_digest = hashlib.sha256()
    with checkpoint_path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            checkpoint_digest.update(chunk)
    digest = checkpoint_digest.hexdigest()
    output_artifacts = {}
    if "coefficients" in context.envelope.output_ports:
        output_artifacts = {
            "coefficients": ArtifactRef.from_local_file(
                f"{context.envelope.graph_id}:{context.node_id}:coefficients",
                checkpoint_path,
                kind="stage_output",
                format="application/x-pytorch",
                metadata={
                    "component": context.component,
                    "node_id": context.node_id,
                    "port": "coefficients",
                },
            )
        }
    return NodeExecutionResult(
        metrics={
            "energy_captured": float(report.energy_captured),
            "n_modes": report.n_modes,
        },
        artifacts={"checkpoint": str(checkpoint_path)},
        output_artifacts=output_artifacts,
        outputs={
            "stage_state": {
                "schema_version": "1.0",
                "component": context.component,
                "execution_fingerprint": context.execution_fingerprint,
                "checkpoint_sha256": digest,
                "fit_report": report._asdict(),
            }
        },
    )


def execute_graph_field_gnn(context):
    """Train a graph-native GNN from NPZ and the upstream POD artifact."""
    if context.runtime is not None and "gnn_candidate" in context.runtime.metadata:
        from dsnnml.service.gnn_candidate_stages import execute_candidate_gnn

        return execute_candidate_gnn(context)
    import hashlib

    from dsnnml.domain.artifacts import ArtifactRef
    from dsnnml.models.gnn_topology import GNNTopologyConfig, GNNTopologyModel
    from dsnnml.models.reduction import PODFitReport, PODReducer, PODReducerConfig
    from dsnnml.service.gnn_snapshot import gnn_dataset_fingerprint, save_gnn_snapshot
    from dsnnml.service.node_runner import NodeExecutionResult
    from dsnnml.training.constraint_registry import build_field_constraints
    from dsnnml.training.logger import TrainingLogger
    from dsnnml.training.metrics import compute_metrics
    from dsnnml.training.resume_checkpoint import RunCheckpointStore

    runtime = context.runtime
    if runtime is None:
        raise ValueError("graph field GNN requires node runtime resources")
    metadata = runtime.metadata
    if metadata.get("execution_shape") != "graph_native_explicit_field":
        raise ValueError("graph field GNN execution shape is invalid")

    condition_variables = _runtime_string_list(metadata, "condition_variables")
    field_variables = _runtime_string_list(metadata, "field_variables")
    n_rings = _runtime_positive_int(metadata, "n_rings")
    n_sectors = _runtime_positive_int(metadata, "n_sectors")
    train_rows = _runtime_positive_int(metadata, "train_rows")
    validation_rows = _runtime_positive_int(metadata, "validation_rows")
    split_seed = _runtime_nonnegative_int(metadata, "split_seed")
    epochs = _runtime_positive_int(metadata, "epochs")
    patience = _runtime_positive_int(metadata, "patience")
    lr = _runtime_positive_float(metadata, "lr")
    parameters = metadata.get("gnn_parameters")
    if not isinstance(parameters, dict):
        raise ValueError("graph field GNN parameters must be an object")

    inputs = context.inputs
    if set(inputs) != {"conditions", "coefficients"}:
        raise ValueError("graph field GNN requires conditions and coefficients inputs")
    source = inputs["conditions"]
    if source.format.lower() not in {"npz", "application/x-npz", "application/npz"}:
        raise ValueError("graph field GNN conditions artifact format must be npz")
    source_path = source.local_path()
    if source_path is None or not source_path.is_file() or source_path.suffix.lower() != ".npz":
        raise ValueError("graph field GNN conditions must be a local NPZ file")
    try:
        with np.load(source_path, allow_pickle=False) as loaded:
            if "conditions" not in loaded or "fields" not in loaded:
                raise ValueError("field training NPZ must contain conditions and fields arrays")
            conditions_np = np.asarray(loaded["conditions"])
            fields_np = np.asarray(loaded["fields"])
    except (OSError, ValueError) as exc:
        if isinstance(exc, ValueError) and str(exc).startswith("field training NPZ"):
            raise
        raise ValueError(f"cannot read field training NPZ: {exc}") from exc
    _validate_runtime_field_arrays(
        conditions_np,
        fields_np,
        condition_variables=condition_variables,
        field_variables=field_variables,
        n_rings=n_rings,
        n_sectors=n_sectors,
    )
    if train_rows + validation_rows >= conditions_np.shape[0]:
        raise ValueError("graph field GNN split must retain holdout rows")

    pod_artifact = inputs["coefficients"]
    if pod_artifact.kind != "stage_output" or (
        pod_artifact.format.lower() != "application/x-pytorch"
    ):
        raise ValueError("graph field GNN coefficients must be a PyTorch stage output")
    pod_path = pod_artifact.local_path()
    if pod_path is None or not pod_path.is_file():
        raise ValueError("graph field GNN POD checkpoint is not materialized")
    pod_payload = torch.load(pod_path, map_location=runtime.device, weights_only=True)
    if not isinstance(pod_payload, dict):
        raise ValueError("graph field GNN POD checkpoint must be an object")
    if pod_payload.get("schema_version") != "1.0" or (pod_payload.get("component") != "PODReducer"):
        raise ValueError("graph field GNN POD checkpoint identity is invalid")
    validate_pod_identity(pod_payload, expected_definition=metadata.get("pod_component_definition"))
    pod_config = pod_payload.get("config")
    pod_state = pod_payload.get("state_dict")
    pod_report = pod_payload.get("fit_report")
    if not all(isinstance(item, dict) for item in (pod_config, pod_state, pod_report)):
        raise ValueError("graph field GNN POD checkpoint fields are incomplete")
    reducer = PODReducer(PODReducerConfig(**pod_config)).to(runtime.device)
    reducer.load_state_dict(pod_state)
    report = PODFitReport(**pod_report)

    generator = torch.Generator().manual_seed(split_seed)
    order = torch.randperm(conditions_np.shape[0], generator=generator)
    train_index = order[:train_rows]
    validation_index = order[train_rows : train_rows + validation_rows]
    conditions = torch.from_numpy(np.ascontiguousarray(conditions_np, dtype=np.float32))
    fields = torch.from_numpy(np.ascontiguousarray(fields_np, dtype=np.float32))
    dataset_fingerprint = gnn_dataset_fingerprint(
        conditions.numpy(), fields.numpy(), train_index.numpy(), validation_index.numpy(),
        order[train_rows + validation_rows:].numpy(),
        check=lambda: context.cancellation_token.raise_if_requested("gnn_dataset_fingerprint")
        if context.cancellation_token is not None else None,
    )
    c_train = conditions[train_index].to(runtime.device)
    c_validation = conditions[validation_index].to(runtime.device)
    f_train = fields[train_index].to(runtime.device)
    f_validation = fields[validation_index].to(runtime.device)
    with torch.no_grad():
        coeff_train = reducer.encode(f_train).detach()
        coeff_validation = reducer.encode(f_validation).detach()

    config = GNNTopologyConfig(
        n_rings=n_rings,
        n_sectors=n_sectors,
        cond_dim=len(condition_variables),
        pod_modes=report.n_modes,
        n_vars=_runtime_positive_int(parameters, "n_vars"),
        field_dim=report.field_dim,
        input_variables=condition_variables,
        output_variables=field_variables,
        hidden_dim=_runtime_positive_int(parameters, "hidden_dim"),
        n_layers=_runtime_positive_int(parameters, "n_layers"),
        dropout=_runtime_bounded_float(parameters, "dropout", 0.0, 1.0),
        aggregator=str(parameters.get("aggregator") or ""),
        n_heads=_runtime_positive_int(parameters, "n_heads"),
        attn_leaky_slope=_runtime_positive_float(parameters, "attn_leaky_slope"),
    )
    if config.aggregator not in {"sage", "gat"}:
        raise ValueError("graph field GNN aggregator must be sage or gat")
    if "component_definition" in context.parameters:
        from dsnnml.models.gnn_designed import bind_gnn_definition

        if torch.device(runtime.device).type != "cpu":
            raise ValueError("custom GNN first version requires CPU")
        bind_gnn_definition(config, context.parameters["component_definition"])
    gnn = GNNTopologyModel(config).attach_pod(reducer).to(runtime.device)

    raw_pinn = metadata.get("pinn")
    pinn = None
    if raw_pinn is not None:
        if not isinstance(raw_pinn, dict):
            raise ValueError("graph field GNN pinn metadata must be an object")
        pinn = PINNTrainConfig(
            enabled=bool(raw_pinn.get("enabled")),
            equations=_runtime_string_list(raw_pinn, "equations", allow_empty=True),
            lambda_pde=_runtime_nonnegative_float(raw_pinn, "lambda_pde"),
        )
    constraint_bundle = build_field_constraints(
        pinn,
        n_rings=n_rings,
        n_sectors=n_sectors,
        device=runtime.device,
    )
    lam_phys = constraint_bundle.weight
    physics_rules = None
    if pinn is not None and pinn.enabled and pinn.lambda_pde > 0:
        physics_rules = FixedFieldPhysics(
            {"enabled": True, "equations": pinn.equations, "lambda_pde": pinn.lambda_pde},
            n_rings=n_rings, n_sectors=n_sectors, n_vars=config.n_vars,
        )
    physics_contract = physics_rules.manifest if physics_rules is not None else None

    def build_optimizer():
        optimizer = torch.optim.Adam(gnn.parameters(), lr=lr)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer,
            T_max=epochs,
        )
        return optimizer, scheduler

    optimizer, scheduler = build_optimizer()
    exact_cpu = torch.device(runtime.device).type == "cpu"
    epoch_contract = {"model_config": vars(gnn.config), "dataset_fingerprint": dataset_fingerprint,
                      "physics_contract": physics_contract,
                      "training_parameters": {"epochs": epochs, "lr": lr, "patience": patience}}
    loss_fn = torch.nn.MSELoss()
    best_val, best_epoch, best_state = float("inf"), 0, None
    history = []
    first_loss = None
    resumed_from_epoch = 0
    resume_status = "not_requested"
    resume_source_run_id = str(metadata.get("resume_source_run_id") or "")
    resume_source = None
    if resume_source_run_id:
        resume_source = runtime.sibling_workspace(resume_source_run_id)
    progress_root = runtime.workspace_path("checkpoints/in_progress")
    require_independent_path(progress_root)
    resume_store = RunCheckpointStore(
        progress_root,
        component=context.component,
        node_id=context.node_id,
        execution_fingerprint=context.execution_fingerprint,
        run_id=runtime.run_id,
        checkpoint_index=None if exact_cpu else CheckpointIndex(runtime.local_workspace().parent),
        write_guard=require_independent_path,
        read_guard=require_independent_path,
    )
    if exact_cpu and (resume_store.manifest_path.exists() or resume_store.manifest_path.is_symlink()):
        resume_source = runtime.local_workspace()
        resume_source_run_id = runtime.run_id
    restore = resume_store.restore(
        (resume_source / "checkpoints" / "in_progress" if resume_source is not None else None),
        source_job_id=resume_source_run_id,
    )
    resume_payload = restore.payload
    resume_status = restore.status
    resume_source_run_id = restore.source_job_id
    if exact_cpu and resume_payload is None and resume_source is not None:
        raise ValueError("ordinary GNN required resume rejected: " + resume_status)
    if exact_cpu and resume_payload is not None:
        from dsnnml.training.gnn_epoch_state import validate

        state = resume_payload.get("ordinary_state")
        if not isinstance(state, dict) or state.get("completed_epoch") != resume_payload.get("completed_epoch"):
            raise ValueError("ordinary GNN epoch envelope mismatch")
        validate(state, gnn, optimizer, contract=epoch_contract,
                 check=lambda point: context.cancellation_token.raise_if_requested(point) if context.cancellation_token else None)
        resume_payload = state
    if resume_payload is not None:
        initial_state = {key: value.detach().clone() for key, value in gnn.state_dict().items()}
        try:
            if not exact_cpu and resume_payload.get("dataset_fingerprint") != dataset_fingerprint:
                raise ValueError("GNN recovery data or split identity changed")
            if not exact_cpu and resume_payload.get("physics_contract") != physics_contract:
                raise ValueError("GNN recovery physics rules changed or are missing")
            completed_epoch = int(resume_payload["completed_epoch"])
            restored_history = resume_payload["history"]
            if (
                completed_epoch < 1
                or completed_epoch > epochs
                or not isinstance(restored_history, list)
                or len(restored_history) != completed_epoch
            ):
                raise ValueError("invalid epoch/history")
            gnn.load_state_dict(resume_payload["model_state_dict"])
            optimizer.load_state_dict(resume_payload["optimizer_state_dict"])
            scheduler.load_state_dict(resume_payload["scheduler_state_dict"])
            history = [dict(item) for item in restored_history]
            best_val = float(resume_payload["best_val_loss"])
            best_epoch = int(resume_payload["best_epoch"])
            best_state = resume_payload["best_state_dict"]
            if not isinstance(best_state, dict):
                raise ValueError("best state missing")
            raw_first_loss = resume_payload.get("first_loss")
            first_loss = float(raw_first_loss) if raw_first_loss is not None else None
            resumed_from_epoch = completed_epoch
            if exact_cpu:
                torch.set_rng_state(resume_payload["torch_rng_state"])
                if getattr(optimizer.step, "_wrapped_by_lr_sched", False):
                    optimizer._opt_called = True
        except (KeyError, TypeError, ValueError, RuntimeError):
            if exact_cpu:
                raise
            gnn.load_state_dict(initial_state)
            optimizer, scheduler = build_optimizer()
            best_val, best_epoch, best_state = float("inf"), 0, None
            history = []
            first_loss = None
            resume_status = "checkpoint_state_invalid"

    def field_r2():
        gnn.eval()
        with torch.no_grad():
            reconstructed = gnn.reconstruct(c_validation)
        return compute_metrics(
            reconstructed.reshape(-1, 1).cpu(),
            f_validation.reshape(-1, 1).cpu(),
            ["distortion_field"],
        ).r2

    event_path = runtime.workspace_path("events.jsonl")
    token = context.cancellation_token
    with TrainingLogger(
        event_path,
        job_id=str(metadata.get("job_id") or runtime.run_id),
        subject_id=str(metadata.get("subject_id") or context.envelope.graph_id),
        context={
            "stage_id": context.stage_id,
            "node_id": context.node_id,
            "component": context.component,
        },
    ) as event_log:
        event_log.run_start(
            epochs=epochs,
            lr=lr,
            device=runtime.device,
            num_params=sum(parameter.numel() for parameter in gnn.parameters()),
            output_variables=field_variables,
            model="GNNTopologyModel" + ("+PINN" if constraint_bundle.enabled else ""),
            pod_modes=report.n_modes,
            pod_energy=report.energy_captured,
            pinn_enabled=constraint_bundle.enabled,
            pinn_lambda=lam_phys,
            pinn_equations=(constraint_bundle.equations if constraint_bundle.enabled else []),
            constraint_warnings=constraint_bundle.warnings,
            resumed_from_epoch=resumed_from_epoch,
            resume_status=resume_status,
            resume_source_job_id=(resume_source_run_id if resumed_from_epoch else ""),
        )
        epoch = resumed_from_epoch
        finished = exact_cpu and resumed_from_epoch and resumed_from_epoch - best_epoch >= patience
        if exact_cpu and resumed_from_epoch:
            # Own the validated progress before any subsequent delivery failure.
            resume_store.save({"ordinary_state": resume_payload}, completed_epoch=resumed_from_epoch)
        for epoch in range(resumed_from_epoch + 1, (resumed_from_epoch if finished else epochs) + 1):
            if token is not None:
                token.raise_if_requested("gnn_epoch_start")
            gnn.train()
            optimizer.zero_grad()
            data_loss = loss_fn(gnn(c_train), coeff_train)
            if constraint_bundle.enabled:
                predicted_fields = gnn.reconstruct(c_train)
                # Ordinary training retains its existing second forward. Canonical
                # CPU operators are now shared with candidates and saved explicitly.
                physics_loss = predicted_fields.new_zeros(())
                for part in predicted_fields.split(1024):
                    if token is not None:
                        token.raise_if_requested("gnn_physics_batch")
                    physics_loss = physics_loss + physics_rules.loss(part).unweighted * (len(part) / len(predicted_fields))
                loss = data_loss + lam_phys * physics_loss
            else:
                physics_loss = None
                loss = data_loss
            loss.backward()
            optimizer.step()
            scheduler.step()
            if first_loss is None:
                first_loss = data_loss.item()
            gnn.eval()
            with torch.no_grad():
                validation_loss = loss_fn(gnn(c_validation), coeff_validation).item()
            record = {
                "epoch": epoch,
                "train_loss": data_loss.item(),
                "val_loss": validation_loss,
                "val_r2": field_r2(),
                "lr": optimizer.param_groups[0]["lr"],
            }
            if physics_loss is not None:
                record["phys_residual"] = float(physics_loss.item())
            history.append(record)
            event_log.epoch(record)
            if token is not None:
                token.raise_if_requested("gnn_epoch_end")
            if validation_loss < best_val - 1e-9:
                best_val, best_epoch = validation_loss, epoch
                best_state = {
                    key: value.detach().clone() for key, value in gnn.state_dict().items()
                }
            try:
                if exact_cpu:
                    from dsnnml.training.gnn_epoch_state import capture

                    progress_payload = {"ordinary_state": capture(
                        gnn, optimizer, scheduler, contract=epoch_contract, completed_epoch=epoch, history=history,
                        best_epoch=best_epoch, best_val_loss=best_val, best_state_dict=best_state, first_loss=first_loss)}
                else:
                    progress_payload = {
                        "total_epochs": epochs,
                        "model_state_dict": gnn.state_dict(),
                        "dataset_fingerprint": dataset_fingerprint,
                        "physics_contract": physics_contract,
                        "optimizer_state_dict": optimizer.state_dict(),
                        "scheduler_state_dict": scheduler.state_dict(),
                        "history": history,
                        "best_val_loss": best_val,
                        "best_epoch": best_epoch,
                        "best_state_dict": best_state,
                        "first_loss": first_loss,
                    }
                resume_store.save(progress_payload, completed_epoch=epoch)
            except ManagedStorageError:
                raise
            except (OSError, RuntimeError, ValueError):
                if exact_cpu:
                    raise
                pass
            if epoch - best_epoch >= patience:
                break
        if best_state is not None:
            gnn.load_state_dict(best_state)
        event_log.run_end(
            best_epoch=best_epoch,
            best_val_loss=best_val,
            stopped_early=(epoch < epochs),
            resumed_from_epoch=resumed_from_epoch,
        )

    last_loss = history[-1]["train_loss"] if history else 1.0
    coefficient_reduction = first_loss / max(last_loss, 1e-12) if first_loss else 1.0
    checkpoint_path = runtime.workspace_path(f"checkpoints/{context.node_id}-gnn.pt")
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    checkpoint_payload = {
        "schema_version": "2.0",
        "component": context.component,
        "node_id": context.node_id,
        "config": vars(gnn.config),
        "dataset_fingerprint": dataset_fingerprint,
        "physics_contract": physics_contract,
        "state_dict": gnn.state_dict(),
        "best_epoch": best_epoch,
        "best_val_loss": float(best_val),
        "history": history,
        "coeff_mse_reduction": coefficient_reduction,
        "resumed_from_epoch": resumed_from_epoch,
        "resume_status": resume_status,
        "resume_source_job_id": (resume_source_run_id if resumed_from_epoch else ""),
        "pod": pod_payload,
    }
    torch.save(checkpoint_payload, checkpoint_path)
    native_path = runtime.workspace_path("gnn/gnn_field.pt")
    save_gnn_snapshot(
        native_path, gnn, pod_payload, dataset_fingerprint,
        {"enabled": constraint_bundle.enabled, "equations": list(constraint_bundle.equations),
         "lambda_pde": float(constraint_bundle.weight)},
        physics_contract=physics_contract,
        check=lambda: token.raise_if_requested("gnn_native_snapshot") if token is not None else None,
    )
    if not exact_cpu:
        resume_store.clear()
    checkpoint_digest = hashlib.sha256()
    with checkpoint_path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            checkpoint_digest.update(chunk)
    digest = checkpoint_digest.hexdigest()
    output_artifacts = {}
    if "predicted_coefficients" in context.envelope.output_ports:
        output_artifacts = {
            "predicted_coefficients": ArtifactRef.from_local_file(
                f"{context.envelope.graph_id}:{context.node_id}:predicted_coefficients",
                checkpoint_path,
                kind="stage_output",
                format="application/x-pytorch",
                version="2.0",
                metadata={
                    "component": context.component,
                    "node_id": context.node_id,
                    "port": "predicted_coefficients",
                },
            )
        }
    return NodeExecutionResult(
        metrics={
            "best_epoch": best_epoch,
            "best_val_loss": float(best_val),
        },
        artifacts={"checkpoint": str(checkpoint_path), "native_snapshot": str(native_path)},
        output_artifacts=output_artifacts,
        outputs={
            "stage_state": {
                "schema_version": "1.0",
                "component": context.component,
                "execution_fingerprint": context.execution_fingerprint,
                "checkpoint_sha256": digest,
                "native_snapshot_schema": "1.0",
                "dataset_fingerprint": dataset_fingerprint,
                "best_epoch": best_epoch,
                "best_val_loss": float(best_val),
                "history": history,
                "coeff_mse_reduction": coefficient_reduction,
                "resumed_from_epoch": resumed_from_epoch,
                "resume_status": resume_status,
                "resume_source_job_id": (resume_source_run_id if resumed_from_epoch else ""),
            }
        },
    )


def execute_graph_field_decoder(context):
    """Evaluate and deliver a graph-native field model from its GNN artifact."""
    if context.runtime is not None and "gnn_candidate" in context.runtime.metadata:
        from dsnnml.service.gnn_candidate_stages import execute_candidate_decoder

        return execute_candidate_decoder(context)
    if (
        context.runtime is not None
        and context.runtime.metadata.get("execution_shape") == "same_grid_temporal_v1"
    ):
        from dsnnml.service.temporal_field_execution import execute_temporal_node

        return execute_temporal_node(context)
    from types import SimpleNamespace

    from dsnnml.domain.artifacts import ArtifactRef
    from dsnnml.models.gnn_topology import GNNTopologyModel
    from dsnnml.models.reduction import PODFitReport, PODReducer, PODReducerConfig
    from dsnnml.service.node_runner import NodeExecutionResult
    from dsnnml.training.constraint_registry import build_field_constraints
    from dsnnml.training.metrics import compute_metrics
    from dsnnml.training.report import ModelReportGenerator

    runtime = context.runtime
    if runtime is None:
        raise ValueError("graph field decoder requires node runtime resources")
    metadata = runtime.metadata
    if metadata.get("execution_shape") != "graph_native_explicit_field":
        raise ValueError("graph field decoder execution shape is invalid")

    condition_variables = _runtime_string_list(metadata, "condition_variables")
    field_variables = _runtime_string_list(metadata, "field_variables")
    n_rings = _runtime_positive_int(metadata, "n_rings")
    n_sectors = _runtime_positive_int(metadata, "n_sectors")
    epochs = _runtime_positive_int(metadata, "epochs")
    lr = _runtime_positive_float(metadata, "lr")
    fmu_step_ms = _runtime_positive_float(metadata, "fmu_step_ms")
    export_onnx = _runtime_bool(metadata, "export_onnx")
    fmu_check = _runtime_bool(metadata, "fmu_check")
    model_relative_path = str(metadata.get("model_relative_path") or "")
    if not model_relative_path:
        raise ValueError("graph field decoder model path is required")
    model_path = runtime.workspace_path(model_relative_path)

    raw_source = metadata.get("source_artifact")
    if not isinstance(raw_source, dict):
        raise ValueError("graph field decoder source artifact must be an object")
    source = ArtifactRef.from_value(raw_source)
    if source.format.lower() not in {
        "npz",
        "application/x-npz",
        "application/npz",
    }:
        raise ValueError("graph field decoder source artifact format must be npz")
    source_path = source.local_path()
    if source_path is None or not source_path.is_file():
        raise ValueError("graph field decoder source artifact is not materialized")
    try:
        with np.load(source_path, allow_pickle=False) as loaded:
            if "conditions" not in loaded or "fields" not in loaded:
                raise ValueError("field training NPZ must contain conditions and fields arrays")
            conditions_np = np.asarray(loaded["conditions"])
            fields_np = np.asarray(loaded["fields"])
    except (OSError, ValueError) as exc:
        if isinstance(exc, ValueError) and str(exc).startswith("field training NPZ"):
            raise
        raise ValueError(f"cannot read field training NPZ: {exc}") from exc
    _validate_runtime_field_arrays(
        conditions_np,
        fields_np,
        condition_variables=condition_variables,
        field_variables=field_variables,
        n_rings=n_rings,
        n_sectors=n_sectors,
    )

    split = metadata.get("split")
    if not isinstance(split, dict):
        raise ValueError("graph field decoder split must be an object")
    train_rows = _runtime_positive_int(split, "train")
    validation_rows = _runtime_positive_int(split, "validation")
    holdout_rows = _runtime_positive_int(split, "holdout")
    split_seed = _runtime_nonnegative_int(split, "seed")
    if train_rows + validation_rows + holdout_rows != conditions_np.shape[0]:
        raise ValueError("graph field decoder split does not match source rows")
    order = torch.randperm(
        conditions_np.shape[0],
        generator=torch.Generator().manual_seed(split_seed),
    )
    holdout_index = order[train_rows + validation_rows :]
    conditions = torch.from_numpy(np.ascontiguousarray(conditions_np, dtype=np.float32))
    fields = torch.from_numpy(np.ascontiguousarray(fields_np, dtype=np.float32))
    candidate_batch = metadata.get("candidate_evaluation_batch_size")
    holdout_device = "cpu" if candidate_batch is not None else runtime.device
    holdout_conditions = conditions[holdout_index].to(holdout_device)
    holdout_fields = fields[holdout_index].to(holdout_device)

    inputs = context.inputs
    if set(inputs) != {"coefficients"}:
        raise ValueError("graph field decoder requires the coefficients input")
    gnn_artifact = inputs["coefficients"]
    if gnn_artifact.kind != "stage_output" or (
        gnn_artifact.format.lower() != "application/x-pytorch"
    ):
        raise ValueError("graph field decoder coefficients must be a PyTorch stage output")
    if gnn_artifact.version != "2.0":
        raise ValueError("graph field decoder requires GNN artifact version 2.0")
    checkpoint_path = gnn_artifact.local_path()
    if checkpoint_path is None or not checkpoint_path.is_file():
        raise ValueError("graph field decoder GNN checkpoint is not materialized")
    checkpoint = torch.load(
        checkpoint_path,
        map_location=runtime.device,
        weights_only=True,
    )
    if not isinstance(checkpoint, dict) or (
        checkpoint.get("schema_version") != "2.0"
        or checkpoint.get("component") != "GNNTopologyModel"
    ):
        raise ValueError("graph field decoder GNN checkpoint identity is invalid")
    pod_payload = checkpoint.get("pod")
    if not isinstance(pod_payload, dict):
        raise ValueError("GNNTopologyModel checkpoint is missing its POD artifact")
    validate_pod_identity(pod_payload, expected_definition=metadata.get("pod_component_definition"))
    pod_config = pod_payload.get("config")
    pod_state = pod_payload.get("state_dict")
    pod_report = pod_payload.get("fit_report")
    if not all(isinstance(item, dict) for item in (pod_config, pod_state, pod_report)):
        raise ValueError("GNNTopologyModel POD artifact fields are incomplete")
    reducer = PODReducer(PODReducerConfig(**pod_config)).to(runtime.device)
    reducer.load_state_dict(pod_state)
    report = PODFitReport(**pod_report)

    config = checkpoint.get("config")
    model_state = checkpoint.get("state_dict")
    history = checkpoint.get("history")
    if not isinstance(config, dict) or not isinstance(model_state, dict):
        raise ValueError("GNNTopologyModel checkpoint fields are incomplete")
    if not isinstance(history, list) or not all(isinstance(item, dict) for item in history):
        raise ValueError("GNNTopologyModel training history is invalid")
    from dsnnml.models.gnn_designed import gnn_config_from_snapshot

    gnn = GNNTopologyModel(gnn_config_from_snapshot(config)).attach_pod(reducer)
    gnn = gnn.to(runtime.device)
    gnn.load_state_dict(model_state)
    best_epoch = int(checkpoint["best_epoch"])
    best_val = float(checkpoint["best_val_loss"])
    coefficient_reduction = float(checkpoint["coeff_mse_reduction"])
    resumed_from_epoch = int(checkpoint.get("resumed_from_epoch", 0))
    resume_status = str(checkpoint.get("resume_status", "not_requested"))
    resume_source_job_id = str(checkpoint.get("resume_source_job_id", ""))

    raw_pinn = metadata.get("pinn")
    pinn = None
    if raw_pinn is not None:
        if not isinstance(raw_pinn, dict):
            raise ValueError("graph field decoder pinn metadata must be an object")
        pinn = PINNTrainConfig(
            enabled=bool(raw_pinn.get("enabled")),
            equations=_runtime_string_list(raw_pinn, "equations", allow_empty=True),
            lambda_pde=_runtime_nonnegative_float(raw_pinn, "lambda_pde"),
        )
    constraint_bundle = build_field_constraints(
        pinn,
        n_rings=n_rings,
        n_sectors=n_sectors,
        device=runtime.device,
    )
    token = context.cancellation_token
    physics_rules = None
    if pinn is not None and pinn.enabled and pinn.lambda_pde > 0:
        physics_rules = FixedFieldPhysics(
            {"enabled": True, "equations": pinn.equations, "lambda_pde": pinn.lambda_pde},
            n_rings=n_rings, n_sectors=n_sectors, n_vars=gnn.config.n_vars,
        )
        physics_rules.validate_manifest(checkpoint.get("physics_contract"))
    elif checkpoint.get("physics_contract") is not None:
        raise ValueError("graph field decoder cannot discard saved physics rules")
    if token is not None:
        token.raise_if_requested("decoder_evaluation")
    gnn.eval()
    diagnostic_values = None
    if candidate_batch is not None:
        from dsnnml.service.gnn_candidate_stages import evaluate_candidate_field

        metrics, relative_l2, diagnostic_values = evaluate_candidate_field(
            gnn, reducer, holdout_conditions, holdout_fields, candidate_batch, physics=physics_rules,
            check=lambda: token.raise_if_requested("candidate_decoder_evaluation") if token is not None else None,
        )
    else:
        with torch.no_grad():
            reconstructed = gnn.reconstruct(holdout_conditions)
        numerator = torch.linalg.norm(holdout_fields - reconstructed, dim=-1)
        denominator = torch.linalg.norm(
            holdout_fields - reducer.field_mean,
            dim=-1,
        ).clamp(min=1e-12)
        relative_l2 = float((numerator / denominator).mean())
        metrics = compute_metrics(
            reconstructed.reshape(-1, 1).cpu(),
            holdout_fields.reshape(-1, 1).cpu(),
            ["distortion_field"],
        )
    conservation = None
    if constraint_bundle.enabled and diagnostic_values is None:
        diagnostic_values = {name: 0. for name in physics_rules.manifest["residual_names"]}
        with torch.no_grad():
            for part in reconstructed.split(1024):
                if token is not None:
                    token.raise_if_requested("decoder_physics_diagnostics")
                for name, value in physics_rules.loss(part).residuals.items():
                    diagnostic_values[name] += float(value) * (len(part) / len(reconstructed))
    if constraint_bundle.enabled:
        conservation = {
            "mass_residual": diagnostic_values.get("mass_conservation", 0.0),
            "momentum_residual": diagnostic_values.get(
                "momentum_conservation",
                0.0,
            ),
        }

    decoder_metrics = {
        "r2": float(metrics.r2),
        "relative_l2": relative_l2,
    }
    decoder_stage = {
        "stage_id": context.stage_id,
        "node_id": context.node_id,
        "component": context.component,
        "status": "succeeded",
        "metrics": decoder_metrics,
    }
    prior_stage_results = metadata.get("stage_results")
    if not isinstance(prior_stage_results, list) or not all(
        isinstance(item, dict) for item in prior_stage_results
    ):
        raise ValueError("graph field decoder stage results must be an array of objects")
    stage_results = [dict(item) for item in prior_stage_results] + [decoder_stage]

    onnx_path = None
    latency = None
    fmu_report = None
    if export_onnx:
        if token is not None:
            token.raise_if_requested("decoder_onnx_export")
        onnx_path = _export_graph_field_onnx(
            gnn,
            len(condition_variables),
            model_path,
            runtime.device,
        )
        if onnx_path is not None:
            latency = _graph_field_onnx_latency(onnx_path, len(condition_variables))
            if fmu_check:
                fmu_report = _graph_field_fmu_readiness(
                    onnx_path,
                    len(condition_variables),
                    fmu_step_ms,
                )

    train_result = SimpleNamespace(
        best_epoch=best_epoch,
        best_val_loss=best_val,
        history=history,
    )
    generator = ModelReportGenerator()
    card = generator.generate(
        model=gnn,
        metrics=metrics,
        training_result=train_result,
        job_id=str(metadata.get("job_id") or runtime.run_id),
        subject_id=str(metadata.get("subject_id") or context.envelope.graph_id),
        subject_name=str(metadata.get("subject_name") or context.envelope.graph_id),
        architecture=str(metadata.get("architecture") or "GNNTopologyModel"),
        input_variables=condition_variables,
        output_variables=field_variables,
        hyperparams={
            "epochs": epochs,
            "lr": lr,
            "n_rings": n_rings,
            "n_sectors": n_sectors,
            "hidden_dim": gnn.config.hidden_dim,
            "n_layers": gnn.config.n_layers,
        },
        physics={
            "pod_modes": report.n_modes,
            "pod_energy_captured": report.energy_captured,
            "pod_compress_ratio": report.compress_ratio,
            "field_dim": report.field_dim,
            "pinn_enabled": constraint_bundle.enabled,
            "pinn_lambda": constraint_bundle.weight,
            "pinn_equations": (constraint_bundle.equations if constraint_bundle.enabled else []),
            "constraint_warnings": constraint_bundle.warnings,
            **({"physics_contract": physics_rules.manifest} if physics_rules is not None else {}),
            **({"conservation_residual": conservation} if conservation else {}),
        },
        artifacts={
            "data_source": str(source_path),
            "event_log": str(runtime.workspace_path("events.jsonl")),
            "onnx_step_model": onnx_path,
        },
        extra={
            "data_loader": "npz",
            "native_snapshot_schema": "1.0",
            "dataset_fingerprint": checkpoint["dataset_fingerprint"],
            "source_artifact_id": source.artifact_id,
            "dataset_split": dict(split),
            "holdout_field_r2": metrics.r2,
            "holdout_relative_l2": relative_l2,
            "coeff_mse_reduction": coefficient_reduction,
            "surrogate_latency": latency,
            "fmu_readiness": fmu_report,
            "stage_results": stage_results,
            "resumed_from_epoch": resumed_from_epoch,
            "resume_status": resume_status,
            "resume_source_job_id": resume_source_job_id,
        },
    )
    generator.save(card, runtime.workspace_path("card.json"))
    base_card_path = runtime.workspace_path("decoder/base_card.json")
    generator.save(card, base_card_path)
    inference_receipt = None
    if onnx_path:
        from dsnnml.service.graph_field_inference_metadata import write_graph_metadata

        inference_receipt = write_graph_metadata(context, model_path=onnx_path, model=gnn, pod_payload=pod_payload)
    summary = {
        "track": "auxiliary_surrogate",
        "native_snapshot_schema": "1.0",
        "dataset_fingerprint": checkpoint["dataset_fingerprint"],
        "best_epoch": best_epoch,
        "best_val_loss": best_val,
        "r2": float(metrics.r2),
        "relative_l2": relative_l2,
        "onnx_step_model": onnx_path,
        "surrogate_p99_us": (latency or {}).get("p99_us"),
        "pinn_enabled": constraint_bundle.enabled,
        "pinn_equations": (constraint_bundle.equations if constraint_bundle.enabled else []),
        "constraint_warnings": constraint_bundle.warnings,
        "stage_results": stage_results,
        "fmu_ready": bool(fmu_report and fmu_report.get("ok")),
        "fmu_p99_us": (fmu_report or {}).get("p99_us"),
        "resumed_from_epoch": resumed_from_epoch,
        "resume_status": resume_status,
        "resume_source_job_id": resume_source_job_id,
    }
    if conservation:
        summary["conservation_residual"] = conservation
    if physics_rules is not None:
        summary["physics_contract"] = physics_rules.manifest
    output_artifacts = {}
    if onnx_path and "reconstructed_field" in context.envelope.output_ports:
        output_artifacts = {
            "reconstructed_field": ArtifactRef.from_local_file(
                f"{context.envelope.graph_id}:{context.node_id}:reconstructed_field",
                onnx_path,
                kind="model",
                format="onnx",
                metadata={
                    "component": context.component,
                    "node_id": context.node_id,
                    "port": "reconstructed_field",
                },
            )
        }
    return NodeExecutionResult(
        metrics=decoder_metrics,
        artifacts={"onnx_step_model": onnx_path, "base_card": str(base_card_path),
                   **({"inference_metadata": str(runtime.workspace_path("inference_metadata.json"))}
                      if inference_receipt else {})}
        if onnx_path
        else {},
        output_artifacts=output_artifacts,
        outputs={"summary": summary, **({"inference_metadata": inference_receipt} if inference_receipt else {})},
    )


def _export_graph_field_onnx(gnn, condition_dim, path, device):
    """Best-effort export of the condition-to-field reconstruction model."""
    try:
        path.parent.mkdir(parents=True, exist_ok=True)

        class ReconstructionWrapper(torch.nn.Module):
            def __init__(self, model):
                super().__init__()
                self.model = model

            def forward(self, conditions):
                return self.model.reconstruct(conditions)

        wrapper = ReconstructionWrapper(gnn).to("cpu").eval()
        dummy = torch.zeros(1, condition_dim)
        torchscript_export(
            wrapper,
            (dummy,),
            str(path),
            input_names=["cond"],
            output_names=["field"],
            dynamic_axes={"cond": {0: "batch"}, "field": {0: "batch"}},
            opset_version=18,
            dynamo=False,
        )
        if device != "cpu":
            gnn.to(device)
        return str(path)
    except Exception:  # noqa: BLE001 - delivery probe must not fail training
        return None


def _graph_field_onnx_latency(onnx_path, condition_dim, runs=2000):
    """Measure condition-to-field ONNX latency when onnxruntime is available."""
    try:
        import time

        import onnxruntime as ort

        session = ort.InferenceSession(
            onnx_path,
            providers=["CPUExecutionProvider"],
        )
        feed = {"cond": np.zeros((1, condition_dim), dtype=np.float32)}
        for _ in range(100):
            session.run(None, feed)
        samples = []
        for _ in range(runs):
            started = time.perf_counter()
            session.run(None, feed)
            samples.append((time.perf_counter() - started) * 1e6)
        values = np.asarray(samples)
        return {
            "p50_us": float(np.percentile(values, 50)),
            "p99_us": float(np.percentile(values, 99)),
            "runs": runs,
        }
    except Exception:  # noqa: BLE001 - optional runtime probe
        return None


def _graph_field_fmu_readiness(onnx_path, condition_dim, step_ms):
    """Run the stateless surrogate through the FMI lifecycle probe."""
    try:
        from dsnnml.fmu.fmu_emulator import StatelessSurrogateEmulator

        emulator = StatelessSurrogateEmulator(
            onnx_path,
            step_size_ms=step_ms,
            device="cpu",
        )
        emulator.instantiate()
        emulator.enter_initialization_mode()
        emulator.exit_initialization_mode()
        generator = np.random.default_rng(0)
        steps = 256
        for index in range(steps):
            emulator.set_cond(generator.standard_normal(condition_dim).astype("float32"))
            if not emulator.do_step(
                index * step_ms / 1000.0,
                step_ms / 1000.0,
            ):
                emulator.terminate()
                return {"ok": False, "error": f"do_step failed at step {index}"}
        stats = emulator.get_timing_stats()
        emulator.terminate()
        budget_us = step_ms * 1000.0
        p99 = stats.get("p99_us")
        return {
            "ok": p99 is not None and p99 < budget_us,
            "p99_us": p99,
            "budget_us": budget_us,
            "headroom_ratio": stats.get("headroom_ratio"),
            "steps": steps,
        }
    except Exception as exc:  # noqa: BLE001 - optional readiness probe
        return {"ok": False, "error": f"{type(exc).__name__}: {exc}"}


def _runtime_bool(metadata, name):
    value = metadata.get(name)
    if not isinstance(value, bool):
        raise ValueError(f"graph field runtime {name} must be boolean")
    return value


def _runtime_string_list(metadata, name, *, allow_empty=False):
    value = metadata.get(name)
    if (
        not isinstance(value, list)
        or (not allow_empty and not value)
        or not all(isinstance(item, str) and item.strip() for item in value)
    ):
        raise ValueError(f"graph field runtime {name} must be a list of strings")
    normalized = [item.strip() for item in value]
    if len(set(normalized)) != len(normalized):
        raise ValueError(f"graph field runtime {name} must not contain duplicates")
    return normalized


def _runtime_positive_int(metadata, name):
    value = metadata.get(name)
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ValueError(f"graph field runtime {name} must be a positive integer")
    return value


def _runtime_nonnegative_int(metadata, name):
    value = metadata.get(name)
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError(f"graph field runtime {name} must be a non-negative integer")
    return value


def _runtime_positive_float(metadata, name):
    value = metadata.get(name)
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"graph field runtime {name} must be numeric")
    result = float(value)
    if not math.isfinite(result) or result <= 0.0:
        raise ValueError(f"graph field runtime {name} must be positive")
    return result


def _runtime_nonnegative_float(metadata, name):
    value = metadata.get(name)
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"graph field runtime {name} must be numeric")
    result = float(value)
    if not math.isfinite(result) or result < 0.0:
        raise ValueError(f"graph field runtime {name} must be non-negative")
    return result


def _runtime_bounded_float(metadata, name, minimum, maximum):
    value = metadata.get(name)
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"graph field runtime {name} must be numeric")
    result = float(value)
    if not math.isfinite(result) or not minimum <= result <= maximum:
        raise ValueError(f"graph field runtime {name} must be in [{minimum}, {maximum}]")
    return result


def _validate_runtime_field_arrays(
    conditions,
    fields,
    *,
    condition_variables,
    field_variables,
    n_rings,
    n_sectors,
):
    if conditions.ndim != 2 or fields.ndim != 2:
        raise ValueError("graph field runtime arrays must be two-dimensional")
    if conditions.shape[0] != fields.shape[0] or conditions.shape[0] < 4:
        raise ValueError("graph field runtime arrays must have matching rows")
    if conditions.shape[1] != len(condition_variables):
        raise ValueError("graph field condition columns do not match variables")
    expected_field_dim = n_rings * n_sectors * len(field_variables)
    if fields.shape[1] != expected_field_dim:
        raise ValueError("graph field columns do not match topology and variables")
    for value in (conditions, fields):
        if not np.issubdtype(value.dtype, np.number) or np.iscomplexobj(value):
            raise ValueError("graph field runtime arrays must be real numeric values")
        if not np.isfinite(value).all():
            raise ValueError("graph field runtime arrays must contain finite values")
