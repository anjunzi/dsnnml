"""Node adapters for the production POD -> GNN -> decoder field graph."""

from __future__ import annotations

import copy
import typing as _typing
from pathlib import Path
from typing import Any

from dsnnml.service.node_adapter import (
    FunctionNodeExecutionAdapter,
    NodeAdapterContext,
    NodeExecutionAdapterRegistry,
    NodeExecutionCompletion,
    NodeExecutionSpec,
)
from dsnnml.service.node_runner import NodeExecutionResult


def build_graph_field_adapter_registry() -> NodeExecutionAdapterRegistry:
    """Create the adapters currently admitted by the explicit field shape."""
    registry = NodeExecutionAdapterRegistry()
    registry.register_component(
        "PODReducer",
        FunctionNodeExecutionAdapter(_prepare_pod, _complete_checkpoint_stage),
    )
    registry.register_component(
        "GNNTopologyModel",
        FunctionNodeExecutionAdapter(_prepare_gnn, _complete_checkpoint_stage),
    )
    registry.register_component(
        "PODDecoder",
        FunctionNodeExecutionAdapter(_prepare_decoder),
    )
    return registry


def _base_spec(
    context: NodeAdapterContext,
    runtime_metadata: _typing.Dict[str, Any],
) -> NodeExecutionSpec:
    if "pod_component_definition" in context.state:
        runtime_metadata = {**runtime_metadata,
                            "pod_component_definition": copy.deepcopy(context.state["pod_component_definition"])}
    if "gnn_candidate" in context.state:
        runtime_metadata = {**runtime_metadata, "gnn_candidate": context.state["gnn_candidate"]}
    return NodeExecutionSpec(
        runtime_metadata=runtime_metadata,
        dependency_artifacts=dict(context.state.get("dependency_artifacts") or {}),
    )


def _prepare_pod(context: NodeAdapterContext) -> NodeExecutionSpec:
    state = context.state
    return _base_spec(
        context,
        {
            "execution_shape": "graph_native_explicit_field",
            "field_variables": list(state["field_vars"]),
            "split_seed": int(state["split"]["seed"]),
            "train_rows": int(state["split"]["train"]),
            "pod_n_modes": state["pod_n_modes"],
            "pod_energy_threshold": float(state["pod_energy_threshold"]),
        },
    )


def _prepare_gnn(context: NodeAdapterContext) -> NodeExecutionSpec:
    state = context.state
    constraint_bundle = state["constraint_bundle"]
    return _base_spec(
        context,
        {
            "execution_shape": "graph_native_explicit_field",
            "condition_variables": list(state["cond_vars"]),
            "field_variables": list(state["field_vars"]),
            "n_rings": int(state["n_rings"]),
            "n_sectors": int(state["n_sectors"]),
            "gnn_parameters": dict(state["gnn_parameters"]),
            "split_seed": int(state["split"]["seed"]),
            "train_rows": int(state["split"]["train"]),
            "validation_rows": int(state["split"]["validation"]),
            "epochs": int(state["epochs"]),
            "lr": float(state["lr"]),
            "patience": int(state["patience"]),
            "job_id": str(state["job_id"]),
            "subject_id": str(state["subject_id"]),
            "pinn": _pinn_metadata(constraint_bundle),
            "resume_source_run_id": str(state.get("resume_source_run_id") or ""),
        },
    )


def _prepare_decoder(context: NodeAdapterContext) -> NodeExecutionSpec:
    state = context.state
    job_context = context.job_context
    pod_node_id = context.profile.node_id("PODReducer")
    if pod_node_id is None:
        raise ValueError("explicit field graph does not contain PODReducer")
    source = job_context.extra["artifact_bindings"].for_node(pod_node_id)["snapshots"]
    model_path = job_context.model_path or (job_context.job_dir / "onnx" / "blackbox_step.onnx")
    try:
        model_relative_path = (
            Path(model_path).resolve().relative_to(job_context.job_dir.resolve()).as_posix()
        )
    except ValueError as exc:
        raise ValueError("PODDecoder model_path must stay inside the Run workspace") from exc
    constraint_bundle = state["constraint_bundle"]
    return _base_spec(
        context,
        {
            "execution_shape": "graph_native_explicit_field",
            "source_artifact": source.to_dict(),
            "production_order": copy.deepcopy(job_context.extra.get("production_order")),
            "condition_variables": list(state["cond_vars"]),
            "field_variables": list(state["field_vars"]),
            "n_rings": int(state["n_rings"]),
            "n_sectors": int(state["n_sectors"]),
            "split": dict(state["split"]),
            "epochs": int(state["epochs"]),
            "lr": float(state["lr"]),
            "job_id": str(state["job_id"]),
            "subject_id": str(state["subject_id"]),
            "subject_name": str(state["subject_name"]),
            "architecture": str(state["architecture"]),
            "fmu_step_ms": float(state["fmu_step_ms"]),
            "export_onnx": True,
            "fmu_check": bool(job_context.delivery_options.get("fmu_readiness_check", True)),
            "model_relative_path": model_relative_path,
            "stage_results": [result.stage_result() for result in state["node_results"]],
            "pinn": _pinn_metadata(constraint_bundle),
        },
    )


def _pinn_metadata(constraint_bundle) -> _typing.Dict[str, Any]:
    return {
        "enabled": bool(constraint_bundle.enabled),
        "equations": list(constraint_bundle.equations),
        "lambda_pde": float(constraint_bundle.weight),
    }


def _complete_checkpoint_stage(
    context: NodeAdapterContext,
    result: NodeExecutionResult,
) -> NodeExecutionCompletion:
    descriptor = result.outputs.get("stage_state")
    component = context.node.component
    if not isinstance(descriptor, dict):
        raise ValueError(f"{component} cache state descriptor is missing")
    if descriptor.get("schema_version") != "1.0":
        raise ValueError(f"{component} cache state version is unsupported")
    if descriptor.get("component") != component:
        raise ValueError(f"{component} cache state component does not match")
    digest = descriptor.get("checkpoint_sha256")
    return NodeExecutionCompletion(
        dependency_artifacts={component: digest},
    )
