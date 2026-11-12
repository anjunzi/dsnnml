from __future__ import annotations

import pickle
from types import SimpleNamespace

import pytest

from dsnnml.domain.artifacts import ArtifactRef
from dsnnml.domain.model_graph import ComponentKind, ComponentNode
from dsnnml.service.graph_field_adapters import (
    build_graph_field_adapter_registry,
)
from dsnnml.service.node_adapter import (
    FunctionNodeExecutionAdapter,
    NodeAdapterContext,
    NodeExecutionAdapterRegistry,
    NodeExecutionSpec,
)
from dsnnml.service.node_runner import NodeExecutionResult


def _adapter(metadata):
    return FunctionNodeExecutionAdapter(
        lambda _context: NodeExecutionSpec(runtime_metadata=metadata)
    )


def test_node_adapter_registry_prefers_node_specific_registration():
    node = ComponentNode(
        "pod-a",
        "PODReducer",
        ComponentKind.REDUCTION,
    )
    registry = NodeExecutionAdapterRegistry()
    registry.register_component("PODReducer", _adapter({"scope": "component"}))
    registry.register_node("pod-a", _adapter({"scope": "node"}))

    spec = registry.prepare(NodeAdapterContext(node, None, None, {}))

    assert spec.runtime_metadata == {"scope": "node"}


def test_node_adapter_registry_rejects_duplicate_and_missing_adapters():
    node = ComponentNode(
        "network",
        "GNNTopologyModel",
        ComponentKind.NEURAL_NETWORK,
    )
    registry = NodeExecutionAdapterRegistry()
    registry.register_component("GNNTopologyModel", _adapter({}))

    with pytest.raises(ValueError, match="already registered"):
        registry.register_component("GNNTopologyModel", _adapter({}))
    with pytest.raises(KeyError, match="no node execution adapter"):
        NodeExecutionAdapterRegistry().prepare(NodeAdapterContext(node, None, None, {}))


def test_node_adapter_registry_requires_transport_safe_metadata():
    node = ComponentNode("pod", "PODReducer", ComponentKind.REDUCTION)
    registry = NodeExecutionAdapterRegistry()
    registry.register_component(
        "PODReducer",
        _adapter({"not_json": object()}),
    )

    with pytest.raises(ValueError, match="must be JSON serializable"):
        registry.prepare(NodeAdapterContext(node, None, None, {}))


def test_graph_field_adapter_registry_is_pickle_safe_for_windows_spawn():
    registry = build_graph_field_adapter_registry()

    restored = pickle.loads(pickle.dumps(registry))

    assert restored.resolve(ComponentNode("decoder", "PODDecoder", ComponentKind.RECONSTRUCTION))


def test_graph_field_adapters_prepare_and_complete_explicit_nodes(tmp_path):
    dataset = tmp_path / "field.npz"
    dataset.write_bytes(b"field")
    source = ArtifactRef.from_local_file(
        "field-v1",
        dataset,
        kind="dataset",
        format="npz",
    )

    class Bindings:
        def for_node(self, node_id):
            assert node_id == "pod"
            return {"snapshots": source}

    profile = SimpleNamespace(
        node_id=lambda component: {
            "PODReducer": "pod",
            "GNNTopologyModel": "network",
            "PODDecoder": "decoder",
        }.get(component)
    )
    job_context = SimpleNamespace(
        job_dir=tmp_path,
        model_path=tmp_path / "onnx" / "model.onnx",
        delivery_options={"fmu_readiness_check": False},
        extra={"artifact_bindings": Bindings()},
    )
    constraint = SimpleNamespace(
        enabled=True,
        equations=["continuity"],
        weight=0.25,
    )
    state = {
        "field_vars": ["pressure"],
        "cond_vars": ["speed"],
        "split": {"seed": 42, "train": 56, "validation": 12, "holdout": 12},
        "pod_n_modes": 4,
        "pod_energy_threshold": 0.99,
        "n_rings": 2,
        "n_sectors": 4,
        "gnn_parameters": {"hidden_dim": 8},
        "epochs": 2,
        "lr": 0.005,
        "patience": 3,
        "job_id": "job-1",
        "subject_id": "graph-1",
        "subject_name": "Field graph",
        "architecture": "GNNTopologyModel",
        "fmu_step_ms": 1.0,
        "constraint_bundle": constraint,
        "resume_source_run_id": "source-run",
        "dependency_artifacts": {},
        "node_results": [],
    }
    registry = build_graph_field_adapter_registry()
    pod = ComponentNode(
        "pod",
        "PODReducer",
        ComponentKind.REDUCTION,
        output_ports=("coefficients",),
    )
    pod_context = NodeAdapterContext(
        pod,
        profile,
        job_context,
        state,
    )

    pod_spec = registry.prepare(pod_context)

    assert pod_spec.runtime_metadata["train_rows"] == 56
    assert pod_spec.runtime_metadata["pod_n_modes"] == 4
    pod_result = NodeExecutionResult(
        outputs={
            "stage_state": {
                "schema_version": "1.0",
                "component": "PODReducer",
                "checkpoint_sha256": "a" * 64,
            }
        }
    )
    pod_result.node_id = "pod"
    pod_result.component = "PODReducer"
    pod_result.stage_id = "stage-1"
    completion = registry.complete(pod_context, pod_result)
    assert completion.dependency_artifacts == {"PODReducer": "a" * 64}
    state["dependency_artifacts"].update(completion.dependency_artifacts)
    state["node_results"].append(pod_result)

    network = ComponentNode(
        "network",
        "GNNTopologyModel",
        ComponentKind.NEURAL_NETWORK,
        trainable=True,
    )
    network_spec = registry.prepare(
        NodeAdapterContext(
            network,
            profile,
            job_context,
            state,
            {"pod": pod_result},
        )
    )
    assert network_spec.dependency_artifacts == {"PODReducer": "a" * 64}
    assert network_spec.runtime_metadata["resume_source_run_id"] == "source-run"
    assert network_spec.runtime_metadata["pinn"] == {
        "enabled": True,
        "equations": ["continuity"],
        "lambda_pde": 0.25,
    }

    decoder = ComponentNode(
        "decoder",
        "PODDecoder",
        ComponentKind.RECONSTRUCTION,
    )
    decoder_spec = registry.prepare(
        NodeAdapterContext(
            decoder,
            profile,
            job_context,
            state,
        )
    )
    assert decoder_spec.runtime_metadata["source_artifact"]["artifact_id"] == "field-v1"
    assert decoder_spec.runtime_metadata["model_relative_path"] == "onnx/model.onnx"
    assert decoder_spec.runtime_metadata["export_onnx"] is True


def test_graph_field_decoder_rejects_model_path_outside_workspace(tmp_path):
    node = ComponentNode(
        "decoder",
        "PODDecoder",
        ComponentKind.RECONSTRUCTION,
    )
    profile = SimpleNamespace(node_id=lambda _component: "pod")
    job_context = SimpleNamespace(
        job_dir=tmp_path / "run",
        model_path=tmp_path / "outside.onnx",
        delivery_options={},
        extra={
            "artifact_bindings": SimpleNamespace(for_node=lambda _node_id: {"snapshots": object()})
        },
    )
    state = {"dependency_artifacts": {}}

    with pytest.raises(ValueError, match="must stay inside the Run workspace"):
        build_graph_field_adapter_registry().prepare(
            NodeAdapterContext(node, profile, job_context, state)
        )


def test_wrong_upstream_identity_rejected_before_prepare():
    node = ComponentNode("pod", "PODReducer", ComponentKind.REDUCTION)
    registry = NodeExecutionAdapterRegistry()
    registry.register_component("PODReducer", FunctionNodeExecutionAdapter(
        lambda _context: pytest.fail("invalid upstream must not reach prepare")))
    upstream = NodeExecutionResult()
    upstream.node_id = "another-source"
    context = NodeAdapterContext(node, None, None, {}, {"source": upstream})
    with pytest.raises(ValueError, match="upstream result identity"):
        registry.prepare(context)
    assert context.state == {}


@pytest.mark.parametrize("field,value", [("node_id", "other"), ("component", "GNNTopologyModel")])
def test_wrong_result_identity_rejected_before_completion(field, value):
    node = ComponentNode("pod", "PODReducer", ComponentKind.REDUCTION)
    registry = NodeExecutionAdapterRegistry()
    registry.register_component("PODReducer", FunctionNodeExecutionAdapter(
        lambda _context: NodeExecutionSpec(),
        lambda *args: pytest.fail("invalid result must not reach completion")))
    result = NodeExecutionResult()
    result.node_id, result.component = "pod", "PODReducer"
    setattr(result, field, value)
    context = NodeAdapterContext(node, None, None, {})
    with pytest.raises(ValueError, match="node result identity"):
        registry.complete(context, result)
    assert context.state == {}


@pytest.mark.parametrize("digest", ["", "A" * 64, "a" * 63, "z" * 64, None])
def test_bad_completed_digest_is_not_returned_as_dependency(digest):
    node = ComponentNode("pod", "PODReducer", ComponentKind.REDUCTION)
    result = NodeExecutionResult(outputs={
        "stage_state": {"schema_version": "1.0", "component": "PODReducer", "checkpoint_sha256": digest}})
    result.node_id, result.component = "pod", "PODReducer"
    context = NodeAdapterContext(node, None, None, {})
    with pytest.raises(ValueError, match="invalid SHA-256"):
        build_graph_field_adapter_registry().complete(context, result)
    assert context.state == {}


@pytest.mark.parametrize("value", [float("nan"), float("inf"), float("-inf")])
def test_nonfinite_metadata_rejected_before_dispatch(value):
    node = ComponentNode("pod", "PODReducer", ComponentKind.REDUCTION)
    registry = NodeExecutionAdapterRegistry()
    registry.register_component("PODReducer", _adapter({"nested": {"value": value}}))
    with pytest.raises(ValueError, match="JSON serializable"):
        registry.prepare(NodeAdapterContext(node, None, None, {}))
