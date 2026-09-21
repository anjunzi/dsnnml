from __future__ import annotations

import pytest

from dsnnml.domain.artifacts import ArtifactRef
from dsnnml.domain.execution import ExecutionShape, GraphExecutionProfile
from dsnnml.domain.model_graph import (
    ComponentKind,
    ComponentNode,
    ExecutionPlanner,
    ModelGraph,
)
from dsnnml.service.node_runner import (
    FunctionNodeRunner,
    NodeExecutionEnvelope,
    NodeExecutionError,
    NodeExecutionResult,
    NodeRunnerRegistry,
)


def _profile() -> GraphExecutionProfile:
    graph = ModelGraph(
        graph_id="blackbox-test",
        name="blackbox",
        nodes=(
            ComponentNode(
                node_id="network",
                component="LSTMBlackbox",
                kind=ComponentKind.NEURAL_NETWORK,
                trainable=True,
                output_ports=("model",),
            ),
        ),
        edges=(),
        output_node="network",
    )
    return GraphExecutionProfile(
        shape=ExecutionShape.FIELD_SURROGATE
        if graph.output_node == "decoder"
        else ExecutionShape.BLACKBOX,
        graph=graph,
        plan=ExecutionPlanner.build(graph),
    )


def test_registry_attaches_graph_identity_to_result():
    registry = NodeRunnerRegistry()
    registry.register(
        FunctionNodeRunner(
            "LSTMBlackbox",
            lambda context: NodeExecutionResult(metrics={"value": context.payload["value"]}),
        )
    )

    result = registry.execute(
        _profile(),
        "LSTMBlackbox",
        payload={"value": 42},
    )

    assert result.metrics == {"value": 42}
    assert result.component == "LSTMBlackbox"
    assert result.node_id == "network"
    assert result.stage_id == "stage-1"
    assert result.stage_result() == {
        "stage_id": "stage-1",
        "node_id": "network",
        "component": "LSTMBlackbox",
        "status": "succeeded",
        "metrics": {"value": 42},
    }


def test_registry_wraps_failure_with_node_and_stage_context():
    registry = NodeRunnerRegistry()

    def fail(_context):
        raise RuntimeError("training exploded")

    registry.register(FunctionNodeRunner("LSTMBlackbox", fail))

    with pytest.raises(NodeExecutionError) as captured:
        registry.execute(_profile(), "LSTMBlackbox")

    error = captured.value
    assert error.component == "LSTMBlackbox"
    assert error.node_id == "network"
    assert error.stage_id == "stage-1"
    assert isinstance(error.__cause__, RuntimeError)
    assert "component=LSTMBlackbox" in str(error)


def test_registry_rejects_duplicate_and_unknown_components():
    registry = NodeRunnerRegistry()
    runner = FunctionNodeRunner(
        "LSTMBlackbox",
        lambda _context: NodeExecutionResult(),
    )
    registry.register(runner)

    with pytest.raises(ValueError, match="already registered"):
        registry.register(runner)
    with pytest.raises(ValueError, match="not registered"):
        NodeRunnerRegistry().execute(_profile(), "LSTMBlackbox")


def test_registry_validates_and_exposes_typed_output_artifacts(tmp_path):
    model = tmp_path / "model.onnx"
    model.write_bytes(b"onnx")
    output = ArtifactRef.from_local_file(
        "blackbox-test:network:model",
        model,
        kind="model",
        format="onnx",
    )
    registry = NodeRunnerRegistry()
    registry.register(
        FunctionNodeRunner(
            "LSTMBlackbox",
            lambda _context: NodeExecutionResult(
                output_artifacts={"model": output},
            ),
        )
    )

    result = registry.execute(_profile(), "LSTMBlackbox")

    assert result.output_artifacts == {"model": output}
    assert result.stage_result()["output_artifacts"]["model"]["format"] == "onnx"


def test_registry_rejects_undeclared_output_artifact(tmp_path):
    model = tmp_path / "model.onnx"
    model.write_bytes(b"onnx")
    registry = NodeRunnerRegistry()
    registry.register(
        FunctionNodeRunner(
            "LSTMBlackbox",
            lambda _context: NodeExecutionResult(
                output_artifacts={"wrong": ArtifactRef.from_local_file("wrong", model)},
            ),
        )
    )

    with pytest.raises(NodeExecutionError, match="undeclared output ports"):
        registry.execute(_profile(), "LSTMBlackbox")


def test_execution_envelope_round_trips_and_executes_without_profile(tmp_path):
    model = tmp_path / "model.onnx"
    model.write_bytes(b"onnx")
    output = ArtifactRef.from_local_file(
        "blackbox-test:network:model",
        model,
        kind="model",
        format="onnx",
    )
    original = NodeExecutionEnvelope.from_profile(
        _profile(),
        "LSTMBlackbox",
        execution_fingerprint="f" * 64,
    )
    restored = NodeExecutionEnvelope.from_dict(original.to_dict())
    registry = NodeRunnerRegistry()
    registry.register(
        FunctionNodeRunner(
            "LSTMBlackbox",
            lambda context: NodeExecutionResult(
                metrics={"graph_id": context.envelope.graph_id},
                output_artifacts={"model": output},
            ),
        )
    )

    result = registry.execute_envelope(restored)

    assert restored == original
    assert result.metrics == {"graph_id": "blackbox-test"}
    assert result.output_artifacts == {"model": output}
    assert result.node_id == "network"


def test_execution_envelope_rejects_missing_inputs_and_non_json_parameters():
    profile = _profile()
    graph = profile.graph
    node = graph.nodes[0]
    with pytest.raises(ValueError, match="missing=training_data"):
        NodeExecutionEnvelope(
            graph_id=graph.graph_id,
            component=node.component,
            node_id=node.node_id,
            stage_id="stage-1",
            input_ports=("training_data",),
        ).validate()

    with pytest.raises(ValueError, match="JSON serializable"):
        NodeExecutionEnvelope(
            graph_id=graph.graph_id,
            component=node.component,
            node_id=node.node_id,
            stage_id="stage-1",
            parameters={"bad": object()},
        ).validate()


def test_execution_envelope_can_be_built_before_production_shape_routing():
    graph = ModelGraph(
        graph_id="future-transform",
        name="future transform",
        nodes=(
            ComponentNode(
                node_id="normalize",
                component="Normalizer",
                kind=ComponentKind.TRANSFORM,
                input_ports=("raw",),
                output_ports=("normalized",),
                parameters={"method": "zscore"},
            ),
        ),
        output_node="normalize",
    )
    plan = ExecutionPlanner.build(graph)
    raw = ArtifactRef.from_value({"artifact_id": "raw-dataset", "version": "v1"})

    envelope = NodeExecutionEnvelope.from_plan(
        graph,
        plan,
        "normalize",
        inputs={"raw": raw},
        execution_fingerprint="a" * 64,
    )

    assert envelope.component == "Normalizer"
    assert envelope.stage_id == "stage-1"
    assert envelope.parameters == {"method": "zscore"}
