from pathlib import Path

import pytest
import yaml

from dsnnml.domain.execution import (
    ExecutionShape,
    GraphExecutionProfile,
    ProductionReadinessError,
)
from dsnnml.domain.model_graph import (
    ComponentKind,
    ComponentNode,
    ExecutionPlanner,
    GraphEdge,
    LegacyModelGraphAdapter,
    ModelGraph,
)
from dsnnml.tools.config_parser import ConfigParser

_ROOT = Path(__file__).parent.parent.parent


def _recipe(name):
    raw = yaml.safe_load(
        (_ROOT / "configs" / "recipes" / name).read_text(encoding="utf-8")
    )
    graph = ModelGraph.from_dict(raw)
    return graph, ExecutionPlanner.build(graph)


def test_shipped_blackbox_compiles_to_blackbox_shape():
    graph, plan = _recipe("blackbox_lstm.yaml")
    profile = GraphExecutionProfile.compile(graph, plan)
    assert profile.shape is ExecutionShape.BLACKBOX
    assert profile.node_id("LSTMBlackbox") == "network"
    assert profile.graph_native_blackbox is True
    assert profile.requires_legacy_config is False


def test_incomplete_blackbox_keeps_legacy_config_bridge():
    graph = ModelGraph(
        graph_id="legacy-blackbox",
        name="Legacy blackbox",
        nodes=(
            ComponentNode(
                "network",
                "LSTMBlackbox",
                ComponentKind.NEURAL_NETWORK,
                trainable=True,
            ),
        ),
        output_node="network",
    )
    profile = GraphExecutionProfile.compile(
        graph,
        ExecutionPlanner.build(graph),
    )

    assert profile.graph_native_blackbox is False
    assert profile.requires_legacy_config is True


def test_shipped_field_recipe_compiles_to_field_shape():
    graph, plan = _recipe("field_surrogate_staged.yaml")
    profile = GraphExecutionProfile.compile(graph, plan)
    assert profile.shape is ExecutionShape.FIELD_SURROGATE
    assert profile.stage_id("PODReducer") == "stage-1"
    assert profile.stage_id("GNNTopologyModel") == "stage-2"
    assert profile.stage_id("PODDecoder") == "stage-3"
    assert profile.graph_native_explicit_field is True
    assert profile.requires_legacy_config is False


def test_explicit_field_input_port_order_is_not_semantic():
    graph, _ = _recipe("field_surrogate_staged.yaml")
    raw = graph.to_dict()
    network = next(
        node for node in raw["nodes"] if node["component"] == "GNNTopologyModel"
    )
    network["input_ports"] = ["conditions", "coefficients"]
    reordered = ModelGraph.from_dict(raw)
    profile = GraphExecutionProfile.compile(
        reordered,
        ExecutionPlanner.build(reordered),
    )

    assert profile.graph_native_explicit_field is True
    assert profile.requires_legacy_config is False


def test_pod_lstm_rbf_recipe_compiles_to_field_shape():
    graph, plan = _recipe("field_surrogate_pod_lstm_rbf.yaml")
    profile = GraphExecutionProfile.compile(graph, plan)

    assert profile.shape is ExecutionShape.FIELD_SURROGATE
    assert profile.node_id("FieldSurrogate") == "surrogate"
    assert graph.nodes[0].input_ports == ("training_data",)
    assert profile.requires_legacy_config is False


def test_wrong_field_topology_is_not_production_ready():
    graph = ModelGraph(
        graph_id="wrong-topology",
        name="Wrong topology",
        nodes=(
            ComponentNode("pod", "PODReducer", ComponentKind.REDUCTION),
            ComponentNode(
                "gnn",
                "GNNTopologyModel",
                ComponentKind.NEURAL_NETWORK,
                trainable=True,
            ),
            ComponentNode("decode", "PODDecoder", ComponentKind.RECONSTRUCTION),
        ),
        edges=(GraphEdge("pod", "decode"), GraphEdge("gnn", "decode", target_port="model")),
        output_node="decode",
    )
    plan = ExecutionPlanner.build(graph)
    with pytest.raises(ProductionReadinessError, match="must connect"):
        GraphExecutionProfile.compile(graph, plan)


def test_repeated_component_waits_for_per_node_production_adapter():
    graph = ModelGraph(
        graph_id="repeated-lstm",
        name="Repeated LSTM",
        nodes=(
            ComponentNode(
                "first",
                "LSTMBlackbox",
                ComponentKind.NEURAL_NETWORK,
                trainable=True,
                input_ports=("training_data",),
                output_ports=("features",),
            ),
            ComponentNode(
                "second",
                "LSTMBlackbox",
                ComponentKind.NEURAL_NETWORK,
                trainable=True,
                input_ports=("features",),
                output_ports=("model",),
            ),
        ),
        edges=(GraphEdge("first", "second", "features", "features"),),
        output_node="second",
    )

    with pytest.raises(
        ProductionReadinessError,
        match="repeated production components require a per-node execution adapter",
    ):
        GraphExecutionProfile.compile(graph, ExecutionPlanner.build(graph))


@pytest.mark.parametrize("recipe", ["reduction_pod.yaml", "reduction_dmd.yaml"])
def test_shipped_reduction_recipe_compiles_to_reduction_shape(recipe):
    graph, plan = _recipe(recipe)
    profile = GraphExecutionProfile.compile(graph, plan)
    assert profile.shape is ExecutionShape.REDUCTION
    assert profile.stage_id(graph.nodes[0].component) == "stage-1"
    assert profile.requires_legacy_config is False


@pytest.mark.parametrize(
    "recipe",
    [
        "reduction_krylov.yaml",
        "reduction_balanced_truncation.yaml",
    ],
)
def test_shipped_rom_recipe_compiles_to_reduction_shape(recipe):
    graph, plan = _recipe(recipe)
    profile = GraphExecutionProfile.compile(graph, plan)
    assert profile.shape is ExecutionShape.REDUCTION
    assert graph.nodes[0].input_ports == ("lti_system",)


def test_shipped_rbf_recipe_compiles_to_reconstruction_shape():
    graph, plan = _recipe("reconstruction_rbf.yaml")
    profile = GraphExecutionProfile.compile(graph, plan)

    assert profile.shape is ExecutionShape.RECONSTRUCTION
    assert profile.node_id("RBFLifter") == "lifter"
    assert profile.requires_legacy_config is False


def test_shipped_anomaly_recipe_has_distinct_offline_delivery():
    from dsnnml.domain.delivery import DeliveryCapabilityError, delivery_capability_for_profile

    graph, plan = _recipe("transformer_anomaly.yaml")
    profile = GraphExecutionProfile.compile(graph, plan)
    assert profile.shape is ExecutionShape.ANOMALY_DETECTION
    assert profile.requires_legacy_config is False
    capability = delivery_capability_for_profile(profile)
    assert capability.delivery_type == "offline_anomaly_detector"
    assert capability.require("onnx") == "onnx"
    assert capability.readiness_checks == ()
    assert capability.planned_formats == ()
    for format_name in ("fmu", "bundle"):
        with pytest.raises(DeliveryCapabilityError):
            capability.require(format_name)


@pytest.mark.parametrize("field,value", [
    ("trainable", False),
    ("kind", "reconstruction"),
    ("input_ports", ["windows"]),
    ("output_ports", ["prediction"]),
])
def test_anomaly_recipe_rejects_incompatible_node_contract(field, value):
    graph, _ = _recipe("transformer_anomaly.yaml")
    raw = graph.to_dict()
    raw["nodes"][0][field] = value
    graph = ModelGraph.from_dict(raw)
    with pytest.raises(ProductionReadinessError, match="one trainable neural_network"):
        GraphExecutionProfile.compile(graph, ExecutionPlanner.build(graph))


def test_standalone_reduction_requires_explicit_snapshot_port():
    graph = ModelGraph(
        graph_id="dmd",
        name="DMD",
        nodes=(ComponentNode("dmd", "DMDReducer", ComponentKind.REDUCTION),),
        output_node="dmd",
    )
    with pytest.raises(ProductionReadinessError, match="snapshots"):
        GraphExecutionProfile.compile(graph, ExecutionPlanner.build(graph))


def test_legacy_distortion_compiles_to_compatibility_shape():
    parsed = ConfigParser(_ROOT / "configs" / "shared_defaults.yaml").parse(
        _ROOT / "configs" / "subjects" / "distortion.yaml"
    )
    assert parsed.is_valid
    graph = LegacyModelGraphAdapter.from_training_config(parsed.config)
    profile = GraphExecutionProfile.compile(graph, ExecutionPlanner.build(graph))
    assert profile.shape is ExecutionShape.LEGACY_COMPOSITE
    assert profile.requires_legacy_config is True
