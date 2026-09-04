from pathlib import Path

import pytest
import yaml

from dsnnml.domain.model_graph import (
    ComponentKind,
    ComponentNode,
    ExecutionPlanner,
    GraphEdge,
    GraphValidationError,
    LegacyModelGraphAdapter,
    ModelGraph,
    ProductionOrder,
)
from dsnnml.tools.config_parser import ConfigParser

_ROOT = Path(__file__).parent.parent.parent


def _field_surrogate_graph() -> ModelGraph:
    return ModelGraph(
        graph_id="field-surrogate-v1",
        name="Field surrogate",
        nodes=(
            ComponentNode("pod", "PODReducer", ComponentKind.REDUCTION),
            ComponentNode(
                "network",
                "LSTMBlackbox",
                ComponentKind.NEURAL_NETWORK,
                trainable=True,
            ),
            ComponentNode("reconstruct", "RBFLifter", ComponentKind.RECONSTRUCTION),
            ComponentNode(
                "physics",
                "PINNConstraint",
                ComponentKind.PHYSICS_CONSTRAINT,
                parameters={"target_node": "network", "equations": ["mass_conservation"]},
            ),
        ),
        edges=(
            GraphEdge("pod", "network"),
            GraphEdge("network", "reconstruct"),
        ),
        output_node="reconstruct",
    )


def test_staged_plan_preserves_pipeline_order():
    plan = ExecutionPlanner.build(_field_surrogate_graph())
    assert [stage.node_ids for stage in plan.stages] == [
        ("pod",),
        ("network",),
        ("reconstruct",),
    ]
    assert plan.stages[0].cacheable is True
    assert plan.stages[1].trainable is True


def test_cycle_is_rejected():
    graph = ModelGraph(
        graph_id="bad",
        name="Bad graph",
        nodes=(
            ComponentNode("a", "A", ComponentKind.TRANSFORM),
            ComponentNode("b", "B", ComponentKind.OUTPUT),
        ),
        edges=(GraphEdge("a", "b"), GraphEdge("b", "a")),
        output_node="b",
    )
    with pytest.raises(GraphValidationError, match="acyclic"):
        graph.validate()


def test_constraint_must_target_trainable_node():
    graph = _field_surrogate_graph()
    bad_nodes = tuple(
        ComponentNode(
            node.node_id,
            node.component,
            node.kind,
            trainable=False if node.node_id == "network" else node.trainable,
            parameters=node.parameters,
        )
        for node in graph.nodes
    )
    with pytest.raises(GraphValidationError, match="trainable"):
        ModelGraph(
            graph_id=graph.graph_id,
            name=graph.name,
            nodes=bad_nodes,
            edges=graph.edges,
            output_node=graph.output_node,
        ).validate()


def test_disconnected_computational_node_is_rejected():
    graph = ModelGraph(
        graph_id="disconnected",
        name="Disconnected",
        nodes=(
            ComponentNode("network", "LSTMBlackbox", ComponentKind.NEURAL_NETWORK),
            ComponentNode("unused", "PODReducer", ComponentKind.REDUCTION),
        ),
        output_node="network",
    )
    with pytest.raises(GraphValidationError, match="do not contribute"):
        graph.validate()


def test_production_order_always_declares_one_output_asset():
    order = ProductionOrder(
        order_id="PO-1",
        name="Field model order",
        recipe_snapshot=_field_surrogate_graph(),
        data_bindings={"training_data": "dataset-v3"},
    )
    assert order.to_dict()["output_asset_count"] == 1


def test_legacy_combined_config_adapts_to_single_output_graph():
    parser = ConfigParser(_ROOT / "configs" / "shared_defaults.yaml")
    result = parser.parse(_ROOT / "configs" / "subjects" / "distortion.yaml")
    assert result.is_valid

    graph = LegacyModelGraphAdapter.from_training_config(result.config)
    graph.validate()

    assert graph.output_node == "model_output"
    assert sum(node.kind is ComponentKind.OUTPUT for node in graph.nodes) == 1
    assert any(node.component == "PINNConstraint" for node in graph.nodes)
    assert ExecutionPlanner.build(graph).stages


@pytest.mark.parametrize(
    "recipe_name",
    ["blackbox_lstm.yaml", "field_surrogate_staged.yaml"],
)
def test_shipped_v4_recipes_are_valid(recipe_name):
    raw = yaml.safe_load(
        (_ROOT / "configs" / "recipes" / recipe_name).read_text(encoding="utf-8")
    )
    graph = ModelGraph.from_dict(raw)
    assert graph.output_node
    assert ExecutionPlanner.build(graph).stages
