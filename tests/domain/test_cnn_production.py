"""Bounded production contract for supervised CNN grid-to-vector regression."""

from __future__ import annotations

import pytest

from dsnnml.domain.component_registry import component_catalog
from dsnnml.domain.delivery import DeliveryCapabilityError, delivery_capability_for_profile
from dsnnml.domain.execution import ExecutionShape, GraphExecutionProfile, ProductionReadinessError
from dsnnml.domain.model_graph import ExecutionPlanner, ModelGraph


def _graph():
    return {
        "graph_id": "cnn-grid-regression-v1",
        "name": "CNN supervised grid regression",
        "training_mode": "staged",
        "nodes": [
            {
                "node_id": "cnn",
                "component": "CNNFieldEncoder",
                "kind": "neural_network",
                "trainable": True,
                "input_ports": ["training_data"],
                "output_ports": ["predictions"],
                "parameters": {
                    "input_variables": ["temperature", "pressure"],
                    "output_variables": ["displacement"],
                    "grid_height": 4,
                    "grid_width": 5,
                },
            }
        ],
        "edges": [],
        "output_node": "cnn",
    }


def _profile(raw):
    graph = ModelGraph.from_dict(raw)
    return GraphExecutionProfile.compile(graph, ExecutionPlanner.build(graph))


def test_cnn_grid_regression_is_graph_native_and_onnx_only():
    profile = _profile(_graph())
    assert profile.shape is ExecutionShape.GRID_REGRESSION
    assert profile.stage_id("CNNFieldEncoder") == "stage-1"
    capability = delivery_capability_for_profile(profile)
    assert capability.delivery_type == "grid_regression_model"
    from dsnnml.fmu.packaging import available

    assert capability.deployable_formats == ("onnx",)
    assert capability.downloadable_formats == (("onnx", "fmu") if available() else ("onnx",))
    assert capability.planned_formats == (() if available() else ("fmu",))
    assert capability.readiness_checks == ()
    for unavailable in ("bundle",) if available() else ("fmu", "bundle"):
        with pytest.raises(DeliveryCapabilityError):
            capability.require(unavailable)


@pytest.mark.parametrize(
    "field,value",
    [
        ("trainable", False),
        ("kind", "reconstruction"),
        ("kind", "output"),
        ("input_ports", ["grids"]),
        ("input_ports", []),
        ("output_ports", ["features"]),
        ("output_ports", []),
    ],
)
def test_cnn_requires_one_trainable_regression_node(field, value):
    raw = _graph()
    raw["nodes"][0][field] = value
    with pytest.raises(ProductionReadinessError, match="one trainable neural_network"):
        _profile(raw)


@pytest.mark.parametrize(
    "parameters",
    [
        {},
        {"grid_height": 1},
        {"grid_width": True},
        {"grid_width": 3.5},
        {"input_variables": []},
        {"output_variables": [" "]},
        {"input_variables": ["a", " a "]},
        {"output_variables": "target"},
        {"checkpoint_interval_batches": -1},
        {"checkpoint_interval_batches": True},
        {"checkpoint_interval_batches": 1.5},
        {"checkpoint_interval_batches": "1"},
    ],
)
def test_cnn_requires_complete_minimum_graph_parameters(parameters):
    raw = _graph()
    if parameters:
        raw["nodes"][0]["parameters"].update(parameters)
    else:
        raw["nodes"][0]["parameters"] = {}
    message = "integer grid axes >=2: grid_height, grid_width" if set(parameters) & {"grid_height", "grid_width"} else "parameters"
    with pytest.raises(ProductionReadinessError, match=message):
        _profile(raw)


def test_cnn_does_not_advertise_joint_training():
    raw = _graph()
    raw["training_mode"] = "joint"
    with pytest.raises(ProductionReadinessError, match="training_mode=staged"):
        _profile(raw)


def test_cnn_cannot_bypass_standalone_guard_by_claiming_to_be_a_constraint():
    raw = _graph()
    raw["nodes"][0]["kind"] = "physics_constraint"
    raw["nodes"][0]["parameters"]["target_node"] = "other"
    raw["nodes"].append(
        {
            "node_id": "other",
            "component": "LSTMBlackbox",
            "kind": "neural_network",
            "trainable": True,
        }
    )
    raw["output_node"] = "other"
    with pytest.raises(ProductionReadinessError, match="one trainable neural_network"):
        _profile(raw)


@pytest.mark.parametrize(
    "component,kind,trainable",
    [
        ("PINNConstraint", "physics_constraint", False),
        ("LSTMBlackbox", "neural_network", True),
        ("PODReducer", "reduction", False),
    ],
)
def test_cnn_rejects_pinn_and_arbitrary_feature_chains(component, kind, trainable):
    raw = _graph()
    raw["nodes"].append(
        {
            "node_id": "other",
            "component": component,
            "kind": kind,
            "trainable": trainable,
            "input_ports": ["features"],
            "output_ports": ["result"],
            "parameters": {"target_node": "cnn"} if component == "PINNConstraint" else {},
        }
    )
    raw["edges"] = [
        {
            "source_node": "cnn",
            "target_node": "other",
            "source_port": "predictions",
            "target_port": "features",
        }
    ]
    raw["output_node"] = "other"
    with pytest.raises(ProductionReadinessError):
        _profile(raw)


def test_cnn_catalog_declares_only_implemented_supervised_contract():
    catalog = {item.component: item.to_dict() for item in component_catalog()}
    assert "CNNFieldEncoder" in {item.component for item in component_catalog(status="production")}
    cnn = catalog["CNNFieldEncoder"]
    assert cnn["status"] == "production" and cnn["trainable"] is True
    assert cnn["export_formats"] == ["onnx"]
    assert cnn["planned_formats"] == cnn["readiness_checks"] == []
    assert cnn["node_contracts_complete"] is True
    assert cnn["parameter_schema"]["required"] == [
        "input_variables",
        "output_variables",
    ]
    dimensions = cnn["parameter_schema"]["allOf"][0]
    assert dimensions["then"]["required"] == ["grid_length"]
    assert dimensions["else"]["then"]["required"] == ["grid_depth", "grid_height", "grid_width"]
    assert dimensions["else"]["else"]["required"] == ["grid_height", "grid_width"]
    assert cnn["default_parameters"] == {
        "channels": [16, 32],
        "kernel_size": 3,
        "epochs": 20,
        "batch_size": 16,
        "lr": 0.001,
        "seed": 42,
    }
    properties = cnn["parameter_schema"]["properties"]
    assert "in_channels" not in properties and "n_outputs" not in properties
    assert all(
        properties[name].get("description") for name in properties
    )
    assert len(cnn["node_contracts"]) == 1
    contract = cnn["node_contracts"][0]
    assert contract["execution_shapes"] == ["grid_regression"]
    assert contract["recipe_ids"] == ["cnn-grid-regression-v1"]
    assert contract["input_ports"][0]["name"] == "training_data"
    assert contract["input_ports"][0]["artifact_formats"] == ["npz"]
    assert contract["output_ports"][0]["name"] == "predictions"
    assert set(contract["parameter_names"]) == set(properties)
    assert "epoch-level resume" not in catalog["TransformerAnomalyDetector"]["description"]
